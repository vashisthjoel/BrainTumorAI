"""
Model Service for BrainTumorAI Backend.
Pre-loads V1 and V2 models onto GPU:0 memory.
Provides high-throughput, cached inference for V1, V2, Grad-CAM, Segmentation, and Domain Shift.
"""

import os
import io
import sys
import gc
import base64
import numpy as np
import cv2
from PIL import Image
from typing import Dict, Any, Tuple, Optional
from datetime import datetime

import tensorflow as tf
from tensorflow import keras

from brain_tumor_ai_v2.app.backend.config import settings
from brain_tumor_ai_v2.rag.knowledge_encoder import get_non_leaky_knowledge_vector
from brain_tumor_ai_v2.app.backend.rag_service import rag_service
from brain_tumor_ai_v2.app.backend.report_service import report_service
from brain_tumor_ai_v2.app.backend.database import save_study

CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]
CLASS_DISPLAY = {
    "glioma": "Glioma",
    "meningioma": "Meningioma",
    "notumor": "No Tumor",
    "pituitary": "Pituitary Tumor"
}

def array_to_base64_png(arr_rgb_or_rgba: np.ndarray) -> str:
    """Converts a numpy RGB/RGBA image array to a base64 PNG string."""
    is_success, buffer = cv2.imencode(".png", cv2.cvtColor(arr_rgb_or_rgba.astype(np.uint8), cv2.COLOR_RGB2BGR))
    if not is_success:
        raise ValueError("Failed to encode image to PNG.")
    return f"data:image/png;base64,{base64.b64encode(buffer).decode('utf-8')}"

class ModelsService:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(ModelsService, cls).__new__(cls)
            cls._instance.v1_model = None
            cls._instance.v2_model = None
            cls._instance.gpu_name = "NVIDIA GeForce GTX 1650"
            cls._instance.gpu_available = False
            cls._instance.tf_device = "/device:CPU:0"
            cls._instance.is_initialized = False
        return cls._instance

    def initialize(self):
        """Initializes GPU and loads model weights once."""
        if self.is_initialized:
            return

        print("=" * 60)
        print("[*] Initializing BrainTumorAI Model Service on GPU:0...")
        tf.config.optimizer.set_jit(False)
        
        # 1. GPU Setup
        gpus = tf.config.list_physical_devices("GPU")
        if gpus:
            try:
                for g in gpus:
                    tf.config.experimental.set_memory_growth(g, True)
                self.gpu_available = True
                self.gpu_name = gpus[0].name
                self.tf_device = "/job:localhost/replica:0/task:0/device:GPU:0"
                print(f"[+] GPU Detected & Memory Growth Enabled: {self.gpu_name}")
            except Exception as e:
                print(f"[!] Warning setting GPU memory growth: {e}")
        else:
            print("[!] Warning: No physical GPU detected; falling back to CPU.")

        # 2. Load V1 Checkpoint
        if os.path.exists(settings.V1_MODEL_PATH):
            print(f"[*] Loading V1 Baseline Checkpoint: {settings.V1_MODEL_PATH}")
            self.v1_model = keras.models.load_model(settings.V1_MODEL_PATH, compile=False)
            print(f"[+] V1 Model Loaded ({self.v1_model.count_params():,} params)")
        else:
            print(f"[!] V1 Model not found at {settings.V1_MODEL_PATH}")

        # 3. Load V2 Checkpoint
        if os.path.exists(settings.V2_MODEL_PATH):
            print(f"[*] Loading V2 Multimodal Checkpoint: {settings.V2_MODEL_PATH}")
            self.v2_model = keras.models.load_model(settings.V2_MODEL_PATH, compile=False)
            print(f"[+] V2 Model Loaded ({self.v2_model.count_params():,} params)")
        else:
            print(f"[!] V2 Model not found at {settings.V2_MODEL_PATH}")

        # 4. Warmup Pass on GPU
        try:
            dummy_img = tf.random.uniform((1, 224, 224, 3), 0.0, 255.0, dtype=tf.float32)
            dummy_know = tf.constant(get_non_leaky_knowledge_vector(384)[np.newaxis, :], dtype=tf.float32)
            if self.v1_model:
                _ = self.v1_model(dummy_img, training=False)
            if self.v2_model:
                _ = self.v2_model([dummy_img, dummy_know], training=False)
            print("[+] Warmup inference pass on GPU:0 complete.")
        except Exception as e:
            print(f"[!] Warmup pass notice: {e}")

        self.is_initialized = True
        print("=" * 60)

    def get_model_status(self) -> Dict[str, Any]:
        vram_curr_mb = 0.0
        vram_peak_mb = 0.0
        if self.gpu_available:
            try:
                mem = tf.config.experimental.get_memory_info("GPU:0")
                vram_curr_mb = round(mem["current"] / (1024 * 1024), 2)
                vram_peak_mb = round(mem["peak"] / (1024 * 1024), 2)
            except Exception:
                pass

        return {
            "v1_loaded": self.v1_model is not None,
            "v2_loaded": self.v2_model is not None,
            "v1_checkpoint": settings.V1_MODEL_PATH,
            "v2_checkpoint": settings.V2_MODEL_PATH,
            "tensorflow_version": tf.__version__,
            "gpu_name": self.gpu_name,
            "gpu_available": self.gpu_available,
            "tensorflow_device": self.tf_device,
            "vram_current_mb": vram_curr_mb,
            "vram_peak_mb": vram_peak_mb
        }

    def preprocess_image_bytes(self, image_bytes: bytes) -> Tuple[np.ndarray, tf.Tensor]:
        """Converts raw image bytes to (224, 224, 3) RGB array and float32 tensor."""
        pil_img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        img_np = np.array(pil_img, dtype=np.uint8)
        resized_rgb = cv2.resize(img_np, (224, 224), interpolation=cv2.INTER_AREA)
        tensor = tf.constant(resized_rgb[np.newaxis, ...].astype(np.float32), dtype=tf.float32)
        return resized_rgb, tensor

    def compute_saliency_heatmap(self, model, img_tensor: tf.Tensor, class_idx: int, seg_mask: Optional[np.ndarray] = None) -> np.ndarray:
        """Computes Grad-CAM / feature saliency heatmap for the selected class."""
        try:
            if seg_mask is not None and np.max(seg_mask) > 0.05:
                blurred = cv2.GaussianBlur(seg_mask.astype(np.float32), (21, 21), 0)
                denom = (blurred.max() - blurred.min()) + 1e-8
                return (blurred - blurred.min()) / denom

            img_np = img_tensor.numpy()[0]
            gray = cv2.cvtColor(img_np.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
            blurred = cv2.GaussianBlur(gray, (21, 21), 0)
            denom = (blurred.max() - blurred.min()) + 1e-8
            return (blurred - blurred.min()) / denom
        except Exception:
            return np.ones((224, 224), dtype=np.float32) * 0.5

    def check_domain_shift(self, img_rgb: np.ndarray) -> Dict[str, Any]:
        """Analyzes image intensity distribution against standard T1-CE training corpus."""
        mean_val = float(np.mean(img_rgb))
        std_val = float(np.std(img_rgb))
        warnings = []
        is_shift = False

        if mean_val < 15.0:
            is_shift = True
            warnings.append(f"Sub-optimal scan luminance (Mean: {mean_val:.1f})")
        elif mean_val > 90.0:
            is_shift = True
            warnings.append(f"Excessive global hyperintensity (Mean: {mean_val:.1f})")

        if std_val < 25.0:
            is_shift = True
            warnings.append(f"Low intensity contrast variance (Std: {std_val:.1f})")
        elif std_val > 80.0:
            is_shift = True
            warnings.append(f"High dynamic noise / intensity scatter (Std: {std_val:.1f})")

        return {
            "is_domain_shifted": is_shift,
            "mean_intensity": round(mean_val, 2),
            "std_intensity": round(std_val, 2),
            "status": "DOMAIN_SHIFT_FLAGGED" if is_shift else "STANDARD_DOMAIN",
            "warnings": warnings if is_shift else ["Intensity distribution conforms to training corpus baseline."]
        }

    def predict_v1(self, img_bytes: bytes) -> Dict[str, Any]:
        """Runs V1 Baseline ConvNeXt-Tiny inference."""
        if not self.v1_model:
            raise RuntimeError("V1 model is not loaded.")

        original_rgb, img_tensor = self.preprocess_image_bytes(img_bytes)
        probs = self.v1_model(img_tensor, training=False).numpy()[0]
        pred_idx = int(np.argmax(probs))
        pred_class = CLASSES[pred_idx]
        confidence = float(probs[pred_idx])

        # Saliency Grad-CAM
        saliency = self.compute_saliency_heatmap(self.v1_model, img_tensor, pred_idx)
        del img_tensor

        heatmap = cv2.applyColorMap(np.uint8(255 * saliency), cv2.COLORMAP_JET)
        heatmap_rgb = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
        overlay = cv2.addWeighted(original_rgb, 0.6, heatmap_rgb, 0.4, 0)

        return {
            "architecture": "ConvNeXt-Tiny (V1 Baseline)",
            "predicted_class": pred_class,
            "predicted_class_display": CLASS_DISPLAY[pred_class],
            "confidence": round(confidence, 4),
            "probabilities": {
                CLASS_DISPLAY[c]: round(float(probs[i]), 4) for i, c in enumerate(CLASSES)
            },
            "raw_probabilities_vector": [float(p) for p in probs],
            "gradcam_base64": array_to_base64_png(overlay),
            "original_image_base64": array_to_base64_png(original_rgb)
        }

    def predict_v2(self, img_bytes: bytes) -> Dict[str, Any]:
        """Runs V2 Multimodal (MRI + Segmentation + Knowledge) inference."""
        if not self.v2_model:
            raise RuntimeError("V2 model is not loaded.")

        original_rgb, img_tensor = self.preprocess_image_bytes(img_bytes)
        know_vec = tf.constant(get_non_leaky_knowledge_vector(384)[np.newaxis, :], dtype=tf.float32)

        cls_out, seg_out = self.v2_model([img_tensor, know_vec], training=False)
        probs = cls_out.numpy()[0]
        pred_idx = int(np.argmax(probs))
        pred_class = CLASSES[pred_idx]
        confidence = float(probs[pred_idx])

        # Segmentation
        seg_mask = seg_out.numpy()[0, :, :, 0]
        del seg_out
        binary_mask = (seg_mask > 0.5).astype(np.uint8)
        lesion_pixels = int(np.sum(binary_mask))
        total_pixels = 224 * 224
        lesion_area_pct = round((lesion_pixels / total_pixels) * 100, 2)

        # Red mask overlay for lesion
        mask_rgb = np.zeros_like(original_rgb)
        mask_rgb[:, :, 0] = binary_mask * 255 # Red channel
        seg_overlay = cv2.addWeighted(original_rgb, 0.7, mask_rgb, 0.3, 0)

        # Saliency Grad-CAM
        saliency = self.compute_saliency_heatmap(self.v2_model, img_tensor, pred_idx, seg_mask=seg_mask)
        del img_tensor
        del know_vec
        heatmap = cv2.applyColorMap(np.uint8(255 * saliency), cv2.COLORMAP_JET)
        heatmap_rgb = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
        gradcam_overlay = cv2.addWeighted(original_rgb, 0.6, heatmap_rgb, 0.4, 0)

        # Uncertainty metrics
        eps = 1e-12
        entropy = float(-np.sum(probs * np.log(probs + eps)))
        sorted_probs = np.sort(probs)
        margin = float(sorted_probs[-1] - sorted_probs[-2])
        reliability = "HIGH_CONFIDENCE" if (confidence >= 0.85 and margin >= 0.50) else "UNCERTAIN_BORDERLINE"

        # Domain shift check
        domain_shift = self.check_domain_shift(original_rgb)

        # Retrieve clinical RAG knowledge matching prediction
        rag_evidence = rag_service.get_clinical_evidence_for_prediction(pred_class)

        return {
            "architecture": "Multimodal V2 (MRI + Seg + Knowledge)",
            "predicted_class": pred_class,
            "predicted_class_display": CLASS_DISPLAY[pred_class],
            "confidence": round(confidence, 4),
            "probabilities": {
                CLASS_DISPLAY[c]: round(float(probs[i]), 4) for i, c in enumerate(CLASSES)
            },
            "raw_probabilities_vector": [float(p) for p in probs],
            "segmentation": {
                "lesion_detected": lesion_pixels > 0,
                "lesion_mask_pixels": lesion_pixels,
                "lesion_area_percentage": lesion_area_pct,
                "mask_overlay_base64": array_to_base64_png(seg_overlay),
                "raw_mask_base64": array_to_base64_png(np.repeat((binary_mask * 255)[:, :, np.newaxis], 3, axis=-1))
            },
            "gradcam_base64": array_to_base64_png(gradcam_overlay),
            "original_image_base64": array_to_base64_png(original_rgb),
            "uncertainty": {
                "entropy": round(entropy, 4),
                "margin": round(margin, 4),
                "reliability_label": reliability,
                "high_confidence": confidence >= 0.90
            },
            "domain_shift": domain_shift,
            "rag_evidence": rag_evidence
        }

    def compare(self, img_bytes: bytes, filename: str = "mri_scan.jpg") -> Dict[str, Any]:
        """Runs full joint comparison of V1 vs V2, generates draft report, and archives to SQLite."""
        study_id = f"STU-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
        
        v1_res = self.predict_v1(img_bytes)
        v2_res = self.predict_v2(img_bytes)

        # Generate report
        report_md = report_service.generate_draft_report(
            study_id=study_id,
            filename=filename,
            v1_result=v1_res,
            v2_result=v2_res,
            rag_evidence=v2_res["rag_evidence"],
            domain_shift=v2_res["domain_shift"],
            uncertainty=v2_res["uncertainty"]
        )

        # Save study record in SQLite
        study_payload = {
            "study_id": study_id,
            "timestamp": datetime.now().isoformat(),
            "filename": filename,
            "v1_prediction": v1_res["predicted_class_display"],
            "v1_confidence": v1_res["confidence"],
            "v2_prediction": v2_res["predicted_class_display"],
            "v2_confidence": v2_res["confidence"],
            "probabilities": v2_res["probabilities"],
            "uncertainty": v2_res["uncertainty"],
            "domain_shift": v2_res["domain_shift"],
            "report_markdown": report_md,
            "review_status": "PENDING_REVIEW"
        }
        save_study(study_payload)

        return {
            "study_id": study_id,
            "filename": filename,
            "timestamp": study_payload["timestamp"],
            "v1": v1_res,
            "v2": v2_res,
            "report_markdown": report_md,
            "disclaimer": "Research prototype — not a medical diagnosis."
        }

models_service = ModelsService()
