"""
Vision Predictor for BrainTumorAI v2.
Loads the trained ConvNeXt-Tiny checkpoint and executes inference with exact preprocessing.
DOES NOT retrain the model.
"""

import os
from typing import Dict, Any, Union, Optional
import numpy as np
from PIL import Image
import cv2

# Class definitions exactly matching training configuration
CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]
CLASS_DISPLAY_NAMES = {
    "glioma": "Glioma",
    "meningioma": "Meningioma",
    "notumor": "No Tumor",
    "pituitary": "Pituitary",
}


class VisionPredictor:
    """Encapsulates image preprocessing and model inference for brain tumor classification."""

    def __init__(self, model_path: Optional[str] = None):
        self.model_path = model_path or self._resolve_default_model_path()
        self.model = None
        self.device = "CPU"
        self._load_model()

    def _resolve_default_model_path(self) -> str:
        """Locate the existing trained model checkpoint."""
        candidate_paths = [
            "saved_models/convnext_tiny_brain_tumor_gpu.keras",
            "saved_models/convnext_tiny_brain_tumor.keras",
            "../saved_models/convnext_tiny_brain_tumor_gpu.keras",
            "../saved_models/convnext_tiny_brain_tumor.keras",
        ]
        for cp in candidate_paths:
            if os.path.exists(cp):
                return os.path.abspath(cp)
        # Default fallback
        return os.path.abspath("saved_models/convnext_tiny_brain_tumor_gpu.keras")

    def _load_model(self):
        """Loads the pre-trained Keras model without modifying weights or architecture."""
        import tensorflow as tf

        # Configure physical devices
        gpus = tf.config.list_physical_devices("GPU")
        if gpus:
            for gpu in gpus:
                try:
                    tf.config.experimental.set_memory_growth(gpu, True)
                except Exception:
                    pass
            self.device = f"GPU ({gpus[0].name})"
        else:
            self.device = "CPU"

        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Trained model checkpoint not found at: {self.model_path}")

        try:
            self.model = tf.keras.models.load_model(self.model_path, compile=False)
        except Exception:
            # Reconstruct architecture and load weights directly
            from src.models.convnext_model import build_convnext_tiny_model
            self.model = build_convnext_tiny_model(weights=None)
            self.model.load_weights(self.model_path)

    def preprocess_image(self, image_input: Union[str, np.ndarray, Image.Image]) -> np.ndarray:
        """Preprocesses input image into (1, 224, 224, 3) float32 array.
        Matches exact training pipeline: 224x224, RGB, float32 [0, 255].
        """
        if isinstance(image_input, str):
            if not os.path.exists(image_input):
                raise FileNotFoundError(f"Image file not found: {image_input}")
            img_bgr = cv2.imread(image_input)
            if img_bgr is None:
                raise ValueError(f"Failed to read image at: {image_input}")
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        elif isinstance(image_input, Image.Image):
            img_rgb = np.array(image_input.convert("RGB"), dtype=np.uint8)
        elif isinstance(image_input, np.ndarray):
            if image_input.ndim == 2:
                # Grayscale to RGB
                img_rgb = cv2.cvtColor(image_input, cv2.COLOR_GRAY2RGB)
            elif image_input.shape[-1] == 4:
                # RGBA to RGB
                img_rgb = cv2.cvtColor(image_input, cv2.COLOR_RGBA2RGB)
            else:
                img_rgb = image_input
        else:
            # Handle file-like objects
            pil_img = Image.open(image_input).convert("RGB")
            img_rgb = np.array(pil_img, dtype=np.uint8)

        # Resize to 224x224
        resized_rgb = cv2.resize(img_rgb, (224, 224), interpolation=cv2.INTER_AREA)
        # Expand batch dimension and convert to float32
        tensor_batch = np.expand_dims(resized_rgb.astype(np.float32), axis=0)
        return tensor_batch

    def predict(self, image_input: Union[str, np.ndarray, Image.Image]) -> Dict[str, Any]:
        """Executes vision model inference on input image.

        Returns structured dict:
        {
          "prediction": "Glioma",
          "raw_class": "glioma",
          "confidence": 0.985,
          "probabilities": {
            "glioma": 0.985,
            "meningioma": 0.010,
            "notumor": 0.003,
            "pituitary": 0.002
          },
          "model": "convnext_tiny_brain_tumor_gpu.keras",
          "device": "GPU"
        }
        """
        img_tensor = self.preprocess_image(image_input)
        raw_preds = self.model.predict(img_tensor, verbose=0)[0]

        # Softmax / probability validation
        probs = [float(p) for p in raw_preds]
        prob_dict = {cls_name: float(probs[i]) for i, cls_name in enumerate(CLASSES)}

        top_idx = int(np.argmax(probs))
        top_raw_class = CLASSES[top_idx]
        top_display_name = CLASS_DISPLAY_NAMES[top_raw_class]
        top_confidence = float(probs[top_idx])

        return {
            "prediction": top_display_name,
            "raw_class": top_raw_class,
            "confidence": round(top_confidence, 4),
            "probabilities": {k: round(v, 4) for k, v in prob_dict.items()},
            "model": os.path.basename(self.model_path),
            "device": self.device,
        }
