"""
Unified Multimodal Inference Pipeline for BrainTumorAI v2.
Combines deep learning vision predictions, probability uncertainty analysis,
heuristic domain-shift (OOD) screening, Grad-CAM visual attention mapping,
and source-grounded medical literature retrieval.
"""

from typing import Dict, Any, Union, Optional, List
import numpy as np
from PIL import Image

from .vision_predictor import VisionPredictor
from .safety import ProbabilityAnalyzer, DomainShiftDetector
from .gradcam import GradCAMGenerator
from .knowledge_context import KnowledgeContextRetriever


class BrainTumorInferencePipeline:
    """Orchestrates image classification with safety/uncertainty screening, Grad-CAM, and RAG context."""

    def __init__(
        self,
        vision_predictor: Optional[VisionPredictor] = None,
        knowledge_retriever: Optional[KnowledgeContextRetriever] = None,
        probability_analyzer: Optional[ProbabilityAnalyzer] = None,
        domain_shift_detector: Optional[DomainShiftDetector] = None,
        gradcam_generator: Optional[GradCAMGenerator] = None,
        model_path: Optional[str] = None,
        base_dir: Optional[str] = None,
        gradcam_output_dir: str = "results/v2_gradcam",
    ):
        self.vision_predictor = vision_predictor or VisionPredictor(model_path=model_path)
        self.knowledge_retriever = knowledge_retriever or KnowledgeContextRetriever(base_dir=base_dir)
        self.probability_analyzer = probability_analyzer or ProbabilityAnalyzer()
        self.domain_shift_detector = domain_shift_detector or DomainShiftDetector()
        self.gradcam_generator = gradcam_generator or GradCAMGenerator(output_dir=gradcam_output_dir)

    def analyze(
        self,
        image_input: Union[str, np.ndarray, Image.Image],
        modality: str = "MRI",
        sequence: Optional[str] = None,
        topics: Optional[List[str]] = None,
        top_k_knowledge: int = 3,
        top_k_papers: int = 3,
        generate_gradcam: bool = True,
    ) -> Dict[str, Any]:
        """Analyzes an input brain MRI image and retrieves corresponding clinical context.

        Returns structured payload:
        {
          "prediction": "Glioma",
          "confidence": 0.985,
          "probabilities": { ... },
          "uncertainty_status": "HIGH_CONFIDENCE_STATISTICAL" | "LOW_CONFIDENCE_STATISTICAL" | "UNCERTAIN_STATISTICAL",
          "probability_analysis": { ... },
          "domain_shift_status": "IN_DISTRIBUTION_LIKE" | "POSSIBLE_DOMAIN_SHIFT" | "UNKNOWN",
          "ood_analysis": { ... },
          "gradcam_path": "results/v2_gradcam/...",
          "medical_context": [ ... ],
          "research_papers": [ ... ],
          "sources": [ ... ],
          "limitations": [ ... ],
          "model_info": { ... }
        }
        """
        # 1. Vision model prediction (does NOT retrain or modify model)
        vision_res = self.vision_predictor.predict(image_input)
        pred_class = vision_res["prediction"]
        pred_probs = vision_res["probabilities"]
        confidence = vision_res["confidence"]

        # 2. Probability & Uncertainty Analysis (entropy, margin, confidence tiers)
        prob_analysis = self.probability_analyzer.analyze(pred_probs)
        uncertainty_status = prob_analysis["uncertainty_status"]

        # 3. OOD / Domain-Shift Analysis (resolution, aspect ratio, luminance, background ratio)
        ood_analysis = self.domain_shift_detector.detect(image_input)
        domain_shift_status = ood_analysis["domain_shift_status"]

        # 4. Grad-CAM visual explanation
        gradcam_path = None
        if generate_gradcam and self.vision_predictor.model is not None:
            try:
                img_tensor = self.vision_predictor.preprocess_image(image_input)
                orig_rgb = np.clip(img_tensor[0], 0, 255).astype(np.uint8)
                gradcam_res = self.gradcam_generator.generate(
                    model=self.vision_predictor.model,
                    img_tensor=img_tensor,
                    original_rgb=orig_rgb,
                    pred_label=pred_class,
                    save_to_disk=True,
                )
                gradcam_path = gradcam_res.get("saved_path")
            except Exception as e:
                print(f"[WARN] Grad-CAM generation encountered issue: {e}")
                gradcam_path = None

        # 5. Retrieve grounded knowledge without overriding vision prediction
        context_res = self.knowledge_retriever.get_context(
            predicted_class=pred_class,
            probability_distribution=pred_probs,
            modality=modality,
            sequence=sequence,
            topics=topics,
            top_k_knowledge=top_k_knowledge,
            top_k_papers=top_k_papers,
        )

        # 6. Assemble contextual limitations & safety flags
        limitations = list(context_res.get("limitations", []))
        if uncertainty_status != "HIGH_CONFIDENCE_STATISTICAL":
            flags_str = ", ".join(prob_analysis.get("flags", [])) or "Ambiguous probability distribution"
            limitations.insert(
                0,
                f"STATISTICAL UNCERTAINTY FLAGGED ({uncertainty_status}): {flags_str}. Top-1 probability: {confidence*100:.1f}%, Margin: {prob_analysis['probability_margin']:.2f}, Entropy: {prob_analysis['entropy']:.2f}."
            )
        if domain_shift_status == "POSSIBLE_DOMAIN_SHIFT":
            ood_flags_str = ", ".join(ood_analysis.get("flags", [])) or "Low-level image statistics anomaly"
            limitations.insert(
                0,
                f"POSSIBLE DOMAIN SHIFT / OOD DETECTED: {ood_flags_str}. Image characteristics deviate from expected brain MRI distribution."
            )

        # 7. Assemble unified diagnostic payload
        return {
            "prediction": pred_class,
            "confidence": confidence,
            "probabilities": pred_probs,
            "uncertainty_status": uncertainty_status,
            "probability_analysis": prob_analysis,
            "domain_shift_status": domain_shift_status,
            "ood_analysis": ood_analysis,
            "gradcam_path": gradcam_path,
            "medical_context": context_res["medical_context"],
            "research_papers": context_res["research_papers"],
            "sources": context_res["sources"],
            "limitations": limitations,
            "model_info": {
                "checkpoint": vision_res["model"],
                "device": vision_res["device"],
                "query_used": context_res["query_used"],
            }
        }
