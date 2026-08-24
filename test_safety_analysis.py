"""
Unit and integration tests for BrainTumorAI v2 Safety, Uncertainty, and Domain-Shift Analysis Layer.
Tests ProbabilityAnalyzer, DomainShiftDetector, GradCAMGenerator, and Unified Pipeline Output.
"""

import os
import sys
import unittest
import numpy as np
from PIL import Image

# Ensure package roots are in sys.path
script_dir = os.path.dirname(os.path.abspath(__file__))
pkg_root = os.path.abspath(os.path.join(script_dir, "..", ".."))
if pkg_root not in sys.path:
    sys.path.insert(0, pkg_root)

from brain_tumor_ai_v2.inference.safety import ProbabilityAnalyzer, DomainShiftDetector
from brain_tumor_ai_v2.inference.gradcam import GradCAMGenerator
from brain_tumor_ai_v2.inference.vision_predictor import VisionPredictor
from brain_tumor_ai_v2.inference.pipeline import BrainTumorInferencePipeline


class TestSafetyAnalysis(unittest.TestCase):

    def setUp(self):
        self.prob_analyzer = ProbabilityAnalyzer()
        self.domain_detector = DomainShiftDetector()
        self.gradcam_gen = GradCAMGenerator(output_dir="results/v2_gradcam")

    def test_1_high_confidence_distribution(self):
        """Verify high-confidence distribution gets categorized as HIGH_CONFIDENCE_STATISTICAL."""
        probs = {"glioma": 0.94, "meningioma": 0.03, "notumor": 0.02, "pituitary": 0.01}
        res = self.prob_analyzer.analyze(probs)
        self.assertEqual(res["uncertainty_status"], "HIGH_CONFIDENCE_STATISTICAL")
        self.assertEqual(res["top1_class"], "glioma")
        self.assertAlmostEqual(res["top1_probability"], 0.94, places=2)
        self.assertAlmostEqual(res["probability_margin"], 0.91, places=2)
        self.assertLess(res["normalized_entropy"], 0.50)
        self.assertEqual(len(res["flags"]), 0)

    def test_2_low_confidence_distribution(self):
        """Verify intermediate confidence distribution gets categorized as LOW_CONFIDENCE_STATISTICAL."""
        probs = {"glioma": 0.62, "meningioma": 0.28, "notumor": 0.06, "pituitary": 0.04}
        res = self.prob_analyzer.analyze(probs)
        self.assertEqual(res["uncertainty_status"], "LOW_CONFIDENCE_STATISTICAL")
        self.assertEqual(res["top1_class"], "glioma")
        self.assertAlmostEqual(res["probability_margin"], 0.34, places=2)

    def test_3_uncertain_ambiguous_distribution(self):
        """Verify nearly uniform or low top-1 distribution gets categorized as UNCERTAIN_STATISTICAL."""
        probs = {"glioma": 0.28, "meningioma": 0.26, "notumor": 0.24, "pituitary": 0.22}
        res = self.prob_analyzer.analyze(probs)
        self.assertEqual(res["uncertainty_status"], "UNCERTAIN_STATISTICAL")
        self.assertIn("LOW_TOP1_CONFIDENCE", res["flags"])
        self.assertIn("NARROW_TOP1_TOP2_MARGIN", res["flags"])
        self.assertIn("HIGH_DISTRIBUTION_ENTROPY", res["flags"])

    def test_4_probability_margin_calculation(self):
        """Verify exact calculation of top-1 vs top-2 probability gap."""
        probs = {"glioma": 0.75, "meningioma": 0.15, "notumor": 0.05, "pituitary": 0.05}
        res = self.prob_analyzer.analyze(probs)
        self.assertAlmostEqual(res["probability_margin"], 0.60, places=4)
        self.assertEqual(res["top1_class"], "glioma")
        self.assertEqual(res["top2_class"], "meningioma")

    def test_5_entropy_calculation(self):
        """Verify Shannon entropy calculation for deterministic vs uniform distributions."""
        # Near zero entropy (deterministic)
        det_probs = {"glioma": 0.9997, "meningioma": 0.0001, "notumor": 0.0001, "pituitary": 0.0001}
        det_res = self.prob_analyzer.analyze(det_probs)
        self.assertLess(det_res["entropy"], 0.05)
        self.assertLess(det_res["normalized_entropy"], 0.05)

        # Max entropy (uniform 4-class: ln(4) approx 1.3863, normalized = 1.0)
        unif_probs = {"glioma": 0.25, "meningioma": 0.25, "notumor": 0.25, "pituitary": 0.25}
        unif_res = self.prob_analyzer.analyze(unif_probs)
        self.assertAlmostEqual(unif_res["normalized_entropy"], 1.0, places=2)

    def test_6_ood_in_distribution_like(self):
        """Verify standard simulated brain MRI array passes as IN_DISTRIBUTION_LIKE."""
        # Simulate standard brain slice: square 224x224, central gray matter (mean ~80), dark skull margin (<15)
        img = np.zeros((224, 224, 3), dtype=np.uint8)
        img[40:184, 40:184, :] = np.random.randint(60, 160, (144, 144, 3), dtype=np.uint8)
        res = self.domain_detector.detect(img)
        self.assertEqual(res["domain_shift_status"], "IN_DISTRIBUTION_LIKE")
        self.assertEqual(len(res["flags"]), 0)
        self.assertAlmostEqual(res["metrics"]["aspect_ratio"], 1.0, places=2)

    def test_7_ood_anomalous_images(self):
        """Verify extreme aspect ratio, blank images, and overexposed images trigger POSSIBLE_DOMAIN_SHIFT."""
        # 1. Extreme Aspect Ratio
        wide_img = np.random.randint(50, 150, (100, 400, 3), dtype=np.uint8)
        res_wide = self.domain_detector.detect(wide_img)
        self.assertEqual(res_wide["domain_shift_status"], "POSSIBLE_DOMAIN_SHIFT")
        self.assertTrue(any("ASPECT_RATIO" in f for f in res_wide["flags"]))

        # 2. Blank uniform image (low contrast/std)
        blank_img = np.ones((224, 224, 3), dtype=np.uint8) * 128
        res_blank = self.domain_detector.detect(blank_img)
        self.assertEqual(res_blank["domain_shift_status"], "POSSIBLE_DOMAIN_SHIFT")
        self.assertTrue(any("LOW_CONTRAST" in f for f in res_blank["flags"]))

        # 3. Overexposed image
        overexp_img = np.ones((224, 224, 3), dtype=np.uint8) * 252
        res_overexp = self.domain_detector.detect(overexp_img)
        self.assertEqual(res_overexp["domain_shift_status"], "POSSIBLE_DOMAIN_SHIFT")

    def test_8_gradcam_creation(self):
        """Verify Grad-CAM generation produces valid heatmap, overlay, and saved file artifact."""
        vp = VisionPredictor()
        test_img = np.zeros((224, 224, 3), dtype=np.uint8)
        test_img[30:190, 30:190, :] = np.random.randint(50, 180, (160, 160, 3), dtype=np.uint8)

        img_tensor = vp.preprocess_image(test_img)
        gradcam_res = self.gradcam_gen.generate(
            model=vp.model,
            img_tensor=img_tensor,
            original_rgb=test_img,
            pred_label="Glioma",
            save_to_disk=True,
            filename_prefix="test_gradcam_artifact"
        )
        self.assertIn("heatmap", gradcam_res)
        self.assertIn("overlay", gradcam_res)
        self.assertIn("saved_path", gradcam_res)
        self.assertEqual(gradcam_res["heatmap"].shape, (224, 224))
        self.assertEqual(gradcam_res["overlay"].shape, (224, 224, 3))
        self.assertIsNotNone(gradcam_res["saved_path"])
        self.assertTrue(os.path.exists(gradcam_res["saved_path"]))

    def test_9_pipeline_extended_output_and_provenance(self):
        """Verify full BrainTumorInferencePipeline output includes all safety, OOD, Grad-CAM, and RAG fields."""
        pipeline = BrainTumorInferencePipeline()
        test_img = np.zeros((224, 224, 3), dtype=np.uint8)
        test_img[40:184, 40:184, :] = np.random.randint(60, 160, (144, 144, 3), dtype=np.uint8)

        res = pipeline.analyze(test_img, generate_gradcam=True)

        # Check all primary payload fields
        expected_keys = [
            "prediction", "confidence", "probabilities",
            "uncertainty_status", "probability_analysis",
            "domain_shift_status", "ood_analysis",
            "gradcam_path", "medical_context", "research_papers",
            "sources", "limitations", "model_info"
        ]
        for k in expected_keys:
            self.assertIn(k, res)

        # Verify uncertainty analysis
        self.assertIn(res["uncertainty_status"], ["HIGH_CONFIDENCE_STATISTICAL", "LOW_CONFIDENCE_STATISTICAL", "UNCERTAIN_STATISTICAL"])
        self.assertIn("probability_margin", res["probability_analysis"])
        self.assertIn("entropy", res["probability_analysis"])

        # Verify domain shift analysis
        self.assertIn(res["domain_shift_status"], ["IN_DISTRIBUTION_LIKE", "POSSIBLE_DOMAIN_SHIFT", "UNKNOWN"])
        self.assertIn("metrics", res["ood_analysis"])

        # Verify Grad-CAM
        self.assertIsNotNone(res["gradcam_path"])
        self.assertTrue(os.path.exists(res["gradcam_path"]))

        # Verify Provenance preservation in medical context & papers
        self.assertGreater(len(res["medical_context"]), 0)
        self.assertIsNotNone(res["medical_context"][0]["source_id"])
        self.assertIsNotNone(res["medical_context"][0]["citation"])
        self.assertIsNotNone(res["medical_context"][0]["url"])

        self.assertGreater(len(res["research_papers"]), 0)
        self.assertIsNotNone(res["research_papers"][0]["paper_id"])
        self.assertIsNotNone(res["research_papers"][0]["citation"])

        self.assertGreater(len(res["limitations"]), 0)


if __name__ == "__main__":
    unittest.main()
