"""
Unit and integration tests for BrainTumorAI v2 Multimodal Inference Pipeline.
Tests Vision Predictor, Knowledge Context Retriever, and Unified Pipeline.
DOES NOT retrain the model or download datasets.
"""

import os
import sys
import unittest
import numpy as np

# Ensure workspace and package roots are in sys.path
script_dir = os.path.dirname(os.path.abspath(__file__))
pkg_root = os.path.abspath(os.path.join(script_dir, "..", ".."))
if pkg_root not in sys.path:
    sys.path.insert(0, pkg_root)

from brain_tumor_ai_v2.inference.vision_predictor import VisionPredictor, CLASSES, CLASS_DISPLAY_NAMES
from brain_tumor_ai_v2.inference.knowledge_context import KnowledgeContextRetriever
from brain_tumor_ai_v2.inference.pipeline import BrainTumorInferencePipeline


class TestInferencePipeline(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        # Initialize components once
        cls.vision_predictor = VisionPredictor()
        cls.knowledge_retriever = KnowledgeContextRetriever()
        cls.pipeline = BrainTumorInferencePipeline(
            vision_predictor=cls.vision_predictor,
            knowledge_retriever=cls.knowledge_retriever
        )
        # Create a synthetic 224x224x3 test image (simulating an MRI scan)
        cls.test_image_array = np.random.randint(0, 256, (224, 224, 3), dtype=np.uint8)

    def test_1_prediction_structure(self):
        """Verify VisionPredictor returns all required structured fields."""
        res = self.vision_predictor.predict(self.test_image_array)
        self.assertIn("prediction", res)
        self.assertIn("raw_class", res)
        self.assertIn("confidence", res)
        self.assertIn("probabilities", res)
        self.assertIn("model", res)
        self.assertIn("device", res)
        self.assertIsInstance(res["probabilities"], dict)

    def test_2_probability_sum(self):
        """Verify output probabilities sum to approximately 1.0 (valid probability distribution)."""
        res = self.vision_predictor.predict(self.test_image_array)
        probs = list(res["probabilities"].values())
        self.assertEqual(len(probs), 4)
        total_prob = sum(probs)
        self.assertAlmostEqual(total_prob, 1.0, places=2)

    def test_3_valid_class_output(self):
        """Verify predicted class is one of the 4 defined brain tumor diagnostic categories."""
        res = self.vision_predictor.predict(self.test_image_array)
        valid_display_names = set(CLASS_DISPLAY_NAMES.values())
        self.assertIn(res["prediction"], valid_display_names)
        self.assertIn(res["raw_class"], CLASSES)
        self.assertGreaterEqual(res["confidence"], 0.0)
        self.assertLessEqual(res["confidence"], 1.0)

    def test_4_knowledge_retrieval_for_glioma(self):
        """Verify KnowledgeContextRetriever returns glioma-specific guidelines and papers."""
        ctx = self.knowledge_retriever.get_context(
            predicted_class="glioma",
            probability_distribution={"glioma": 0.95, "meningioma": 0.02, "notumor": 0.02, "pituitary": 0.01}
        )
        self.assertEqual(ctx["category"], "glioma")
        self.assertGreater(len(ctx["medical_context"]), 0)
        self.assertEqual(ctx["medical_context"][0]["category"], "glioma")
        self.assertGreater(len(ctx["research_papers"]), 0)
        self.assertGreater(len(ctx["sources"]), 0)

    def test_5_knowledge_retrieval_for_meningioma(self):
        """Verify KnowledgeContextRetriever returns meningioma-specific guidelines (EANO, dural signs)."""
        ctx = self.knowledge_retriever.get_context(
            predicted_class="meningioma",
            probability_distribution={"meningioma": 0.92, "glioma": 0.04, "notumor": 0.02, "pituitary": 0.02}
        )
        self.assertEqual(ctx["category"], "meningioma")
        self.assertGreater(len(ctx["medical_context"]), 0)
        self.assertEqual(ctx["medical_context"][0]["category"], "meningioma")
        self.assertTrue(any("dural" in k["statement"].lower() or "dural" in str(k.get("key_features", {})).lower() for k in ctx["medical_context"]))

    def test_6_knowledge_retrieval_for_pituitary(self):
        """Verify KnowledgeContextRetriever returns sellar/pituitary guidelines and Knosp grading."""
        ctx = self.knowledge_retriever.get_context(
            predicted_class="pituitary",
            probability_distribution={"pituitary": 0.94, "glioma": 0.02, "meningioma": 0.02, "notumor": 0.02}
        )
        self.assertEqual(ctx["category"], "pituitary")
        self.assertGreater(len(ctx["medical_context"]), 0)
        self.assertEqual(ctx["medical_context"][0]["category"], "pituitary")
        self.assertTrue(any("knosp" in k["concept"].lower() or "sellar" in k["statement"].lower() or "endocrine" in str(k).lower() for k in ctx["medical_context"]))

    def test_7_knowledge_retrieval_for_normal_brain(self):
        """Verify KnowledgeContextRetriever maps 'notumor' to 'normal_brain' baseline context."""
        ctx = self.knowledge_retriever.get_context(
            predicted_class="notumor",
            probability_distribution={"notumor": 0.98, "glioma": 0.01, "meningioma": 0.005, "pituitary": 0.005}
        )
        self.assertEqual(ctx["category"], "normal_brain")
        self.assertGreater(len(ctx["medical_context"]), 0)
        self.assertEqual(ctx["medical_context"][0]["category"], "normal_brain")

    def test_8_provenance_preserved(self):
        """Verify that every retrieved context record preserves URL, citation, source ID, and year."""
        ctx = self.knowledge_retriever.get_context("glioma")
        first_k = ctx["medical_context"][0]
        self.assertIsNotNone(first_k["source_id"])
        self.assertIsNotNone(first_k["citation"])
        self.assertIsNotNone(first_k["url"])
        self.assertTrue(first_k["url"].startswith("http"))
        self.assertIsNotNone(first_k["publication_year"])

        first_p = ctx["research_papers"][0]
        self.assertIsNotNone(first_p["paper_id"])
        self.assertIsNotNone(first_p["title"])
        self.assertIsNotNone(first_p["citation"])

    def test_9_empty_or_unknown_query_handling(self):
        """Verify graceful fallback without raising uncaught exceptions."""
        ctx = self.knowledge_retriever.get_context("unknown_class_nonexistent")
        self.assertIn("medical_context", ctx)
        self.assertIn("research_papers", ctx)
        self.assertIn("limitations", ctx)

    def test_10_pipeline_full_integration(self):
        """Verify BrainTumorInferencePipeline end-to-end multimodal execution."""
        result = self.pipeline.analyze(self.test_image_array)
        self.assertIn("prediction", result)
        self.assertIn("confidence", result)
        self.assertIn("probabilities", result)
        self.assertIn("medical_context", result)
        self.assertIn("research_papers", result)
        self.assertIn("sources", result)
        self.assertIn("limitations", result)
        self.assertIn("model_info", result)
        self.assertGreater(len(result["medical_context"]), 0)
        self.assertGreater(len(result["research_papers"]), 0)
        self.assertGreater(len(result["sources"]), 0)


if __name__ == "__main__":
    unittest.main()
