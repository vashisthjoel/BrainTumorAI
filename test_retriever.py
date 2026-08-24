"""
Unit and integration tests for BrainTumorAI v2 Knowledge Retrieval / RAG system.
"""

import os
import sys
import unittest
import json

# Setup paths
script_dir = os.path.dirname(os.path.abspath(__file__))
pkg_root = os.path.abspath(os.path.join(script_dir, ".."))
if pkg_root not in sys.path:
    sys.path.insert(0, pkg_root)

# Check if brain_tumor_ai_v2 is accessible
try:
    from rag.retriever import KnowledgeRetriever
    from rag.models import StructuredQuery
except ImportError:
    from brain_tumor_ai_v2.rag.retriever import KnowledgeRetriever
    from brain_tumor_ai_v2.rag.models import StructuredQuery


class TestKnowledgeRetriever(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        # Determine base directory
        if os.path.exists("brain_tumor_ai_v2/knowledge"):
            cls.base_dir = os.path.abspath("brain_tumor_ai_v2")
        elif os.path.exists("knowledge"):
            cls.base_dir = os.path.abspath(".")
        else:
            cls.base_dir = os.path.abspath("brain_tumor_ai_v2")

        cls.retriever = KnowledgeRetriever(base_dir=cls.base_dir)

    def test_glioma_mri_query(self):
        """Verify glioma MRI query returns top glioma knowledge and papers with provenance."""
        res = self.retriever.retrieve("glioma MRI characteristics")
        self.assertGreater(len(res.knowledge_statements), 0)
        self.assertGreater(len(res.research_papers), 0)
        self.assertEqual(res.knowledge_statements[0].category, "glioma")
        self.assertIn("glioma", res.research_papers[0].tumor_categories)
        self.assertIsNotNone(res.knowledge_statements[0].source_id)
        self.assertIsNotNone(res.knowledge_statements[0].citation)

    def test_meningioma_mri_query(self):
        """Verify meningioma MRI query returns meningioma knowledge, dural features, and sources."""
        res = self.retriever.retrieve("meningioma T1 contrast enhancement dural tail")
        self.assertGreater(len(res.knowledge_statements), 0)
        self.assertEqual(res.knowledge_statements[0].category, "meningioma")
        self.assertIn("meningioma", res.research_papers[0].tumor_categories)
        self.assertTrue(any("dural" in k.text.lower() or "dural" in k.details.get("t1_ce_features", "").lower() for k in res.knowledge_statements))
        self.assertGreater(len(res.sources), 0)

    def test_pituitary_mri_query(self):
        """Verify pituitary query correctly targets cavernous sinus invasion / Knosp grade."""
        res = self.retriever.retrieve("pituitary tumor cavernous sinus invasion")
        self.assertGreater(len(res.knowledge_statements), 0)
        self.assertEqual(res.knowledge_statements[0].category, "pituitary")
        self.assertTrue(any("knosp" in k.concept.lower() or "knosp" in k.text.lower() for k in res.knowledge_statements))
        self.assertGreater(len(res.research_papers), 0)

    def test_normal_brain_flair_query(self):
        """Verify normal brain query returns baseline reference and incidental finding knowledge."""
        res = self.retriever.retrieve("normal brain FLAIR")
        self.assertGreater(len(res.knowledge_statements), 0)
        self.assertEqual(res.knowledge_statements[0].category, "normal_brain")
        self.assertIn("normal_brain", res.research_papers[0].tumor_categories)
        # Verify it distinguishes normal baseline from disease
        self.assertTrue(any("symmetry" in k.text.lower() or "baseline" in k.concept.lower() or "aging" in k.concept.lower() for k in res.knowledge_statements))

    def test_brain_tumor_treatment_query(self):
        """Verify treatment query returns standard-of-care protocols (Stupp, RTOG, Surgery)."""
        res = self.retriever.retrieve("glioma Stupp protocol temozolomide radiotherapy")
        self.assertGreater(len(res.knowledge_statements), 0)
        stupp_statement = next((k for k in res.knowledge_statements if "stupp" in k.concept.lower() or "temozolomide" in k.text.lower()), None)
        self.assertIsNotNone(stupp_statement)
        self.assertIn("temozolomide", str(stupp_statement.details.get("systemic_treatment", "")).lower())

    def test_segmentation_benchmark_query(self):
        """Verify segmentation query returns BraTS benchmark and deep learning literature."""
        res = self.retriever.retrieve("brain tumor segmentation BraTS nnU-Net")
        self.assertGreater(len(res.research_papers), 0)
        brats_paper = next((p for p in res.research_papers if "brats" in p.title.lower() or "segmentation" in p.title.lower() or "nnu-net" in p.title.lower()), None)
        self.assertIsNotNone(brats_paper)

    def test_structured_query(self):
        """Verify structured query object with category, sequence, and topic filters."""
        sq = StructuredQuery(
            tumor_category="meningioma",
            modality="MRI",
            sequence="T1 post-contrast",
            topics=["enhancement", "edema"],
            top_k_knowledge=2,
            top_k_papers=2
        )
        res = self.retriever.retrieve(sq)
        self.assertEqual(len(res.knowledge_statements), 2)
        self.assertEqual(len(res.research_papers), 2)
        self.assertEqual(res.knowledge_statements[0].category, "meningioma")
        self.assertIn("meningioma", res.research_papers[0].tumor_categories)

    def test_provenance_and_urls_preserved(self):
        """Verify source IDs, DOIs, URLs, citations, and publication years are preserved."""
        res = self.retriever.retrieve("WHO CNS5 glioma classification")
        self.assertGreater(len(res.knowledge_statements), 0)
        k = res.knowledge_statements[0]
        self.assertIsNotNone(k.source_id)
        self.assertIsNotNone(k.citation)
        self.assertIsNotNone(k.url)
        self.assertTrue(k.url.startswith("http"))
        self.assertIsNotNone(k.publication_year)

        p = res.research_papers[0]
        self.assertIsNotNone(p.paper_id)
        self.assertIsNotNone(p.title)
        self.assertIsNotNone(p.citation)
        if p.doi:
            self.assertTrue(len(p.doi) > 0)

    def test_no_duplicate_results(self):
        """Verify retrieved statements and papers contain no duplicate concepts or paper IDs."""
        res = self.retriever.retrieve("glioma meningioma pituitary MRI")
        concepts = [k.concept for k in res.knowledge_statements]
        self.assertEqual(len(concepts), len(set(concepts)))

        paper_ids = [p.paper_id for p in res.research_papers]
        self.assertEqual(len(paper_ids), len(set(paper_ids)))

    def test_unknown_query_fails_gracefully(self):
        """Verify completely unknown or nonsense query returns graceful empty response without crashing."""
        res = self.retriever.retrieve("xyzabc999nonexistentquerykeyword")
        self.assertEqual(len(res.knowledge_statements), 0)
        self.assertEqual(len(res.research_papers), 0)
        self.assertIsNotNone(res.metadata)

    def test_cleveland_clinic_sources(self):
        """Verify Cleveland Clinic glioma and meningioma sources are retrieved with full provenance."""
        res_g = self.retriever.retrieve("Cleveland Clinic glioma symptoms diagnosis workup")
        self.assertTrue(any(k.source_id == "SRC_CC_GLIOMA" for k in res_g.knowledge_statements))
        cc_k = next(k for k in res_g.knowledge_statements if k.source_id == "SRC_CC_GLIOMA")
        self.assertIn("https://my.clevelandclinic.org/health/diseases/21969-glioma", cc_k.url)
        self.assertEqual(cc_k.publication_year, 2025)

        res_m = self.retriever.retrieve("Cleveland Clinic meningioma treatment surgery radiosurgery")
        self.assertTrue(any("SRC_CC_MENINGIOMA" in k.source_id for k in res_m.knowledge_statements))

    def test_mayo_clinic_pituitary_source(self):
        """Verify Mayo Clinic pituitary tumor source is retrieved with full provenance."""
        res_p = self.retriever.retrieve("Mayo Clinic pituitary tumors symptoms functional nonfunctional")
        self.assertTrue(any(k.source_id == "SRC_MAYO_PITUITARY" for k in res_p.knowledge_statements))
        mayo_k = next(k for k in res_p.knowledge_statements if k.source_id == "SRC_MAYO_PITUITARY")
        self.assertIn("https://www.mayoclinic.org/diseases-conditions/pituitary-tumors/symptoms-causes/syc-20350548", mayo_k.url)
        self.assertEqual(mayo_k.publication_year, 2024)

    def test_index_rebuild_reproducibility(self):
        """Verify index rebuilds deterministically and matches document counts."""
        self.retriever.rebuild_index()
        self.assertEqual(len(self.retriever.knowledge_docs), 21)
        self.assertEqual(len(self.retriever.paper_docs), 53)
        self.assertEqual(len(self.retriever.sources), 16)


if __name__ == "__main__":
    unittest.main()
