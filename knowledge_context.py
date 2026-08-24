"""
Knowledge Context Retriever for BrainTumorAI v2.
Connects model predictions and probabilities to the RAG retrieval layer.
"""

from typing import Dict, Any, List, Optional
from brain_tumor_ai_v2.rag.retriever import KnowledgeRetriever
from brain_tumor_ai_v2.rag.models import StructuredQuery


CLASS_TO_KNOWLEDGE_CATEGORY = {
    "glioma": "glioma",
    "meningioma": "meningioma",
    "pituitary": "pituitary",
    "notumor": "normal_brain",
    "no_tumor": "normal_brain",
    "normal_brain": "normal_brain",
}

DEFAULT_LIMITATIONS = [
    "Retrieved medical literature and knowledge statements provide contextual reference only and do not replace formal radiologist/pathologist review.",
    "Model predictions are statistical classifications on single MRI inputs and must be validated with full clinical history, multi-sequence MRI, and histological confirmation where indicated.",
    "Absence of detectable tumor ('No Tumor') on imaging does not rule out microscopic disease or non-neoplastic neurological conditions."
]


class KnowledgeContextRetriever:
    """Bridges vision model outputs to the structured medical knowledge base and literature catalog."""

    def __init__(self, retriever: Optional[KnowledgeRetriever] = None, base_dir: Optional[str] = None):
        self.retriever = retriever or KnowledgeRetriever(base_dir=base_dir)

    def get_context(
        self,
        predicted_class: str,
        probability_distribution: Optional[Dict[str, float]] = None,
        modality: str = "MRI",
        sequence: Optional[str] = None,
        topics: Optional[List[str]] = None,
        top_k_knowledge: int = 3,
        top_k_papers: int = 3,
    ) -> Dict[str, Any]:
        """Retrieves source-grounded medical evidence matching the model's prediction.

        Returns:
        {
          "category": "...",
          "query": "...",
          "medical_context": [ ... ],
          "research_papers": [ ... ],
          "sources": [ ... ],
          "limitations": [ ... ]
        }
        """
        raw_cat = predicted_class.lower().replace(" ", "_")
        target_category = CLASS_TO_KNOWLEDGE_CATEGORY.get(raw_cat, raw_cat)

        query_topics = topics or []
        if not query_topics:
            if target_category == "glioma":
                query_topics = ["classification", "mri_features", "treatment"]
            elif target_category == "meningioma":
                query_topics = ["radiology_features", "enhancement", "grading"]
            elif target_category == "pituitary":
                query_topics = ["sellar_anatomy", "cavernous_sinus", "diagnosis"]
            elif target_category == "normal_brain":
                query_topics = ["normal_anatomy", "signal_characteristics", "incidental_findings"]

        sq = StructuredQuery(
            free_text=f"{target_category} {modality} {' '.join(query_topics)}".strip(),
            tumor_category=target_category,
            modality=modality,
            sequence=sequence,
            topics=query_topics,
            top_k_knowledge=top_k_knowledge,
            top_k_papers=top_k_papers,
        )

        response = self.retriever.retrieve(sq)

        # Structure knowledge statements preserving all provenance
        medical_context_list = []
        for ks in response.knowledge_statements:
            medical_context_list.append({
                "concept": ks.concept,
                "category": ks.category,
                "statement": ks.text,
                "score": ks.score,
                "source_id": ks.source_id,
                "paper_id": ks.paper_id,
                "url": ks.url,
                "citation": ks.citation,
                "publication_year": ks.publication_year,
                "evidence_type": ks.evidence_type,
                "confidence": ks.confidence,
                "key_features": {
                    "t1_ce": ks.details.get("t1_ce_features"),
                    "flair": ks.details.get("flair_features"),
                    "edema": ks.details.get("edema"),
                    "mass_effect": ks.details.get("mass_effect"),
                    "treatment": ks.details.get("treatment"),
                    "molecular": ks.details.get("molecular_features"),
                }
            })

        # Structure research papers
        research_papers_list = []
        for pr in response.research_papers:
            research_papers_list.append({
                "paper_id": pr.paper_id,
                "title": pr.title,
                "authors": pr.authors,
                "year": pr.year,
                "journal": pr.journal,
                "doi": pr.doi,
                "pmid": pr.pmid,
                "pmc_id": pr.pmc_id,
                "url": pr.url,
                "open_access": pr.open_access,
                "score": pr.score,
                "key_findings": pr.key_findings,
                "relevance_to_project": pr.relevance_to_project,
                "citation": pr.citation,
                "source_id": pr.source_id,
            })

        # Structure sources
        sources_list = []
        for src in response.sources:
            sources_list.append({
                "source_id": src.source_id,
                "source_type": src.source_type,
                "organization": src.organization,
                "title": src.title,
                "url": src.url,
                "authority_level": src.authority_level,
            })

        return {
            "category": target_category,
            "query_used": sq.free_text,
            "medical_context": medical_context_list,
            "research_papers": research_papers_list,
            "sources": sources_list,
            "limitations": DEFAULT_LIMITATIONS,
        }
