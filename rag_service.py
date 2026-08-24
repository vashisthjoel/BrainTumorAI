"""
RAG Service for BrainTumorAI Backend.
Connects FastAPI to the verified 21 medical statements, 53 papers, and 16 sources.
"""

from typing import Dict, Any, List, Optional
from brain_tumor_ai_v2.inference.knowledge_context import KnowledgeContextRetriever
from brain_tumor_ai_v2.rag.retriever import KnowledgeRetriever
from brain_tumor_ai_v2.rag.models import StructuredQuery
from brain_tumor_ai_v2.app.backend.config import settings

class RAGService:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(RAGService, cls).__new__(cls)
            cls._instance._retriever = KnowledgeRetriever(base_dir=settings.KNOWLEDGE_BASE_DIR)
            cls._instance._context_retriever = KnowledgeContextRetriever(
                retriever=cls._instance._retriever,
                base_dir=settings.KNOWLEDGE_BASE_DIR
            )
        return cls._instance

    def query_knowledge(
        self,
        query_text: str,
        category: Optional[str] = None,
        top_k_knowledge: int = 4,
        top_k_papers: int = 4
    ) -> Dict[str, Any]:
        """Free-text or categorical RAG query."""
        sq = StructuredQuery(
            free_text=query_text,
            tumor_category=category,
            top_k_knowledge=top_k_knowledge,
            top_k_papers=top_k_papers
        )
        resp = self._retriever.retrieve(sq)
        
        statements = []
        for ks in resp.knowledge_statements:
            statements.append({
                "concept": ks.concept,
                "category": ks.category,
                "statement": ks.text,
                "score": round(ks.score, 4),
                "source_id": ks.source_id,
                "paper_id": ks.paper_id,
                "url": ks.url,
                "citation": ks.citation,
                "publication_year": ks.publication_year,
                "evidence_type": ks.evidence_type,
                "confidence": ks.confidence
            })
            
        papers = []
        for pr in resp.research_papers:
            papers.append({
                "paper_id": pr.paper_id,
                "title": pr.title,
                "authors": pr.authors,
                "year": pr.year,
                "journal": pr.journal,
                "doi": pr.doi,
                "pmid": pr.pmid,
                "url": pr.url,
                "score": round(pr.score, 4),
                "key_findings": pr.key_findings,
                "relevance_to_project": pr.relevance_to_project,
                "citation": pr.citation,
                "source_id": pr.source_id
            })

        sources = []
        for src in resp.sources:
            sources.append({
                "source_id": src.source_id,
                "source_type": src.source_type,
                "organization": src.organization,
                "title": src.title,
                "url": src.url,
                "authority_level": src.authority_level
            })

        return {
            "query": query_text,
            "category": category,
            "statements": statements,
            "papers": papers,
            "sources": sources
        }

    def get_clinical_evidence_for_prediction(self, predicted_class: str) -> Dict[str, Any]:
        """Retrieves structured evidence tailored to the AI prediction."""
        return self._context_retriever.get_context(predicted_class=predicted_class)

rag_service = RAGService()
