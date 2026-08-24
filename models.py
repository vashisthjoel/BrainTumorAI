"""
Data models for the BrainTumorAI v2 Knowledge Retrieval / RAG system.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any, Union


@dataclass
class StructuredQuery:
    """Represents a structured or free-text retrieval query."""
    free_text: Optional[str] = None
    tumor_category: Optional[str] = None
    modality: Optional[str] = None
    sequence: Optional[str] = None
    topics: List[str] = field(default_factory=list)
    top_k_knowledge: int = 3
    top_k_papers: int = 3

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "StructuredQuery":
        return cls(
            free_text=data.get("free_text") or data.get("query"),
            tumor_category=data.get("tumor_category") or data.get("category"),
            modality=data.get("modality"),
            sequence=data.get("sequence"),
            topics=data.get("topics", []) if isinstance(data.get("topics"), list) else [data.get("topics")] if data.get("topics") else [],
            top_k_knowledge=data.get("top_k_knowledge", 3),
            top_k_papers=data.get("top_k_papers", 3),
        )


@dataclass
class SourceInfo:
    """Provenance details about an authoritative source."""
    source_id: str
    source_type: str
    organization: str
    title: str
    url: Optional[str] = None
    authority_level: Optional[str] = None
    description: Optional[str] = None


@dataclass
class KnowledgeResult:
    """A retrieved medical knowledge fact statement with complete provenance."""
    concept: str
    category: str
    text: str
    score: float
    source_id: str
    paper_id: Optional[str] = None
    url: Optional[str] = None
    citation: Optional[str] = None
    publication_year: Optional[int] = None
    evidence_type: Optional[str] = None
    confidence: Optional[str] = None
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "concept": self.concept,
            "category": self.category,
            "text": self.text,
            "score": round(self.score, 4),
            "source_id": self.source_id,
            "paper_id": self.paper_id,
            "url": self.url,
            "citation": self.citation,
            "publication_year": self.publication_year,
            "evidence_type": self.evidence_type,
            "confidence": self.confidence,
            "details": self.details,
        }


@dataclass
class PaperResult:
    """A retrieved peer-reviewed research paper record."""
    paper_id: str
    title: str
    authors: List[str]
    year: Optional[int]
    journal: Optional[str]
    doi: Optional[str]
    pmid: Optional[str]
    pmc_id: Optional[str]
    url: Optional[str]
    open_access: Optional[bool]
    tumor_categories: List[str]
    modality: List[str]
    score: float
    key_findings: List[str]
    imaging_features: List[str]
    clinical_features: List[str]
    relevance_to_project: Optional[str]
    citation: Optional[str]
    source_id: Optional[str]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "paper_id": self.paper_id,
            "title": self.title,
            "authors": self.authors,
            "year": self.year,
            "journal": self.journal,
            "doi": self.doi,
            "pmid": self.pmid,
            "pmc_id": self.pmc_id,
            "url": self.url,
            "open_access": self.open_access,
            "tumor_categories": self.tumor_categories,
            "modality": self.modality,
            "score": round(self.score, 4),
            "key_findings": self.key_findings,
            "imaging_features": self.imaging_features,
            "clinical_features": self.clinical_features,
            "relevance_to_project": self.relevance_to_project,
            "citation": self.citation,
            "source_id": self.source_id,
        }


@dataclass
class RetrievalResponse:
    """Complete retrieval response containing knowledge, papers, and sources."""
    query: Union[str, Dict[str, Any]]
    knowledge_statements: List[KnowledgeResult]
    research_papers: List[PaperResult]
    sources: List[SourceInfo]
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "query": self.query,
            "knowledge_statements": [k.to_dict() for k in self.knowledge_statements],
            "research_papers": [p.to_dict() for p in self.research_papers],
            "sources": [
                {
                    "source_id": s.source_id,
                    "source_type": s.source_type,
                    "organization": s.organization,
                    "title": s.title,
                    "url": s.url,
                    "authority_level": s.authority_level,
                }
                for s in self.sources
            ],
            "metadata": self.metadata,
        }
