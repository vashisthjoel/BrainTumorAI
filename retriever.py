"""
Core Knowledge Retriever implementation for BrainTumorAI v2.
Combines category routing, lexical BM25 ranking, sequence-specific boosting, and full provenance linking.
"""

import json
import os
from typing import List, Dict, Any, Optional, Union, Tuple, Set

from .models import (
    StructuredQuery,
    KnowledgeResult,
    PaperResult,
    SourceInfo,
    RetrievalResponse,
)
from .indexer import BM25Index, tokenize


class KnowledgeRetriever:
    """Lightweight, source-grounded local retriever for brain tumor knowledge and research literature."""

    def __init__(self, base_dir: Optional[str] = None):
        if base_dir is None:
            # Assume running from project root or brain_tumor_ai_v2
            if os.path.exists("brain_tumor_ai_v2/knowledge"):
                self.base_dir = os.path.abspath("brain_tumor_ai_v2")
            else:
                self.base_dir = os.path.abspath(".")
        else:
            self.base_dir = os.path.abspath(base_dir)

        self.knowledge_dir = os.path.join(self.base_dir, "knowledge")
        self.index_dir = os.path.join(self.base_dir, "rag", "index")
        os.makedirs(self.index_dir, exist_ok=True)

        self.sources: Dict[str, SourceInfo] = {}
        self.knowledge_docs: List[Dict[str, Any]] = []
        self.paper_docs: List[Dict[str, Any]] = []

        self.knowledge_index: Optional[BM25Index] = None
        self.paper_index: Optional[BM25Index] = None

        self._load_or_build()

    def _load_sources(self):
        """Load sources from sources.jsonl into lookup table."""
        sources_path = os.path.join(self.knowledge_dir, "sources.jsonl")
        if os.path.exists(sources_path):
            with open(sources_path, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        s = json.loads(line)
                        self.sources[s["source_id"]] = SourceInfo(
                            source_id=s.get("source_id", "UNKNOWN"),
                            source_type=s.get("source_type", "OTHER"),
                            organization=s.get("organization", "Unknown Organization"),
                            title=s.get("title", "Untitled Source"),
                            url=s.get("url"),
                            authority_level=s.get("authority_level"),
                            description=s.get("description"),
                        )

    def _load_documents(self):
        """Load knowledge statements and papers from jsonl files."""
        # 1. Knowledge statements
        k_path = os.path.join(self.knowledge_dir, "medical_knowledge.jsonl")
        self.knowledge_docs = []
        if os.path.exists(k_path):
            with open(k_path, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        self.knowledge_docs.append(json.loads(line))

        # 2. Papers
        p_path = os.path.join(self.knowledge_dir, "paper_index.jsonl")
        self.paper_docs = []
        if os.path.exists(p_path):
            with open(p_path, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        self.paper_docs.append(json.loads(line))

    def _load_or_build(self):
        """Load serialized indexes if available, else build them on the fly."""
        self._load_sources()
        self._load_documents()

        k_idx_file = os.path.join(self.index_dir, "knowledge_index.json")
        p_idx_file = os.path.join(self.index_dir, "paper_index.json")

        if os.path.exists(k_idx_file) and os.path.exists(p_idx_file):
            try:
                with open(k_idx_file, "r", encoding="utf-8") as f:
                    k_data = json.load(f)
                    self.knowledge_index = BM25Index.from_dict(k_data, self.knowledge_docs)

                with open(p_idx_file, "r", encoding="utf-8") as f:
                    p_data = json.load(f)
                    self.paper_index = BM25Index.from_dict(p_data, self.paper_docs)
                return
            except Exception as e:
                print(f"[WARN] Error loading index cache ({e}), rebuilding...")

        self.rebuild_index()

    def rebuild_index(self):
        """Rebuild and save all indexes deterministically."""
        self._load_sources()
        self._load_documents()

        # Knowledge index fields
        k_fields = [
            "concept", "category", "definition", "mri_features", "ct_features",
            "t1_features", "t1_ce_features", "t2_features", "flair_features",
            "enhancement", "edema", "mass_effect", "calcification", "bone_involvement",
            "molecular_features", "treatment", "surgery", "radiotherapy",
            "systemic_treatment", "prognosis", "recurrence", "symptoms", "signs", "diagnosis"
        ]
        self.knowledge_index = BM25Index(k1=1.5, b=0.75)
        self.knowledge_index.build(self.knowledge_docs, k_fields)

        # Paper index fields
        p_fields = [
            "title", "tumor_categories", "topic", "modality", "mri_sequences",
            "key_findings", "imaging_features", "clinical_features",
            "relevance_to_project", "study_type", "authors", "journal"
        ]
        self.paper_index = BM25Index(k1=1.5, b=0.75)
        self.paper_index.build(self.paper_docs, p_fields)

        # Save to disk
        k_idx_file = os.path.join(self.index_dir, "knowledge_index.json")
        with open(k_idx_file, "w", encoding="utf-8") as f:
            json.dump(self.knowledge_index.to_dict(), f, indent=2)

        p_idx_file = os.path.join(self.index_dir, "paper_index.json")
        with open(p_idx_file, "w", encoding="utf-8") as f:
            json.dump(self.paper_index.to_dict(), f, indent=2)

        # Save index metadata
        meta_file = os.path.join(self.index_dir, "index_metadata.json")
        with open(meta_file, "w", encoding="utf-8") as f:
            json.dump({
                "indexed_knowledge_statements": len(self.knowledge_docs),
                "indexed_research_papers": len(self.paper_docs),
                "indexed_sources": len(self.sources),
                "status": "READY",
            }, f, indent=2)

    def _extract_query_elements(self, query: Union[str, Dict[str, Any], StructuredQuery]) -> StructuredQuery:
        """Parse any query form into a standardized StructuredQuery."""
        if isinstance(query, StructuredQuery):
            sq = query
        elif isinstance(query, dict):
            sq = StructuredQuery.from_dict(query)
        elif isinstance(query, str):
            sq = StructuredQuery(free_text=query)
        else:
            sq = StructuredQuery(free_text=str(query))

        # Auto-detect missing structured attributes from free_text
        if sq.free_text:
            q_lower = sq.free_text.lower()
            if not sq.tumor_category:
                if "glioblastoma" in q_lower or "glioma" in q_lower or "gbm" in q_lower or "astrocytoma" in q_lower or "oligodendroglioma" in q_lower:
                    sq.tumor_category = "glioma"
                elif "meningioma" in q_lower or "dural" in q_lower:
                    sq.tumor_category = "meningioma"
                elif "pituitary" in q_lower or "sellar" in q_lower or "pitnet" in q_lower or "adenoma" in q_lower:
                    sq.tumor_category = "pituitary"
                elif "normal" in q_lower or "healthy" in q_lower or "no tumor" in q_lower or "no_tumor" in q_lower:
                    sq.tumor_category = "normal_brain"

            if not sq.sequence:
                if "t1-ce" in q_lower or "t1 post" in q_lower or "contrast" in q_lower or "enhancement" in q_lower:
                    sq.sequence = "T1-CE"
                elif "flair" in q_lower:
                    sq.sequence = "FLAIR"
                elif "t2" in q_lower:
                    sq.sequence = "T2"
                elif "diffusion" in q_lower or "dwi" in q_lower or "adc" in q_lower:
                    sq.sequence = "DWI/ADC"
                elif "perfusion" in q_lower or "pwi" in q_lower or "rcbv" in q_lower:
                    sq.sequence = "PWI"

            if not sq.modality:
                if "mri" in q_lower or "magnetic" in q_lower:
                    sq.modality = "MRI"
                elif "ct" in q_lower or "computed tomography" in q_lower:
                    sq.modality = "CT"

        return sq

    def retrieve(self, query: Union[str, Dict[str, Any], StructuredQuery]) -> RetrievalResponse:
        """Execute unified retrieval across medical knowledge statements and research papers."""
        sq = self._extract_query_elements(query)

        # 1. Build unified search tokens
        query_text_parts = []
        if sq.free_text:
            query_text_parts.append(sq.free_text)
        if sq.tumor_category:
            query_text_parts.append(sq.tumor_category)
        if sq.modality:
            query_text_parts.append(sq.modality)
        if sq.sequence:
            query_text_parts.append(sq.sequence)
        if sq.topics:
            query_text_parts.extend(sq.topics)

        full_query_string = " ".join(query_text_parts).strip()
        tokens = tokenize(full_query_string)

        if not tokens:
            # Unknown / empty query fallback
            return RetrievalResponse(
                query=query if isinstance(query, (str, dict)) else sq.free_text or "Empty Query",
                knowledge_statements=[],
                research_papers=[],
                sources=[],
                metadata={"status": "NO_TOKENS_FOUND", "matched_category": None}
            )

        # 2. Retrieve Knowledge Statements
        k_ranked = self.knowledge_index.search(
            query_tokens=tokens,
            category_filter=sq.tumor_category,
            top_k=sq.top_k_knowledge * 2  # oversample for deduplication
        )

        knowledge_results: List[KnowledgeResult] = []
        seen_concepts: Set[str] = set()

        for doc, score in k_ranked:
            concept = doc.get("concept", "Unknown Concept")
            if concept in seen_concepts:
                continue
            seen_concepts.add(concept)

            # Choose the most descriptive text field for display
            text_summary = doc.get("definition") or doc.get("mri_features") or str(doc)

            # Extra field matching boost
            if sq.sequence:
                seq_lower = sq.sequence.lower()
                if seq_lower in str(doc.get("t1_ce_features", "")).lower() or seq_lower in str(doc.get("flair_features", "")).lower():
                    score *= 1.4

            kr = KnowledgeResult(
                concept=concept,
                category=doc.get("category", "unknown"),
                text=text_summary,
                score=score,
                source_id=doc.get("source_id", "UNKNOWN"),
                paper_id=doc.get("paper_id"),
                url=doc.get("source_url"),
                citation=doc.get("citation"),
                publication_year=doc.get("publication_year"),
                evidence_type=doc.get("evidence_type"),
                confidence=doc.get("confidence"),
                details={k: v for k, v in doc.items() if k not in {"concept", "category", "source_id", "source_url", "citation"}},
            )
            knowledge_results.append(kr)
            if len(knowledge_results) >= sq.top_k_knowledge:
                break

        # 3. Retrieve Research Papers
        p_ranked = self.paper_index.search(
            query_tokens=tokens,
            category_filter=sq.tumor_category,
            top_k=sq.top_k_papers * 2
        )

        paper_results: List[PaperResult] = []
        seen_papers: Set[str] = set()

        for doc, score in p_ranked:
            pid = doc.get("paper_id", "")
            if pid in seen_papers:
                continue
            seen_papers.add(pid)

            pr = PaperResult(
                paper_id=pid,
                title=doc.get("title", "Untitled"),
                authors=doc.get("authors", []) if isinstance(doc.get("authors"), list) else [doc.get("authors")],
                year=doc.get("year"),
                journal=doc.get("journal"),
                doi=doc.get("doi"),
                pmid=doc.get("pmid"),
                pmc_id=doc.get("pmc_id"),
                url=doc.get("url"),
                open_access=doc.get("open_access"),
                tumor_categories=doc.get("tumor_categories", []),
                modality=doc.get("modality", []) if isinstance(doc.get("modality"), list) else [doc.get("modality")],
                score=score,
                key_findings=doc.get("key_findings", []) if isinstance(doc.get("key_findings"), list) else [doc.get("key_findings")],
                imaging_features=doc.get("imaging_features", []) if isinstance(doc.get("imaging_features"), list) else [],
                clinical_features=doc.get("clinical_features", []) if isinstance(doc.get("clinical_features"), list) else [],
                relevance_to_project=doc.get("relevance_to_project"),
                citation=doc.get("citation"),
                source_id=doc.get("source_id"),
            )
            paper_results.append(pr)
            if len(paper_results) >= sq.top_k_papers:
                break

        # 4. Resolve Sources
        referenced_sources: Dict[str, SourceInfo] = {}
        for kr in knowledge_results:
            if kr.source_id and kr.source_id in self.sources:
                referenced_sources[kr.source_id] = self.sources[kr.source_id]
        for pr in paper_results:
            if pr.source_id and pr.source_id in self.sources:
                referenced_sources[pr.source_id] = self.sources[pr.source_id]

        return RetrievalResponse(
            query=query if isinstance(query, (str, dict)) else sq.free_text or full_query_string,
            knowledge_statements=knowledge_results,
            research_papers=paper_results,
            sources=list(referenced_sources.values()),
            metadata={
                "status": "SUCCESS",
                "matched_category": sq.tumor_category,
                "extracted_sequence": sq.sequence,
                "extracted_modality": sq.modality,
                "tokens_searched": tokens,
            }
        )
