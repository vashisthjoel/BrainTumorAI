"""
BM25 Lexical and Metadata Indexer for BrainTumorAI v2 Knowledge Base.
Pure Python, lightweight, deterministic, CPU-efficient, zero external LLM dependencies.
"""

import json
import math
import os
import re
from typing import List, Dict, Any, Tuple, Set, Optional


STOP_WORDS: Set[str] = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
    "any", "are", "aren't", "as", "at", "be", "because", "been", "before", "being",
    "below", "between", "both", "but", "by", "can", "could", "did", "do", "does",
    "doing", "down", "during", "each", "few", "for", "from", "further", "had",
    "has", "have", "having", "he", "her", "here", "hers", "herself", "him",
    "himself", "his", "how", "i", "if", "in", "into", "is", "it", "its", "itself",
    "let's", "me", "more", "most", "my", "myself", "no", "nor", "not", "of", "off",
    "on", "once", "only", "or", "other", "ought", "our", "ours", "ourselves", "out",
    "over", "own", "same", "she", "should", "so", "some", "such", "than", "that",
    "the", "their", "theirs", "them", "themselves", "then", "there", "these",
    "they", "this", "those", "through", "to", "too", "under", "until", "up", "very",
    "was", "we", "were", "what", "when", "where", "which", "while", "who", "whom",
    "why", "with", "would", "you", "your", "yours", "yourself", "yourselves"
}

SYNONYM_MAP: Dict[str, str] = {
    "gbm": "glioblastoma",
    "pitnet": "pituitary",
    "adenoma": "pituitary",
    "meningiomas": "meningioma",
    "gliomas": "glioma",
    "pituitaries": "pituitary",
    "t1ce": "t1_ce",
    "t1-ce": "t1_ce",
    "t1_post_contrast": "t1_ce",
    "t1_contrast": "t1_ce",
    "postcontrast": "t1_ce",
    "flair": "flair",
    "dwi": "dwi",
    "adc": "adc",
    "pwi": "perfusion",
    "dsc": "perfusion",
    "mrs": "spectroscopy",
    "brats": "segmentation",
    "knosp": "cavernous_sinus",
    "stupp": "temozolomide",
    "simpson": "resection",
    "normal": "normal_brain",
    "healthy": "normal_brain",
    "non-tumor": "normal_brain",
    "no_tumor": "normal_brain",
    "notumor": "normal_brain",
}


def tokenize(text: str) -> List[str]:
    """Tokenize and normalize medical text for lexical search."""
    if not text:
        return []
    
    # Lowercase
    clean = text.lower()
    
    # Normalize sequence terms
    clean = re.sub(r'\bt1[\s\-_]?(?:ce|post[\s\-_]?contrast|contrast|gadolinium|\+c)\b', ' t1_ce ', clean)
    clean = re.sub(r'\bt2[\s\-_]?flair\b', ' t2 flair ', clean)
    clean = re.sub(r'\bno[\s\-_]?tumor\b', ' normal_brain ', clean)
    clean = re.sub(r'\bhealthy[\s\-_]?brain\b', ' normal_brain ', clean)
    clean = re.sub(r'\bcavernous[\s\-_]?sinus\b', ' cavernous_sinus ', clean)
    clean = re.sub(r'\bradiation[\s\-_]?therapy\b', ' radiotherapy ', clean)
    
    # Split non-alphanumeric except underscores
    tokens = re.findall(r'[a-zA-Z0-9_]+', clean)
    
    normalized = []
    for token in tokens:
        if token in STOP_WORDS and token not in {"no", "not"}:
            continue
        mapped = SYNONYM_MAP.get(token, token)
        normalized.append(mapped)
        
    return normalized


class BM25Index:
    """Lightweight BM25 inverted index with parameter tuning and category routing."""

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.documents: List[Dict[str, Any]] = []
        self.doc_lengths: List[int] = []
        self.avg_doc_length: float = 0.0
        self.inverted_index: Dict[str, List[Tuple[int, int]]] = {}  # term -> list of (doc_id, tf)
        self.idf: Dict[str, float] = {}
        self.doc_categories: List[str] = []

    def build(self, documents: List[Dict[str, Any]], text_fields: List[str]):
        """Index a collection of documents using specified text fields."""
        self.documents = documents
        self.doc_lengths = []
        self.inverted_index = {}
        self.doc_categories = []

        total_length = 0
        doc_term_freqs: List[Dict[str, int]] = []

        for doc_id, doc in enumerate(documents):
            # Extract category
            cat = doc.get("category") or (doc.get("tumor_categories", ["general"])[0] if doc.get("tumor_categories") else "general")
            self.doc_categories.append(cat)

            # Combine fields with weighting
            full_text = []
            for field in text_fields:
                val = doc.get(field)
                if val:
                    if isinstance(val, list):
                        full_text.append(" ".join([str(v) for v in val]))
                    elif isinstance(val, dict):
                        full_text.append(" ".join([f"{k}: {v}" for k, v in val.items()]))
                    else:
                        full_text.append(str(val))

            tokens = tokenize(" ".join(full_text))
            doc_len = len(tokens)
            self.doc_lengths.append(doc_len)
            total_length += doc_len

            tf: Dict[str, int] = {}
            for token in tokens:
                tf[token] = tf.get(token, 0) + 1
            doc_term_freqs.append(tf)

            for term, count in tf.items():
                if term not in self.inverted_index:
                    self.inverted_index[term] = []
                self.inverted_index[term].append((doc_id, count))

        n_docs = len(documents)
        self.avg_doc_length = total_length / n_docs if n_docs > 0 else 1.0

        # Calculate IDF (Robertson-Spärck Jones formula)
        self.idf = {}
        for term, postings in self.inverted_index.items():
            df = len(postings)
            self.idf[term] = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))

    def search(
        self,
        query_tokens: List[str],
        category_filter: Optional[str] = None,
        top_k: int = 5
    ) -> List[Tuple[Dict[str, Any], float]]:
        """Search BM25 index with optional category filtering and category boost."""
        if not self.documents or not query_tokens:
            return []

        scores: Dict[int, float] = {}

        for token in query_tokens:
            if token not in self.inverted_index:
                continue
            idf = self.idf.get(token, 0.0)
            postings = self.inverted_index[token]

            for doc_id, tf in postings:
                doc_len = self.doc_lengths[doc_id]
                numerator = tf * (self.k1 + 1.0)
                denominator = tf + self.k1 * (1.0 - self.b + self.b * (doc_len / self.avg_doc_length))
                bm25_score = idf * (numerator / denominator)

                scores[doc_id] = scores.get(doc_id, 0.0) + bm25_score

        # Category filter / boost adjustments
        ranked_results: List[Tuple[Dict[str, Any], float]] = []
        for doc_id, score in scores.items():
            doc = self.documents[doc_id]
            doc_cat = self.doc_categories[doc_id]

            final_score = score

            if category_filter:
                norm_filter = category_filter.lower().replace(" ", "_")
                if norm_filter in {"no_tumor", "normal", "healthy"}:
                    norm_filter = "normal_brain"

                doc_cats = doc.get("tumor_categories", [doc_cat])
                if norm_filter == doc_cat or norm_filter in doc_cats:
                    final_score *= 5.0
                else:
                    # Penalize non-matching category when explicitly filtered
                    final_score *= 0.1

            ranked_results.append((doc, final_score))

        # Sort by score descending
        ranked_results.sort(key=lambda x: x[1], reverse=True)
        return ranked_results[:top_k]

    def to_dict(self) -> Dict[str, Any]:
        """Serialize index metadata and parameters."""
        return {
            "k1": self.k1,
            "b": self.b,
            "n_docs": len(self.documents),
            "avg_doc_length": self.avg_doc_length,
            "doc_lengths": self.doc_lengths,
            "doc_categories": self.doc_categories,
            "idf": self.idf,
            "inverted_index": {
                term: [[d, tf] for d, tf in postings]
                for term, postings in self.inverted_index.items()
            },
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any], documents: List[Dict[str, Any]]) -> "BM25Index":
        """Reconstruct index from serialized dict."""
        idx = cls(k1=data.get("k1", 1.5), b=data.get("b", 0.75))
        idx.documents = documents
        idx.avg_doc_length = data.get("avg_doc_length", 1.0)
        idx.doc_lengths = data.get("doc_lengths", [])
        idx.doc_categories = data.get("doc_categories", [])
        idx.idf = data.get("idf", {})
        idx.inverted_index = {
            term: [(d, tf) for d, tf in postings]
            for term, postings in data.get("inverted_index", {}).items()
        }
        return idx
