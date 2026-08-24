"""
Command Line Query Interface for BrainTumorAI v2 Knowledge Retrieval / RAG.

Usage examples:
  python -m rag.query "meningioma MRI enhancement"
  python -m rag.query --category glioma --modality MRI --topic segmentation
  python -m rag.query "pituitary tumor cavernous sinus invasion" --json
"""

import argparse
import json
import sys
import os

# Ensure package root is in sys.path
script_dir = os.path.dirname(os.path.abspath(__file__))
pkg_root = os.path.abspath(os.path.join(script_dir, ".."))
if pkg_root not in sys.path:
    sys.path.insert(0, pkg_root)

from rag.retriever import KnowledgeRetriever
from rag.models import StructuredQuery


def format_cli_output(response):
    """Format retrieval response into readable terminal output."""
    print("\n" + "=" * 78)
    print(" BRAINTUMORAI v2 KNOWLEDGE RETRIEVAL / RAG SYSTEM")
    print("=" * 78)
    print(f"Query: {response.query}")
    if response.metadata.get("matched_category"):
        print(f"Detected Category: [{response.metadata['matched_category'].upper()}]")
    if response.metadata.get("extracted_sequence"):
        print(f"Detected Sequence: [{response.metadata['extracted_sequence']}]")
    print("-" * 78)

    # 1. Knowledge statements
    print(f"\n[1] TOP KNOWLEDGE STATEMENTS ({len(response.knowledge_statements)} found):")
    print("-" * 78)
    if not response.knowledge_statements:
        print("  No matching knowledge statements found for this query.")
    for i, ks in enumerate(response.knowledge_statements, 1):
        print(f"\n  {i}. CONCEPT: {ks.concept.upper()} (Category: {ks.category})")
        print(f"     Score: {ks.score:.3f} | Evidence: {ks.evidence_type or 'N/A'}")
        print(f"     Statement: {ks.text}")
        if ks.details.get("t1_ce_features"):
            print(f"     T1-CE: {ks.details['t1_ce_features']}")
        if ks.details.get("flair_features"):
            print(f"     FLAIR: {ks.details['flair_features']}")
        if ks.details.get("treatment"):
            print(f"     Treatment: {ks.details['treatment']}")
        print(f"     Provenance: [{ks.source_id}] - {ks.citation or 'N/A'}")
        if ks.url:
            print(f"     URL: {ks.url}")

    # 2. Research papers
    print(f"\n[2] TOP RESEARCH PAPERS ({len(response.research_papers)} found):")
    print("-" * 78)
    if not response.research_papers:
        print("  No matching research papers found for this query.")
    for i, pr in enumerate(response.research_papers, 1):
        authors_short = pr.authors[0] if pr.authors else "Unknown"
        if pr.authors and len(pr.authors) > 1:
            authors_short += " et al."
        print(f"\n  {i}. [{pr.paper_id}] {pr.title}")
        print(f"     Authors: {authors_short} ({pr.year or 'N/A'}) | Journal: {pr.journal or 'N/A'}")
        print(f"     Score: {pr.score:.3f} | Open Access: {'Yes' if pr.open_access else 'No'}")
        if pr.key_findings:
            first_finding = pr.key_findings[0] if isinstance(pr.key_findings, list) else pr.key_findings
            print(f"     Key Finding: {first_finding}")
        if pr.doi:
            print(f"     DOI: {pr.doi}")
        if pr.url:
            print(f"     URL: {pr.url}")
        print(f"     Citation: {pr.citation or 'N/A'}")

    # 3. Sources
    print(f"\n[3] AUTHORITATIVE SOURCES ({len(response.sources)} referenced):")
    print("-" * 78)
    if not response.sources:
        print("  No external sources directly referenced in top results.")
    for i, src in enumerate(response.sources, 1):
        print(f"  {i}. [{src.source_id}] {src.organization} - {src.title}")
        print(f"     Type: {src.source_type} | Authority: {src.authority_level or 'Standard'}")
        if src.url:
            print(f"     URL: {src.url}")
    print("\n" + "=" * 78 + "\n")


def main():
    parser = argparse.ArgumentParser(description="BrainTumorAI v2 Knowledge Retrieval CLI")
    parser.add_argument("query_text", nargs="?", default=None, help="Free-text medical query string")
    parser.add_argument("--category", type=str, default=None, help="Target tumor category (glioma, meningioma, pituitary, normal_brain)")
    parser.add_argument("--modality", type=str, default=None, help="Imaging modality (MRI, CT, PET, Pathology)")
    parser.add_argument("--sequence", type=str, default=None, help="MRI Sequence (T1, T1-CE, T2, FLAIR, DWI, ADC, PWI)")
    parser.add_argument("--topic", type=str, action="append", default=[], help="Topic keywords (e.g. segmentation, enhancement, edema, treatment)")
    parser.add_argument("--top_k_knowledge", type=int, default=3, help="Max knowledge statements to return")
    parser.add_argument("--top_k_papers", type=int, default=3, help="Max research papers to return")
    parser.add_argument("--json", action="store_true", help="Output results in JSON format")

    args = parser.parse_args()

    # Determine base directory
    if os.path.exists("brain_tumor_ai_v2/knowledge"):
        base_dir = os.path.abspath("brain_tumor_ai_v2")
    elif os.path.exists("knowledge"):
        base_dir = os.path.abspath(".")
    else:
        base_dir = os.path.abspath("brain_tumor_ai_v2")

    retriever = KnowledgeRetriever(base_dir=base_dir)

    sq = StructuredQuery(
        free_text=args.query_text,
        tumor_category=args.category,
        modality=args.modality,
        sequence=args.sequence,
        topics=args.topic,
        top_k_knowledge=args.top_k_knowledge,
        top_k_papers=args.top_k_papers
    )

    response = retriever.retrieve(sq)

    if args.json:
        print(json.dumps(response.to_dict(), indent=2))
    else:
        format_cli_output(response)


if __name__ == "__main__":
    main()
