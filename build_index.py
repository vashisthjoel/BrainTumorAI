"""
Build and rebuild script for BrainTumorAI v2 Knowledge and Paper indexes.
Reproducible, deterministic build from source jsonl files.
"""

import sys
import os

# Ensure package root is in sys.path
script_dir = os.path.dirname(os.path.abspath(__file__))
pkg_root = os.path.abspath(os.path.join(script_dir, ".."))
if pkg_root not in sys.path:
    sys.path.insert(0, pkg_root)

from rag.retriever import KnowledgeRetriever


def main():
    if os.path.exists("brain_tumor_ai_v2/knowledge"):
        base_dir = os.path.abspath("brain_tumor_ai_v2")
    elif os.path.exists("knowledge"):
        base_dir = os.path.abspath(".")
    else:
        base_dir = os.path.abspath("brain_tumor_ai_v2")

    print(f"[*] Initializing index builder using base dir: {base_dir}")
    retriever = KnowledgeRetriever(base_dir=base_dir)
    print("[*] Rebuilding BM25 lexical and metadata indexes from source JSONL files...")
    retriever.rebuild_index()

    k_count = len(retriever.knowledge_docs)
    p_count = len(retriever.paper_docs)
    s_count = len(retriever.sources)

    print(f"[SUCCESS] Successfully built and cached all indexes in {retriever.index_dir}")
    print(f"  - Indexed Knowledge Statements: {k_count}")
    print(f"  - Indexed Research Papers: {p_count}")
    print(f"  - Indexed Authoritative Sources: {s_count}")


if __name__ == "__main__":
    main()
