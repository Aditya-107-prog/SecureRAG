"""
reranker.py
-----------
Cross-encoder re-ranker — improves document ordering after hybrid search.

Why re-rank?
- Hybrid search (BM25 + vector) retrieves candidates efficiently
- But the ranking isn't always perfect — a cross-encoder reads the
  query AND document together for much more accurate relevance scoring
- We re-rank the top-10 candidates, then pass top-5 to CRAG critic

Model: cross-encoder/ms-marco-MiniLM-L-6-v2
- Free, runs locally on CPU
- ~80MB download, cached after first run
- Fast enough for real-time use (~100ms per batch)

Zero API cost.
"""

import os
from sentence_transformers import CrossEncoder

# ── Model (downloaded once, cached forever) ────────────────────────────────────
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

_reranker = None


def get_reranker() -> CrossEncoder:
    global _reranker
    if _reranker is None:
        print("  Loading re-ranker model (first run: ~80MB download)...")
        _reranker = CrossEncoder(RERANKER_MODEL)
        print("  Re-ranker ready.")
    return _reranker


def rerank(query: str, docs: list[dict], top_k: int = 5) -> list[dict]:
    """
    Re-rank documents using cross-encoder scores.

    Args:
        query: user's question
        docs: list of retrieved docs (from hybrid search)
        top_k: how many to return after re-ranking

    Returns:
        top_k docs sorted by cross-encoder relevance score
    """
    if not docs:
        return docs

    reranker = get_reranker()

    # Build (query, document_text) pairs for cross-encoder
    pairs = [(query, doc["text"][:512]) for doc in docs]  # truncate to 512 tokens

    # Score all pairs
    scores = reranker.predict(pairs)

    # Attach scores and sort
    for doc, score in zip(docs, scores):
        doc["rerank_score"] = float(score)

    reranked = sorted(docs, key=lambda x: x["rerank_score"], reverse=True)
    return reranked[:top_k]


if __name__ == "__main__":
    # Quick test
    from src.retrieval.hybrid_search import HybridSearcher

    query = "Log4j remote code execution vulnerability CVE-2021-44228"
    print(f"Query: {query}\n")

    searcher = HybridSearcher()

    # Get more candidates than we need (re-ranker picks best from these)
    candidates = searcher.search(query, top_k=10)
    print(f"Before re-ranking (top 5 of {len(candidates)}):")
    for i, d in enumerate(candidates[:5]):
        print(f"  [{i+1}] {d['id']} (hybrid score={d['score']:.4f})")

    # Re-rank
    reranked = rerank(query, candidates, top_k=5)
    print(f"\nAfter re-ranking (top 5):")
    for i, d in enumerate(reranked):
        print(f"  [{i+1}] {d['id']} (rerank score={d['rerank_score']:.4f})")