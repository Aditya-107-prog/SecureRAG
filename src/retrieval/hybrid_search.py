"""
hybrid_search.py
----------------
Combines BM25 (keyword) + vector (semantic) search using Reciprocal Rank Fusion.

Why hybrid?
- BM25 catches exact CVE ID matches ("CVE-2021-44228") that semantic search misses
- Vector search catches semantic matches ("Log4Shell" → "Log4j RCE") that BM25 misses
- RRF fusion combines both ranked lists without needing to tune weights

Zero LLM calls = zero cost.
"""

import json
import os
from rank_bm25 import BM25Okapi
from src.retrieval.vector_store import get_vector_store

# ── BM25 index cache path ──────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROCESSED_DIR = os.path.join(BASE_DIR, "../../data/processed")
CACHE_DIR = os.path.join(BASE_DIR, "../../data/bm25_cache")
os.makedirs(CACHE_DIR, exist_ok=True)

# ── Reciprocal Rank Fusion constant (standard value) ──────────────────────────
RRF_K = 60


def load_chunks(filename: str) -> list[dict]:
    path = os.path.join(PROCESSED_DIR, filename)
    chunks = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            chunks.append(json.loads(line.strip()))
    return chunks


def build_bm25_index(chunks: list[dict], name: str) -> BM25Okapi:
    """Build or load cached BM25 index for a chunk set."""
    cache_path = os.path.join(CACHE_DIR, f"{name}_bm25.json")

    if os.path.exists(cache_path):
        print(f"  Loading cached BM25 index: {name}")
        with open(cache_path, "r") as f:
            tokenized = json.load(f)
            return BM25Okapi(tokenized)

    print(f"  Building BM25 index: {name} ({len(chunks)} docs)...")
    # Tokenize by splitting on whitespace (simple but effective)
    tokenized = [doc["text"].lower().split() for doc in chunks]
    index = BM25Okapi(tokenized)

    with open(cache_path, "w") as f:
        json.dump(tokenized, f)
    print(f"  BM25 index cached → {cache_path}")
    return index


def reciprocal_rank_fusion(rankings: list[list[str]], k: int = RRF_K) -> list[tuple[str, float]]:
    """
    Merge multiple ranked lists using RRF.
    rankings: list of lists of doc IDs, ordered by relevance
    returns: list of (doc_id, score) sorted by descending fused score
    """
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking):
            scores[doc_id] = scores.get(doc_id, 0) + 1 / (k + rank + 1)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


class HybridSearcher:
    """
    Combines BM25 + vector search over CISA KEV and MITRE ATT&CK.
    """

    def __init__(self):
        print("Initialising HybridSearcher...")

        # Load vector store
        self.store = get_vector_store()

        # Load chunks for BM25
        kev_chunks = load_chunks("cisa_kev_chunks.jsonl")
        mitre_chunks = load_chunks("mitre_attack_chunks.jsonl")

        # Build BM25 indexes
        self.kev_bm25 = build_bm25_index(kev_chunks, "kev")
        self.mitre_bm25 = build_bm25_index(mitre_chunks, "mitre")

        # Store chunks indexed by ID for fast lookup
        self.kev_by_id = {c["id"]: c for c in kev_chunks}
        self.mitre_by_id = {c["id"]: c for c in mitre_chunks}
        self.kev_ids = [c["id"] for c in kev_chunks]
        self.mitre_ids = [c["id"] for c in mitre_chunks]

        print("HybridSearcher ready.")

    def _bm25_search(self, index: BM25Okapi, ids: list[str], query: str, top_k: int) -> list[str]:
        """Return top_k doc IDs from BM25 search."""
        scores = index.get_scores(query.lower().split())
        ranked = sorted(zip(ids, scores), key=lambda x: x[1], reverse=True)
        return [doc_id for doc_id, _ in ranked[:top_k]]

    def _vector_search(self, collection, query: str, top_k: int) -> list[str]:
        """Return top_k doc IDs from vector search."""
        results = collection.query(query_texts=[query], n_results=top_k)
        return results["ids"][0]

    def search(
        self,
        query: str,
        source: str = "both",   # "kev", "mitre", or "both"
        top_k: int = 5,
        bm25_k: int = 10,       # fetch more from each then fuse
        vector_k: int = 10,
    ) -> list[dict]:
        """
        Run hybrid search and return top_k fused results.

        Returns list of dicts with: id, text, metadata, score
        """
        results = []

        if source in ("kev", "both"):
            bm25_ids = self._bm25_search(self.kev_bm25, self.kev_ids, query, bm25_k)
            vec_ids  = self._vector_search(self.store["kev"], query, vector_k)
            fused    = reciprocal_rank_fusion([bm25_ids, vec_ids])

            for doc_id, score in fused[:top_k]:
                if doc_id in self.kev_by_id:
                    chunk = self.kev_by_id[doc_id]
                    results.append({**chunk, "score": score, "collection": "kev"})

        if source in ("mitre", "both"):
            bm25_ids = self._bm25_search(self.mitre_bm25, self.mitre_ids, query, bm25_k)
            vec_ids  = self._vector_search(self.store["mitre"], query, vector_k)
            fused    = reciprocal_rank_fusion([bm25_ids, vec_ids])

            for doc_id, score in fused[:top_k]:
                if doc_id in self.mitre_by_id:
                    chunk = self.mitre_by_id[doc_id]
                    results.append({**chunk, "score": score, "collection": "mitre"})

        # Sort all results by fused score
        results.sort(key=lambda x: x["score"], reverse=True)
        return results[:top_k]


if __name__ == "__main__":
    searcher = HybridSearcher()

    # Test queries
    queries = [
        "CVE-2021-44228 Log4j remote code execution",
        "ransomware exploitation techniques",
        "privilege escalation Windows",
    ]

    for q in queries:
        print(f"\n{'='*50}")
        print(f"Query: {q}")
        print("=" * 50)
        results = searcher.search(q, source="both", top_k=3)
        for i, r in enumerate(results):
            print(f"\n[{i+1}] [{r['collection'].upper()}] {r['id']} (score={r['score']:.4f})")
            print(r["text"][:200] + "...")