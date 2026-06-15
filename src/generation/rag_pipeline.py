"""
rag_pipeline.py
---------------
Full RAG + CRAG pipeline with re-ranker.

Flow:
  1. User query → Hybrid Search (BM25 + vector) — retrieves top-10 candidates
  2. Cross-encoder re-ranker — reorders candidates by true relevance, keeps top-5
  3. CRAG Critic — grades retrieval quality (relevant/partial/irrelevant)
  4. If insufficient → rewrite query → re-retrieve + re-rank (max 2 attempts)
  5. Answer generation with cited sources

Cost: FREE (Groq for all LLM calls, re-ranker runs locally)
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

from src.retrieval.hybrid_search import HybridSearcher
from src.retrieval.reranker import rerank
from src.crag.critic import grade_retrieval, rewrite_query
from src.llm_client import invoke, print_session_summary

MAX_REWRITE_ATTEMPTS = 2

ANSWER_SYSTEM = """You are a cybersecurity expert assistant with access to CVE and MITRE ATT&CK data.
Answer questions clearly and concisely based only on the provided context.
Always cite the specific CVE IDs or MITRE technique IDs you reference.
If the context doesn't fully answer the question, say so honestly."""


def format_context(docs: list[dict]) -> str:
    context = ""
    for i, doc in enumerate(docs):
        source = doc.get("collection", "").upper()
        context += f"\n[Source {i+1}: {source} - {doc['id']}]\n"
        context += doc["text"][:600] + "\n"
    return context


def format_sources(docs: list[dict]) -> list[str]:
    sources = []
    for doc in docs:
        source = doc.get("collection", "").upper()
        sources.append(f"{source}: {doc['id']}")
    return sources


def run_pipeline(
    query: str,
    top_k: int = 5,
    candidate_k: int = 10,       # fetch more candidates for re-ranker
    search_source: str = "both",
    verbose: bool = True,
) -> dict:
    """
    Run the full RAG + CRAG pipeline for a query.

    Returns:
        {
            "query": original query,
            "final_query": query used for final retrieval,
            "answer": generated answer,
            "sources": list of cited source IDs,
            "docs": retrieved documents,
            "rewrites": number of query rewrites,
            "grade": final retrieval grade,
        }
    """
    if verbose:
        print(f"\n{'='*60}")
        print(f"Query: {query}")
        print(f"{'='*60}")

    searcher = HybridSearcher()
    current_query = query
    rewrites = 0
    docs = []
    grade_result = {}

    # ── CRAG Loop ──────────────────────────────────────────────────────────────
    for attempt in range(MAX_REWRITE_ATTEMPTS + 1):
        if verbose:
            print(f"\n[Attempt {attempt + 1}] Retrieving...")

        # Step 1: Hybrid search (get more candidates than needed)
        candidates = searcher.search(
            current_query, source=search_source, top_k=candidate_k
        )

        # Step 2: Re-rank candidates
        if verbose:
            print(f"  Retrieved {len(candidates)} candidates → re-ranking...")
        docs = rerank(current_query, candidates, top_k=top_k)

        if verbose:
            print(f"  Top {len(docs)} after re-ranking: {[d['id'] for d in docs]}")

        # Step 3: CRAG critic grades retrieval
        if verbose:
            print(f"  Grading retrieval quality...")
        grade_result = grade_retrieval(current_query, docs)

        if verbose:
            print(f"  Grade: {grade_result['grade']} — {grade_result['reason']}")

        # Sufficient or last attempt → proceed to generation
        if grade_result["sufficient"] or attempt == MAX_REWRITE_ATTEMPTS:
            if not grade_result["sufficient"] and verbose:
                print(f"  Max attempts reached — generating with best available context.")
            break

        # Step 4: Rewrite query and retry
        if verbose:
            print(f"  Rewriting query...")
        current_query = rewrite_query(current_query, grade_result["reason"])
        rewrites += 1

        if verbose:
            print(f"  Rewritten: {current_query}")

    # ── Answer Generation ──────────────────────────────────────────────────────
    if verbose:
        print(f"\n[Generating answer...]")

    context = format_context(docs)
    prompt = f"""Question: {query}

Context from cybersecurity knowledge base:
{context}

Answer the question based on the context above.
Be specific, cite CVE IDs or MITRE technique IDs where relevant.
Keep the answer concise (3-5 sentences)."""

    answer = invoke(
        prompt=prompt,
        system=ANSWER_SYSTEM,
        max_tokens=400,
    )

    sources = format_sources(docs)

    result = {
        "query": query,
        "final_query": current_query,
        "answer": answer,
        "sources": sources,
        "docs": docs,
        "rewrites": rewrites,
        "grade": grade_result.get("grade", "unknown"),
    }

    if verbose:
        print(f"\n{'='*60}")
        print(f"ANSWER:")
        print(f"{answer}")
        print(f"\nSOURCES:")
        for s in sources:
            print(f"  - {s}")
        print(f"\nStats: {rewrites} rewrite(s), final grade={grade_result.get('grade')}")
        print(f"{'='*60}")

    return result


if __name__ == "__main__":
    test_queries = [
        "What is the Log4j vulnerability and how do I fix it?",
        "What ransomware campaigns have exploited Microsoft Exchange vulnerabilities?",
        "How do adversaries perform privilege escalation on Windows?",
    ]

    for query in test_queries:
        result = run_pipeline(query)
        print()

    print_session_summary()