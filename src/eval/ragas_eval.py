"""
eval.py
-------
Evaluation suite with independent judge to avoid self-evaluation bias.

Generation : Groq Llama 3.3 70B
Judge      : Amazon Nova Micro (Bedrock) — completely different model/architecture
Precision  : Rule-based entity matching — no LLM bias at all

This separation is intentional and methodologically sound:
- Same model judging its own outputs inflates scores
- Nova Micro is a different architecture (Amazon vs Meta) with different biases
- Entity matching for context precision is fully objective

Metrics:
  - Faithfulness      : Nova Micro judges if answer is grounded in context
  - Answer Relevancy  : Nova Micro judges if answer addresses the question
  - Context Precision : Rule-based — do retrieved docs contain entities from ground truth?

Compares 3 configs:
  1. Basic RAG       — vector search only
  2. Hybrid RAG      — BM25 + vector + rerank
  3. Hybrid + CRAG   — full pipeline with critic + rewrite

Cost: Groq FREE + Nova Micro ~$0.00
"""

import sys
import os
import re
import json
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

from dotenv import load_dotenv
load_dotenv()

import boto3
from src.retrieval.vector_store import get_vector_store
from src.retrieval.hybrid_search import HybridSearcher
from src.retrieval.reranker import rerank
from src.crag.critic import grade_retrieval, rewrite_query
from src.llm_client import invoke, print_session_summary

BASE_DIR            = os.path.dirname(os.path.abspath(__file__))
EVAL_QUESTIONS_PATH = os.path.join(BASE_DIR, "../../data/eval_questions.json")
RESULTS_PATH        = os.path.join(BASE_DIR, "../../data/eval_results.json")

MAX_QUESTIONS = 10

ANSWER_SYSTEM = """You are a cybersecurity expert. Answer based only on the provided context.
Cite specific CVE IDs or MITRE technique IDs. Be concise (2-4 sentences)."""

# Nova Micro judge system prompt
JUDGE_SYSTEM = """You are an independent evaluation judge assessing AI-generated answers.
Score strictly and objectively. Respond ONLY with a decimal number between 0.0 and 1.0.
No explanation, no other text."""


# ── Nova Micro judge client ────────────────────────────────────────────────────

_bedrock_client = None

def get_bedrock():
    global _bedrock_client
    if _bedrock_client is None:
        _bedrock_client = boto3.client(
            "bedrock-runtime",
            region_name=os.getenv("AWS_REGION", "ap-southeast-2")
        )
    return _bedrock_client


def nova_judge(prompt: str) -> float:
    """
    Call Amazon Nova Micro as an independent judge.
    Returns a score between 0.0 and 1.0.
    Different model + architecture from Groq = genuine independence.
    """
    client = get_bedrock()
    body = {
        "messages": [{
            "role": "user",
            "content": [{"text": f"{JUDGE_SYSTEM}\n\n{prompt}"}]
        }],
        "inferenceConfig": {"maxTokens": 10, "temperature": 0.0}
    }
    try:
        response = client.invoke_model(
            modelId="amazon.nova-micro-v1:0",
            body=json.dumps(body)
        )
        result = json.loads(response["body"].read())
        text = result["output"]["message"]["content"][0]["text"].strip()
        return min(1.0, max(0.0, float(text)))
    except Exception as e:
        print(f"      [Nova judge error: {e}]")
        return 0.5


# ── Pipeline configs (generation via Groq) ────────────────────────────────────

def basic_rag(query: str, store) -> tuple[str, list[str]]:
    kev      = store["kev"].query(query_texts=[query], n_results=4)
    mitre    = store["mitre"].query(query_texts=[query], n_results=2)
    contexts = kev["documents"][0] + mitre["documents"][0]
    ctx_str  = "\n\n".join(f"[Doc {i+1}] {c[:400]}" for i, c in enumerate(contexts[:5]))
    answer   = invoke(
        prompt=f"Question: {query}\n\nContext:\n{ctx_str}\n\nAnswer:",
        system=ANSWER_SYSTEM, max_tokens=200,
    )
    return answer, contexts[:5]


def hybrid_rag(query: str, searcher) -> tuple[str, list[str]]:
    candidates = searcher.search(query, source="both", top_k=10)
    docs       = rerank(query, candidates, top_k=5)
    contexts   = [d["text"] for d in docs]
    ctx_str    = "\n\n".join(f"[Doc {i+1}] {c[:400]}" for i, c in enumerate(contexts))
    answer     = invoke(
        prompt=f"Question: {query}\n\nContext:\n{ctx_str}\n\nAnswer:",
        system=ANSWER_SYSTEM, max_tokens=200,
    )
    return answer, contexts


def hybrid_crag(query: str, searcher) -> tuple[str, list[str]]:
    current_query = query
    docs = []
    for attempt in range(3):
        candidates = searcher.search(current_query, source="both", top_k=10)
        docs       = rerank(current_query, candidates, top_k=5)
        grade      = grade_retrieval(current_query, docs)
        if grade["sufficient"] or attempt == 2:
            break
        current_query = rewrite_query(current_query, grade["reason"])
    contexts = [d["text"] for d in docs]
    ctx_str  = "\n\n".join(f"[Doc {i+1}] {c[:400]}" for i, c in enumerate(contexts))
    answer   = invoke(
        prompt=f"Question: {query}\n\nContext:\n{ctx_str}\n\nAnswer:",
        system=ANSWER_SYSTEM, max_tokens=200,
    )
    return answer, contexts


# ── Scoring functions ──────────────────────────────────────────────────────────

def score_faithfulness(answer: str, contexts: list[str]) -> float:
    """
    Nova Micro judges: is the answer grounded in the retrieved context?
    Independent model = no self-serving bias.
    """
    ctx = "\n".join(f"- {c[:300]}" for c in contexts[:3])
    prompt = f"""You are judging whether an AI answer is grounded in provided context.

Context:
{ctx}

Answer to judge:
{answer}

Score the answer's faithfulness to the context:
1.0 = every claim in the answer is directly supported by the context
0.5 = most claims are supported, minor unsupported details
0.0 = answer contains significant information not found in the context

Respond with a single decimal number (0.0 to 1.0) only:"""
    return nova_judge(prompt)


def score_answer_relevancy(question: str, answer: str) -> float:
    """
    Nova Micro judges: does the answer address the question?
    Independent model = no self-serving bias.
    """
    prompt = f"""You are judging whether an AI answer addresses the question asked.

Question: {question}

Answer to judge:
{answer}

Score how well the answer addresses the question:
1.0 = directly and completely answers the question
0.5 = partially answers or addresses a related but different question
0.0 = does not answer the question at all

Respond with a single decimal number (0.0 to 1.0) only:"""
    return nova_judge(prompt)


def extract_security_entities(text: str) -> set[str]:
    """
    Rule-based extraction of security entities from text.
    Extracts CVE IDs and MITRE technique IDs using regex.
    Completely objective — no LLM involved.
    """
    entities = set()

    # CVE IDs: CVE-YYYY-NNNNN
    cve_pattern = r'CVE-\d{4}-\d{4,7}'
    entities.update(re.findall(cve_pattern, text, re.IGNORECASE))

    # MITRE technique IDs: T1234 or T1234.001
    mitre_pattern = r'T\d{4}(?:\.\d{3})?'
    entities.update(re.findall(mitre_pattern, text))

    # Vendor/product names (common ones)
    keywords = [
        "log4j", "log4shell", "exchange", "proxylogon", "printnightmare",
        "zerologon", "bluekeep", "eternalblue", "follina", "apache",
        "microsoft", "cisco", "vmware", "fortinet", "pulse", "solarwinds"
    ]
    text_lower = text.lower()
    for kw in keywords:
        if kw in text_lower:
            entities.add(kw)

    return entities


def score_context_precision(question: str, contexts: list[str], ground_truth: str) -> float:
    """
    Rule-based context precision — fully objective, zero LLM bias.

    Method: extract security entities (CVE IDs, technique IDs, vendor names)
    from the ground truth answer, then check what proportion of retrieved
    documents contain at least one of those entities.

    This directly measures whether retrieved docs are relevant to the
    expected answer without any model subjectivity.
    """
    # Extract entities we expect to appear in good context
    expected_entities = extract_security_entities(ground_truth)
    expected_entities.update(extract_security_entities(question))

    if not expected_entities:
        # No extractable entities — fall back to keyword overlap
        question_words = set(question.lower().split())
        relevant_count = sum(
            1 for ctx in contexts
            if len(question_words & set(ctx.lower().split())) > 2
        )
        return relevant_count / len(contexts) if contexts else 0.0

    # Count how many retrieved docs contain at least one expected entity
    relevant_count = 0
    for ctx in contexts:
        ctx_entities = extract_security_entities(ctx)
        ctx_lower    = ctx.lower()
        # Check entity overlap
        if ctx_entities & expected_entities:
            relevant_count += 1
            continue
        # Also check raw keyword presence for vendor names
        for entity in expected_entities:
            if entity.lower() in ctx_lower:
                relevant_count += 1
                break

    return relevant_count / len(contexts) if contexts else 0.0


# ── Run + score ────────────────────────────────────────────────────────────────

def run_config(name: str, questions: list[dict], pipeline_fn) -> list[dict]:
    print(f"\n{'='*60}")
    print(f"Running: {name}")
    print(f"{'='*60}")
    records = []
    for i, q in enumerate(questions):
        print(f"\n  [{i+1}/{len(questions)}] {q['question'][:60]}...")
        try:
            answer, contexts = pipeline_fn(q["question"])
            records.append({
                "question":     q["question"],
                "ground_truth": q["ground_truth"],
                "answer":       answer,
                "contexts":     contexts,
            })
            time.sleep(0.3)
        except Exception as e:
            print(f"    Error: {e} — skipping")
    return records


def score_records(name: str, records: list[dict]) -> dict:
    print(f"\n  Scoring: {name} ({len(records)} answers)...")
    print(f"  Faithfulness + Relevancy → Nova Micro (independent judge)")
    print(f"  Context Precision        → Rule-based entity matching (objective)")

    f_scores, r_scores, p_scores = [], [], []

    for i, r in enumerate(records):
        print(f"    [{i+1}/{len(records)}] scoring...")

        f = score_faithfulness(r["answer"], r["contexts"])
        rv = score_answer_relevancy(r["question"], r["answer"])
        p = score_context_precision(r["question"], r["contexts"], r["ground_truth"])

        f_scores.append(f)
        r_scores.append(rv)
        p_scores.append(p)

        print(f"      faithfulness={f:.2f} relevancy={rv:.2f} precision={p:.2f}")
        time.sleep(0.2)

    return {
        "faithfulness":      round(sum(f_scores) / len(f_scores), 4),
        "answer_relevancy":  round(sum(r_scores) / len(r_scores), 4),
        "context_precision": round(sum(p_scores) / len(p_scores), 4),
    }


def print_results_table(all_results: dict):
    print(f"\n{'='*65}")
    print(f"{'EVALUATION RESULTS':^65}")
    print(f"{'='*65}")
    print(f"  Generation : Groq Llama 3.3 70B")
    print(f"  Judge      : Amazon Nova Micro (independent model)")
    print(f"  Precision  : Rule-based entity matching (objective)")
    print(f"{'='*65}")
    print(f"{'Config':<25} {'Faithfulness':>13} {'Ans Relevancy':>14} {'Ctx Precision':>14}")
    print(f"{'-'*65}")

    for name, m in all_results.items():
        print(
            f"{name:<25} "
            f"{m['faithfulness']:>13.4f} "
            f"{m['answer_relevancy']:>14.4f} "
            f"{m['context_precision']:>14.4f}"
        )
    print(f"{'='*65}")

    configs = list(all_results.keys())
    if len(configs) >= 2:
        base = all_results[configs[0]]
        full = all_results[configs[-1]]
        print(f"\nImprovement (Basic RAG → Hybrid+CRAG):")
        for metric in ["faithfulness", "answer_relevancy", "context_precision"]:
            diff = full[metric] - base[metric]
            pct  = (diff / base[metric] * 100) if base[metric] > 0 else 0
            sign = "+" if diff >= 0 else ""
            print(f"  {metric:<22}: {sign}{diff:.4f}  ({sign}{pct:.1f}%)")


def main():
    with open(EVAL_QUESTIONS_PATH) as f:
        questions = json.load(f)[:MAX_QUESTIONS]

    print(f"SecureRAG Evaluation Suite")
    print(f"Questions : {len(questions)}")
    print(f"Generator : Groq Llama 3.3 70B (FREE)")
    print(f"Judge     : Amazon Nova Micro (independent, ~$0.00)")
    print(f"Precision : Rule-based entity matching (FREE)\n")

    store    = get_vector_store()
    searcher = HybridSearcher()

    # ── Collect answers ────────────────────────────────────────────────────────
    all_records = {
        "Basic RAG":     run_config("1. Basic RAG",     questions, lambda q: basic_rag(q, store)),
        "Hybrid RAG":    run_config("2. Hybrid RAG",    questions, lambda q: hybrid_rag(q, searcher)),
        "Hybrid + CRAG": run_config("3. Hybrid + CRAG", questions, lambda q: hybrid_crag(q, searcher)),
    }

    # ── Score ──────────────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("Scoring with independent judges...")
    print(f"{'='*60}")

    all_results = {}
    for name, records in all_records.items():
        all_results[name] = score_records(name, records)

    print_results_table(all_results)

    with open(RESULTS_PATH, "w") as f:
        json.dump({
            "results":    all_results,
            "n_questions": len(questions),
            "methodology": {
                "generator":          "Groq Llama 3.3 70B",
                "faithfulness_judge": "Amazon Nova Micro (Bedrock)",
                "relevancy_judge":    "Amazon Nova Micro (Bedrock)",
                "precision_method":   "Rule-based CVE/MITRE entity matching"
            }
        }, f, indent=2)
    print(f"\nResults saved → {RESULTS_PATH}")

    print_session_summary()


if __name__ == "__main__":
    main()