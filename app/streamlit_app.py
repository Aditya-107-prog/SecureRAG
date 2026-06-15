"""
streamlit_app.py
----------------
Interactive demo UI for the Security RAG + CRAG system.

Features:
  - Query input with example questions
  - Mode toggle: Basic RAG vs Full CRAG pipeline
  - Retrieved sources panel with CRAG grade
  - Answer display with citations
  - Session cost tracker

Run: streamlit run app/streamlit_app.py
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import streamlit as st
import time

from src.retrieval.hybrid_search import HybridSearcher
from src.retrieval.reranker import rerank
from src.retrieval.vector_store import get_vector_store
from src.crag.critic import grade_retrieval, rewrite_query
from src.llm_client import invoke

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Security RAG + CRAG",
    page_icon="🛡️",
    layout="wide",
)

# ── Session state ──────────────────────────────────────────────────────────────
if "history" not in st.session_state:
    st.session_state.history = []
if "groq_calls" not in st.session_state:
    st.session_state.groq_calls = 0

# ── Cache heavy objects ────────────────────────────────────────────────────────
@st.cache_resource
def load_searcher():
    return HybridSearcher()

@st.cache_resource
def load_store():
    return get_vector_store()


ANSWER_SYSTEM = """You are a cybersecurity expert assistant with access to CVE and MITRE ATT&CK data.
Answer questions clearly based only on the provided context.
Cite specific CVE IDs or MITRE technique IDs. Be concise (3-5 sentences)."""

GRADE_COLORS = {
    "relevant":   "🟢",
    "partial":    "🟡",
    "irrelevant": "🔴",
    "unknown":    "⚪",
}

EXAMPLE_QUERIES = [
    "What is the Log4j vulnerability CVE-2021-44228?",
    "How do adversaries perform privilege escalation on Windows?",
    "What Microsoft Exchange vulnerabilities are actively exploited?",
    "What is PrintNightmare and how does it work?",
    "How do adversaries maintain persistence using scheduled tasks?",
    "What is Zerologon CVE-2020-1472?",
]


def run_basic_rag(query: str, store) -> dict:
    """Basic RAG — vector search only, no re-rank, no CRAG."""
    results = store["kev"].query(query_texts=[query], n_results=4)
    mitre = store["mitre"].query(query_texts=[query], n_results=2)

    docs = []
    for doc, meta in zip(
        results["documents"][0] + mitre["documents"][0],
        results["metadatas"][0] + mitre["metadatas"][0]
    ):
        docs.append({"text": doc, "metadata": meta,
                     "id": meta.get("cve_id") or meta.get("technique_id", ""),
                     "collection": meta.get("source", "").replace("_", " ")})

    context = "\n\n".join(f"[{d['id']}] {d['text'][:400]}" for d in docs[:5])
    answer = invoke(
        prompt=f"Question: {query}\n\nContext:\n{context}\n\nAnswer:",
        system=ANSWER_SYSTEM, max_tokens=300,
    )
    st.session_state.groq_calls += 1
    return {"answer": answer, "docs": docs[:5], "rewrites": 0, "grade": "N/A (Basic RAG)"}


def run_crag_pipeline(query: str, searcher, max_attempts: int = 2) -> dict:
    """Full CRAG pipeline — hybrid + rerank + critic + rewrite."""
    current_query = query
    rewrites = 0
    docs = []
    grade_result = {"grade": "unknown", "reason": ""}
    rewrite_log = []

    for attempt in range(max_attempts + 1):
        candidates = searcher.search(current_query, source="both", top_k=10)
        docs = rerank(current_query, candidates, top_k=5)
        grade_result = grade_retrieval(current_query, docs)
        st.session_state.groq_calls += 1

        if grade_result["sufficient"] or attempt == max_attempts:
            break

        new_query = rewrite_query(current_query, grade_result["reason"])
        st.session_state.groq_calls += 1
        rewrite_log.append({
            "attempt": attempt + 1,
            "original": current_query,
            "rewritten": new_query,
            "grade": grade_result["grade"],
            "reason": grade_result["reason"],
        })
        current_query = new_query
        rewrites += 1

    context = "\n\n".join(
        f"[{d['id']}] {d['text'][:400]}" for d in docs
    )
    answer = invoke(
        prompt=f"Question: {query}\n\nContext:\n{context}\n\nAnswer:",
        system=ANSWER_SYSTEM, max_tokens=300,
    )
    st.session_state.groq_calls += 1

    return {
        "answer": answer,
        "docs": docs,
        "rewrites": rewrites,
        "grade": grade_result.get("grade", "unknown"),
        "grade_reason": grade_result.get("reason", ""),
        "rewrite_log": rewrite_log,
        "final_query": current_query,
    }


# ── UI ─────────────────────────────────────────────────────────────────────────
st.title("🛡️ Security RAG + CRAG System")
st.caption("Cybersecurity Q&A over CISA KEV (1,619 CVEs) + MITRE ATT&CK (697 techniques)")

# Sidebar
with st.sidebar:
    st.header("⚙️ Settings")
    mode = st.radio(
        "Pipeline Mode",
        ["🔵 Full CRAG Pipeline", "⚪ Basic RAG (comparison)"],
        help="CRAG adds retrieval quality grading and automatic query rewriting"
    )
    use_crag = mode.startswith("🔵")

    st.divider()
    st.header("💡 Example Queries")
    for ex in EXAMPLE_QUERIES:
        if st.button(ex, use_container_width=True, key=ex):
            st.session_state["query_input"] = ex

    st.divider()
    st.metric("Groq API Calls (session)", st.session_state.groq_calls)
    st.caption("All Groq calls are FREE on the free tier")

# Main query input
query = st.text_input(
    "Ask a security question",
    placeholder="e.g. What is CVE-2021-44228 and how do I fix it?",
    key="query_input",
)

col1, col2 = st.columns([1, 5])
with col1:
    search_btn = st.button("🔍 Search", type="primary", use_container_width=True)
with col2:
    if use_crag:
        st.info("**CRAG mode**: retrieval quality is graded — bad results trigger automatic query rewriting")
    else:
        st.warning("**Basic RAG mode**: vector search only, no quality checks")

# Run pipeline
if search_btn and query.strip():
    searcher = load_searcher()
    store = load_store()

    with st.spinner("Searching knowledge base..."):
        start = time.time()
        if use_crag:
            result = run_crag_pipeline(query, searcher)
        else:
            result = run_basic_rag(query, store)
        elapsed = time.time() - start

    # ── Answer ─────────────────────────────────────────────────────────────────
    st.divider()
    st.subheader("💬 Answer")
    st.write(result["answer"])
    st.caption(f"Generated in {elapsed:.1f}s")

    # ── CRAG details ───────────────────────────────────────────────────────────
    if use_crag:
        grade = result.get("grade", "unknown")
        icon = GRADE_COLORS.get(grade, "⚪")
        col1, col2, col3 = st.columns(3)
        col1.metric("Retrieval Grade", f"{icon} {grade.upper()}")
        col2.metric("Query Rewrites", result.get("rewrites", 0))
        col3.metric("Response Time", f"{elapsed:.1f}s")

        if result.get("rewrite_log"):
            with st.expander("🔄 Query Rewrite Log"):
                for log in result["rewrite_log"]:
                    st.markdown(f"**Attempt {log['attempt']}** — Grade: `{log['grade']}`")
                    st.markdown(f"*Reason*: {log['reason']}")
                    st.markdown(f"**Original**: {log['original']}")
                    st.markdown(f"**Rewritten**: {log['rewritten']}")
                    st.divider()

    # ── Retrieved Sources ──────────────────────────────────────────────────────
    st.subheader("📚 Retrieved Sources")
    docs = result.get("docs", [])
    for i, doc in enumerate(docs):
        source = doc.get("collection", doc.get("metadata", {}).get("source", ""))
        doc_id = doc.get("id", "")
        score = doc.get("rerank_score", doc.get("score", 0))

        with st.expander(f"[{i+1}] {source} — {doc_id}  (score: {score:.4f})"):
            st.text(doc["text"][:600] + "...")

    # Save to history
    st.session_state.history.append({
        "query": query, "mode": "CRAG" if use_crag else "Basic",
        "answer": result["answer"], "grade": result.get("grade", "N/A"),
    })

elif search_btn and not query.strip():
    st.warning("Please enter a question.")

# ── History ────────────────────────────────────────────────────────────────────
if st.session_state.history:
    st.divider()
    with st.expander(f"🕒 Session History ({len(st.session_state.history)} queries)"):
        for i, h in enumerate(reversed(st.session_state.history)):
            st.markdown(f"**[{h['mode']}]** {h['query']}")
            st.caption(f"Grade: {h['grade']} | {h['answer'][:150]}...")
            st.divider()