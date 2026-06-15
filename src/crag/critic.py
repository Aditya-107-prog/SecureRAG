"""
critic.py
---------
CRAG Critic — uses Groq (Llama 3.3 70B) to judge whether retrieved context
is sufficient to answer the user's query.

If insufficient → triggers query rewriter → re-retrieves.
This is what separates our system from basic RAG.

Cost: FREE (Groq)
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

from src.llm_client import invoke, print_session_summary

GRADE_RELEVANT   = "relevant"
GRADE_PARTIAL    = "partial"
GRADE_IRRELEVANT = "irrelevant"

CRITIC_SYSTEM = """You are a retrieval quality judge for a cybersecurity knowledge base.
Your job is to assess whether retrieved documents can answer a user's security question.
Be strict but fair. Answer only in the exact format requested."""


def grade_retrieval(query: str, retrieved_docs: list[dict]) -> dict:
    context = ""
    for i, doc in enumerate(retrieved_docs[:3]):
        context += f"\n[Document {i+1}] ({doc.get('collection','').upper()} - {doc['id']})\n"
        context += doc["text"][:400] + "...\n"

    prompt = f"""User question: {query}

Retrieved documents:
{context}

Assess if these documents contain enough information to answer the question.

Respond in exactly this format (no extra text):
GRADE: <relevant|partial|irrelevant>
REASON: <one sentence explaining your grade>"""

    response = invoke(
        prompt=prompt,
        system=CRITIC_SYSTEM,
        max_tokens=100,
    )

    grade = GRADE_IRRELEVANT
    reason = "Could not parse grade."

    for line in response.strip().split("\n"):
        if line.startswith("GRADE:"):
            raw = line.replace("GRADE:", "").strip().lower()
            if raw in (GRADE_RELEVANT, GRADE_PARTIAL, GRADE_IRRELEVANT):
                grade = raw
        elif line.startswith("REASON:"):
            reason = line.replace("REASON:", "").strip()

    return {
        "grade": grade,
        "reason": reason,
        "sufficient": grade == GRADE_RELEVANT,
    }


def rewrite_query(original_query: str, reason: str) -> str:
    prompt = f"""Original search query: {original_query}
Why it failed: {reason}

Rewrite this query to better retrieve cybersecurity information.
Make it more specific, use technical terms, CVE IDs if relevant.

Respond with ONLY the rewritten query, nothing else."""

    rewritten = invoke(
        prompt=prompt,
        system="You are a cybersecurity search query optimizer.",
        max_tokens=60,
    )

    return rewritten.strip()


if __name__ == "__main__":
    print("=" * 50)
    print("Test 1: Relevant retrieval")
    print("=" * 50)

    good_docs = [{
        "id": "CVE-2021-44228",
        "collection": "kev",
        "text": """CVE ID: CVE-2021-44228
Vendor: Apache
Product: Log4j2
Vulnerability Name: Apache Log4j2 Remote Code Execution Vulnerability
Description: Apache Log4j2 contains a vulnerability where JNDI features do not
protect against attacker-controlled LDAP and other JNDI related endpoints.
Required Action: Apply updates per vendor instructions.
Known Ransomware Use: Known"""
    }]

    result = grade_retrieval("What is the Log4j vulnerability?", good_docs)
    print(f"Grade     : {result['grade']}")
    print(f"Reason    : {result['reason']}")
    print(f"Sufficient: {result['sufficient']}")

    print("\n" + "=" * 50)
    print("Test 2: Irrelevant retrieval")
    print("=" * 50)

    bad_docs = [{
        "id": "T1068",
        "collection": "mitre",
        "text": """MITRE ATT&CK Technique: T1068 - Exploitation for Privilege Escalation
Tactics: Privilege Escalation
Platforms: Windows
Description: Adversaries may exploit vulnerabilities to elevate privileges."""
    }]

    result2 = grade_retrieval("What is the Log4j vulnerability CVE-2021-44228?", bad_docs)
    print(f"Grade     : {result2['grade']}")
    print(f"Reason    : {result2['reason']}")
    print(f"Sufficient: {result2['sufficient']}")

    if not result2["sufficient"]:
        print("\n" + "=" * 50)
        print("Test 3: Query rewrite (triggered by bad retrieval)")
        print("=" * 50)
        rewritten = rewrite_query(
            "What is the Log4j vulnerability CVE-2021-44228?",
            result2["reason"]
        )
        print(f"Original : What is the Log4j vulnerability CVE-2021-44228?")
        print(f"Rewritten: {rewritten}")

    print_session_summary()