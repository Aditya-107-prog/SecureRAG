"""
llm_client.py
-------------
Central LLM client for all projects.
Primary  : Groq (Llama 3.1 70B) — free, high quality
Fallback : Amazon Nova Micro (Bedrock) — if Groq rate limits

All LLM calls across the project go through invoke() here.
Token usage and estimated cost is printed after every call.
"""

import os
import json
import boto3
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

# ── Models ─────────────────────────────────────────────────────────────────────
GROQ_MODEL = "llama-3.3-70b-versatile"   # primary — free, great quality
NOVA_MICRO_MODEL = "amazon.nova-micro-v1:0"     # fallback — bedrock

# ── Cost tracking (Groq is free, track Nova usage just in case) ────────────────
_usage = {"groq_calls": 0, "nova_calls": 0, "nova_input": 0, "nova_output": 0}

NOVA_COST_PER_1M = {"input": 0.035, "output": 0.14}

# ── Clients ────────────────────────────────────────────────────────────────────
_groq_client = None
_bedrock_client = None


def _get_groq():
    global _groq_client
    if _groq_client is None:
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY not found in .env file")
        _groq_client = Groq(api_key=api_key)
    return _groq_client


def _get_bedrock():
    global _bedrock_client
    if _bedrock_client is None:
        _bedrock_client = boto3.client(
            "bedrock-runtime",
            region_name=os.getenv("AWS_REGION", "ap-southeast-2")
        )
    return _bedrock_client


def invoke(
    prompt: str,
    system: str = "You are a helpful cybersecurity assistant.",
    max_tokens: int = 256,
    use_fallback: bool = False,  # set True to force Nova Micro
) -> str:
    """
    Single entry point for all LLM calls in the project.
    Tries Groq first, falls back to Nova Micro if needed.
    """
    if use_fallback:
        return _invoke_nova(prompt, system, max_tokens)

    try:
        return _invoke_groq(prompt, system, max_tokens)
    except Exception as e:
        print(f"  [Groq error: {e}] — falling back to Nova Micro...")
        return _invoke_nova(prompt, system, max_tokens)


def _invoke_groq(prompt: str, system: str, max_tokens: int) -> str:
    """Call Groq API."""
    client = _get_groq()

    response = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
        max_tokens=max_tokens,
        temperature=0.1,  # low temp for consistent outputs
    )

    text = response.choices[0].message.content
    usage = response.usage

    _usage["groq_calls"] += 1
    print(f"  [groq] in={usage.prompt_tokens} out={usage.completion_tokens} | FREE | total groq calls={_usage['groq_calls']}")

    return text


def _invoke_nova(prompt: str, system: str, max_tokens: int) -> str:
    """Call Amazon Nova Micro via Bedrock as fallback."""
    client = _get_bedrock()

    body = {
        "messages": [{"role": "user", "content": [{"text": f"{system}\n\n{prompt}"}]}],
        "inferenceConfig": {"maxTokens": max_tokens, "temperature": 0.1}
    }

    response = client.invoke_model(
        modelId=NOVA_MICRO_MODEL,
        body=json.dumps(body)
    )

    result = json.loads(response["body"].read())
    text = result["output"]["message"]["content"][0]["text"]

    usage = result.get("usage", {})
    inp = usage.get("inputTokens", 0)
    out = usage.get("outputTokens", 0)
    _usage["nova_calls"]  += 1
    _usage["nova_input"]  += inp
    _usage["nova_output"] += out

    cost = (inp / 1_000_000 * NOVA_COST_PER_1M["input"]) + \
           (out / 1_000_000 * NOVA_COST_PER_1M["output"])
    print(f"  [nova] in={inp} out={out} | est. cost=${cost:.5f} | total nova calls={_usage['nova_calls']}")

    return text


def print_session_summary():
    nova_cost = (
        _usage["nova_input"]  / 1_000_000 * NOVA_COST_PER_1M["input"] +
        _usage["nova_output"] / 1_000_000 * NOVA_COST_PER_1M["output"]
    )
    print(f"\n{'='*40}")
    print(f"Session Summary")
    print(f"  Groq calls : {_usage['groq_calls']} (free)")
    print(f"  Nova calls : {_usage['nova_calls']}")
    print(f"  Nova cost  : ${nova_cost:.4f}")
    print(f"  Total cost : ${nova_cost:.4f}")
    print(f"{'='*40}")


if __name__ == "__main__":
    # Quick test — makes 1 Groq call
    print("Testing Groq (primary)...")
    response = invoke(
        prompt="What is CVE-2021-44228 in one sentence?",
        system="You are a cybersecurity expert.",
        max_tokens=100,
    )
    print(f"Response: {response}")

    print("\nTesting Nova Micro (fallback)...")
    response2 = invoke(
        prompt="What is a SQL injection attack in one sentence?",
        system="You are a cybersecurity expert.",
        max_tokens=100,
        use_fallback=True,
    )
    print(f"Response: {response2}")

    print_session_summary()