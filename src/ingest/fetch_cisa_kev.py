"""
fetch_cisa_kev.py
-----------------
Downloads the CISA Known Exploited Vulnerabilities (KEV) catalog
and saves it as both raw JSON and a cleaned JSONL for ingestion.

CISA KEV is the best starting dataset:
- ~1100 high-quality, real-world exploited CVEs
- Free, public, no API key needed
- Updated frequently by CISA
"""

import requests
import json
import os
from datetime import datetime

# ── paths ──────────────────────────────────────────────────────────────────────
RAW_DIR = os.path.join(os.path.dirname(__file__), "../../data/raw")
PROCESSED_DIR = os.path.join(os.path.dirname(__file__), "../../data/processed")

os.makedirs(RAW_DIR, exist_ok=True)
os.makedirs(PROCESSED_DIR, exist_ok=True)

CISA_KEV_URL = "https://www.cisa.gov/sites/default/files/feeds/known_exploited_vulnerabilities.json"


def fetch_raw_kev() -> dict:
    """Download raw KEV JSON from CISA."""
    print("Fetching CISA KEV catalog...")
    response = requests.get(CISA_KEV_URL, timeout=30)
    response.raise_for_status()
    data = response.json()
    print(f"  Downloaded {len(data['vulnerabilities'])} vulnerabilities")
    return data


def save_raw(data: dict):
    """Save raw JSON for reference."""
    path = os.path.join(RAW_DIR, "cisa_kev_raw.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    print(f"  Raw data saved → {path}")


def clean_and_chunk(data: dict) -> list[dict]:
    """
    Convert each CVE record into a clean text chunk for RAG ingestion.
    Each chunk becomes one retrievable document in the vector store.
    """
    chunks = []
    for vuln in data["vulnerabilities"]:
        # Build a natural-language style chunk so embeddings work well
        # (embedding models prefer prose over raw JSON key-value dumps)
        text = f"""CVE ID: {vuln.get('cveID', 'N/A')}
Vendor: {vuln.get('vendorProject', 'N/A')}
Product: {vuln.get('product', 'N/A')}
Vulnerability Name: {vuln.get('vulnerabilityName', 'N/A')}
Description: {vuln.get('shortDescription', 'N/A')}
Required Action: {vuln.get('requiredAction', 'N/A')}
Date Added to KEV: {vuln.get('dateAdded', 'N/A')}
Due Date for Remediation: {vuln.get('dueDate', 'N/A')}
Known Ransomware Use: {vuln.get('knownRansomwareCampaignUse', 'N/A')}
"""
        chunks.append({
            "id": vuln.get("cveID", ""),
            "text": text.strip(),
            "metadata": {
                "source": "CISA_KEV",
                "cve_id": vuln.get("cveID", ""),
                "vendor": vuln.get("vendorProject", ""),
                "product": vuln.get("product", ""),
                "date_added": vuln.get("dateAdded", ""),
                "ransomware": vuln.get("knownRansomwareCampaignUse", "Unknown"),
            }
        })
    return chunks


def save_processed(chunks: list[dict]):
    """Save as JSONL — one chunk per line, easy to stream during ingestion."""
    path = os.path.join(PROCESSED_DIR, "cisa_kev_chunks.jsonl")
    with open(path, "w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(json.dumps(chunk) + "\n")
    print(f"  Processed chunks saved → {path}")
    print(f"  Total chunks: {len(chunks)}")


def main():
    print("=" * 50)
    print("CISA KEV Ingestion Pipeline")
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 50)

    data = fetch_raw_kev()
    save_raw(data)

    chunks = clean_and_chunk(data)
    save_processed(chunks)

    # Quick preview of one chunk
    print("\nSample chunk (first entry):")
    print("-" * 40)
    print(chunks[0]["text"])
    print("-" * 40)
    print("\nDone! Ready for vector store ingestion.")


if __name__ == "__main__":
    main()