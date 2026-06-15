"""
fetch_mitre.py
--------------
Downloads MITRE ATT&CK techniques from the official TAXII server
and converts them into clean text chunks for RAG ingestion.

We pull Enterprise ATT&CK (most relevant for threat detection).
No API key needed — fully public.
"""

import requests
import json
import os
from datetime import datetime

RAW_DIR = os.path.join(os.path.dirname(__file__), "../../data/raw")
PROCESSED_DIR = os.path.join(os.path.dirname(__file__), "../../data/processed")

os.makedirs(RAW_DIR, exist_ok=True)
os.makedirs(PROCESSED_DIR, exist_ok=True)

# MITRE publishes ATT&CK as a single JSON bundle on GitHub — easiest source
MITRE_URL = "https://raw.githubusercontent.com/mitre/cti/master/enterprise-attack/enterprise-attack.json"


def fetch_raw_mitre() -> dict:
    """Download raw MITRE ATT&CK STIX bundle."""
    print("Fetching MITRE ATT&CK Enterprise bundle...")
    print("  (This is ~50MB, may take 30-60 seconds...)")
    response = requests.get(MITRE_URL, timeout=120)
    response.raise_for_status()
    data = response.json()
    print(f"  Downloaded {len(data['objects'])} STIX objects")
    return data


def save_raw(data: dict):
    """Save raw bundle."""
    path = os.path.join(RAW_DIR, "mitre_attack_raw.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    print(f"  Raw data saved → {path}")


def extract_techniques(data: dict) -> list[dict]:
    """
    Extract only 'attack-pattern' objects (techniques/sub-techniques).
    Filter out deprecated/revoked ones.
    """
    techniques = []
    for obj in data["objects"]:
        if obj.get("type") != "attack-pattern":
            continue
        if obj.get("revoked") or obj.get("x_mitre_deprecated"):
            continue

        # Extract ATT&CK ID (e.g. T1059)
        attack_id = ""
        for ref in obj.get("external_references", []):
            if ref.get("source_name") == "mitre-attack":
                attack_id = ref.get("external_id", "")
                break

        # Extract tactic(s) this technique belongs to
        tactics = [
            phase["phase_name"].replace("-", " ").title()
            for phase in obj.get("kill_chain_phases", [])
            if phase.get("kill_chain_name") == "mitre-attack"
        ]

        # Build detection info if available
        detection = obj.get("x_mitre_detection", "No detection guidance provided.")

        # Build platforms list
        platforms = ", ".join(obj.get("x_mitre_platforms", []))

        techniques.append({
            "id": attack_id,
            "name": obj.get("name", ""),
            "tactics": tactics,
            "description": obj.get("description", ""),
            "detection": detection,
            "platforms": platforms,
        })

    print(f"  Extracted {len(techniques)} active techniques/sub-techniques")
    return techniques


def clean_and_chunk(techniques: list[dict]) -> list[dict]:
    """Convert each technique into a prose chunk for embedding."""
    chunks = []
    for tech in techniques:
        tactics_str = ", ".join(tech["tactics"]) if tech["tactics"] else "N/A"

        text = f"""MITRE ATT&CK Technique: {tech['id']} - {tech['name']}
Tactics: {tactics_str}
Platforms: {tech['platforms'] or 'N/A'}
Description: {tech['description']}
Detection Guidance: {tech['detection']}
"""
        chunks.append({
            "id": tech["id"],
            "text": text.strip(),
            "metadata": {
                "source": "MITRE_ATTACK",
                "technique_id": tech["id"],
                "technique_name": tech["name"],
                "tactics": tactics_str,
                "platforms": tech["platforms"],
            }
        })
    return chunks


def save_processed(chunks: list[dict]):
    """Save as JSONL."""
    path = os.path.join(PROCESSED_DIR, "mitre_attack_chunks.jsonl")
    with open(path, "w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(json.dumps(chunk) + "\n")
    print(f"  Processed chunks saved → {path}")
    print(f"  Total chunks: {len(chunks)}")


def main():
    print("=" * 50)
    print("MITRE ATT&CK Ingestion Pipeline")
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 50)

    data = fetch_raw_mitre()
    save_raw(data)

    techniques = extract_techniques(data)
    chunks = clean_and_chunk(techniques)
    save_processed(chunks)

    # Quick preview
    print("\nSample chunk (first technique):")
    print("-" * 40)
    print(chunks[0]["text"][:500])
    print("-" * 40)
    print("\nDone! Ready for vector store ingestion.")


if __name__ == "__main__":
    main()