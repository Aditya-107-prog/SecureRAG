"""
vector_store.py
---------------
Builds and manages the ChromaDB vector store.
Uses BAAI/bge-base-en-v1.5 for embeddings — free, local, no API cost.

Run this once to build the index, then it persists to disk.
"""

import json
import os
import chromadb
from chromadb.utils import embedding_functions
from tqdm import tqdm

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROCESSED_DIR = os.path.join(BASE_DIR, "../../data/processed")
CHROMA_DIR = os.path.join(BASE_DIR, "../../data/chroma_db")

os.makedirs(CHROMA_DIR, exist_ok=True)

# ── Embedding model (local, free) ──────────────────────────────────────────────
# BGE is one of the best open-source embedding models for retrieval tasks
EMBEDDING_MODEL = "BAAI/bge-base-en-v1.5"

# ── Batch size — don't embed too many at once or it'll be slow ─────────────────
BATCH_SIZE = 64


def load_chunks(filename: str) -> list[dict]:
    """Load JSONL chunks from processed directory."""
    path = os.path.join(PROCESSED_DIR, filename)
    chunks = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            chunks.append(json.loads(line.strip()))
    print(f"  Loaded {len(chunks)} chunks from {filename}")
    return chunks


def get_collection(client: chromadb.PersistentClient, name: str, ef):
    """Get or create a ChromaDB collection."""
    return client.get_or_create_collection(
        name=name,
        embedding_function=ef,
        metadata={"hnsw:space": "cosine"}  # cosine similarity for text
    )


def ingest_chunks(collection, chunks: list[dict], batch_size: int = BATCH_SIZE):
    """Ingest chunks into ChromaDB in batches."""
    # Skip chunks already in the collection
    existing = set(collection.get()["ids"])
    new_chunks = [c for c in chunks if c["id"] not in existing]

    if not new_chunks:
        print(f"  All chunks already ingested, skipping.")
        return

    print(f"  Ingesting {len(new_chunks)} new chunks (skipping {len(existing)} existing)...")

    for i in tqdm(range(0, len(new_chunks), batch_size), desc="  Embedding"):
        batch = new_chunks[i:i + batch_size]
        collection.add(
            ids=[c["id"] for c in batch],
            documents=[c["text"] for c in batch],
            metadatas=[c["metadata"] for c in batch],
        )

    print(f"  Done. Collection now has {collection.count()} documents.")


def build_vector_store():
    """Main function — build the full vector store."""
    print("=" * 50)
    print("Building Vector Store")
    print(f"Embedding model: {EMBEDDING_MODEL}")
    print("=" * 50)

    # Set up embedding function (downloads model on first run ~400MB, cached after)
    print("\nLoading embedding model (downloads on first run, ~400MB)...")
    ef = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=EMBEDDING_MODEL
    )
    print("  Model ready.")

    # Connect to persistent ChromaDB
    client = chromadb.PersistentClient(path=CHROMA_DIR)

    # ── Ingest CISA KEV ────────────────────────────────────────────────────────
    print("\n[1/2] Ingesting CISA KEV...")
    kev_chunks = load_chunks("cisa_kev_chunks.jsonl")
    kev_collection = get_collection(client, "cisa_kev", ef)
    ingest_chunks(kev_collection, kev_chunks)

    # ── Ingest MITRE ATT&CK ───────────────────────────────────────────────────
    print("\n[2/2] Ingesting MITRE ATT&CK...")
    mitre_chunks = load_chunks("mitre_attack_chunks.jsonl")
    mitre_collection = get_collection(client, "mitre_attack", ef)
    ingest_chunks(mitre_collection, mitre_chunks)

    print("\n" + "=" * 50)
    print("Vector store built successfully!")
    print(f"  CISA KEV    : {kev_collection.count()} documents")
    print(f"  MITRE ATT&CK: {mitre_collection.count()} documents")
    print(f"  Stored at   : {CHROMA_DIR}")
    print("=" * 50)

    return client


def get_vector_store():
    """
    Returns a ready-to-use ChromaDB client + collections.
    Call this from other modules instead of rebuilding every time.
    """
    ef = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=EMBEDDING_MODEL
    )
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    return {
        "client": client,
        "kev": client.get_collection("cisa_kev", embedding_function=ef),
        "mitre": client.get_collection("mitre_attack", embedding_function=ef),
        "ef": ef,
    }


def test_retrieval(query: str = "Log4j vulnerability remote code execution"):
    """Quick test to verify retrieval is working."""
    print(f"\nTest query: '{query}'")
    store = get_vector_store()

    results = store["kev"].query(
        query_texts=[query],
        n_results=3,
    )
    print("\nTop 3 KEV results:")
    for i, doc in enumerate(results["documents"][0]):
        print(f"\n[{i+1}] {doc[:200]}...")


if __name__ == "__main__":
    build_vector_store()

    # Run a quick test after building
    print("\nRunning retrieval test...")
    test_retrieval("Apache Log4j remote code execution vulnerability")