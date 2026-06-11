import os
import json
import time
import requests
import numpy as np
import faiss


EMBED_MODEL = "nomic-embed-text"
EMBED_DIM   = 768
OLLAMA_URL = os.environ.get("OLLAMA_HOST", "http://localhost:11434") + "/api/embeddings"
BATCH_SIZE  = 20

INDEX_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "index")


def embed_batch(texts: list[str]) -> list[list[float]]:
    vectors = []
    for text in texts:
        response = requests.post(
            OLLAMA_URL,
            json={"model": EMBED_MODEL, "prompt": text}
        )
        if response.status_code != 200:
            raise RuntimeError(f"Ollama returned {response.status_code}: {response.text}")
        vectors.append(response.json()["embedding"])
    return vectors


def build_index(chunks: list[dict], doc_name: str = "document") -> tuple:
    os.makedirs(INDEX_DIR, exist_ok=True)

    total         = len(chunks)
    total_batches = (total + BATCH_SIZE - 1) // BATCH_SIZE

    print(f"\n  Embedding: {doc_name}")
    print(f"  Chunks   : {total}")
    print(f"  Batches  : {total_batches}\n")

    try:
        test = requests.post(OLLAMA_URL, json={"model": EMBED_MODEL, "prompt": "test"}, timeout=10)
        if test.status_code != 200:
            raise RuntimeError()
        print("  Ollama is running and ready\n")
    except Exception:
        print("  ERROR: cannot reach Ollama at localhost:11434")
        print("  Run: ollama serve")
        exit(1)

    all_vectors = []

    for batch_num, i in enumerate(range(0, total, BATCH_SIZE), start=1):
        batch = chunks[i : i + BATCH_SIZE]
        texts = [c["text"] for c in batch]
        print(f"  Batch {batch_num}/{total_batches}", flush=True)
        try:
            vectors = embed_batch(texts)
        except Exception as e:
            print(f"  Batch {batch_num} failed: {e} — retrying in 5s...")
            time.sleep(5)
            vectors = embed_batch(texts)
        all_vectors.extend(vectors)

    matrix = np.array(all_vectors, dtype="float32")
    faiss.normalize_L2(matrix)

    index = faiss.IndexFlatIP(EMBED_DIM)
    index.add(matrix)

    print(f"\n  Index built — {index.ntotal} vectors")
    return index, chunks


def save(index: faiss.Index, chunks: list[dict], doc_name: str = "document") -> None:
    os.makedirs(INDEX_DIR, exist_ok=True)

    index_path = os.path.join(INDEX_DIR, f"{doc_name}.faiss")
    meta_path  = os.path.join(INDEX_DIR, f"{doc_name}_meta.json")

    faiss.write_index(index, index_path)

    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)

    index_mb = os.path.getsize(index_path) / (1024 * 1024)
    meta_mb  = os.path.getsize(meta_path)  / (1024 * 1024)

    print(f"\n  Saved: {doc_name}.faiss ({index_mb:.1f} MB)")
    print(f"  Saved: {doc_name}_meta.json ({meta_mb:.1f} MB)")


def load(doc_name: str = "document") -> tuple:
    index_path = os.path.join(INDEX_DIR, f"{doc_name}.faiss")
    meta_path  = os.path.join(INDEX_DIR, f"{doc_name}_meta.json")

    if not os.path.exists(index_path):
        raise FileNotFoundError(f"No index found at {index_path}")

    index = faiss.read_index(index_path)

    with open(meta_path, "r", encoding="utf-8") as f:
        chunks = json.load(f)

    print(f"  Loaded {index.ntotal} vectors and {len(chunks)} chunks from disk")
    return index, chunks


def embed_query(query: str) -> np.ndarray:
    response = requests.post(OLLAMA_URL, json={"model": EMBED_MODEL, "prompt": query})
    vector = np.array([response.json()["embedding"]], dtype="float32")
    faiss.normalize_L2(vector)
    return vector
