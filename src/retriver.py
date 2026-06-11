import os
import json
import requests
import numpy as np
import faiss


OLLAMA_URL = os.environ.get("OLLAMA_HOST", "http://localhost:11434") + "/api/embeddings"
EMBED_MODEL = "nomic-embed-text"
EMBED_DIM   = 768

INDEX_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "index")


def embed_query(query: str) -> np.ndarray:
    # convert the user question into a vector using the same model as the index
    response = requests.post(
        OLLAMA_URL,
        json={"model": EMBED_MODEL, "prompt": query}
    )
    vector = np.array([response.json()["embedding"]], dtype="float32")
    faiss.normalize_L2(vector)
    return vector


def search(query: str, doc_name: str = "document", k: int = 5) -> list[dict]:
    index_path = os.path.join(INDEX_DIR, f"{doc_name}.faiss")
    meta_path  = os.path.join(INDEX_DIR, f"{doc_name}_meta.json")

    # load the index and metadata for this specific document
    index = faiss.read_index(index_path)
    with open(meta_path, "r", encoding="utf-8") as f:
        chunks = json.load(f)

    # embed the question then find the most similar chunks
    q_vector    = embed_query(query)
    scores, ids = index.search(q_vector, k)

    results = []
    for score, idx in zip(scores[0], ids[0]):
        if idx == -1:
            continue
        chunk          = chunks[idx].copy()
        chunk["score"] = round(float(score), 4)
        results.append(chunk)

    return results
