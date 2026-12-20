"""ChromaDB vector store using OpenAI text-embedding-3-small."""
import os

import chromadb
from openai import OpenAI

EMBED_MODEL = "text-embedding-3-small"
COLLECTION = "company_docs"


def _client() -> OpenAI:
    return OpenAI()  # reads OPENAI_API_KEY


def embed(texts: list[str]) -> list[list[float]]:
    out = []
    for i in range(0, len(texts), 100):  # batch to stay under request limits
        resp = _client().embeddings.create(model=EMBED_MODEL, input=texts[i:i + 100])
        out.extend(d.embedding for d in resp.data)
    return out


def get_collection(path: str | None = None):
    path = path or os.getenv("CHROMA_PATH", "./chroma_db")
    return chromadb.PersistentClient(path=path).get_or_create_collection(
        COLLECTION, metadata={"hnsw:space": "cosine"})


def add_chunks(chunks, collection=None) -> int:
    col = collection or get_collection()
    if not chunks:
        return 0
    ids = [f"{c.metadata['source']}-p{c.metadata['page']}-c{c.metadata['chunk']}" for c in chunks]
    col.upsert(ids=ids, documents=[c.text for c in chunks],
               metadatas=[c.metadata for c in chunks], embeddings=embed([c.text for c in chunks]))
    return len(chunks)


def search(query: str, n: int = 10, doc_type: str | None = None, collection=None) -> list[dict]:
    """Vector search with optional metadata filter. similarity = 1 - cosine distance."""
    col = collection or get_collection()
    res = col.query(query_embeddings=embed([query]), n_results=n,
                    where={"doc_type": doc_type} if doc_type else None)
    return [{"text": t, "metadata": m, "similarity": 1 - d}
            for t, m, d in zip(res["documents"][0], res["metadatas"][0], res["distances"][0])]
