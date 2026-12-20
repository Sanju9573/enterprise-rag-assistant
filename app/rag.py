"""End-to-end question answering: retrieve, rerank, generate a cited answer."""
import time

from openai import OpenAI

from app import store
from app.rerank import rerank

CHAT_MODEL = "gpt-4o"

SYSTEM_PROMPT = (
    "You answer employee questions using ONLY the provided context passages. "
    "Cite every claim with its passage tag like [policy.pdf p.3]. "
    "If the context does not contain the answer, reply exactly: "
    "\"I could not find this in the provided documents.\" Do not guess."
)


def format_context(passages: list[dict]) -> str:
    return "\n\n".join(
        f"[{p['metadata']['source']} p.{p['metadata']['page']}]\n{p['text']}" for p in passages)


def retrieve(query: str, doc_type: str | None = None, top_k: int = 4, fetch_k: int = 12) -> list[dict]:
    return rerank(query, store.search(query, n=fetch_k, doc_type=doc_type), top_k=top_k)


def answer(query: str, doc_type: str | None = None, top_k: int = 4) -> dict:
    start = time.perf_counter()
    passages = retrieve(query, doc_type=doc_type, top_k=top_k)
    resp = OpenAI().chat.completions.create(
        model=CHAT_MODEL, temperature=0,
        messages=[{"role": "system", "content": SYSTEM_PROMPT},
                  {"role": "user", "content": f"Context:\n{format_context(passages)}\n\nQuestion: {query}"}])
    return {
        "answer": resp.choices[0].message.content,
        "sources": [{"source": p["metadata"]["source"], "page": p["metadata"]["page"]} for p in passages],
        "latency_s": round(time.perf_counter() - start, 2),
    }
