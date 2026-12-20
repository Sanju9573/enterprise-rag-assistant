"""Lightweight reranker: blends vector similarity with BM25-style keyword overlap.

Pure Python so it is easy to test. Vector search finds semantically close chunks;
the keyword score pushes up chunks that actually contain the query's terms, which
helps with the 'similar but irrelevant' retrieval failure.
"""
import math
import re
from collections import Counter

_STOP = {"the", "a", "an", "of", "to", "and", "or", "in", "on", "for", "is", "are",
         "what", "how", "do", "does", "i", "my", "we", "our", "with", "be", "can"}


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in _STOP]


def bm25_scores(query: str, docs: list[str], k1: float = 1.5, b: float = 0.75) -> list[float]:
    q_terms = tokenize(query)
    tokenized = [tokenize(d) for d in docs]
    n = len(docs)
    if n == 0:
        return []
    avg_len = sum(len(d) for d in tokenized) / n or 1.0
    df = Counter(t for d in tokenized for t in set(d))
    scores = []
    for d in tokenized:
        tf, score = Counter(d), 0.0
        for t in q_terms:
            if t not in tf:
                continue
            idf = math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
            score += idf * tf[t] * (k1 + 1) / (tf[t] + k1 * (1 - b + b * len(d) / avg_len))
        scores.append(score)
    return scores


def _normalize(xs: list[float]) -> list[float]:
    lo, hi = min(xs), max(xs)
    return [0.0 if hi == lo else (x - lo) / (hi - lo) for x in xs]


def rerank(query: str, hits: list[dict], top_k: int = 4, alpha: float = 0.6) -> list[dict]:
    """hits: [{'text', 'metadata', 'similarity'}]. alpha weights vector vs keyword score."""
    if not hits:
        return []
    kw = _normalize(bm25_scores(query, [h["text"] for h in hits]))
    vec = _normalize([h["similarity"] for h in hits])
    ranked = sorted(zip(hits, vec, kw), key=lambda x: alpha * x[1] + (1 - alpha) * x[2], reverse=True)
    return [h for h, _, _ in ranked[:top_k]]
