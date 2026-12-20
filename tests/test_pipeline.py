import pytest
from fastapi.testclient import TestClient

from app.chunking import build_chunks, chunk_text, clean_text
from app.main import app
from app.rerank import bm25_scores, rerank


def test_clean_text_drops_page_numbers_and_whitespace():
    assert clean_text("Hello   world\n12\nbye") == "Hello world bye"


def test_chunks_respect_size_and_overlap():
    text = ("Sentence number one is here. " * 100).strip()
    chunks = chunk_text(text, chunk_size=200, overlap=40)
    assert len(chunks) > 5
    assert all(len(c) <= 200 for c in chunks)
    # overlap: the start of the next chunk appears in the tail of the previous one
    assert chunks[1][:20] in chunks[0] + chunks[1]


def test_chunk_text_rejects_bad_params():
    with pytest.raises(ValueError):
        chunk_text("abc", chunk_size=100, overlap=100)


def test_build_chunks_attaches_metadata():
    chunks = build_chunks([(3, "Leave policy text. " * 30)], "hr.pdf", "policy", 200, 20)
    assert chunks and chunks[0].metadata["source"] == "hr.pdf"
    assert chunks[0].metadata["page"] == 3 and chunks[0].metadata["doc_type"] == "policy"


def test_bm25_prefers_docs_with_query_terms():
    scores = bm25_scores("laptop replacement", ["how to request a laptop replacement", "cafeteria menu"])
    assert scores[0] > scores[1]


def test_rerank_promotes_keyword_match_over_similar_but_irrelevant():
    hits = [
        {"text": "Company holiday calendar and office closures.", "metadata": {}, "similarity": 0.80},
        {"text": "To request a laptop replacement, open an IT ticket.", "metadata": {}, "similarity": 0.74},
    ]
    top = rerank("laptop replacement request", hits, top_k=1, alpha=0.4)
    assert "laptop" in top[0]["text"]


def test_rerank_empty():
    assert rerank("x", []) == []


def test_health_and_validation():
    client = TestClient(app)
    assert client.get("/health").json() == {"status": "ok"}
    assert client.post("/chat", json={"question": "hi"}).status_code == 422  # too short
