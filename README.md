# Enterprise RAG Knowledge Assistant

A retrieval-augmented generation (RAG) assistant that answers employee questions over company policies and technical manuals. Every answer cites its source passages, and an evaluation script scores retrieval quality and response time on a fixed question set.

## How it works
```
PDFs / .txt / .md  ->  clean + chunk (size, overlap, metadata)  ->  OpenAI embeddings
      ->  ChromaDB (cosine search + optional doc_type filter)  ->  rerank (vector + BM25 blend)
      ->  GPT-4o answer using only retrieved passages, with [file p.N] citations
```

| Component | Implementation |
|---|---|
| LLM | OpenAI GPT-4o (`temperature=0`, refuses when context lacks the answer) |
| Embeddings | `text-embedding-3-small` |
| Vector DB | ChromaDB (persistent, cosine) |
| Reranking | Blend of vector similarity and BM25 keyword score (`app/rerank.py`) |
| API | FastAPI (`POST /chat`, `GET /health`) |
| Docs | PyPDF |
| Evaluation | Retrieval accuracy and latency, plus optional RAGAS |
| Deployment | Dockerfile included (built for AWS ECS Fargate) |

## Project layout
```
app/chunking.py   cleaning + sentence-aware chunking with overlap
app/rerank.py     BM25 + vector reranker
app/store.py      ChromaDB + embeddings
app/rag.py        retrieve -> rerank -> generate with citations
app/ingest.py     CLI to ingest a folder of documents
app/main.py       FastAPI service
eval/run_eval.py  evaluation runner
tests/            unit tests (no API key needed)
```

## Run it
```bash
pip install -r requirements.txt
export OPENAI_API_KEY=sk-...
python -m app.ingest --docs ./docs --doc-type policy     # put your PDFs in ./docs first
uvicorn app.main:app --reload
curl -X POST localhost:8000/chat -H 'content-type: application/json' \
     -d '{"question": "How many days of paid leave do new hires get?"}'
pytest                                                   # unit tests
```

## Evaluation
Write your questions in `eval/questions.jsonl` (see `eval/questions.example.jsonl`), run the **baseline before tuning**, then re-run after each change:
```bash
python -m eval.run_eval --questions eval/questions.jsonl --out eval/results_baseline.json
python -m eval.run_eval --questions eval/questions.jsonl --out eval/results_tuned.json --ragas
```

### Results
| Metric | Baseline | Tuned |
|---|---|---|
| Documents ingested | n/a | [TBD] |
| Evaluation questions | n/a | [TBD] |
| Retrieval accuracy | [TBD] | [TBD] |
| Avg response time | [TBD] | [TBD] |
| Faithfulness (RAGAS) | [TBD] | [TBD] |
| Answer correctness (RAGAS) | [TBD] | [TBD] |

## Tuning levers
Chunk size and overlap (`--chunk-size`, `--overlap`), metadata filtering (`doc_type`), reranking weight (`alpha` in `rerank`), and the system prompt.

**Known failure mode:** semantically similar but irrelevant chunks; the keyword blend in the reranker targets this.
