"""Evaluate retrieval and answer quality on a fixed question set.

Always reports (no extra deps):
  - retrieval accuracy: expected source document appears in the retrieved passages
  - average response time
Optionally reports RAGAS faithfulness / answer correctness (pip install ragas datasets).

Run the baseline BEFORE tuning, save it, then re-run after each change:
  python -m eval.run_eval --questions eval/questions.jsonl --out eval/results_baseline.json

questions.jsonl, one JSON object per line:
  {"question": "...", "expected_source": "policy.pdf", "reference": "ground-truth answer"}
"""
import argparse
import json
import statistics
import time

from app.rag import answer


def load(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def run(questions: list[dict], top_k: int = 4, use_ragas: bool = False) -> dict:
    rows, hits, latencies = [], 0, []
    for q in questions:
        t0 = time.perf_counter()
        res = answer(q["question"], top_k=top_k)
        latencies.append(time.perf_counter() - t0)
        retrieved = {s["source"] for s in res["sources"]}
        hit = q["expected_source"] in retrieved
        hits += hit
        rows.append({"question": q["question"], "hit": hit, "answer": res["answer"],
                     "reference": q.get("reference"), "sources": sorted(retrieved)})
    report = {
        "questions": len(questions),
        "retrieval_accuracy": round(hits / len(questions), 3),
        "avg_response_time_s": round(statistics.mean(latencies), 2),
        "p95_response_time_s": round(sorted(latencies)[int(0.95 * (len(latencies) - 1))], 2),
        "failures": [r for r in rows if not r["hit"]],
    }
    if use_ragas:
        report["ragas"] = _ragas(rows, questions, top_k)
    return report


def _ragas(rows, questions, top_k):
    from datasets import Dataset
    from ragas import evaluate
    from ragas.metrics import answer_correctness, faithfulness

    from app.rag import retrieve

    data = Dataset.from_dict({
        "question": [r["question"] for r in rows],
        "answer": [r["answer"] for r in rows],
        "contexts": [[p["text"] for p in retrieve(q["question"], top_k=top_k)] for q in questions],
        "ground_truth": [r["reference"] or "" for r in rows],
    })
    return {k: float(v) for k, v in evaluate(data, metrics=[faithfulness, answer_correctness]).items()}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", default="eval/questions.jsonl")
    ap.add_argument("--out", default="eval/results.json")
    ap.add_argument("--top-k", type=int, default=4)
    ap.add_argument("--ragas", action="store_true")
    a = ap.parse_args()
    result = run(load(a.questions), a.top_k, a.ragas)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(json.dumps({k: v for k, v in result.items() if k != "failures"}, indent=2))
    print(f"{len(result['failures'])} retrieval misses saved to {a.out}")
