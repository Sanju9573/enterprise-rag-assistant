"""Ingest PDFs / text files from a folder into ChromaDB.

Usage: python -m app.ingest --docs ./docs --doc-type policy
"""
import argparse
from pathlib import Path

from pypdf import PdfReader

from app.chunking import build_chunks
from app.store import add_chunks


def read_pages(path: Path) -> list[tuple[int, str]]:
    if path.suffix.lower() == ".pdf":
        return [(i + 1, p.extract_text() or "") for i, p in enumerate(PdfReader(str(path)).pages)]
    return [(1, path.read_text(encoding="utf-8", errors="ignore"))]


def ingest_folder(folder: str, doc_type: str = "general", chunk_size: int = 800, overlap: int = 120) -> dict:
    files = [p for p in sorted(Path(folder).rglob("*")) if p.suffix.lower() in {".pdf", ".txt", ".md"}]
    total_chunks = 0
    for f in files:
        total_chunks += add_chunks(build_chunks(read_pages(f), f.name, doc_type, chunk_size, overlap))
        print(f"ingested {f.name}")
    return {"documents": len(files), "chunks": total_chunks}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", required=True)
    ap.add_argument("--doc-type", default="general")
    ap.add_argument("--chunk-size", type=int, default=800)
    ap.add_argument("--overlap", type=int, default=120)
    a = ap.parse_args()
    print(ingest_folder(a.docs, a.doc_type, a.chunk_size, a.overlap))
