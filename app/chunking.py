"""Text cleaning and chunking with configurable size and overlap."""
import re
from dataclasses import dataclass, field


@dataclass
class Chunk:
    text: str
    metadata: dict = field(default_factory=dict)


def clean_text(text: str) -> str:
    """Collapse whitespace and strip page-number-only lines."""
    lines = [ln for ln in text.splitlines() if not re.fullmatch(r"\s*\d+\s*", ln)]
    return re.sub(r"\s+", " ", " ".join(lines)).strip()


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 120) -> list[str]:
    """Split text into chunks of ~chunk_size characters with overlap.

    Breaks on a sentence boundary when one exists in the back half of the window,
    so chunks rarely end mid-sentence.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not 0 <= overlap < chunk_size:
        raise ValueError("overlap must be >= 0 and < chunk_size")
    text = clean_text(text)
    chunks, start = [], 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            boundary = max(text.rfind(". ", start, end), text.rfind("? ", start, end))
            if boundary > start + chunk_size // 2:
                end = boundary + 1
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


def build_chunks(pages: list[tuple[int, str]], source: str, doc_type: str,
                 chunk_size: int = 800, overlap: int = 120) -> list[Chunk]:
    """Chunk each page and attach metadata used for filtering and citations."""
    out = []
    for page_no, page_text in pages:
        for i, piece in enumerate(chunk_text(page_text, chunk_size, overlap)):
            out.append(Chunk(piece, {"source": source, "page": page_no,
                                     "doc_type": doc_type, "chunk": i}))
    return out
