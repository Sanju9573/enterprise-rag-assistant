from fastapi import FastAPI
from pydantic import BaseModel, Field

app = FastAPI(title="Enterprise RAG Knowledge Assistant")


class ChatRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    doc_type: str | None = None
    top_k: int = Field(default=4, ge=1, le=10)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/chat")
def chat(req: ChatRequest):
    from app.rag import answer  # imported lazily so /health works without API keys
    return answer(req.question, doc_type=req.doc_type, top_k=req.top_k)
