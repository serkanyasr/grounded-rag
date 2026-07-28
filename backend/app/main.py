"""FastAPI uygulaması: sorgu ve sağlık uçları."""
from __future__ import annotations

from fastapi import FastAPI

from app.generation.generate import answer_question
from app.models import QueryRequest, QueryResponse

app = FastAPI(title="Aura RAG Destek Asistanı", version="1.0.0")


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest) -> QueryResponse:
    return answer_question(req.question)
