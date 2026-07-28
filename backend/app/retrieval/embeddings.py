"""Yoğun (dense) embedding: OpenAI text-embedding-3-small.
Seyrek (sparse) embedding: fastembed BM25 (yerel, ücretsiz) — hybrid retrieval için.
"""
from __future__ import annotations

from functools import lru_cache

from openai import OpenAI

from app.config import get_settings


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Metin listesini OpenAI ile yoğun vektörlere çevirir (batch)."""
    if not texts:
        return []
    settings = get_settings()
    client = OpenAI(api_key=settings.openai_api_key)
    out: list[list[float]] = []
    # OpenAI batch limiti güvenli aralıkta parçala.
    for i in range(0, len(texts), 128):
        batch = texts[i : i + 128]
        resp = client.embeddings.create(model=settings.embedding_model, input=batch)
        out.extend([d.embedding for d in resp.data])
    return out


def embed_query(text: str) -> list[float]:
    return embed_texts([text])[0]


@lru_cache
def _sparse_model():
    from fastembed import SparseTextEmbedding

    return SparseTextEmbedding(model_name="Qdrant/bm25")


def sparse_embed(texts: list[str]):
    """BM25 seyrek vektörleri (indices + values) üretir."""
    return list(_sparse_model().embed(texts))


def sparse_embed_query(text: str):
    return next(iter(_sparse_model().query_embed(text)))
