"""Qdrant sarmalayıcı: dense + sparse (hybrid) koleksiyon yönetimi ve sorgu.

Hybrid retrieval: dense (semantik) ve sparse/BM25 (anahtar-kelime) adaylar ayrı
çekilir ve Qdrant'ın native RRF (Reciprocal Rank Fusion) füzyonu ile birleştirilir.
Bu, yalnız-dense'in kaçırdığı tam-eşleşme (ör. "E-102" hata kodu) sorgularını yakalar.
"""
from __future__ import annotations

from qdrant_client import QdrantClient, models

from app.config import get_settings
from app.models import Chunk
from app.retrieval.embeddings import (
    embed_query,
    embed_texts,
    sparse_embed,
    sparse_embed_query,
)

DENSE = "dense"
SPARSE = "sparse"


def get_client() -> QdrantClient:
    return QdrantClient(url=get_settings().qdrant_url)


def wait_for_qdrant(timeout: float = 60.0) -> QdrantClient:
    """Qdrant hazır olana kadar bağlantıyı yeniden dener (compose başlangıç yarışı)."""
    import time

    deadline = time.time() + timeout
    last_err: Exception | None = None
    while time.time() < deadline:
        try:
            client = get_client()
            client.get_collections()
            return client
        except Exception as e:  # noqa: BLE001
            last_err = e
            time.sleep(2)
    raise RuntimeError(f"Qdrant'a ulaşılamadı: {last_err}")


def recreate_collection(client: QdrantClient) -> None:
    """Koleksiyonu sıfırdan kurar (ingestion idempotent olsun diye)."""
    settings = get_settings()
    client.recreate_collection(
        collection_name=settings.qdrant_collection,
        vectors_config={
            DENSE: models.VectorParams(
                size=settings.embedding_dim, distance=models.Distance.COSINE
            )
        },
        sparse_vectors_config={SPARSE: models.SparseVectorParams()},
    )


def index_chunks(client: QdrantClient, chunks: list[Chunk]) -> int:
    """Chunk'ları dense + sparse vektörleriyle koleksiyona yazar."""
    if not chunks:
        return 0
    settings = get_settings()
    texts = [c.text for c in chunks]
    dense_vecs = embed_texts(texts)
    sparse_vecs = sparse_embed(texts)

    points = []
    for i, (chunk, dv, sv) in enumerate(zip(chunks, dense_vecs, sparse_vecs)):
        points.append(
            models.PointStruct(
                id=i,
                vector={
                    DENSE: dv,
                    SPARSE: models.SparseVector(
                        indices=sv.indices.tolist(), values=sv.values.tolist()
                    ),
                },
                payload=chunk.model_dump(),
            )
        )
    client.upsert(collection_name=settings.qdrant_collection, points=points)
    return len(points)


def hybrid_search(client: QdrantClient, query: str, top_k: int) -> list[dict]:
    """Dense + sparse prefetch, RRF füzyonu. Skorlu payload listesi döner."""
    settings = get_settings()
    dense_q = embed_query(query)
    sparse_q = sparse_embed_query(query)

    result = client.query_points(
        collection_name=settings.qdrant_collection,
        prefetch=[
            models.Prefetch(query=dense_q, using=DENSE, limit=top_k),
            models.Prefetch(
                query=models.SparseVector(
                    indices=sparse_q.indices.tolist(), values=sparse_q.values.tolist()
                ),
                using=SPARSE,
                limit=top_k,
            ),
        ],
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        limit=top_k,
        with_payload=True,
    )
    hits = []
    for p in result.points:
        payload = dict(p.payload or {})
        payload["_score"] = p.score
        hits.append(payload)
    return hits
