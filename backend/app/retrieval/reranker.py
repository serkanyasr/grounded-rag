"""Cross-encoder reranking (yerel, fastembed).

Hybrid retrieval hızlı ama kaba adaylar getirir; cross-encoder her (soru, chunk)
çiftini birlikte puanlayarak sıralamayı iyileştirir. Yerel ve ücretsizdir; config
ile kapatılabilir (USE_RERANKER=false).
"""
from __future__ import annotations

import math
from functools import lru_cache

from app.config import get_settings


@lru_cache
def _model():
    from fastembed.rerank.cross_encoder import TextCrossEncoder

    return TextCrossEncoder(model_name=get_settings().reranker_model)


def rerank(query: str, hits: list[dict], top_n: int) -> list[dict]:
    """hits (payload dict, '_score' içerir) listesini yeniden puanlar ve sıralar.

    Reranker skorunu '_rerank_score' olarak ekler; ilk top_n döner.
    """
    if not hits:
        return []
    docs = [h["text"] for h in hits]
    scores = list(_model().rerank(query, docs))
    # bge-reranker ham logit döndürür; sigmoid ile [0,1] olasılığa çevir
    # (yorumlanabilir ve abstention eşiği için ölçek-bağımsız).
    for h, s in zip(hits, scores):
        h["_rerank_score"] = 1.0 / (1.0 + math.exp(-float(s)))
    ranked = sorted(hits, key=lambda h: h["_rerank_score"], reverse=True)
    return ranked[:top_n]
