"""Retrieval hattı: hybrid arama -> (opsiyonel) rerank -> bağlam + abstention kararı.

Dönüş: (chunks, should_abstain). should_abstain True ise en iyi adayın güven skoru
eşiğin altındadır ve generation'a gitmeden yanıt vermekten kaçınılır.
"""
from __future__ import annotations

from app.config import get_settings
from app.models import Source
from app.retrieval.reranker import rerank
from app.retrieval.vectorstore import get_client, hybrid_search


def retrieve(query: str) -> tuple[list[dict], bool]:
    """Hybrid arama + (opsiyonel) rerank. should_abstain yalnızca hiç aday yoksa True.

    Not: cross-encoder'ın mutlak skoru (özellikle Türkçe'de) kalibresiz ve
    eşiklemeye elverişsiz olduğundan; ayrıca konu-yakın ama cevapsız sorular yüksek
    retrieval skoru alabildiğinden, asıl semantik abstention generation katmanında
    LLM'in INSUFFICIENT_CONTEXT kararıyla yapılır (bkz. generation/generate.py).
    Reranker burada yalnızca sıralama/bağlam seçimi için kullanılır.
    """
    settings = get_settings()
    client = get_client()

    hits = hybrid_search(client, query, top_k=settings.top_k)
    if not hits:
        return [], True

    if settings.use_reranker:
        hits = rerank(query, hits, top_n=settings.final_k)
    else:
        hits = hits[: settings.final_k]

    return hits, False


def hit_to_source(hit: dict) -> Source:
    score = hit.get("_rerank_score", hit.get("_score", 0.0))
    text = hit.get("text", "")
    return Source(
        source_file=hit.get("source_file", ""),
        doc_title=hit.get("doc_title", ""),
        section=hit.get("section", ""),
        content_type=hit.get("content_type", "text"),
        location=hit.get("location", ""),
        score=round(float(score), 4),
        snippet=text[:240] + ("…" if len(text) > 240 else ""),
    )
