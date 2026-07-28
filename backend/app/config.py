"""Uygulama yapılandırması. Tüm ayarlar ortam değişkenlerinden (.env) okunur."""
from __future__ import annotations

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # --- OpenAI ---
    openai_api_key: str = ""
    chat_model: str = "gpt-4o-mini"
    vision_model: str = "gpt-4o"
    embedding_model: str = "text-embedding-3-small"
    embedding_dim: int = 1536

    # --- Qdrant ---
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "aura_kb"

    # --- Korpus ---
    # Konteyner içinde /data/corpus'a mount edilir; lokal geliştirmede repo yolu.
    corpus_dir: str = "knowledge_base"

    # --- Retrieval ---
    top_k: int = 20  # hybrid retrieval'dan çekilen aday sayısı
    final_k: int = 5  # rerank sonrası generation'a giden chunk sayısı
    use_reranker: bool = True
    reranker_model: str = "BAAI/bge-reranker-base"

    # --- Abstention ---
    # Semantik abstention, generation katmanında LLM'in INSUFFICIENT_CONTEXT kararıyla
    # yapılır (cross-encoder mutlak skoru kalibresiz olduğundan eşiklemeye güvenilmez).
    # Retrieval katmanında yalnızca "hiç aday yok" durumunda kaçınılır.

    # --- Chunking ---
    chunk_tokens: int = 500
    chunk_overlap_tokens: int = 80

    # --- API ---
    backend_url: str = "http://localhost:8000"


@lru_cache
def get_settings() -> Settings:
    return Settings()
