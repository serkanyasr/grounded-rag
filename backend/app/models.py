"""Paylaşılan veri şemaları: dahili Document/Chunk ve API request/response modelleri."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

ContentType = Literal["text", "table", "image"]


class Chunk(BaseModel):
    """İndekslenebilir en küçük birim."""

    id: str
    text: str
    source_file: str
    doc_title: str
    section: str = ""
    content_type: ContentType = "text"
    # Kaynağın hangi sayfa/konumdan geldiği (izlenebilirlik için).
    location: str = ""


class Source(BaseModel):
    """Yanıtın dayandığı kaynak atfı (frontend'de gösterilir)."""

    source_file: str
    doc_title: str
    section: str = ""
    content_type: ContentType = "text"
    location: str = ""
    score: float = 0.0
    snippet: str = ""


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1)


class QueryResponse(BaseModel):
    answer: str
    sources: list[Source] = []
    abstained: bool = False
