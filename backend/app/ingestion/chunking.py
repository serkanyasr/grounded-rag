"""RawSegment -> Chunk bölme.

Stratejiler:
- Metin: başlık-farkında; segment token bütçesini aşarsa, cümle sınırlarını
  koruyarak ~chunk_tokens boyutunda, overlap'li parçalara bölünür. Bölüm başlığı
  her parçaya ön ek olarak eklenir (bağlam kaybını önler).
- Tablo/görsel-tablo: satır-sütun ilişkisi kritik olduğundan tablo mümkün olduğunca
  bölünmez; bölünmesi gerekirse başlık satırı her parçaya yeniden eklenir (atomiklik).

Neden naif "hepsini düz metne çevir + sabit boyda böl" yetersiz: tablolarda başlık
satırından kopan bir hücre anlamını yitirir; bu yüzden tablolar satır-grubu olarak,
başlık korunarak bölünür.
"""
from __future__ import annotations

import hashlib

import tiktoken

from app.config import get_settings
from app.ingestion.loaders import RawSegment
from app.models import Chunk

_enc = tiktoken.get_encoding("cl100k_base")


def _n_tokens(text: str) -> int:
    return len(_enc.encode(text))


def _mk_id(source_file: str, idx: int, text: str) -> str:
    h = hashlib.sha1(f"{source_file}:{idx}:{text}".encode()).hexdigest()[:16]
    return h


def _split_text(text: str, max_tokens: int, overlap: int) -> list[str]:
    """Token bazlı, satır sınırlarını koruyan overlap'li bölme."""
    if _n_tokens(text) <= max_tokens:
        return [text]
    lines = text.split("\n")
    chunks: list[str] = []
    cur: list[str] = []
    cur_tok = 0
    for line in lines:
        lt = _n_tokens(line) + 1
        if cur_tok + lt > max_tokens and cur:
            chunks.append("\n".join(cur))
            # Overlap: son birkaç satırı taşı.
            back, acc = [], 0
            for l in reversed(cur):
                acc += _n_tokens(l) + 1
                back.insert(0, l)
                if acc >= overlap:
                    break
            cur, cur_tok = back[:], sum(_n_tokens(l) + 1 for l in back)
        cur.append(line)
        cur_tok += lt
    if cur:
        chunks.append("\n".join(cur))
    return chunks


def _is_table(text: str) -> bool:
    table_lines = [l for l in text.splitlines() if l.strip().startswith("|")]
    return len(table_lines) >= 2


def _split_table(text: str, max_tokens: int) -> list[str]:
    """Markdown tablosunu satır-grubu hâlinde böler; başlık her parçada korunur."""
    if _n_tokens(text) <= max_tokens:
        return [text]
    lines = text.splitlines()
    preamble = [l for l in lines if not l.strip().startswith("|")]
    table = [l for l in lines if l.strip().startswith("|")]
    if len(table) < 2:
        return _split_text(text, max_tokens, 0)
    header, sep, body = table[0], table[1], table[2:]
    prefix = "\n".join(preamble + [header, sep])
    chunks: list[str] = []
    cur: list[str] = []
    for row in body:
        cur.append(row)
        if _n_tokens(prefix + "\n" + "\n".join(cur)) > max_tokens and len(cur) > 1:
            last = cur.pop()
            chunks.append(prefix + "\n" + "\n".join(cur))
            cur = [last]
    if cur:
        chunks.append(prefix + "\n" + "\n".join(cur))
    return chunks


def chunk_segments(segments: list[RawSegment]) -> list[Chunk]:
    settings = get_settings()
    max_tokens = settings.chunk_tokens
    overlap = settings.chunk_overlap_tokens

    chunks: list[Chunk] = []
    idx = 0
    for seg in segments:
        if seg.content_type == "table" or _is_table(seg.text):
            # Tablo hücrelerinin çoğu tabloda başlık her parçada korunmalı.
            parts = _split_table(seg.text, max_tokens)
            ctype = "table"
        else:
            parts = _split_text(seg.text, max_tokens, overlap)
            ctype = seg.content_type
        for part in parts:
            # Bölüm başlığını her chunk'a ön ek olarak ekle (bağlam).
            body = part.strip()
            if seg.section and not body.startswith("#") and seg.section not in body[:80]:
                body = f"[{seg.doc_title} — {seg.section}]\n{body}"
            chunks.append(
                Chunk(
                    id=_mk_id(seg.source_file, idx, part),
                    text=body,
                    source_file=seg.source_file,
                    doc_title=seg.doc_title,
                    section=seg.section,
                    content_type=ctype,
                    location=seg.location,
                )
            )
            idx += 1
    return chunks
