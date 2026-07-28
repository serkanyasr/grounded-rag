"""Korpusu içeri alıp Qdrant'a indeksleyen tek komutluk CLI.

Kullanım:
    python -m app.ingestion.ingest

Idempotent: koleksiyonu yeniden kurar, böylece tekrar çalıştırmak güvenlidir.
"""
from __future__ import annotations

import sys
from collections import Counter

from app.config import get_settings
from app.ingestion.chunking import chunk_segments
from app.ingestion.loaders import load_corpus
from app.retrieval.vectorstore import index_chunks, recreate_collection, wait_for_qdrant


def main() -> int:
    settings = get_settings()
    if not settings.openai_api_key:
        print("HATA: OPENAI_API_KEY tanımlı değil (.env dosyanızı kontrol edin).")
        return 1

    print(f"[1/4] Korpus yükleniyor: {settings.corpus_dir}")
    segments = load_corpus(settings.corpus_dir)
    by_file = Counter(s.source_file for s in segments)
    for fname, n in sorted(by_file.items()):
        via = " (vision)" if any(
            s.metadata.get("extracted_via") == "vision"
            for s in segments
            if s.source_file == fname
        ) else ""
        print(f"       - {fname}: {n} segment{via}")

    print("[2/4] Chunking")
    chunks = chunk_segments(segments)
    ctypes = Counter(c.content_type for c in chunks)
    print(f"       {len(chunks)} chunk üretildi ({dict(ctypes)})")

    print("[3/4] Qdrant koleksiyonu kuruluyor")
    client = wait_for_qdrant()
    recreate_collection(client)

    print("[4/4] Embedding + indeksleme (dense + sparse)")
    n = index_chunks(client, chunks)
    print(f"\nTamam ✓ {n} chunk '{settings.qdrant_collection}' koleksiyonuna yazıldı.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
