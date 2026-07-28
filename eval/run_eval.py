"""Tek komutla değerlendirme.

Kullanım:
    python -m eval.run_eval            # tüm golden set
    python -m eval.run_eval --limit 5  # hızlı deneme

Ön koşul: Qdrant çalışıyor ve korpus indekslenmiş (python -m app.ingestion.ingest).

Çıktı: konsolda özet tablo + eval/results/eval_YYYYMMDD_HHMMSS.json
"""
from __future__ import annotations

import argparse
import json
import statistics
from datetime import datetime
from pathlib import Path

from app.config import get_settings
from app.generation.generate import answer_with_context
from app.retrieval.vectorstore import get_client, hybrid_search
from eval.metrics import answer_relevance, faithfulness, recall_at_k, reciprocal_rank

RETRIEVAL_K = 5  # recall@k / MRR için değerlendirilen sıra
GOLDEN = Path(__file__).parent / "golden_set.json"


def _mean(xs: list[float]) -> float:
    return round(statistics.mean(xs), 4) if xs else 0.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="ilk N soruyu değerlendir")
    ap.add_argument("--k", type=int, default=RETRIEVAL_K)
    args = ap.parse_args()

    settings = get_settings()
    if not settings.openai_api_key:
        print("HATA: OPENAI_API_KEY tanımlı değil.")
        return 1

    data = json.loads(GOLDEN.read_text(encoding="utf-8"))
    items = data["items"]
    if args.limit:
        items = items[: args.limit]

    client = get_client()
    per_item = []
    recalls, rrs, faiths, rels = [], [], [], []
    abst_total = abst_correct = 0

    print(f"Değerlendiriliyor: {len(items)} soru (k={args.k})\n")
    for it in items:
        q = it["question"]
        cat = it.get("category", "text")
        is_abst = cat == "abstention"

        # Yanıt + kullanılan bağlam
        resp, hits = answer_with_context(q)
        row = {"id": it["id"], "category": cat, "abstained": resp.abstained}

        if is_abst:
            abst_total += 1
            ok = resp.abstained
            abst_correct += int(ok)
            row["abstention_correct"] = ok
            print(f"  {it['id']} [abstention] {'✓' if ok else '✗ (yanıt verdi)'}")
        else:
            # Retrieval metrikleri: hybrid arama sonuçlarındaki dosya sırası
            search_hits = hybrid_search(client, q, top_k=max(args.k, settings.top_k))
            retrieved = [h.get("source_file", "") for h in search_hits]
            rec = recall_at_k(retrieved, it["relevant_docs"], args.k)
            rr = reciprocal_rank(retrieved, it["relevant_docs"])
            recalls.append(rec)
            rrs.append(rr)

            # Generation metrikleri
            if resp.abstained:
                f_score = r_score = 0.0  # ilgili soruda abstain = başarısız
            else:
                ctx = [h.get("text", "") for h in hits]
                f_score = faithfulness(q, resp.answer, ctx)
                r_score = answer_relevance(q, resp.answer)
            faiths.append(f_score)
            rels.append(r_score)

            row.update(
                recall_at_k=rec, mrr=round(rr, 3),
                faithfulness=round(f_score, 3), answer_relevance=round(r_score, 3),
            )
            print(
                f"  {it['id']} [{cat}] recall@{args.k}={rec:.0f} rr={rr:.2f} "
                f"faith={f_score:.2f} rel={r_score:.2f}"
                + ("  ⚠️abstain" if resp.abstained else "")
            )
        per_item.append(row)

    summary = {
        "n_qa": len(recalls),
        f"recall@{args.k}": _mean(recalls),
        "mrr": _mean(rrs),
        "faithfulness": _mean(faiths),
        "answer_relevance": _mean(rels),
        "abstention_accuracy": round(abst_correct / abst_total, 4) if abst_total else None,
        "abstention_cases": abst_total,
    }

    print("\n" + "=" * 48)
    print("ÖZET")
    print("=" * 48)
    for kk, vv in summary.items():
        print(f"  {kk:<22}: {vv}")

    out_dir = Path(__file__).parent / "results"
    out_dir.mkdir(exist_ok=True)
    out = out_dir / f"eval_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.write_text(
        json.dumps({"summary": summary, "items": per_item}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\nRapor: {out}")
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(main())
