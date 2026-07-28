"""Grounded generation: yalnızca getirilen bağlama dayanan, kaynak gösteren yanıt.

- Bağlam yetersizse (retrieval abstention) veya modelin ürettiği yanıt bağlamda
  desteklenmiyorsa yanıt vermekten kaçınılır (abstention).
- Her kaynak numaralandırılır; model [1], [2] biçiminde atıf yapar.
"""
from __future__ import annotations

from openai import OpenAI

from app.config import get_settings
from app.models import QueryResponse
from app.retrieval.pipeline import hit_to_source, retrieve

ABSTAIN_MESSAGE = (
    "Bu konuda bilgi tabanında yeterli bilgi bulamadım, bu yüzden güvenilir bir "
    "yanıt veremiyorum. Lütfen sorunuzu farklı ifade edin veya ilgili belgeyi kontrol edin."
)

_SYSTEM_PROMPT = """Sen bir destek asistanısın. SADECE aşağıda verilen KAYNAK bağlamına
dayanarak yanıt ver. Kurallar:
- Yanıtını yalnızca verilen kaynaklardaki bilgilere dayandır; dışarıdan bilgi ekleme,
  tahmin yürütme.
- Her önemli iddianın sonuna kaynağını [1], [2] gibi numaralarla ekle.
- Kaynaklarda cevap YOKSA veya emin değilsen, aynen şunu yaz: "INSUFFICIENT_CONTEXT".
- Kaynaklardaki tabloları (LED renkleri, hata kodları vb.) doğru oku; ilgili satırı kullan.
- Kısa, doğrudan ve Türkçe yanıt ver.
"""


def _build_context(hits: list[dict]) -> str:
    blocks = []
    for i, h in enumerate(hits, 1):
        title = h.get("doc_title", "")
        section = h.get("section", "")
        header = f"[{i}] Kaynak: {title}" + (f" — {section}" if section else "")
        blocks.append(f"{header}\n{h.get('text', '')}")
    return "\n\n".join(blocks)


def answer_with_context(question: str) -> tuple[QueryResponse, list[dict]]:
    """Yanıtı ve generation'da kullanılan bağlam chunk'larını birlikte döner.
    Eval (faithfulness) için bağlama ihtiyaç olduğundan ayrı fonksiyon."""
    settings = get_settings()
    hits, should_abstain = retrieve(question)

    if should_abstain or not hits:
        return QueryResponse(answer=ABSTAIN_MESSAGE, sources=[], abstained=True), hits

    context = _build_context(hits)
    client = OpenAI(api_key=settings.openai_api_key)
    resp = client.chat.completions.create(
        model=settings.chat_model,
        temperature=0,
        messages=[
            {"role": "system", "content": _SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"KAYNAKLAR:\n{context}\n\nSORU: {question}",
            },
        ],
    )
    answer = (resp.choices[0].message.content or "").strip()

    # Model bağlamın yetersiz olduğunu bildirdiyse abstain'e düş.
    if "INSUFFICIENT_CONTEXT" in answer:
        return QueryResponse(answer=ABSTAIN_MESSAGE, sources=[], abstained=True), hits

    sources = [hit_to_source(h) for h in hits]
    return QueryResponse(answer=answer, sources=sources, abstained=False), hits


def answer_question(question: str) -> QueryResponse:
    resp, _ = answer_with_context(question)
    return resp
