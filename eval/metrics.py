"""Değerlendirme metrikleri.

Retrieval: recall@k ve MRR (ilgili dökümanın getirilip getirilmediği / sırası).
Generation: faithfulness/groundedness (yanıt bağlamda destekleniyor mu) ve
answer relevance (yanıt soruyu karşılıyor mu) — LLM-as-judge (gpt-4o-mini).
"""
from __future__ import annotations

import json

from openai import OpenAI

from app.config import get_settings


# --- Retrieval metrikleri ---------------------------------------------------

def recall_at_k(retrieved_files: list[str], relevant: list[str], k: int) -> float:
    """İlgili dökümanlardan en az biri ilk k sonuçta varsa 1.0, yoksa 0.0."""
    if not relevant:
        return 0.0
    topk = retrieved_files[:k]
    return 1.0 if any(r in topk for r in relevant) else 0.0


def reciprocal_rank(retrieved_files: list[str], relevant: list[str]) -> float:
    """İlk ilgili dökümanın sırasına göre 1/rank; yoksa 0."""
    if not relevant:
        return 0.0
    for i, f in enumerate(retrieved_files, 1):
        if f in relevant:
            return 1.0 / i
    return 0.0


# --- Generation metrikleri (LLM-as-judge) -----------------------------------

_FAITHFULNESS_PROMPT = """Aşağıda bir SORU, bir YANIT ve yanıtın dayanması gereken
KAYNAK bağlamı var. Yanıttaki iddiaların TAMAMI kaynak bağlamıyla destekleniyor mu?
Yalnızca bağlamdaki bilgilerle desteklenen iddialar kabul edilir; bağlamda olmayan
ek bilgi 'desteklenmiyor' sayılır.

1-5 arası puan ver:
5 = tüm iddialar bağlamla tam desteklenir
3 = kısmen desteklenir / küçük desteklenmeyen ayrıntı var
1 = büyük ölçüde desteklenmez veya çelişir

Sadece şu JSON'u döndür: {"score": <1-5>, "reason": "<kısa>"}"""

_RELEVANCE_PROMPT = """Aşağıda bir SORU ve bir YANIT var. Yanıt soruyu ne kadar
doğrudan ve yeterli biçimde karşılıyor?

1-5 arası puan ver:
5 = soruyu tam ve doğrudan yanıtlar
3 = kısmen yanıtlar / eksik
1 = soruyla alakasız veya yanıtsız

Sadece şu JSON'u döndür: {"score": <1-5>, "reason": "<kısa>"}"""


def _judge(prompt: str, user: str) -> float:
    settings = get_settings()
    client = OpenAI(api_key=settings.openai_api_key)
    resp = client.chat.completions.create(
        model=settings.chat_model,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": prompt},
            {"role": "user", "content": user},
        ],
    )
    try:
        data = json.loads(resp.choices[0].message.content or "{}")
        score = float(data.get("score", 1))
    except (json.JSONDecodeError, ValueError, TypeError):
        score = 1.0
    return (max(1.0, min(5.0, score)) - 1.0) / 4.0  # 0..1 normalize


def faithfulness(question: str, answer: str, contexts: list[str]) -> float:
    ctx = "\n\n---\n\n".join(contexts)
    return _judge(
        _FAITHFULNESS_PROMPT,
        f"SORU: {question}\n\nYANIT: {answer}\n\nKAYNAK:\n{ctx}",
    )


def answer_relevance(question: str, answer: str) -> float:
    return _judge(_RELEVANCE_PROMPT, f"SORU: {question}\n\nYANIT: {answer}")
