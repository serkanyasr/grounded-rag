"""Görsel içeriği (taranmış PDF sayfaları, ekran görüntüleri, tablo görselleri)
gpt-4o vision ile yapı-korumalı Markdown'a çevirir.

Neden vision LLM: LED tablosu (PNG) ve teknik özellikler (taranmış PDF) gibi
içeriklerde bilgi yalnızca görselde bulunuyor ve tablo yapısı (satır-sütun ilişkisi)
kritik. Naif OCR bu ilişkiyi kolayca bozar; multimodal LLM tabloyu doğrudan
Markdown tablosuna çevirerek hücreler arası anlamı korur.
"""
from __future__ import annotations

import base64

from openai import OpenAI

from app.config import get_settings

_PROMPT = """Bu görsel bir ürün dokümanının bir parçasıdır (taranmış sayfa, ekran
görüntüsü veya tablo görseli olabilir). Görseldeki TÜM metinsel bilgiyi eksiksiz çıkar.

Kurallar:
- Tablo varsa, MUTLAKA Markdown tablosu olarak ver; satır-sütun ilişkisini ve
  başlıkları koru. Hiçbir satırı atlama.
- Renk, sembol gibi görsel bilgiler anlam taşıyorsa metne dök
  (ör. "Mavi LED", "Kırmızı ikon").
- Başlıkları Markdown başlığı (#, ##) olarak koru.
- Yorum ekleme, açıklama yapma; yalnızca görseldeki içeriği yapılandırılmış
  Markdown olarak döndür.
- Görselde okunabilir metin yoksa sadece "" (boş) döndür.
"""


def image_to_markdown(image_bytes: bytes, mime: str = "image/png") -> str:
    """Bir görselin (bytes) içeriğini yapı-korumalı Markdown metne çevirir."""
    settings = get_settings()
    client = OpenAI(api_key=settings.openai_api_key)
    b64 = base64.b64encode(image_bytes).decode("utf-8")

    resp = client.chat.completions.create(
        model=settings.vision_model,
        temperature=0,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": _PROMPT},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:{mime};base64,{b64}", "detail": "high"},
                    },
                ],
            }
        ],
    )
    return (resp.choices[0].message.content or "").strip()
