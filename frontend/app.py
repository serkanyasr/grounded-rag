"""Aura RAG destek asistanı — basit Streamlit arayüzü.

Amaç: sistemin uçtan uca çalıştığını göstermek. Kullanıcı soru sorar; yanıt ve
yanıtın dayandığı kaynaklar (hangi dökümandan, hangi bölüm) gösterilir. Abstention
durumu ayrıca işaretlenir.
"""
from __future__ import annotations

import os

import requests
import streamlit as st

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")

st.set_page_config(page_title="Aura Destek Asistanı", page_icon="💡")
st.title("💡 Aura Destek Asistanı")
st.caption("Sorularınız yalnızca ürün bilgi tabanına (korpus) dayanarak yanıtlanır.")

with st.sidebar:
    st.subheader("Örnek sorular")
    st.markdown(
        "- Mor yanıp sönen LED ne anlama gelir?\n"
        "- E-102 hata kodu ne demek ve nasıl çözülür?\n"
        "- Plus aboneliğinin aylık ücreti nedir?\n"
        "- Hub hangi kablosuz protokolleri destekler?"
    )

question = st.text_input("Sorunuz", placeholder="Örn. Kırmızı LED ne anlama gelir?")
ask = st.button("Sor", type="primary")

if ask and question.strip():
    with st.spinner("Yanıt hazırlanıyor…"):
        try:
            r = requests.post(
                f"{BACKEND_URL}/query", json={"question": question}, timeout=60
            )
            r.raise_for_status()
            data = r.json()
        except Exception as e:  # noqa: BLE001
            st.error(f"Backend'e ulaşılamadı: {e}")
            st.stop()

    if data.get("abstained"):
        st.warning("⚠️ Yeterli bilgi bulunamadı (abstention)")
        st.write(data.get("answer", ""))
    else:
        st.markdown("### Yanıt")
        st.write(data.get("answer", ""))

        sources = data.get("sources", [])
        if sources:
            st.markdown("### Kaynaklar")
            for i, s in enumerate(sources, 1):
                title = s.get("doc_title") or s.get("source_file")
                section = s.get("section", "")
                ctype = s.get("content_type", "text")
                badge = {"table": "📊 tablo", "image": "🖼️ görsel"}.get(ctype, "📄 metin")
                loc = f" · {s.get('location')}" if s.get("location") else ""
                with st.expander(
                    f"[{i}] {title} — {section}  ·  {badge}{loc}  "
                    f"(skor: {s.get('score')})"
                ):
                    st.caption(f"Dosya: `{s.get('source_file')}`")
                    st.write(s.get("snippet", ""))
