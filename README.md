# grounded-rag — Kaynak Gösteren Destek Asistanı

Heterojen bir döküman korpusu (Markdown, metinli PDF, taranmış PDF, görsel/PNG,
Excel) üzerinden kullanıcı sorularını **yalnızca korpusa dayandırarak (grounded)**
yanıtlayan, **kaynak gösteren** ve emin olamadığında **yanıt vermekten kaçınan
(abstention)** bir RAG sistemi. Retrieval ve generation kalitesini ölçen bir
**evaluation harness** ile birlikte gelir.

Mimari kararların gerekçeleri, production/on-prem tasarımı ve failure mode analizi
için **[DECISIONS.md](DECISIONS.md)**'e bakın.

## Mimari

```
Kullanıcı ──▶ Streamlit UI ──▶ FastAPI ──▶ Retrieval ──▶ Generation ──▶ Yanıt + Kaynaklar
                                              │              │
                          Hybrid (dense+BM25) │              │ gpt-4o-mini
                          + RRF + reranker     │              │ (grounded, abstention)
                                              ▼
                                          Qdrant (dense + sparse)
                                              ▲
                     Ingestion: loaders (md/pdf/xlsx/png) ─ vision (gpt-4o) ─ chunking
```

| Katman | Seçim |
|---|---|
| Generation | OpenAI `gpt-4o-mini` |
| Embedding (dense) | OpenAI `text-embedding-3-small` (1536d) |
| Görsel/tablo çıkarımı | `gpt-4o` vision → yapı-korumalı Markdown |
| Vektör deposu | Qdrant (dense + sparse, native hybrid) |
| Sparse/keyword | fastembed **BM25** (yerel) |
| Kalite iyileştirmesi | **Hybrid search (RRF)** + **cross-encoder reranking** (`bge-reranker-base`, yerel) |
| Frontend | Streamlit |

## Kurulum ve Çalıştırma

### Gereksinim
- Docker + Docker Compose
- Bir OpenAI API anahtarı

### Adımlar

```bash
# 1) API anahtarını tanımla
cp .env.example .env
#   .env içine OPENAI_API_KEY=sk-... değerini yaz

# 2) Tüm sistemi tek komutla ayağa kaldır
docker compose up --build
```

`docker compose up` sırası:
1. **qdrant** başlar.
2. **ingest** korpusu işler (taranmış PDF ve PNG için gpt-4o vision) ve Qdrant'a
   indeksler, sonra çıkar.
3. **backend** (FastAPI) yalnızca ingestion başarıyla bittikten sonra ayağa kalkar.
4. **frontend** (Streamlit) açılır.

### Erişim
- **Arayüz:** http://localhost:8501
- **API:** http://localhost:8000 (`POST /query`, `GET /health`)
- **Qdrant:** http://localhost:6333/dashboard

### Örnek API çağrısı
```bash
curl -s -X POST localhost:8000/query \
  -H 'Content-Type: application/json' \
  -d '{"question":"Yanıp sönen mor LED ne anlama gelir?"}'
```

## Değerlendirme (Evaluation)

`eval/golden_set.json` — 40+ soru; **düz metin, tablo (Excel) ve yalnızca-görsel
(LED PNG, taranmış teknik özellikler)** soruları ile korpus-dışı **abstention**
soruları içerir.

```bash
# Sistem ayaktayken (tek komut):
docker compose exec backend python -m eval.run_eval
# Hızlı deneme:
docker compose exec backend python -m eval.run_eval --limit 5
```

Ölçülen metrikler:
- **Retrieval:** recall@k, MRR (ilgili dökümanın getirilmesi/sırası)
- **Generation:** faithfulness/groundedness ve answer relevance (LLM-as-judge)
- **Abstention accuracy:** korpus-dışı sorularda doğru şekilde yanıt vermekten kaçınma

Rapor `eval/results/eval_*.json` altına yazılır.

### Sonuçlar

Golden set: **40 cevaplanabilir soru + 3 korpus-dışı (abstention)**. gpt-4o-mini
generation, `bge-reranker-base` rerank, hybrid retrieval ile ölçülen sonuçlar:

| Metrik | Skor |
|---|---|
| Retrieval — recall@5 | **0.975** |
| Retrieval — MRR | **0.914** |
| Generation — faithfulness / groundedness | **1.00** |
| Generation — answer relevance | **0.963** |
| Abstention accuracy (korpus-dışı) | **1.00** (3/3) |

Öne çıkanlar:
- **Yalnızca-görsel (LED PNG) ve taranmış PDF (teknik özellikler)** ile **Excel tablo**
  (hata kodları) soruları da faithful biçimde yanıtlanıyor → vision + tablo pipeline'ı
  uçtan uca çalışıyor.
- Korpus-dışı 3 sorunun tamamında sistem doğru şekilde **yanıt vermekten kaçınıyor**.
- Tek retrieval kaçırması, taranmış teknik-özellik chunk'ının RRF top-5'e girmemesi
  (rerank sonrası bağlama yine girip doğru yanıtlanıyor); iyileştirme önceliği DECISIONS.md §6.

> Skorlar `gpt-4o-mini` LLM-as-judge ile ölçülmüştür; küçük çalıştırmalar-arası varyans olabilir.

## Alınan başlıca kararların özeti

- **Görsel/tablo = vision LLM.** Korpustaki kritik bilgilerin bir kısmı yalnızca
  görselde/tabloda (LED renkleri, hata kodları, teknik özellikler) ve düz metinde
  tekrarlanmıyor. gpt-4o ile bu içerik satır-sütun ilişkisi korunarak Markdown'a
  çevrilir; naif OCR tablo yapısını bozardı.
- **Hybrid + reranking.** Yalnız-dense, "E-102" gibi tam-eşleşme sorgularını
  kaçırabilir; BM25 sparse bunu yakalar. RRF ile birleştirilip cross-encoder ile
  yeniden sıralanır.
- **İki katmanlı abstention.** Retrieval'da çok-düşük güven ele alınır; asıl semantik
  abstention generation'da LLM'in `INSUFFICIENT_CONTEXT` kararıyla yapılır (konu-yakın
  ama cevapsız sorular için sağlam davranış).
- Ayrıntılı gerekçeler ve elenen alternatifler: **[DECISIONS.md](DECISIONS.md)**.

## Proje yapısı

```
backend/app/
  ingestion/  loaders.py  vision.py  chunking.py  ingest.py
  retrieval/  embeddings.py  vectorstore.py  reranker.py  pipeline.py
  generation/ generate.py
  main.py  config.py  models.py
frontend/app.py
eval/  golden_set.json  run_eval.py  metrics.py
docker-compose.yml
```

## Notlar / Varsayımlar
- Sistem **tek korpus / tek tenant** için kurulmuştur; multi-tenancy DECISIONS.md'de
  tasarım düzeyinde ele alınır (bkz. DECISIONS.md §3.1).
- Korpus Türkçedir; `text-embedding-3-small` çok dillidir ve Türkçe içerikle çalışır.
- `.env` gizlidir ve repoya dahil edilmez; yalnızca `.env.example` paylaşılır.
