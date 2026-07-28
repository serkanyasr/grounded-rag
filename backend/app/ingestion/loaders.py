"""Çok formatlı yükleyiciler. Her dosyayı, kaynak bağlamı korunmuş
`RawSegment` listesine dönüştürür. Bölme (chunking) ayrı bir adımdır.

Formatlar:
- .md   → başlık (H2) bölümlerine göre segmentlenir.
- .pdf  → PyMuPDF ile sayfa sayfa; metin katmanı olan sayfa doğrudan,
          metni boş (taranmış) sayfa vision ile Markdown'a çevrilir.
- .xlsx → openpyxl; her sayfa (sheet) başlık satırıyla Markdown tablosuna dökülür.
- .png  → doğrudan vision ile Markdown'a çevrilir.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import fitz  # PyMuPDF
import openpyxl

from app.ingestion.vision import image_to_markdown

# Taranmış sayfa tespiti için eşik: çıkarılan metin bu kadar karakterden azsa
# sayfayı görsel kabul edip vision'a gönderiyoruz.
_SCANNED_PAGE_MIN_CHARS = 20


@dataclass
class RawSegment:
    text: str
    source_file: str
    doc_title: str
    section: str = ""
    content_type: str = "text"  # text | table | image
    location: str = ""
    metadata: dict = field(default_factory=dict)


def _doc_title(path: Path, first_text: str = "") -> str:
    """Belge başlığını ilk Markdown başlığından ya da dosya adından türetir."""
    m = re.search(r"^#\s+(.+)$", first_text, re.MULTILINE)
    if m:
        return m.group(1).strip()
    return path.stem.replace("_", " ")


# --- Markdown ---------------------------------------------------------------

def load_markdown(path: Path) -> list[RawSegment]:
    text = path.read_text(encoding="utf-8")
    title = _doc_title(path, text)
    segments: list[RawSegment] = []

    # H2 başlıklarına göre böl; başlık öncesi giriş "Genel" bölümü olur.
    parts = re.split(r"(?m)^##\s+(.+)$", text)
    intro = parts[0].strip()
    if intro:
        segments.append(
            RawSegment(intro, path.name, title, section="Giriş", content_type="text")
        )
    # parts: [intro, heading1, body1, heading2, body2, ...]
    for i in range(1, len(parts), 2):
        heading = parts[i].strip()
        body = parts[i + 1].strip() if i + 1 < len(parts) else ""
        if not body:
            continue
        segments.append(
            RawSegment(
                f"## {heading}\n{body}",
                path.name,
                title,
                section=heading,
                content_type="text",
            )
        )
    return segments


# --- PDF --------------------------------------------------------------------

def load_pdf(path: Path) -> list[RawSegment]:
    segments: list[RawSegment] = []
    doc = fitz.open(path)
    title = path.stem.replace("_", " ")
    for i, page in enumerate(doc):
        page_no = i + 1
        text = (page.get_text() or "").strip()
        if len(text) >= _SCANNED_PAGE_MIN_CHARS:
            segments.append(
                RawSegment(
                    text,
                    path.name,
                    title,
                    section=f"Sayfa {page_no}",
                    content_type="text",
                    location=f"sayfa {page_no}",
                )
            )
        else:
            # Taranmış/görsel sayfa → yüksek çözünürlükte render edip vision'a ver.
            pix = page.get_pixmap(dpi=200)
            md = image_to_markdown(pix.tobytes("png"), mime="image/png")
            if md:
                segments.append(
                    RawSegment(
                        md,
                        path.name,
                        title,
                        section=f"Sayfa {page_no} (görsel)",
                        content_type="image",
                        location=f"sayfa {page_no}",
                        metadata={"extracted_via": "vision"},
                    )
                )
    doc.close()
    return segments


# --- XLSX -------------------------------------------------------------------

def load_xlsx(path: Path) -> list[RawSegment]:
    segments: list[RawSegment] = []
    wb = openpyxl.load_workbook(path, data_only=True)
    title = path.stem.replace("_", " ")
    for ws in wb.worksheets:
        rows = [
            [("" if c is None else str(c)).strip() for c in row]
            for row in ws.iter_rows(values_only=True)
        ]
        rows = [r for r in rows if any(cell for cell in r)]
        if not rows:
            continue
        header = rows[0]
        body = rows[1:]
        # Sütun-satır ilişkisini koruyan Markdown tablosu.
        md_lines = [
            "| " + " | ".join(header) + " |",
            "| " + " | ".join(["---"] * len(header)) + " |",
        ]
        for r in body:
            r = (r + [""] * len(header))[: len(header)]
            md_lines.append("| " + " | ".join(r) + " |")
        table_md = f"## {ws.title}\n" + "\n".join(md_lines)
        segments.append(
            RawSegment(
                table_md,
                path.name,
                title,
                section=ws.title,
                content_type="table",
                location=f"sayfa: {ws.title}",
                metadata={"columns": header},
            )
        )
    return segments


# --- PNG / görsel -----------------------------------------------------------

def load_image(path: Path) -> list[RawSegment]:
    md = image_to_markdown(path.read_bytes(), mime=f"image/{path.suffix.lstrip('.')}")
    if not md:
        return []
    title = path.stem.replace("_", " ")
    return [
        RawSegment(
            md,
            path.name,
            title,
            section="Görsel içerik",
            content_type="image",
            location=path.name,
            metadata={"extracted_via": "vision"},
        )
    ]


_LOADERS = {
    ".md": load_markdown,
    ".pdf": load_pdf,
    ".xlsx": load_xlsx,
    ".png": load_image,
    ".jpg": load_image,
    ".jpeg": load_image,
}


def load_file(path: Path) -> list[RawSegment]:
    loader = _LOADERS.get(path.suffix.lower())
    if loader is None:
        return []
    return loader(path)


def load_corpus(corpus_dir: str) -> list[RawSegment]:
    """Korpus dizinindeki tüm desteklenen dosyaları yükler."""
    base = Path(corpus_dir)
    segments: list[RawSegment] = []
    for path in sorted(base.iterdir()):
        if path.is_file():
            segments.extend(load_file(path))
    return segments
