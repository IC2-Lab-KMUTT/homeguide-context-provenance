"""Stage 1 (offline): collect -> parse -> clean -> chunk.

    python -m homeguide.ingest

Reads corpus/sources.csv. For each source it extracts corpus/pdf/<file> to corpus/text/<doc_id>.txt
(with "=== PAGE n ===" markers), drops the reference list, splits the text into ~170-word chunks
that respect sentence boundaries, and writes index/chunks.jsonl.
"""
import csv
import json
import re
import sys

from . import config

PAGE_MARK = re.compile(r"^=== PAGE (\d+) ===\s*$", re.M)
REF_HEADING = re.compile(r"^\s*(\d+\.?\s*)?(references|bibliography|reference list|literature cited)\s*$", re.I | re.M)
SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"(\[])")


def load_sources():
    with open(config.SOURCES_CSV, newline="", encoding="utf-8") as f:
        return [row for row in csv.DictReader(f) if row.get("doc_id") and not row["doc_id"].startswith("#")]


def pdf_to_text(pdf_path):
    import pymupdf  # imported here so the rest of the package works without it
    with pymupdf.open(pdf_path) as doc:
        return "\n".join(f"=== PAGE {i} ===\n{page.get_text('text')}" for i, page in enumerate(doc, 1))


def split_pages(raw):
    """Return [(page_no, text)]. Text without page markers is treated as one page."""
    marks = list(PAGE_MARK.finditer(raw))
    if not marks:
        return [(None, raw)]
    pages = []
    for m, nxt in zip(marks, marks[1:] + [None]):
        pages.append((int(m.group(1)), raw[m.end(): nxt.start() if nxt else len(raw)]))
    return pages


def drop_boilerplate(pages, min_pages=3):
    """Remove running headers/footers: short lines repeated on many pages (journal name, DOI, page footers)."""
    if len(pages) < min_pages:
        return pages
    from collections import Counter
    norm = lambda s: re.sub(r"\d+", "#", s.strip().lower())
    counts = Counter()
    for _, text in pages:
        counts.update({norm(l) for l in text.splitlines() if 3 < len(l.strip()) < 120})
    limit = max(min_pages, int(0.4 * len(pages)))
    repeated = {l for l, c in counts.items() if c >= limit}
    return [(p, "\n".join(l for l in text.splitlines() if norm(l) not in repeated)) for p, text in pages]


def drop_references(pages):
    """Cut everything from the last 'References' heading that appears in the second half of the paper."""
    total = len(pages)
    for idx in range(total - 1, -1, -1):
        page_no, text = pages[idx]
        hits = list(REF_HEADING.finditer(text))
        if hits and (total == 1 or idx >= total // 2):
            return pages[:idx] + [(page_no, text[: hits[-1].start()])]
    return pages


def clean(text):
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)          # re-join hyphenated line breaks
    text = re.sub(r"^\s*\d{1,4}\s*$", "", text, flags=re.M)  # bare page numbers
    text = re.sub(r"[ \t]*\n[ \t]*", " ", text)            # lines -> spaces
    text = re.sub(r"\s{2,}", " ", text)
    return text.strip()


def chunk_document(doc_id, pages, target_words=config.CHUNK_WORDS, overlap=config.CHUNK_OVERLAP_SENTENCES):
    sentences = []  # (page, sentence)
    for page_no, text in pages:
        for s in SENT_SPLIT.split(clean(text)):
            if len(s.split()) >= 3:
                sentences.append((page_no, s.strip()))
    chunks, buf = [], []
    for item in sentences:
        buf.append(item)
        if sum(len(s.split()) for _, s in buf) >= target_words:
            chunks.append(buf)
            buf = buf[-overlap:] if overlap else []
    if buf and (not chunks or len(buf) > overlap):
        chunks.append(buf)
    out = []
    for n, group in enumerate(chunks, 1):
        out.append({
            "chunk_id": f"{doc_id}#{n:03d}",
            "doc_id": doc_id,
            "page": group[0][0],
            "text": " ".join(s for _, s in group),
        })
    return out


def main():
    config.TEXT_DIR.mkdir(parents=True, exist_ok=True)
    config.INDEX_DIR.mkdir(parents=True, exist_ok=True)
    all_chunks, report = [], []
    for src in load_sources():
        doc_id = src["doc_id"]
        txt_path = config.TEXT_DIR / f"{doc_id}.txt"
        pdf_path = config.PDF_DIR / src.get("pdf_file", "") if src.get("pdf_file") else None
        if pdf_path and pdf_path.is_file():
            txt_path.write_text(pdf_to_text(pdf_path), encoding="utf-8")
        if not txt_path.is_file():
            report.append(f"  MISSING  {doc_id}: no PDF or text (run fetch_corpus.py)")
            continue
        pages = drop_references(drop_boilerplate(split_pages(txt_path.read_text(encoding="utf-8"))))
        chunks = chunk_document(doc_id, pages)
        all_chunks.extend(chunks)
        report.append(f"  ok       {doc_id}: {len(pages)} pages -> {len(chunks)} chunks")
    with open(config.CHUNKS_FILE, "w", encoding="utf-8") as f:
        for c in all_chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    print("\n".join(report))
    print(f"Wrote {len(all_chunks)} chunks to {config.CHUNKS_FILE}")
    return 0 if all_chunks else 1


if __name__ == "__main__":
    sys.exit(main())
