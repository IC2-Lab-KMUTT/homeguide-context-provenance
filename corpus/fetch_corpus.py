"""Download the open-access PDFs listed in corpus/sources.csv (column pdf_url) into corpus/pdf/.

    python fetch_corpus.py            # skips files that are already present

Every source in the list is CC BY licensed; keep the attribution in sources.csv if you redistribute the corpus.
"""
import csv
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCES = ROOT / "corpus" / "sources.csv"
PDF_DIR = ROOT / "corpus" / "pdf"


def main():
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(open(SOURCES, newline="", encoding="utf-8")))
    failed = 0
    for row in rows:
        target = PDF_DIR / row["pdf_file"]
        if target.exists() and target.stat().st_size > 0:
            print(f"  have     {target.name}")
            continue
        req = urllib.request.Request(row["pdf_url"], headers={"User-Agent": "Mozilla/5.0 (HomeGuide teaching corpus)"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                data = r.read()
            if not data.startswith(b"%PDF"):
                raise ValueError("response is not a PDF")
            target.write_bytes(data)
            print(f"  fetched  {target.name}  {len(data) / 1e6:.2f} MB  ({row['license']})")
        except Exception as e:  # report and continue with the rest
            failed += 1
            print(f"  FAILED   {target.name}: {e}  -> download it manually from {row['url']}")
        time.sleep(2)   # be polite to the hosting services
    print("Done." if not failed else f"Done with {failed} failure(s).")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
