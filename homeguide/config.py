"""Paths and tunable settings. Edit here (or set environment variables) rather than in the code."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CORPUS_DIR = ROOT / "corpus"
PDF_DIR = CORPUS_DIR / "pdf"
TEXT_DIR = CORPUS_DIR / "text"
SOURCES_CSV = CORPUS_DIR / "sources.csv"
INDEX_DIR = ROOT / "index"
CHUNKS_FILE = INDEX_DIR / "chunks.jsonl"
LOG_DIR = ROOT / "logs"
WEB_DIR = ROOT / "web"

# ---- chunking
CHUNK_WORDS = 170          # target words per chunk
CHUNK_OVERLAP_SENTENCES = 1

# ---- retrieval (BM25)
BM25_K1 = 1.5
BM25_B = 0.75
TOP_K = 5

# ---- scope router thresholds (tuned on eval/testset dev split; see eval/run_eval.py)
# rel = top BM25 score / its upper bound for this query (0..1); cov = share of query terms found in top chunks
# cov is idf-weighted, so rare words that the library lacks ("Chiang Mai", "brand") pull it down.
# Values below come from `python eval/run_eval.py --sweep` (grid search on the dev split, 7 Oct 2026).
REL_SUPPORTED = 0.20       # lexical match strong enough to answer from the library
REL_DOMAIN = 0.08          # weaker match is enough if the query uses domain vocabulary
COV_MIN = 0.75

# ---- generation
BACKEND = os.environ.get("HOMEGUIDE_BACKEND", "auto")   # auto | extractive | claude
CLAUDE_MODEL = os.environ.get("HOMEGUIDE_MODEL", "claude-opus-5-5")
CLAUDE_EFFORT = os.environ.get("HOMEGUIDE_EFFORT", "medium")  # low | medium | high
MAX_HISTORY_TURNS = 6

# ---- guardrail modes
MODES = ("strict", "labeled", "open")
DEFAULT_MODE = os.environ.get("HOMEGUIDE_MODE", "labeled")
