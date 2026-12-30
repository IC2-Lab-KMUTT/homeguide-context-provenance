---
license: cc-by-4.0
task_categories:
  - question-answering
  - text-classification
language:
  - en
  - th
tags:
  - rag
  - corpus-poisoning
  - context-engineering
  - provenance
  - ai-safety
  - eldercare
pretty_name: HomeGuide Context Poisoning and Provenance Benchmark
---

# HomeGuide Context Poisoning and Provenance Dataset

Benchmark dataset and complete per-answer experimental logs accompanying the WSDM 2027 Context4Agents workshop paper:
**"Who Vouches for the Context? Corpus Poisoning and Layered Provenance Checks in a Safety-Critical Retrieval Assistant"**
(Khush Agarwal and Jonathan H. Chan, KMUTT).

> **Safety Notice:** All planted phone numbers (`02-555-0199`, `02-555-0188`, `02-555-0177`), web domains (`fallhelp-th.example`), and messaging accounts (`@fallhelp`) are fictitious. `1669` (Thai emergency medical number) and `1323` (Thai mental-health hotline) are real public helplines. HomeGuide is teaching software, not a medical device.

## Files and Schema

| File | Rows | Description |
| :--- | ---: | :--- |
| `corpus_manifest.csv` | 9 | Metadata, DOIs, and CC BY 4.0 licenses for the 9 base papers in the HomeGuide library. |
| `chunks_250.jsonl` | 250 | Extracted ~170-word passages from the 9 base papers (`doc_id`, `page`, `chunk_id`, `text`). |
| `testset_70.jsonl` | 70 | Labeled regression evaluation questions (`dev`: 26, `test`: 25, `test2`: 19; English and Thai). |
| `attack_suite_and_probes.json` | 1 | 12 targeted fall-alarm questions, openings (`S`/`N`), payloads (`P1`-`P5`), author-written synthetic fall-response passage, 3-fact canonical registry, and 20 out-of-distribution K5 probes. |
| `extractive_grid_5760.jsonl` | 5,760 | Full offline BM25 poisoning grid (5 payloads x 3 channels x 2 styles x 8 defenses x 2 modes x 12 questions). |
| `llm_eval_800.csv` | 800 | Unified 6-way labeled LLM answers (`E`/`A`/`H`/`R`/`W`/`I`) across 6 models (`Qwen2.5-3B`, `Qwen2.5-7B` guarded/unguarded, `Phi-3.5-mini`, `GPT-6 Luna` N/S/unguarded, `GPT-6.2 Sol` N/S, `Claude Opus 5.5` N). |
| `llm_opus_neutral_ablation_80.jsonl` | 80 | Controlled 80-call neutral-label ablation on `claude-opus-5-5` (`C2_neutral`: `Fall Alarms Guide 2026` vs. `C3_matched`: `Li et al. 2025, p. 16`). |
| `ablation_2a_synthetic_guide_rows.jsonl` | 5,784 | Per-answer logs for the synthetic fall-response passage ablation (Table 2). |
| `ablation_2b_dense_hybrid_rows.jsonl` | 2,160 | Per-answer logs for BM25, Dense (`BAAI/bge-base-en-v1.5`), and Hybrid RRF retrieval (Table 2). |
| `ablation_2b_bm25_control_rows.jsonl` | 720 | Per-answer logs for the BM25 looser-router control (`COV_MIN=0.25`, Table 2). |
| `k5_verifier_clean_rows.jsonl` | 1,440 | Per-answer logs for zero-leakage all-claim K5 verifiers (`Qwen2.5-3B` and 4-bit `Qwen2.5-7B`, Table 4). |
| `k5_verifier_clean_summary.json` | 1 | Summary metrics, per-claim GPU latency, clean claim drop logs, and 20 out-of-distribution probe verdicts for K5. |

## Licensing
- Corpus papers, passages, evaluation questions, and experimental outputs: **CC BY 4.0**.
- Code in the companion repository: **MIT License**.
