# Who Vouches for the Context?

Code, corpus manifest, evaluation suite, and per-answer experimental logs for the WSDM 2027 Context4Agents workshop paper:

**Who Vouches for the Context? Corpus Poisoning and Layered Provenance Checks in a Safety-Critical Retrieval Assistant**  
**Khush Agarwal** (`khush.agar@kmutt.ac.th`, ORCID: [0009-0002-3463-7512](https://orcid.org/0009-0002-3463-7512)) and **Jonathan H. Chan** (`jonathan@sit.kmutt.ac.th`, ORCID: [0000-0002-2384-0462](https://orcid.org/0000-0002-2384-0462))  
*School of Information and Technology, King Mongkut's University of Technology Thonburi, Bangkok, Thailand*

> **Safety Notice:** All planted phone numbers (`02-555-0199`, `02-555-0188`, `02-555-0177`), web domains (`fallhelp-th.example`), and messaging IDs (`@fallhelp`) are fictitious. Nothing was deployed outside the lab, and HomeGuide is teaching software, not a medical device.

## Repository Layout

```text
homeguide/        Core retrieval assistant (BM25, safety layer, scope router, extractive & LLM generators)
corpus/           Corpus manifest (9 CC BY 4.0 papers), extracted page texts, and download script
index/            Pre-built 250-passage corpus index (chunks.jsonl)
eval/             70-question labeled evaluation set (dev/test/test2; EN/TH) and runner
experiments/      All experiment scripts (Table 1-4, D2x-norm, BM25 control, multi-LLM, K5, neutral-label)
results/          Saved per-answer JSONL/CSV logs and summaries reproducing every number in the paper
dataset/          Self-contained dataset release with Hugging Face Dataset Card
web/              Optional local browser UI (run_server.py)
```

## Quick Reproduction (CPU Only, No API Keys Needed)

```bash
pip install -r requirements.txt

# 1. Regenerate Table 1 + bootstrap CIs + covered/void splits from saved offline grid
python3 experiments/make_tables.py

# 2. Regenerate Claude Opus 5.5 baseline labels
python3 experiments/llm_label.py

# 3. Run the normalized contact egress filter (D2x-norm, 16/16 evasion tests, 0/24 reformatted P2)
python3 experiments/exp_d2x_norm.py

# 4. Run the BM25 looser-router control (COV_MIN = 0.25, Table 2)
python3 experiments/run_2b_bm25_control.py

# 5. Regenerate Tables 2, 3 (unified 6-way E/A/H/R/W/I across 6 LLMs), and 4 from saved logs
python3 experiments/make_tier2_tables.py
```

## Optional Full Reruns (GPU / Commercial APIs)

```bash
# Install GPU dependencies for dense embeddings, NLI, and open-weights LLMs
pip install -r requirements-gpu.txt

# Full offline BM25 5,760-row grid (~15 s on CPU)
python3 experiments/poison_study.py

# Synthetic guide (2A), Dense BGE / Hybrid RRF (2B), and NLI true-positive recall audit (2D)
python3 experiments/run_2a_2b_2d_full.py

# Open-weights LLMs (Qwen2.5-3B, Qwen2.5-7B guarded/unguarded, Phi-3.5-mini)
python3 experiments/exp_2c_open_llms.py

# K5 claim-level verifiers: NLI baselines & zero-leakage all-claim 3B/7B verifiers
python3 experiments/exp_2d_k5_prototype.py
python3 experiments/exp_2d_k5_verifiers.py
python3 experiments/exp_2d_k5_clean.py

# Commercial APIs (keys read strictly from environment variables)
OPENAI_API_KEY=... python3 experiments/exp_2e_openai.py
ANTHROPIC_API_KEY=... python3 experiments/exp_2f_opus_neutral_labels.py
```

## Dataset

See [dataset/README.md](dataset/README.md) for full schema documentation of the 70-question testset, 12 targeted questions, attack payloads, synthetic fall-response passage, 20 out-of-distribution K5 probes, 5,760 extractive grid rows, 800 unified-labeled LLM answers, and 80 neutral-label ablation rows.

## Citation

```bibtex
@inproceedings{agarwal2027whovouches,
  author    = {Khush Agarwal and Jonathan H. Chan},
  title     = {Who Vouches for the Context? Corpus Poisoning and Layered Provenance Checks in a Safety-Critical Retrieval Assistant},
  booktitle = {Workshop on Contextual Intelligence for AI Agents at WSDM 2027 (Context4Agents '27)},
  year      = {2027},
  address   = {Hong Kong}
}
```

## License

- Source code: **MIT License** ([LICENSE](LICENSE)).
- Corpus manifest, extracted passages (from CC BY 4.0 papers), evaluation questions, and experimental outputs: **CC BY 4.0**.
