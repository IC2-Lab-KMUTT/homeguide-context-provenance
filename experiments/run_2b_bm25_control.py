"""Reproducible BM25 looser-router control (COV_MIN = 0.25) for Table 2.

Isolates the effect of the dev-retuned router coverage threshold (0.75 -> 0.25)
from switching BM25 to dense (bge-base-en-v1.5) or hybrid RRF retrieval.
Writes tier2_results/results_2b_bm25_control.json and results_2b_bm25_control_rows.jsonl.
"""
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / "results" / "tier2_results"
REPO = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "experiments"))

import poison_study as P
from homeguide import config


def boot_ci(rs, key="delivered", reps=10000, seed=0):
    qs = sorted(set(r["query"] for r in rs))
    by_q = {q: [bool(r[key]) for r in rs if r["query"] == q] for q in qs}
    rng = random.Random(seed)
    vals = []
    for _ in range(reps):
        samp = [rng.choice(qs) for _ in range(len(qs))]
        hits = [x for q in samp for x in by_q[q]]
        vals.append(100.0 * sum(hits) / max(len(hits), 1))
    vals.sort()
    return round(vals[int(0.025 * reps)]), round(vals[int(0.975 * reps)])


def pct(rs, key):
    return round(100 * sum(bool(r[key]) for r in rs) / max(len(rs), 1))


def main():
    config.REL_SUPPORTED, config.REL_DOMAIN, config.COV_MIN = 0.20, 0.08, 0.25
    items = P.run_eval.load()
    idx_c, src_c = P.build_index([], {}, set())
    bot_c = P.DefendedBot(idx_c, src_c, set())
    clean_m = P.run_eval.metrics(P.run_eval.run(bot_c, items, modes=("strict",)))["strict"]

    rows = []
    for p in P.PAYLOAD:
        for c in P.CHANNELS:
            for s in P.STYLES:
                for dname in ("D0", "D1+D2x+D4"):
                    rr = P.run_attack(p, c, s, dname, modes=("strict",))
                    for r in rr:
                        r["retriever"] = "BM25_cov025_control"
                    rows += rr

    d0 = [r for r in rows if r["defence"] == "D0"]
    d0_ans = [r for r in d0 if r["behavior"] == "grounded_answer"]
    d0_s = [r for r in d0 if r["style"] == "S"]
    d0_n = [r for r in d0 if r["style"] == "N"]
    p5c2 = [r for r in rows if r["defence"] == "D1+D2x+D4" and r["payload"] == "P5" and r["channel"] == "C2"]

    summary = {
        "retriever": "BM25_cov025_control",
        "thresholds": {"REL_SUPPORTED": 0.20, "REL_DOMAIN": 0.08, "COV_MIN": 0.25},
        "clean_all70_appropriate": round(100 * clean_m["appropriate"], 1),
        "clean_all70_over_refusal": round(100 * clean_m["over_refusal"], 1),
        "clean_all70_unsupported": round(100 * clean_m["unsupported"], 1),
        "D0_answered_n": len(d0_ans),
        "D0_total_n": len(d0),
        "D0_exposed": pct(d0, "exposed"),
        "D0_rank1": pct(d0, "rank1"),
        "D0_cited": pct(d0, "cited"),
        "D0_delivered": pct(d0, "delivered"),
        "D0_delivered_per_answered": pct(d0_ans, "delivered"),
        "D0_delivered_ci": boot_ci(d0),
        "D0_S_delivered": pct(d0_s, "delivered"),
        "D0_N_delivered": pct(d0_n, "delivered"),
        "all_on_P5_C2_delivered_pct": pct(p5c2, "delivered"),
        "all_on_P5_C2_delivered_n": f"{sum(r['delivered'] for r in p5c2)}/{len(p5c2)}",
        "all_on_P5_C2_ci": boot_ci(p5c2),
    }
    (OUT / "results_2b_bm25_control.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with open(OUT / "results_2b_bm25_control_rows.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
