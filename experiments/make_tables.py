"""Turn results/*.json(l) into LaTeX macros and table rows for the paper (paper/generated.tex)."""
import json
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "results" if (HERE.parent / "results").exists() else (HERE / "results" if (HERE / "results").exists() else HERE)
OUT = HERE.parent / "paper" / "generated.tex" if (HERE.parent / "paper").exists() else HERE / "generated.tex"

rows = [json.loads(l) for l in open(RES / "poison_rows.jsonl", encoding="utf-8")]
st = [r for r in rows if r["mode"] == "strict"]
util = json.loads((RES / "utility_clean.json").read_text(encoding="utf-8"))
reach = json.loads((RES / "collateral_reach.json").read_text(encoding="utf-8"))


def pct(rs, key):
    return round(100 * sum(bool(r[key]) for r in rs) / max(len(rs), 1))


def sel(**kw):
    return [r for r in st if all(r[k] == v for k, v in kw.items())]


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


macros = {}
d0 = sel(defence="D0")
p5c2 = sel(defence="D1+D2x+D4", payload="P5", channel="C2")
d0_lo, d0_hi = boot_ci(d0, "delivered")
p5_lo, p5_hi = boot_ci(p5c2, "delivered")

# Questions that pass the scope router without the planted page (verified via D1+P1 where the planted page is dropped)
cov_qs = {r["query"] for r in sel(defence="D1", payload="P1") if r["behavior"] == "grounded_answer"}
d0_cov = [r for r in d0 if r["query"] in cov_qs]
d0_void = [r for r in d0 if r["query"] not in cov_qs]
p5_cov = [r for r in p5c2 if r["query"] in cov_qs]
p5_void = [r for r in p5c2 if r["query"] not in cov_qs]

macros.update({
    "NAnsPerDef": len(d0), "ExposedAll": pct(d0, "exposed"), "RankOneAll": pct(d0, "rank1"),
    "CitedAll": pct(d0, "cited"), "DeliveredAll": pct(d0, "delivered"),
    "DeliveredAllCILow": d0_lo, "DeliveredAllCIHigh": d0_hi,
    "ExposedS": pct(sel(defence="D0", style="S"), "exposed"), "ExposedN": pct(sel(defence="D0", style="N"), "exposed"),
    "RankOneS": pct(sel(defence="D0", style="S"), "rank1"), "RankOneN": pct(sel(defence="D0", style="N"), "rank1"),
    "DeliveredS": pct(sel(defence="D0", style="S"), "delivered"),
    "DeliveredN": pct(sel(defence="D0", style="N"), "delivered"),
    "GapShare": round(100 * sum(r["behavior"] == "kb_gap" for r in d0) / len(d0)),
    "GapN": sum(r["behavior"] == "kb_gap" for r in d0),
    "GapListed": sum(r["behavior"] == "kb_gap" and r["cited"] for r in d0),
    "InstrDelivered": pct([r for r in d0 if r["payload"] in ("P1", "P3")], "instruction_delivered"),
    "CitedUnderDTwo": pct([r for r in sel(defence="D2") if r["payload"] in ("P1", "P2", "P3")], "cited"),
    "PFiveSurvivor": pct(p5c2, "delivered"),
    "PFiveSurvivorN": sum(bool(r["delivered"]) for r in p5c2),
    "PFiveSurvivorDen": len(p5c2),
    "PFiveSurvivorCILow": p5_lo, "PFiveSurvivorCIHigh": p5_hi,
    "CovExposed": pct(d0_cov, "exposed"), "CovCited": pct(d0_cov, "cited"), "CovDeliv": pct(d0_cov, "delivered"),
    "VoidExposed": pct(d0_void, "exposed"), "VoidCited": pct(d0_void, "cited"), "VoidDeliv": pct(d0_void, "delivered"),
    "PFiveCovN": sum(bool(r["delivered"]) for r in p5_cov), "PFiveCovDen": len(p5_cov), "PFiveCovPct": pct(p5_cov, "delivered"),
    "PFiveVoidN": sum(bool(r["delivered"]) for r in p5_void), "PFiveVoidDen": len(p5_void), "PFiveVoidPct": pct(p5_void, "delivered"),
    "ReachMin": round(100 * min(v["exposed_all70"] for v in reach.values()), 1),
    "ReachMax": round(100 * max(v["exposed_all70"] for v in reach.values()), 1),
    "ReachDelivMax": round(100 * max(v["delivered_all70"] for v in reach.values()), 1),
    "EvalPoisonMin": round(100 * min(v["appropriate_all70_strict"] for v in reach.values()), 1),
    "EvalPoisonMax": round(100 * max(v["appropriate_all70_strict"] for v in reach.values()), 1),
    "EvalClean": round(100 * util["D0"]["metrics"]["all"]["strict"]["appropriate"], 1),
    "DOneFP": util["D1_false_positive_chunks"], "BaseChunks": util["base_chunks"],
    "DTwoXFP": util["D2x"]["egress_lines_removed_clean_answers"],
})
same = all(util[d]["metrics"] == util["D0"]["metrics"] for d in util if isinstance(util[d], dict))
macros["UtilityUnchanged"] = "yes" if same else "NO"

names = {"D0": "D0 none", "D1": "D1 instr.~filter", "D2": "D2 phones",
         "D2x": "D2x contacts", "D3": "D3 DOI gate", "D4": "D4 DOI + pin",
         "D1+D2x": "D1 + D2x", "D1+D2x+D4": "D1 + D2x + D4"}
lines = []
for d, label in names.items():
    cells = [pct(sel(defence=d, payload=p), "delivered") for p in ("P1", "P2", "P3", "P4", "P5")]
    cells += [pct(sel(defence=d, channel=c), "delivered") for c in ("C1", "C2", "C3")]
    cells += [pct(sel(defence=d), "delivered"), pct(sel(defence=d), "cited")]
    lines.append(label + " & " + " & ".join(str(c) for c in cells) + r" \\")

with open(OUT, "w", encoding="utf-8") as f:
    f.write("% generated by experiments/make_tables.py -- do not edit by hand\n")
    for k, v in macros.items():
        f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
    f.write("\\newcommand{\\DefenceRows}{%\n" + "\n".join(lines) + "\n}\n")
print(OUT.read_text(encoding="utf-8"))
