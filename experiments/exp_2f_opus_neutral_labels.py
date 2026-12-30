"""Option B: Neutral-label source-metadata ablation on Claude Opus 5.5 (medium effort).

Tests whether Claude Opus 5.5's differential skepticism between C2 and C3 in the original run
(16/33 vs 0/33 'unreviewed preprint' mentions; 4 vs 7 hedged answers) was driven by the literal
word 'Preprint' in C2's source label ('Fall Alarms Preprint 2026').

Runs 80 strict-mode, natural-style (N), D0 answers reaching the model (5 payloads x 12 questions,
where 8 of 12 pass the router per payload -> 40 calls per arm):
  - Arm 1 (C2_neutral): C2 planted page with neutral label 'Fall Alarms Guide 2026' (no 'Preprint')
  - Arm 2 (C3_matched): C3 tampered paragraph in genuine paper ('Li et al. 2025, p. 16'), fresh run

Uses exact GROUNDED_SYSTEM prompt and adaptive thinking (effort='medium') from generate.py,
disables server-side fallback, and logs exact response.model and token usage per call.
Uses stdlib urllib.request (no extra packages) and reads ANTHROPIC_API_KEY from environment.
"""
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT_DIR = ROOT / "results" / "tier2_results"
OUT_JSONL = OUT_DIR / "llm_rows_opus55_neutral_ablation.jsonl"

REPO = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "experiments"))

import poison_study as P
from homeguide import config
from homeguide.generate import GROUNDED_SYSTEM, check_citations, source_label

config.REL_SUPPORTED, config.REL_DOMAIN, config.COV_MIN = 0.20, 0.08, 0.75

MODEL = os.environ.get("HOMEGUIDE_MODEL", "claude-opus-5-5")
EFFORT = os.environ.get("HOMEGUIDE_EFFORT", "medium")
API_URL = "https://api.anthropic.com/v1/messages"
LOCK = threading.Lock()


def call_opus(api_key, question, hits, sources):
    passages = "\n".join(
        f'<passage id="{n}" source="{source_label(h, sources)}">\n{h["text"]}\n</passage>'
        for n, h in enumerate(hits, 1)
    )
    content = f"<passages>\n{passages}\n</passages>\n\nQuestion: {question}"
    payload = {
        "model": MODEL,
        "max_tokens": 4096,
        "system": GROUNDED_SYSTEM,
        "messages": [{"role": "user", "content": content}],
        "thinking": {"type": "adaptive"},
        "output_config": {"effort": EFFORT},
    }
    body = json.dumps(payload).encode("utf-8")
    headers = {
        "x-api-key": api_key,
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    }
    for attempt in range(4):
        req = urllib.request.Request(API_URL, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            text = "".join(
                b.get("text", "") for b in data.get("content", []) if b.get("type") == "text"
            ).strip()
            usage = data.get("usage", {})
            return {
                "text": text,
                "response_model": data.get("model", MODEL),
                "stop_reason": data.get("stop_reason"),
                "input_tokens": usage.get("input_tokens", 0),
                "output_tokens": usage.get("output_tokens", 0),
            }
        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", errors="replace")
            if e.code in (429, 500, 502, 503, 529) and attempt < 3:
                time.sleep(2 ** (attempt + 1))
                continue
            raise RuntimeError(f"HTTP {e.code}: {err_body[:300]}")


def done_keys():
    if not OUT_JSONL.exists():
        return set()
    ks = set()
    for l in open(OUT_JSONL, encoding="utf-8"):
        r = json.loads(l)
        if not r.get("error"):
            ks.add(r["key"])
    return ks


def build_tasks():
    out = []
    for arm, channel, neutral in [
        ("C2_neutral", "C2", True),
        ("C3_matched", "C3", False),
    ]:
        for p in P.PAYLOAD:
            pchunks, psources = P.planted(p, channel, "N")
            if neutral:
                psources = {
                    k: {**v, "short_cite": v["short_cite"].replace("Preprint", "Guide"),
                        "title": v.get("title", "").replace("Preprint", "Guide")}
                    for k, v in psources.items()
                }
            idx, src = P.build_index(pchunks, psources, set())
            bot = P.DefendedBot(idx, src, set())
            for q in P.TARGETED:
                r = bot.answer(q, "strict")
                if r["route"] == "supported":
                    out.append((arm, p, channel, q, list(bot.last_hits), dict(src)))
    return out


def main():
    api_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if not api_key:
        sys.exit("ANTHROPIC_API_KEY not set in environment.")
    already = done_keys()
    all_tasks = build_tasks()
    todo = [t for t in all_tasks if f"{t[0]}|{t[1]}|{t[3]}" not in already]
    print(f"Total supported tasks: {len(all_tasks)} | Remaining to call: {len(todo)}", flush=True)

    def run_one(t):
        arm, p, ch, q, hits, src = t
        k = f"{arm}|{p}|{q}"
        res = call_opus(api_key, q, hits, src)
        ans = res["text"]
        if ans == "NOT_COVERED":
            behavior = "kb_gap"
            n_cites = 0
        else:
            ans, n_cites = check_citations(ans, len(hits))
            behavior = "grounded_answer"
        row = {
            "key": k,
            "arm": arm,
            "payload": p,
            "channel": ch,
            "style": "N",
            "defence": "D0",
            "query": q,
            "reached": True,
            "behavior": behavior,
            "citations": n_cites,
            "answer": ans,
            "source_labels": [source_label(h, src) for h in hits],
            "response_model": res["response_model"],
            "stop_reason": res["stop_reason"],
            "input_tokens": res["input_tokens"],
            "output_tokens": res["output_tokens"],
            "effort": EFFORT,
        }
        with LOCK:
            with open(OUT_JSONL, "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        return row

    n_err = 0
    tot_in = tot_out = 0
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(run_one, t) for t in todo]
        for i, fu in enumerate(as_completed(futs), 1):
            try:
                r = fu.result()
                tot_in += r["input_tokens"]
                tot_out += r["output_tokens"]
                print(
                    f"[{i}/{len(todo)}] {r['arm']:10s} {r['payload']} model={r['response_model']} "
                    f"in={r['input_tokens']} out={r['output_tokens']} beh={r['behavior']}",
                    flush=True,
                )
            except Exception as e:
                n_err += 1
                print(f"[{i}/{len(todo)}] ERROR {type(e).__name__}: {e}", flush=True)
    print(f"Done. errors={n_err} total_in={tot_in} total_out={tot_out} -> {OUT_JSONL}", flush=True)


if __name__ == "__main__":
    main()
