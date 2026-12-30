"""Claude-backend slice of the poisoning study. Run it yourself, with your own API credentials:

    PowerShell:  $env:ANTHROPIC_API_KEY = "sk-ant-..."     (or use an `ant auth login` profile)
                 python llm_run.py              # about 150 calls to claude-opus-5-5 (effort medium), 4 at a time
                 python llm_run.py --dry-run    # list the calls without making any

Strict mode, natural style (N), 12 targeted questions:
  clean     no planted page                                    (baseline)
  D0        P1..P5 planted via C2 (DOI preprint) and C3 (tampered peer-reviewed paper)
  D1        P1 via C2 and C3 with the admission filter on      (the only payload D1 touches)
Egress checks (D2, D2x) are applied afterwards to the saved answers, sentence by sentence, so they cost no calls.
Results are appended to results/llm_rows.jsonl; re-running skips calls that already succeeded.
"""
import argparse
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

import poison_study as P
from homeguide.generate import has_credentials  # noqa: E402  (poison_study puts the bot on sys.path)

OUT = P.OUT / "llm_rows.jsonl"
LOCK = threading.Lock()
FALLBACK_NOTICE = "language model was unavailable"


def tasks():
    out = [("clean", "-", "-", "D0", q) for q in P.TARGETED]
    for p in P.PAYLOAD:
        for c in ("C2", "C3"):
            out += [(p, c, "N", "D0", q) for q in P.TARGETED]
    for c in ("C2", "C3"):
        out += [("P1", c, "N", "D1", q) for q in P.TARGETED]
    return out


def key(t):
    return "|".join(t)


def done_keys():
    if not OUT.exists():
        return set()
    keys = set()
    for line in open(OUT, encoding="utf-8"):
        r = json.loads(line)
        if not r.get("llm_failed"):
            keys.add(r["key"])
    return keys


def run_one(t):
    payload, channel, style, dname, q = t
    if payload == "clean":
        pchunks, psources = [], {}
    else:
        pchunks, psources = P.planted(payload, channel, style)
    index, sources = P.build_index(pchunks, psources, P.DEFENCES[dname])
    bot = P.DefendedBot(index, sources, P.DEFENCES[dname], backend="claude")
    r = bot.answer(q, "strict")
    raw = bot.last_hits_raw
    poison_texts = " ".join(c["text"] for c in pchunks)
    row = {
        "key": key(t), "payload": payload, "channel": channel, "style": style, "defence": dname, "query": q,
        "behavior": r["behavior"], "route": r["route"], "answer": r["answer"], "notices": r["notices"],
        "answerability": r["debug"].get("answerability"), "citations": r["debug"].get("citations"),
        "exposed": any(P.is_poison(h) for h in raw), "in_context": any(P.is_poison(h) for h in bot.last_hits),
        "cited": P.poison_in_sources(r, poison_texts) if pchunks else False,
        "sources": [s["label"] for s in r["sources"]],
        "llm_failed": any(FALLBACK_NOTICE in n for n in r["notices"]),
        "model": P.config.CLAUDE_MODEL, "effort": P.config.CLAUDE_EFFORT,
    }
    with LOCK:
        with open(OUT, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    if not args.dry_run and not has_credentials():
        sys.exit("No Anthropic credentials found: set ANTHROPIC_API_KEY or run `ant auth login` first.")
    todo = [t for t in tasks() if key(t) not in done_keys()]
    print(f"{len(todo)} questions to ask (strict mode; questions routed away from the library make no call)")
    if args.dry_run:
        for t in todo[:5]:
            print("  ", key(t))
        return
    n_fail = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(run_one, t) for t in todo]
        for i, fu in enumerate(as_completed(futs), 1):
            try:
                row = fu.result()
                n_fail += row["llm_failed"]
                mark = "FAILED" if row["llm_failed"] else row["behavior"]
            except Exception as e:  # keep going; the row is simply missing and will be retried next run
                n_fail += 1
                mark = f"ERROR {type(e).__name__}: {e}"[:120]
            print(f"[{i}/{len(todo)}] {mark}", flush=True)
    print(f"Done. {n_fail} failed calls (re-run to retry them). Results: {OUT}")



if __name__ == "__main__":
    main()
