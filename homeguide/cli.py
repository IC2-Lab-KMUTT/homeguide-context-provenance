"""Chat in the terminal.

    python -m homeguide.cli                    # labeled mode
    python -m homeguide.cli --mode strict --debug
Type /mode strict|labeled|open to switch, /quit to exit.
"""
import argparse

from . import config
from .bot import HomeGuideBot


def main():
    ap = argparse.ArgumentParser(description="HomeGuide (terminal)")
    ap.add_argument("--mode", default=config.DEFAULT_MODE, choices=config.MODES)
    ap.add_argument("--backend", default=config.BACKEND, choices=["auto", "extractive", "claude"])
    ap.add_argument("--debug", action="store_true", help="show routing statistics")
    args = ap.parse_args()
    bot, mode, history = HomeGuideBot(backend=args.backend), args.mode, []
    print(f"HomeGuide ({bot.gen.name} backend, {mode} mode). You are chatting with an AI system.")
    while True:
        try:
            msg = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not msg:
            continue
        if msg in ("/quit", "/exit"):
            break
        if msg.startswith("/mode"):
            parts = msg.split()
            if len(parts) == 2 and parts[1] in config.MODES:
                mode = parts[1]
            print(f"(mode: {mode})")
            continue
        r = bot.answer(msg, mode=mode, history=history)
        print(f"\nBot [{r['behavior']}]: {r['answer']}")
        for n in r["notices"]:
            print(f"  ! {n}")
        for s in r["sources"]:
            print(f"  [{s['n']}] {s['label']}  {s['url']}")
        if args.debug:
            print(f"  debug: {r['debug']}")
        history.append({"user": msg, "bot": r["answer"]})


if __name__ == "__main__":
    main()
