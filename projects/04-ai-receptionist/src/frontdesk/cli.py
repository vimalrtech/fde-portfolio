"""CLI: play a scenario transcript, or run the eval."""
from __future__ import annotations

import argparse
import json


def main(argv=None):
    p = argparse.ArgumentParser(prog="frontdesk")
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("demo")
    d.add_argument("--scenario", default="book_appointment")
    sub.add_parser("eval")
    a = p.parse_args(argv)

    if a.cmd == "demo":
        from .simulate import run, suite
        sc = next((s for s in suite() if s.name == a.scenario), None)
        if sc is None:
            print("scenarios:", ", ".join(s.name for s in suite()))
            return
        outcome, transcript = run(sc)
        for t in transcript:
            print(f"{t.speaker:>7}: {t.text}")
        print("\noutcome:", outcome)
    else:
        from .evaluate import evaluate
        print(json.dumps(evaluate(), indent=2))


if __name__ == "__main__":
    main()
