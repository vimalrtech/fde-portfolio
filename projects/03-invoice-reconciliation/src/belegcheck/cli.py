"""Command line: run the pipeline, print the eval, or write the audit report."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main(argv=None):
    p = argparse.ArgumentParser(prog="belegcheck")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("eval", "report", "demo"):
        sp = sub.add_parser(name)
        sp.add_argument("--n", type=int, default=40)
        sp.add_argument("--seed", type=int, default=0)
        if name == "report":
            sp.add_argument("--out", default="reports/audit.md")

    a = p.parse_args(argv)
    from .generate import generate
    from .pipeline import run
    batch = generate(n=a.n, seed=a.seed)
    res = run(batch)

    if a.cmd == "eval":
        from .metrics import evaluate
        print(json.dumps(evaluate(batch, res), indent=2))
    elif a.cmd == "report":
        from .report import audit_report
        out = Path(a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(audit_report(batch, res))
        print("wrote", out)
    elif a.cmd == "demo":
        from .metrics import evaluate
        from .report import audit_report
        print(audit_report(batch, res)[:1500])
        print("\n--- metrics ---")
        print(json.dumps(evaluate(batch, res), indent=2))


if __name__ == "__main__":
    main()
