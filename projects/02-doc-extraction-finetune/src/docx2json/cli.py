"""Command line: gen-data, selfcheck (no GPU), train, eval, report.

Typical Colab run:
    docx2json gen-data
    docx2json eval --model base          # the 'before' number
    docx2json train
    docx2json eval --model finetuned --adapter artifacts/adapter --with-api
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main(argv=None):
    p = argparse.ArgumentParser(prog="docx2json")
    sub = p.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("gen-data", help="generate train/val/test jsonl")
    g.add_argument("--out", default="data")
    g.add_argument("--n-train", type=int, default=500)
    g.add_argument("--n-test", type=int, default=150)

    sc = sub.add_parser("selfcheck", help="score gold-as-prediction (no GPU) to prove plumbing")
    sc.add_argument("--data", default="data")

    t = sub.add_parser("train", help="LoRA SFT (GPU)")
    t.add_argument("--base-model", default="Qwen/Qwen2.5-1.5B-Instruct")
    t.add_argument("--data", default="data")
    t.add_argument("--out", default="artifacts/adapter")
    t.add_argument("--epochs", type=float, default=2.0)

    e = sub.add_parser("eval", help="run a model over the test set and score it (GPU)")
    e.add_argument("--base-model", default="Qwen/Qwen2.5-1.5B-Instruct")
    e.add_argument("--model", choices=["base", "finetuned"], default="base")
    e.add_argument("--adapter", default=None)
    e.add_argument("--data", default="data")
    e.add_argument("--out", default="reports")
    e.add_argument("--with-api", action="store_true", help="also run a frontier API baseline")
    e.add_argument("--limit", type=int, default=None)

    a = p.parse_args(argv)

    if a.cmd == "gen-data":
        from .data import build
        paths = build(a.out, n_train=a.n_train, n_test=a.n_test)
        print({k: str(v) for k, v in paths.items()})
        return

    if a.cmd == "selfcheck":
        from .data import load_jsonl
        from .evaluate import score_predictions
        from .schema import Invoice
        rows = load_jsonl(Path(a.data) / "test.jsonl")
        targets = [Invoice(**r["target"]) for r in rows]
        gold = [r["completion"] for r in rows]
        empty = ["" for _ in rows]
        print("gold-as-prediction:", json.dumps(score_predictions(targets, gold), indent=1))
        print("empty-as-prediction:", json.dumps(score_predictions(targets, empty), indent=1))
        return

    if a.cmd == "train":
        from .train import TrainConfig, train
        out = train(TrainConfig(base_model=a.base_model, data_dir=a.data,
                                output_dir=a.out, epochs=a.epochs))
        print("adapter saved to", out)
        return

    if a.cmd == "eval":
        from .data import load_jsonl
        from .evaluate import run_model, write_report
        from .infer import HFExtractor
        rows = load_jsonl(Path(a.data) / "test.jsonl")
        if a.limit:
            rows = rows[:a.limit]
        name = "finetuned" if a.model == "finetuned" else "base"
        predictor = HFExtractor(a.base_model, adapter_dir=a.adapter if a.model == "finetuned" else None)
        agg, raw, secs = run_model(predictor, rows)
        results = {name: agg}
        costs: dict[str, float] = {}
        print(f"{name}: {json.dumps(agg, indent=1)}  ({secs}s)")

        if a.with_api:
            from . import api_baseline as ab
            if ab.available():
                api = ab.AnthropicExtractor()
                agg_api, _, _ = run_model(api, rows)
                results[api.model.replace("-", "_")] = agg_api
                costs[api.model.replace("-", "_")] = api.cost_usd()
                print("api:", json.dumps(agg_api, indent=1), "cost", api.cost_usd())
            else:
                print("--with-api set but no SDK/key; skipping frontier baseline")

        path = write_report(results, a.out, costs=costs or None)
        print("report:", path)
        return


if __name__ == "__main__":
    main()
