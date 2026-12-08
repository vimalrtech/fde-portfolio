"""Score predictions against the test set and build the comparison report.

Scoring, the report table and the chart are pure-Python/matplotlib and run with
no GPU - so the plumbing is testable here, and only the actual model inference
needs Colab. A predictor is any object with ``.predict(list[str]) -> list[str]``
(HFExtractor, AnthropicExtractor, or a stub in tests).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from .data import load_jsonl
from .metrics import RowScore, aggregate, score_row
from .schema import SCALAR_FIELDS, Invoice


def score_predictions(targets: list[Invoice], raw_outputs: list[str]) -> dict:
    scores: list[RowScore] = [score_row(g, o) for g, o in zip(targets, raw_outputs)]
    return aggregate(scores)


def run_model(predictor, test_rows: list[dict]) -> tuple[dict, list[str], float]:
    texts = [r["text"] for r in test_rows]
    targets = [Invoice(**r["target"]) for r in test_rows]
    t0 = time.time()
    raw = predictor.predict(texts)
    elapsed = time.time() - t0
    return score_predictions(targets, raw), raw, round(elapsed, 1)


def evaluate_from_file(data_dir: str | Path, predictions: dict[str, list[str]]) -> dict:
    """predictions: {model_name: [raw_output, ...]} aligned to test.jsonl order."""
    rows = load_jsonl(Path(data_dir) / "test.jsonl")
    targets = [Invoice(**r["target"]) for r in rows]
    return {name: score_predictions(targets, raw) for name, raw in predictions.items()}


# ----------------------------------------------------------------- report ---
HEADLINE = [("record_exact_match", "Record exact match"),
            ("field_accuracy", "Field accuracy"),
            ("json_valid_rate", "Valid JSON"),
            ("line_item_f1", "Line-item F1")]


def write_report(results: dict[str, dict], out_dir: str | Path,
                 costs: dict[str, float] | None = None) -> Path:
    out = Path(out_dir)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    (out / "eval_results.json").write_text(json.dumps(results, indent=2))
    _chart(results, out / "figures" / "headline.png")

    models = list(results)
    lines = ["# Fine-tune eval report", "",
             "Structured invoice extraction, scored against ground truth on the "
             f"held-out test set (n={results[models[0]]['n']}).", "",
             "![headline](figures/headline.png)", "",
             "| Metric | " + " | ".join(models) + " |",
             "|---|" + "---|" * len(models)]
    for key, label in HEADLINE:
        lines.append(f"| {label} | " +
                     " | ".join(f"{results[m][key]:.3f}" for m in models) + " |")
    if costs:
        lines.append("| Cost for test set (USD) | " +
                     " | ".join(f"{costs.get(m, 0):.4f}" if m in costs else "-"
                               for m in models) + " |")
    lines += ["", "## Per-field accuracy", "",
              "| Field | " + " | ".join(models) + " |",
              "|---|" + "---|" * len(models)]
    for f in SCALAR_FIELDS:
        lines.append(f"| {f} | " +
                     " | ".join(f"{results[m]['per_field_accuracy'][f]:.3f}" for m in models)
                     + " |")
    (out / "REPORT.md").write_text("\n".join(lines))
    return out / "REPORT.md"


def _chart(results: dict[str, dict], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    models = list(results)
    colors = ["#B4B2A9", "#185FA5", "#D85A30", "#4C9A6A"]
    fig, axes = plt.subplots(1, len(HEADLINE), figsize=(13, 3.4))
    for ax, (key, label) in zip(axes, HEADLINE):
        vals = [results[m][key] for m in models]
        ax.bar(range(len(models)), vals,
               color=[colors[i % len(colors)] for i in range(len(models))], width=0.6)
        ax.set_title(label, fontsize=10, loc="left")
        ax.set_ylim(0, 1)
        ax.set_xticks(range(len(models)), [m.replace("_", "\n") for m in models], fontsize=7.5)
        for i, v in enumerate(vals):
            ax.text(i, v, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="y", labelsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
