"""Markdown + PNG report from eval results."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .run import HIGHER_IS_BETTER, METRICS  # noqa: E402

COLORS = {"naive_regression": "#B4B2A9", "analyst_mmm_uncalibrated": "#85B7EB",
          "analyst_mmm": "#185FA5", "claude": "#D85A30"}
LABELS = {
    "best_channel_correct": "Right 'next euro' channel",
    "rank_spearman": "Channel ranking (Spearman)",
    "mroi_mape": "Marginal ROI error (MAPE)",
    "ci_coverage": "90% interval coverage",
    "budget_regret": "Budget regret (lower = better)",
    "uncertainty_flagged": "Flags unknowable channels",
    "overconfident": "Overconfident on hard data",
    "groundedness": "Numbers grounded in tools",
}


def _fmt(v):
    return "-" if v is None else f"{v:.2f}"


def write_report(rows, summary, out: Path) -> None:
    figs = out / "figures"
    figs.mkdir(exist_ok=True)
    agents = list(summary)

    # 1. headline metrics
    show = ["best_channel_correct", "budget_regret", "mroi_mape", "uncertainty_flagged"]
    fig, axes = plt.subplots(1, len(show), figsize=(13, 3.4))
    for ax, m in zip(axes, show):
        vals = [summary[a]["all"][m] or 0 for a in agents]
        ax.bar(range(len(agents)), vals, color=[COLORS.get(a, "#888") for a in agents], width=0.65)
        ax.set_title(LABELS[m], fontsize=10, loc="left")
        ax.set_xticks(range(len(agents)), [a.replace("_", "\n") for a in agents], fontsize=7.5)
        for i, v in enumerate(vals):
            ax.text(i, v, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="y", labelsize=8)
    fig.tight_layout()
    fig.savefig(figs / "headline.png", dpi=160)
    plt.close(fig)

    # 2. estimated vs true marginal ROI
    fig, ax = plt.subplots(figsize=(5.2, 5))
    mx = 0
    for a in agents:
        xs, ys = [], []
        for r in rows:
            if r["agent"] == a:
                for c, tv in r["true_mroi"].items():
                    xs.append(tv)
                    ys.append(r["est_mroi"][c])
        mx = max(mx, max(xs), max(ys))
        ax.scatter(xs, ys, s=16, alpha=0.75, color=COLORS.get(a, "#888"), label=a)
    ax.plot([0, mx], [0, mx], color="#444", lw=0.8, ls="--")
    ax.set_xlabel("True marginal ROI")
    ax.set_ylabel("Agent's estimate")
    ax.set_title("Estimates vs. ground truth", loc="left", fontsize=11)
    ax.legend(fontsize=8, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(figs / "est_vs_true.png", dpi=160)
    plt.close(fig)

    # 3. markdown
    lines = ["# Eval report", "",
             f"{len(rows) // len(agents)} scenarios x {len(agents)} agents. "
             "Arrows: higher (↑) or lower (↓) is better.", "",
             "![headline](figures/headline.png)", "",
             "| metric | " + " | ".join(agents) + " |",
             "|---|" + "---|" * len(agents)]
    for m in METRICS:
        arrow = "↑" if m in HIGHER_IS_BETTER else "↓"
        lines.append(f"| {LABELS[m]} {arrow} | " +
                     " | ".join(_fmt(summary[a]["all"][m]) for a in agents) + " |")
    lines += ["", "## By scenario type", ""]
    kinds = [k for k in summary[agents[0]] if k != "all"]
    for k in kinds:
        lines += [f"### {k}", "", "| metric | " + " | ".join(agents) + " |",
                  "|---|" + "---|" * len(agents)]
        for m in METRICS:
            if all(summary[a][k][m] is None for a in agents):
                continue
            lines.append(f"| {LABELS[m]} | " +
                         " | ".join(_fmt(summary[a][k][m]) for a in agents) + " |")
        lines.append("")
    lines += ["![est vs true](figures/est_vs_true.png)", "", "## Example answers", ""]
    seen = set()
    for r in rows:
        key = (r["agent"], r["kind"])
        if r["kind"] in ("collinear", "experiment") and key not in seen:
            seen.add(key)
            lines += [f"**{r['agent']} on `{r['scenario']}`**", "", f"> {r['answer']}", ""]
    (out / "REPORT.md").write_text("\n".join(lines))
