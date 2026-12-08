"""Run agents over the scenario suite and write a report."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from ..agent.agents import AnalystAgent, NaiveAgent
from .metrics import score
from .scenarios import suite

METRICS = ["best_channel_correct", "rank_spearman", "mroi_mape", "ci_coverage",
           "budget_regret", "uncertainty_flagged", "overconfident", "groundedness"]
HIGHER_IS_BETTER = {"best_channel_correct", "rank_spearman", "ci_coverage",
                    "uncertainty_flagged", "groundedness"}


def make_agents(names: list[str], n_boot: int):
    out = []
    for n in names:
        if n == "naive":
            out.append(NaiveAgent())
        elif n == "analyst":
            out.append(AnalystAgent(calibrate=True, n_boot=n_boot))
        elif n == "analyst_uncal":
            out.append(AnalystAgent(calibrate=False, n_boot=n_boot))
        elif n == "claude":
            from ..agent.llm import ClaudeAgent
            out.append(ClaudeAgent(n_boot=n_boot))
        else:
            raise ValueError(n)
    return out


def run(agents=("naive", "analyst_uncal", "analyst"), size="full", n_boot=200,
        out_dir="reports") -> dict:
    rows = []
    for kind, ds in suite(size):
        public = ds.public()
        for agent in make_agents(list(agents), n_boot):
            t0 = time.time()
            ans, sess = agent.run(public)
            m = score(ans, sess, ds)
            m.update(agent=agent.name, scenario=ds.name, kind=kind,
                     seconds=round(time.time() - t0, 2),
                     est_mroi={c.channel: c.marginal_roi for c in ans.channels},
                     true_mroi=ds.truth["mroi"], answer=ans.answer, flags=ans.flags)
            rows.append(m)
            print(f"{agent.name:26s} {ds.name:24s} best={m['best_channel_correct']:.0f} "
                  f"regret={m['budget_regret']:+.2f} grounded={m['groundedness']:.2f}")
    summary = summarize(rows)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "eval_results.json").write_text(json.dumps({"rows": rows, "summary": summary}, indent=1))
    from .report import write_report
    write_report(rows, summary, out)
    return summary


def summarize(rows: list[dict]) -> dict:
    agents = sorted({r["agent"] for r in rows}, key=[r["agent"] for r in rows].index)
    kinds = sorted({r["kind"] for r in rows})
    res: dict = {}
    for a in agents:
        res[a] = {"all": _agg([r for r in rows if r["agent"] == a])}
        for k in kinds:
            res[a][k] = _agg([r for r in rows if r["agent"] == a and r["kind"] == k])
    return res


def _agg(rs: list[dict]) -> dict:
    out = {}
    for m in METRICS:
        vals = [r[m] for r in rs if r[m] is not None]
        out[m] = round(float(np.mean(vals)), 3) if vals else None
    out["n"] = len(rs)
    return out
