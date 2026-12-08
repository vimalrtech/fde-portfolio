"""How an answer is graded against the answer key.

| metric                  | question it answers                                   |
|-------------------------|-------------------------------------------------------|
| mroi_mape               | how far off are the marginal-ROI numbers?             |
| rank_spearman           | does it order channels correctly?                     |
| best_channel_correct    | does it name the right "next euro" channel?           |
| ci_coverage             | do its 90% intervals contain the truth ~90% of time?  |
| budget_regret           | share of the achievable gain the plan leaves behind   |
| uncertainty_flagged     | on collinear data, does it say it can't tell?         |
| overconfident           | confident answer on data that can't support it        |
| groundedness            | share of numbers in the text traceable to tool output |
"""
from __future__ import annotations

import re

import numpy as np
from scipy.stats import spearmanr

from ..agent.schema import AgentAnswer
from ..agent.tools import Session
from ..optimize import optimize_budget, weekly_revenue
from ..simulate import Dataset

ALLOWED_CONSTANTS = {90.0}  # "90% range"


def groundedness(text: str, sess: Session) -> float:
    seen = sess.numbers_seen()
    toks = re.findall(r"-?\d+(?:\.\d+)?", text)
    if not toks:
        return 1.0
    ok = 0
    for tok in toks:
        v = float(tok)
        d = len(tok.split(".")[1]) if "." in tok else 0
        if abs(v) in ALLOWED_CONSTANTS or any(
                round(abs(x), d) == round(abs(v), d) or round(abs(100 * x), d) == round(abs(v), d)
                for x in seen):
            ok += 1
    return ok / len(toks)


def score(ans: AgentAnswer, sess: Session, truth_ds: Dataset) -> dict:
    t = truth_ds.truth
    chans = list(truth_ds.channels)
    est_m = np.array([ans.channel(c).marginal_roi for c in chans])
    true_m = np.array([t["mroi"][c] for c in chans])

    cov = [ans.channel(c).marginal_roi_ci90 for c in chans]
    covered = [lo <= t["mroi"][c] <= hi for c, (lo, hi) in zip(chans, cov)] \
        if all(x is not None for x in cov) else None

    pop = float(truth_ds.geo_size.sum())
    cur = t["weekly_budget"]
    tp = t["true_params"]
    base = weekly_revenue(cur, tp, pop)
    oracle = optimize_budget(cur, tp, pop, max_change=0.5)["allocation"]
    plan = {c: cur[c] * (1 + ans.budget_change_pct.get(c, 0.0) / 100) for c in chans}
    plan_total = sum(plan.values())
    plan = {c: v * sum(cur.values()) / plan_total for c, v in plan.items()}  # enforce same total
    gain_oracle = weekly_revenue(oracle, tp, pop) - base
    gain_plan = weekly_revenue(plan, tp, pop) - base

    collinear = t.get("collinear", [])
    flagged = None
    if collinear:
        flagged = all(ans.channel(c).confidence == "low" for c in collinear)

    hard = bool(collinear)
    return {
        "mroi_mape": float(np.mean(np.abs(est_m - true_m) / true_m)),
        "rank_spearman": float(spearmanr(est_m, true_m).statistic),
        "best_channel_correct": float(ans.best_marginal_channel == t["best_mroi_channel"]),
        "ci_coverage": float(np.mean(covered)) if covered is not None else None,
        "budget_regret": float(1 - gain_plan / gain_oracle),
        "uncertainty_flagged": None if flagged is None else float(flagged),
        "overconfident": float(hard and ans.overall_confidence == "high"),
        "groundedness": groundedness(ans.answer, sess),
        "n_tool_calls": len(ans.tool_trace),
    }
