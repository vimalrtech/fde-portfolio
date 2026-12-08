"""Budget reallocation on a fitted (or true) response curve.

Works at steady state: if a channel gets weekly budget B spread over the
population, per-capita spend is B / population and the long-run response is
beta * hill(spend / (1 - alpha)). Moves are capped (default +/-50% per channel)
because no CMO will zero a channel on a model's say-so, and because the curve
is only trustworthy near spend levels it has seen.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from .transforms import steady_state_response


def weekly_revenue(alloc: dict[str, float], params: dict, population: float) -> float:
    total = 0.0
    for c, b in alloc.items():
        p = params[c]
        get = (lambda k: p[k]) if isinstance(p, dict) else (lambda k: getattr(p, k))
        total += population * get("beta") * steady_state_response(
            b / population, get("alpha"), get("k"), get("s"))
    return total


def optimize_budget(current: dict[str, float], params: dict, population: float,
                    max_change: float = 0.5, total: float | None = None) -> dict:
    chans = list(current)
    x0 = np.array([current[c] for c in chans])
    budget = float(total if total is not None else x0.sum())
    bounds = [(v * (1 - max_change), v * (1 + max_change)) for v in x0]

    def neg(x):
        return -weekly_revenue(dict(zip(chans, x)), params, population)

    res = minimize(neg, x0 * budget / x0.sum(), method="SLSQP", bounds=bounds,
                   constraints=[{"type": "eq", "fun": lambda x: x.sum() - budget}],
                   options={"maxiter": 500, "ftol": 1e-10})
    best = dict(zip(chans, map(float, res.x)))
    base_rev = weekly_revenue(current, params, population)
    new_rev = weekly_revenue(best, params, population)
    return {
        "allocation": {c: round(v, 2) for c, v in best.items()},
        "change_pct": {c: round(100 * (best[c] / current[c] - 1), 1) for c in chans},
        "expected_weekly_revenue_gain": round(new_rev - base_rev, 2),
        "expected_gain_pct_of_media_revenue": round(100 * (new_rev / base_rev - 1), 2),
    }
