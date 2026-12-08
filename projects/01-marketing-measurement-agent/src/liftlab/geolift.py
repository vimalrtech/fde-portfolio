"""Geo-lift test analysis with a synthetic control.

Question: "We doubled video spend in 4 regions for 6 weeks. What did it buy?"

1. Before the test, learn non-negative weights on control geos so their
   weighted revenue tracks the treated geos (the *synthetic control*).
2. After the test starts, the gap between treated and synthetic revenue is
   the lift.
3. Uncertainty comes from **placebo tests in time**: pretend the test started
   on earlier weeks when nothing happened, and see how big a "lift" the same
   procedure finds from noise alone.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import nnls

from .simulate import Dataset


@dataclass
class LiftResult:
    channel: str
    lift: float
    se: float
    ci90: tuple[float, float]
    incremental_spend: float
    iroi: float
    iroi_ci90: tuple[float, float]
    pre_fit_mape: float
    p_value: float

    def summary(self) -> dict:
        return {
            "channel": self.channel,
            "incremental_revenue": round(self.lift, 2),
            "incremental_revenue_ci90": [round(x, 2) for x in self.ci90],
            "incremental_spend": round(self.incremental_spend, 2),
            "incremental_roi": round(self.iroi, 3),
            "incremental_roi_ci90": [round(x, 3) for x in self.iroi_ci90],
            "pre_period_fit_mape": round(self.pre_fit_mape, 4),
            "placebo_p_value": round(self.p_value, 3),
        }


def _synth_gap(treated: np.ndarray, controls: np.ndarray, start: int) -> tuple[np.ndarray, float]:
    """treated: (T,), controls: (n, T) totals. Returns post-start gap series, pre MAPE."""
    A = np.vstack([controls[:, :start], np.ones((1, start))]).T  # intercept via extra column
    w, _ = nnls(A, treated[:start])
    synth = np.vstack([controls, np.ones((1, controls.shape[1]))]).T @ w
    pre_mape = float(np.mean(np.abs(treated[:start] - synth[:start]) / treated[:start]))
    return treated[start:] - synth[start:], pre_mape


def analyze_geolift(ds: Dataset) -> LiftResult:
    e = ds.experiment
    if e is None:
        raise ValueError("dataset has no experiment")
    tot_rev = ds.revenue * ds.geo_size[:, None]
    controls_idx = [g for g in range(ds.n_geos) if g not in e.treated_geos]
    treated = tot_rev[e.treated_geos].sum(0)
    gap, pre_mape = _synth_gap(treated, tot_rev[controls_idx], e.start)
    lift = float(gap.sum())

    # placebo-in-time: pretend the test started at earlier weeks (no real
    # treatment then) and measure the "lift" the method finds from noise alone
    horizon = ds.n_weeks - e.start
    placebo = []
    for fake in range(26, e.start - horizon + 1):
        pg, _ = _synth_gap(treated[: fake + horizon], tot_rev[controls_idx][:, : fake + horizon], fake)
        placebo.append(pg.sum())
    placebo = np.array(placebo)
    se = float(max(np.std(placebo, ddof=1), 1e-9))
    ci = (lift - 1.645 * se, lift + 1.645 * se)
    p = float((np.sum(np.abs(placebo) >= abs(lift)) + 1) / (len(placebo) + 1))

    ci_idx = ds.channels.index(e.channel)
    obs = ds.spend[ci_idx][e.treated_geos][:, e.start:e.end]
    inc_spend = float((obs * (1 - 1 / e.boost) * ds.geo_size[e.treated_geos][:, None]).sum())
    return LiftResult(e.channel, lift, se, ci, inc_spend, lift / inc_spend,
                      (ci[0] / inc_spend, ci[1] / inc_spend), pre_mape, p)
