"""Tools the agent can call. Same functions back the rules agent and the LLM.

Each tool returns small JSON-able dicts: an LLM reads them, and the
groundedness eval checks that every number in the final answer came from here.
"""
from __future__ import annotations

import json
from typing import Any, Callable

import numpy as np

from ..geolift import analyze_geolift
from ..mmm import fit_mmm
from ..optimize import optimize_budget
from ..simulate import Dataset


class Session:
    """Holds the customer's data and every tool output (the audit log)."""

    def __init__(self, ds: Dataset, n_boot: int = 200):
        self.ds = ds
        self.n_boot = n_boot
        self.log: list[tuple[str, dict, Any]] = []
        self._mmm = None
        self._lift = None

    # -- tools ---------------------------------------------------------------
    def data_overview(self) -> dict:
        ds = self.ds
        size = ds.geo_size[:, None]
        weekly = {c: round(float((ds.spend[i] * size).sum() / ds.n_weeks), 2)
                  for i, c in enumerate(ds.channels)}
        out = {
            "weeks": ds.n_weeks, "geos": ds.n_geos,
            "population": round(float(ds.geo_size.sum()), 1),
            "avg_weekly_spend": weekly,
            "avg_weekly_revenue": round(float((ds.revenue * size).sum() / ds.n_weeks), 2),
            "experiment": None,
        }
        if ds.experiment:
            e = ds.experiment
            out["experiment"] = {"channel": e.channel, "treated_geos": e.treated_geos,
                                 "start_week": e.start, "end_week": e.end, "spend_multiplier": e.boost}
        return self._record("data_overview", {}, out)

    def analyze_experiment(self) -> dict:
        if self.ds.experiment is None:
            return self._record("analyze_experiment", {}, {"error": "no experiment in data"})
        self._lift = analyze_geolift(self.ds)
        return self._record("analyze_experiment", {}, self._lift.summary())

    def fit_model(self, calibrate_with_experiment: bool = False) -> dict:
        cal = None
        if calibrate_with_experiment:
            if self._lift is None:
                self.analyze_experiment()
            if self._lift is not None:
                cal = {"channel": self._lift.channel, "lift": self._lift.lift, "se": self._lift.se}
        self._mmm = fit_mmm(self.ds, calibration=cal, n_boot=self.n_boot)
        return self._record("fit_model", {"calibrate_with_experiment": calibrate_with_experiment},
                            self._mmm.summary())

    def optimize(self, max_change: float = 0.5) -> dict:
        if self._mmm is None:
            self.fit_model()
        ov = self.data_overview()
        out = optimize_budget(ov["avg_weekly_spend"], self._mmm.params, ov["population"], max_change)
        return self._record("optimize", {"max_change": max_change}, out)

    # -- plumbing ------------------------------------------------------------
    def _record(self, name, args, out):
        self.log.append((name, args, out))
        return out

    def numbers_seen(self) -> list[float]:
        nums: list[float] = []

        def walk(x):
            if isinstance(x, bool):
                return
            if isinstance(x, (int, float, np.floating)):
                nums.append(float(x))
            elif isinstance(x, dict):
                for v in x.values():
                    walk(v)
            elif isinstance(x, (list, tuple)):
                for v in x:
                    walk(v)
        for _, _, out in self.log:
            walk(out)
        return nums

    def registry(self) -> dict[str, Callable[..., dict]]:
        return {"data_overview": self.data_overview, "analyze_experiment": self.analyze_experiment,
                "fit_model": self.fit_model, "optimize": self.optimize}


TOOL_SPECS = [
    {"name": "data_overview",
     "description": "Size of the dataset, average weekly spend per channel, population, and any geo experiment that was run.",
     "input_schema": {"type": "object", "properties": {}}},
    {"name": "analyze_experiment",
     "description": "Analyse the geo-lift experiment with a synthetic control. Returns incremental revenue, incremental ROI and 90% intervals.",
     "input_schema": {"type": "object", "properties": {}}},
    {"name": "fit_model",
     "description": "Fit the marketing mix model. Returns ROI and marginal ROI per channel with 90% intervals, fit quality, and highly correlated channel pairs. Set calibrate_with_experiment=true to anchor the model to the experiment.",
     "input_schema": {"type": "object", "properties": {
         "calibrate_with_experiment": {"type": "boolean"}}}},
    {"name": "optimize",
     "description": "Recommend a weekly budget reallocation (same total) using the fitted model. Each channel may move by at most max_change (default 0.5 = 50%).",
     "input_schema": {"type": "object", "properties": {"max_change": {"type": "number"}}}},
]


def dumps(x) -> str:
    return json.dumps(x, default=float)
