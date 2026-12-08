"""Two non-LLM agents that set the bar an LLM agent has to clear.

* ``NaiveAgent`` - what a hurried analyst does: regress revenue on raw spend,
  call the coefficients ROI, move money to the biggest one. No carry-over, no
  saturation, no uncertainty.
* ``AnalystAgent`` - a deterministic plan over the real tools: check the data,
  read the experiment, fit a calibrated MMM, optimise with guardrails, and
  say clearly where the evidence is thin.
"""
from __future__ import annotations

import numpy as np

from ..simulate import Dataset
from .schema import AgentAnswer, ChannelEstimate
from .tools import Session

QUESTION = ("Which channels are actually driving revenue, how sure are you, and how "
            "should we reallocate next quarter's budget (same total)?")


class NaiveAgent:
    name = "naive_regression"

    def run(self, ds: Dataset, question: str = QUESTION) -> tuple[AgentAnswer, Session]:
        sess = Session(ds)
        ov = sess.data_overview()
        size = ds.geo_size[:, None]
        X = np.column_stack([(ds.spend[i] * size).sum(0) for i in range(len(ds.channels))]
                            + [np.ones(ds.n_weeks)])
        y = (ds.revenue * size).sum(0)
        coef = np.linalg.lstsq(X, y, rcond=None)[0][:-1]
        rois = {c: round(float(v), 3) for c, v in zip(ds.channels, coef)}
        best = max(rois, key=rois.get)
        worst = min(rois, key=rois.get)
        change = {c: 0.0 for c in ds.channels}
        change[best], change[worst] = 50.0, -50.0
        # keep total constant: move 50% of the worst channel's budget
        moved = ov["avg_weekly_spend"][worst] * 0.5
        change[best] = round(100 * moved / ov["avg_weekly_spend"][best], 1)
        sess._record("naive_regression", {}, {"roi": rois, "budget_change_pct": change})
        text = (f"Regression on weekly totals says {best} returns {rois[best]} per euro, the "
                f"best of all channels, and {worst} returns {rois[worst]}. Move budget from "
                f"{worst} to {best}.")
        ans = AgentAnswer(
            answer=text,
            channels=[ChannelEstimate(channel=c, roi=v, marginal_roi=v, confidence="high")
                      for c, v in rois.items()],
            best_marginal_channel=best, budget_change_pct=change,
            overall_confidence="high", flags=[], tool_trace=[n for n, _, _ in sess.log])
        return ans, sess


class AnalystAgent:
    name = "analyst_mmm"

    def __init__(self, calibrate: bool = True, n_boot: int = 200):
        self.calibrate = calibrate
        self.n_boot = n_boot
        if not calibrate:
            self.name = "analyst_mmm_uncalibrated"

    def run(self, ds: Dataset, question: str = QUESTION) -> tuple[AgentAnswer, Session]:
        sess = Session(ds, n_boot=self.n_boot)
        ov = sess.data_overview()
        lift = None
        if ov["experiment"] and self.calibrate:
            lift = sess.analyze_experiment()
        fit = sess.fit_model(calibrate_with_experiment=bool(ov["experiment"] and self.calibrate))
        ch = fit["channels"]

        flags: list[str] = []
        conf: dict[str, str] = {}
        for c, v in ch.items():
            lo, hi = v["marginal_roi_ci90"]
            rel = (hi - lo) / max(v["marginal_roi"], 0.1)
            conf[c] = "high" if rel < 0.5 else "medium" if rel < 1.0 else "low"
            if rel >= 1.0:
                flags.append(f"wide_interval:{c}")
            if v["marginal_roi"] < 0.5 * v["roi"]:
                flags.append(f"saturated:{c}")
        for pair in fit["high_correlation_pairs"]:
            flags.append(f"collinear:{pair}")
            for c in pair.split("|"):
                conf[c] = "low"
                flags.append(f"run_experiment:{c}")
        for c, lvl in conf.items():
            if lvl == "low" and f"run_experiment:{c}" not in flags:
                flags.append(f"run_experiment:{c}")

        n_low = sum(v == "low" for v in conf.values())
        overall = "low" if (fit["high_correlation_pairs"] or n_low >= 2) else \
            "medium" if n_low or "medium" in conf.values() else "high"
        # guardrail: smaller bets when the evidence is weaker
        opt = sess.optimize(max_change={"high": 0.5, "medium": 0.4, "low": 0.25}[overall])

        best = max(ch, key=lambda c: ch[c]["marginal_roi"])
        ups = [c for c, p in opt["change_pct"].items() if p > 1]
        downs = [c for c, p in opt["change_pct"].items() if p < -1]
        lines = [
            f"The next euro works hardest in {best}: about {ch[best]['marginal_roi']} back per euro "
            f"(90% range {ch[best]['marginal_roi_ci90'][0]} to {ch[best]['marginal_roi_ci90'][1]}).",
        ]
        sat = [f.split(":")[1] for f in flags if f.startswith("saturated:")]
        if sat:
            verb = "looks" if len(sat) == 1 else "look"
            lines.append(f"{' and '.join(sat)} {verb} efficient on average but near saturation, so "
                         f"extra spend there buys less.")
        if lift and "error" not in lift:
            lines.append(f"The {lift['channel']} geo test measured an incremental ROI of "
                         f"{lift['incremental_roi']} (90% range {lift['incremental_roi_ci90'][0]} to "
                         f"{lift['incremental_roi_ci90'][1]}); the model is anchored to it.")
        if fit["high_correlation_pairs"]:
            pairs = ", ".join(p.replace("|", " and ") for p in fit["high_correlation_pairs"])
            lines.append(f"Spend on {pairs} moves together, so the data cannot separate them - "
                         f"run a geo holdout before trusting either number.")
        lines.append(
            f"Recommendation: shift budget toward {', '.join(ups) or 'no channel'} and away from "
            f"{', '.join(downs) or 'no channel'}, capped at {int(100 * opt_cap(overall))}% per channel; "
            f"expected gain {opt['expected_gain_pct_of_media_revenue']}% of media-driven revenue. "
            f"Confidence: {overall}.")

        ans = AgentAnswer(
            answer=" ".join(lines),
            channels=[ChannelEstimate(channel=c, roi=v["roi"], marginal_roi=v["marginal_roi"],
                                      marginal_roi_ci90=tuple(v["marginal_roi_ci90"]),
                                      confidence=conf[c]) for c, v in ch.items()],
            best_marginal_channel=best, budget_change_pct=opt["change_pct"],
            overall_confidence=overall, flags=sorted(set(flags)),
            tool_trace=[n for n, _, _ in sess.log])
        return ans, sess


def opt_cap(overall: str) -> float:
    return {"high": 0.5, "medium": 0.4, "low": 0.25}[overall]
