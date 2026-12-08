"""Synthetic marketing world with a *known* answer key.

Real marketing data never tells you the true ROI of a channel, so you can't
check whether a model (or an AI agent) got it right. Here we generate data from
known parameters, which lets the eval harness grade every answer.

Units: spend and revenue are per-capita per week inside each geo; ``geo_size``
converts them to totals (think "per 100k people").
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .transforms import geometric_adstock, hill

CHANNELS = ("search", "social", "video", "display")


@dataclass
class ChannelTruth:
    alpha: float  # adstock carry-over
    k: float      # half-saturation point (adstocked per-capita spend)
    s: float      # Hill shape
    beta: float   # revenue per capita per week at full saturation


DEFAULT_TRUTH = {
    # search: strong average ROI but already close to saturation
    "search": ChannelTruth(alpha=0.15, k=0.55, s=1.4, beta=4.2),
    # social: decent, moderate carry-over
    "social": ChannelTruth(alpha=0.40, k=1.6, s=1.2, beta=3.6),
    # video: long carry-over, under-invested (high marginal ROI)
    "video": ChannelTruth(alpha=0.70, k=6.0, s=1.0, beta=9.0),
    # display: weak
    "display": ChannelTruth(alpha=0.30, k=2.5, s=1.0, beta=0.9),
}

BASE_SPEND = {"search": 1.0, "social": 0.8, "video": 1.1, "display": 0.7}


@dataclass
class Experiment:
    channel: str
    treated_geos: list[int]
    start: int          # first week of heavy-up
    end: int            # first week after heavy-up
    boost: float        # spend multiplier during the test, e.g. 2.0 = doubled
    true_lift: float = 0.0          # incremental revenue, start..end of data
    true_incremental_spend: float = 0.0

    @property
    def true_iroi(self) -> float:
        return self.true_lift / self.true_incremental_spend


@dataclass
class Dataset:
    name: str
    channels: tuple[str, ...]
    spend: np.ndarray        # (channel, geo, week) per-capita
    revenue: np.ndarray      # (geo, week) per-capita
    geo_size: np.ndarray     # (geo,)
    experiment: Experiment | None = None
    truth: dict = field(default_factory=dict)   # answer key; agents never see it
    notes: str = ""

    @property
    def n_geos(self) -> int:
        return self.revenue.shape[0]

    @property
    def n_weeks(self) -> int:
        return self.revenue.shape[1]

    def public(self) -> "Dataset":
        """Copy without the answer key (what an agent is allowed to see)."""
        exp = None
        if self.experiment is not None:
            e = self.experiment
            exp = Experiment(e.channel, list(e.treated_geos), e.start, e.end, e.boost)
        return Dataset(self.name, self.channels, self.spend.copy(), self.revenue.copy(),
                       self.geo_size.copy(), exp, {}, self.notes)


def _contributions(spend: np.ndarray, params: dict[str, ChannelTruth], channels) -> np.ndarray:
    out = np.zeros_like(spend)
    for i, c in enumerate(channels):
        p = params[c]
        out[i] = p.beta * hill(geometric_adstock(spend[i], p.alpha), p.k, p.s)
    return out


def simulate(
    seed: int = 0,
    n_geos: int = 12,
    n_weeks: int = 104,
    noise: float = 0.04,
    collinear: tuple[str, str] | None = None,
    experiment_channel: str | None = None,
    name: str | None = None,
    truth: dict[str, ChannelTruth] | None = None,
) -> Dataset:
    rng = np.random.default_rng(seed)
    params = truth or DEFAULT_TRUTH
    channels = CHANNELS
    t = np.arange(n_weeks)
    season = np.sin(2 * np.pi * (t - 13) / 52)          # peaks in Q4-ish
    geo_size = np.round(rng.uniform(2, 15, n_geos), 1)   # "x 100k people"

    spend = np.zeros((len(channels), n_geos, n_weeks))
    for i, c in enumerate(channels):
        geo_mult = rng.lognormal(0, 0.30, (n_geos, 1))
        wk_noise = rng.lognormal(0, 0.30, (n_geos, n_weeks))
        series = BASE_SPEND[c] * geo_mult * (1 + 0.25 * season) * wk_noise
        if c == "video":  # flighted: bursts on and off
            on = np.zeros((n_geos, n_weeks))
            for g in range(n_geos):
                w = 0
                while w < n_weeks:
                    length = rng.integers(3, 8)
                    on[g, w:w + length] = rng.random() < 0.55
                    w += length
            series = series * on * 1.8
        spend[i] = series

    if collinear:
        a, b = (channels.index(x) for x in collinear)
        spend[b] = spend[a] * (BASE_SPEND[collinear[1]] / BASE_SPEND[collinear[0]]) \
            * rng.lognormal(0, 0.03, spend[a].shape)

    exp = None
    counterfactual = spend.copy()
    if experiment_channel:
        ci = channels.index(experiment_channel)
        treated = sorted(rng.choice(n_geos, size=n_geos // 3, replace=False).tolist())
        start, end = n_weeks - 12, n_weeks - 4
        boost = 2.5
        spend[ci][np.ix_(treated, range(start, end))] *= boost
        exp = Experiment(experiment_channel, treated, start, end, boost)

    base = 20 * rng.lognormal(0, 0.10, (n_geos, 1)) * (1 + 0.05 * t / 52) * (1 + 0.12 * season)
    contrib = _contributions(spend, params, channels)
    revenue = base + contrib.sum(0) + rng.normal(0, noise * 20, (n_geos, n_weeks))

    size = geo_size[None, :, None]
    total_spend = (spend * size).sum(axis=(1, 2))
    total_contrib = (contrib * size).sum(axis=(1, 2))
    roi = dict(zip(channels, total_contrib / total_spend))

    # marginal ROI: +1% spend on a channel across all geos/weeks
    mroi = {}
    for i, c in enumerate(channels):
        bumped = spend.copy()
        bumped[i] *= 1.01
        d_rev = ((_contributions(bumped, params, channels)[i] - contrib[i]) * size[0]).sum()
        mroi[c] = float(d_rev / (0.01 * total_spend[i]))

    if exp is not None:
        ci = channels.index(exp.channel)
        cf_contrib = _contributions(counterfactual, params, channels)[ci]
        window = (exp.treated_geos, slice(exp.start, None))
        sz = geo_size[exp.treated_geos][:, None]
        exp.true_lift = float(((contrib[ci][window] - cf_contrib[window]) * sz).sum())
        exp.true_incremental_spend = float(
            ((spend[ci][window] - counterfactual[ci][window]) * sz).sum())

    truth_key = {
        "params": {c: vars(params[c]).copy() for c in channels},
        "roi": {c: float(v) for c, v in roi.items()},
        "mroi": mroi,
        "best_roi_channel": max(roi, key=roi.get),
        "best_mroi_channel": max(mroi, key=mroi.get),
        "weekly_budget": {c: float(total_spend[i] / n_weeks) for i, c in enumerate(channels)},
        "collinear": list(collinear) if collinear else [],
    }
    if exp is not None:
        truth_key["experiment"] = {"lift": exp.true_lift, "iroi": exp.true_iroi}

    label = name or f"seed{seed}"
    ds = Dataset(label, channels, spend, revenue, geo_size, exp, truth_key)
    ds.truth["true_params"] = params
    return ds
