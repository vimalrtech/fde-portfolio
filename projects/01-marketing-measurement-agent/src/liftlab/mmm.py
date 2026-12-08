"""A small, honest marketing mix model.

Design choices (and why):

* **Non-linear part by grid search, linear part by bounded least squares.**
  Adstock decay and saturation are searched on a grid per channel (coordinate
  descent); given those, channel effects are solved exactly with non-negative
  coefficients. Fast, deterministic, easy to explain in an interview.
* **Uncertainty by moving-block bootstrap over weeks.** Blocks keep the
  autocorrelation that adstock creates. Transform parameters are held fixed in
  the bootstrap, so intervals are a little too narrow; the eval harness
  measures exactly how narrow (CI coverage).
* **Optional experiment calibration.** A geo-lift result is added as one extra
  weighted observation: "the channel's predicted lift in the test geos should
  equal the measured lift". Weighted by the test's own standard error, this is
  the least-squares cousin of using a lift test as a Bayesian prior.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import lsq_linear

from .simulate import Dataset
from .transforms import geometric_adstock, hill

ALPHA_GRID = np.round(np.arange(0.0, 0.85, 0.1), 2)
K_MULT_GRID = (0.25, 0.5, 1.0, 2.0, 4.0)
S_GRID = (1.0, 1.5)


@dataclass
class ChannelFit:
    alpha: float
    k: float
    s: float
    beta: float


@dataclass
class MMMResult:
    channels: tuple[str, ...]
    params: dict[str, ChannelFit]
    roi: dict[str, float]
    roi_ci: dict[str, tuple[float, float]]
    mroi: dict[str, float]
    mroi_ci: dict[str, tuple[float, float]]
    r2: float
    mape: float
    feature_corr: dict[str, float]          # "a|b" -> correlation of media features
    calibrated_with: str | None = None
    diagnostics: dict = field(default_factory=dict)

    def summary(self) -> dict:
        return {
            "channels": {
                c: {
                    "roi": round(self.roi[c], 3),
                    "roi_ci90": [round(x, 3) for x in self.roi_ci[c]],
                    "marginal_roi": round(self.mroi[c], 3),
                    "marginal_roi_ci90": [round(x, 3) for x in self.mroi_ci[c]],
                    "adstock_alpha": self.params[c].alpha,
                }
                for c in self.channels
            },
            "fit": {"r2": round(self.r2, 4), "mape": round(self.mape, 4)},
            "high_correlation_pairs": {k: round(v, 3) for k, v in self.feature_corr.items()
                                       if abs(v) > 0.85},
            "calibrated_with": self.calibrated_with,
        }


# ---------------------------------------------------------------- design ---
def _controls(ds: Dataset) -> np.ndarray:
    G, T = ds.n_geos, ds.n_weeks
    t = np.arange(T)
    cols = []
    for g in range(G):                         # geo intercepts
        m = np.zeros((G, T))
        m[g] = 1.0
        cols.append(m.ravel())
    cols.append(np.tile(t / 52.0, G))         # trend
    for h in (1, 2):                           # yearly seasonality
        cols.append(np.tile(np.sin(2 * np.pi * h * t / 52), G))
        cols.append(np.tile(np.cos(2 * np.pi * h * t / 52), G))
    return np.column_stack(cols)


def _feature(spend_c: np.ndarray, alpha: float, k: float, s: float) -> np.ndarray:
    return hill(geometric_adstock(spend_c, alpha), k, s)


def _k_scale(spend_c: np.ndarray) -> float:
    pos = spend_c[spend_c > 0]
    return float(np.median(pos)) if pos.size else 1.0


@dataclass
class _Calib:
    channel: str
    lift: float
    se: float


def _calib_row(ds: Dataset, ci: int, a: float, k: float, s: float) -> float:
    """Model-implied lift per unit beta in the experiment (treated geos, start..end)."""
    e = ds.experiment
    obs = ds.spend[ci][e.treated_geos]
    cf = obs.copy()
    cf[:, e.start:e.end] /= e.boost
    diff = _feature(obs, a, k, s) - _feature(cf, a, k, s)
    return float((diff[:, e.start:] * ds.geo_size[e.treated_geos][:, None]).sum())


def _solve(X, y, n_media, w=None):
    lb = np.r_[np.zeros(n_media), np.full(X.shape[1] - n_media, -np.inf)]
    ub = np.full(X.shape[1], np.inf)
    if w is not None:
        X, y = X * w[:, None], y * w
    return lsq_linear(X, y, bounds=(lb, ub), method="bvls").x


# ------------------------------------------------------------------- fit ---
def fit_mmm(ds: Dataset, calibration: dict | None = None, n_boot: int = 200,
            seed: int = 0, passes: int = 3, refit_transforms: int = 30) -> MMMResult:
    """Fit the MMM. ``calibration`` = {"channel", "lift", "se"} from a geo test.

    ``refit_transforms``: number of extra bootstrap fits that re-run the
    adstock/saturation grid search on resampled weeks. Their transform choices
    are mixed into the linear bootstrap so intervals reflect curve uncertainty,
    not just coefficient noise.
    """
    point = _fit_core(ds, calibration, passes)
    if not refit_transforms:
        return _finish(ds, point, calibration, n_boot, seed, alt_transforms=None)
    rng = np.random.default_rng(seed + 1)
    alts = []
    T = ds.n_weeks
    block = 8
    for _ in range(refit_transforms):
        starts = rng.integers(0, T - block + 1, int(np.ceil(T / block)))
        weeks = np.concatenate([np.arange(s0, s0 + block) for s0 in starts])[:T]
        alts.append(_fit_core(ds, calibration, passes=1, weeks=weeks, init=point["cur"])["cur"])
    return _finish(ds, point, calibration, n_boot, seed, alt_transforms=alts)


def _rows(ds: Dataset, weeks):
    """Row indices of the (geo, week) panel for a resampled list of weeks."""
    if weeks is None:
        return None
    return (np.arange(ds.n_geos)[:, None] * ds.n_weeks + np.asarray(weeks)[None, :]).ravel()


def _fit_core(ds: Dataset, calibration, passes, weeks=None, init=None) -> dict:
    C = len(ds.channels)
    rows = _rows(ds, weeks)
    y_full = ds.revenue.ravel()
    Z_full = _controls(ds)
    y = y_full if rows is None else y_full[rows]
    Z = Z_full if rows is None else Z_full[rows]
    kscale = [_k_scale(ds.spend[i]) for i in range(C)]
    cal = _Calib(**calibration) if calibration else None
    cal_ci = ds.channels.index(cal.channel) if cal else None

    cur = list(init) if init else [(0.3, 1.0 * kscale[i], 1.0) for i in range(C)]
    feats = [_feature(ds.spend[i], *cur[i]).ravel() for i in range(C)]
    sub = (lambda f: f) if rows is None else (lambda f: f[rows])

    X0 = np.column_stack([sub(f) for f in feats] + [Z])
    sigma = float(np.std(y - X0 @ _solve(X0, y, C)))

    def sse(fs, cal_val):
        X = np.column_stack([sub(f) for f in fs] + [Z])
        yy, w = y, None
        if cal is not None:
            row = np.zeros(X.shape[1])
            row[cal_ci] = cal_val
            X = np.vstack([X, row])
            yy = np.r_[y, cal.lift]
            w = np.r_[np.ones(len(y)), sigma / cal.se]
        coef = _solve(X, yy, C, w)
        r = (yy - X @ coef) * (w if w is not None else 1.0)
        return float(r @ r), coef

    cal_val = _calib_row(ds, cal_ci, *cur[cal_ci]) if cal else 0.0
    best, coef = sse(feats, cal_val)
    for _ in range(passes):
        for i in range(C):
            for a in ALPHA_GRID:
                for km in K_MULT_GRID:
                    for s in S_GRID:
                        cand = (float(a), km * kscale[i], s)
                        trial = feats.copy()
                        trial[i] = _feature(ds.spend[i], *cand).ravel()
                        tv = _calib_row(ds, i, *cand) if (cal and i == cal_ci) else cal_val
                        val, cf = sse(trial, tv)
                        if val < best - 1e-9:
                            best, coef, feats, cal_val = val, cf, trial, tv
                            cur[i] = cand
    return {"cur": cur, "coef": coef, "feats": feats, "cal_val": cal_val, "sigma": sigma}


def _finish(ds: Dataset, point: dict, calibration, n_boot, seed, alt_transforms) -> MMMResult:
    C = len(ds.channels)
    G, T = ds.n_geos, ds.n_weeks
    y = ds.revenue.ravel()
    Z = _controls(ds)
    cal = _Calib(**calibration) if calibration else None
    cal_ci = ds.channels.index(cal.channel) if cal else None
    size = ds.geo_size[:, None]
    spend_tot = np.array([(ds.spend[i] * size).sum() for i in range(C)])

    def pieces(cur):
        F = np.stack([_feature(ds.spend[i], *cur[i]) for i in range(C)])
        Fb = np.stack([_feature(ds.spend[i] * 1.01, *cur[i]) for i in range(C)])
        unit_c = np.array([(F[i] * size).sum() for i in range(C)])
        unit_m = np.array([((Fb[i] - F[i]) * size).sum() for i in range(C)])
        X = np.column_stack([F[i].ravel() for i in range(C)] + [Z])
        cv = _calib_row(ds, cal_ci, *cur[cal_ci]) if cal else 0.0
        return X, unit_c, unit_m, cv

    cur, coef = point["cur"], point["coef"]
    X, unit_c, unit_m, _ = pieces(cur)
    pred = X @ coef
    r2 = 1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2)
    mape = float(np.mean(np.abs((y - pred) / y)))
    roi_pt = coef[:C] * unit_c / spend_tot
    mroi_pt = coef[:C] * unit_m / (0.01 * spend_tot)

    variants = [pieces(c) for c in alt_transforms] if alt_transforms else [pieces(cur)]
    rng = np.random.default_rng(seed)
    block = 8
    n_blocks = int(np.ceil(T / block))
    yg = y.reshape(G, T)
    sigma = point["sigma"]
    dr, dm = [], []
    for b in range(n_boot):
        Xv, uc, um, cv = variants[b % len(variants)]
        starts = rng.integers(0, T - block + 1, n_blocks)
        weeks = np.concatenate([np.arange(s0, s0 + block) for s0 in starts])[:T]
        Xb = Xv.reshape(G, T, -1)[:, weeks].reshape(G * T, -1)
        yb = yg[:, weeks].ravel()
        w = None
        if cal is not None:
            row = np.zeros(Xb.shape[1])
            row[cal_ci] = cv
            Xb = np.vstack([Xb, row])
            yb = np.r_[yb, rng.normal(cal.lift, cal.se)]
            w = np.r_[np.ones(G * T), sigma / cal.se]
        cb = _solve(Xb, yb, C, w)
        dr.append(cb[:C] * uc / spend_tot)
        dm.append(cb[:C] * um / (0.01 * spend_tot))
    dr, dm = np.array(dr), np.array(dm)

    def q(d, i):
        return (float(np.quantile(d[:, i], 0.05)), float(np.quantile(d[:, i], 0.95)))

    corr = np.corrcoef(X[:, :C].T)
    pairs = {f"{ds.channels[i]}|{ds.channels[j]}": float(corr[i, j])
             for i in range(C) for j in range(i + 1, C)}
    return MMMResult(
        channels=ds.channels,
        params={c: ChannelFit(cur[i][0], cur[i][1], cur[i][2], float(coef[i]))
                for i, c in enumerate(ds.channels)},
        roi={c: float(roi_pt[i]) for i, c in enumerate(ds.channels)},
        roi_ci={c: q(dr, i) for i, c in enumerate(ds.channels)},
        mroi={c: float(mroi_pt[i]) for i, c in enumerate(ds.channels)},
        mroi_ci={c: q(dm, i) for i, c in enumerate(ds.channels)},
        r2=float(r2), mape=mape, feature_corr=pairs,
        calibrated_with=cal.channel if cal else None,
        diagnostics={"sigma": float(np.std(y - pred))},
    )
