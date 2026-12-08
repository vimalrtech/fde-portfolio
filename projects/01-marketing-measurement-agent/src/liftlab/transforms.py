"""Media transforms shared by the simulator and the model.

Two ideas carry most of marketing mix modelling:

* **Adstock** - advertising keeps working after the week it runs. Geometric
  adstock carries a fraction ``alpha`` of last week's effect into this week.
* **Saturation** - the 10th euro into a channel buys less than the 1st. A Hill
  curve maps (adstocked) spend to a 0..1 response with half-saturation point
  ``k`` and shape ``s``.
"""
from __future__ import annotations

import numpy as np


def geometric_adstock(x: np.ndarray, alpha: float) -> np.ndarray:
    """Carry-over along the last axis (time). Works on 1-D or 2-D (geo x time)."""
    x = np.asarray(x, dtype=float)
    out = np.empty_like(x)
    carry = np.zeros(x.shape[:-1])
    for t in range(x.shape[-1]):
        carry = x[..., t] + alpha * carry
        out[..., t] = carry
    return out


def hill(x: np.ndarray, k: float, s: float) -> np.ndarray:
    """Hill saturation: 0 at x=0, 0.5 at x=k, approaches 1 as x grows."""
    x = np.clip(np.asarray(x, dtype=float), 0.0, None)
    xs = np.power(x, s)
    return xs / (xs + k**s)


def steady_state_response(weekly_spend: float, alpha: float, k: float, s: float) -> float:
    """Long-run weekly response (0..1) if ``weekly_spend`` is held constant."""
    return float(hill(np.array(weekly_spend / (1.0 - alpha)), k, s))
