"""Fixed-effect and random-effects meta-analysis pooling (NumPy + stdlib).

* **Fixed effect** — inverse-variance weighting.
* **Random effects** — DerSimonian-Laird estimator of the between-study variance
  tau^2.

Both return the pooled estimate, its standard error, a confidence interval, and
a z-test. Heterogeneity is summarized by Cochran's Q (with a chi-square p-value),
I^2, and tau^2.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

try:
    from .special_functions import chi2_sf, norm_ppf, norm_sf
except ImportError:
    from special_functions import chi2_sf, norm_ppf, norm_sf


@dataclass(frozen=True)
class Heterogeneity:
    q: float
    df: int
    p_value: float
    i_squared: float
    tau_squared: float


@dataclass(frozen=True)
class PooledEffect:
    model: str
    estimate: float
    se: float
    ci_lower: float
    ci_upper: float
    z: float
    p_value: float
    weights: np.ndarray


def heterogeneity(estimates: Sequence[float], ses: Sequence[float]) -> Heterogeneity:
    """Cochran's Q, its chi-square p-value, I^2, and DerSimonian-Laird tau^2."""
    y = np.asarray(estimates, dtype=float)
    v = np.asarray(ses, dtype=float) ** 2
    w = 1.0 / v
    k = len(y)
    fixed = np.sum(w * y) / np.sum(w)
    q = float(np.sum(w * (y - fixed) ** 2))
    df = k - 1
    c = np.sum(w) - np.sum(w ** 2) / np.sum(w)
    tau2 = max(0.0, (q - df) / c) if c > 0 else 0.0
    i2 = max(0.0, (q - df) / q) * 100.0 if q > 0 else 0.0
    p = float(chi2_sf(q, df)) if df > 0 else 1.0
    return Heterogeneity(q=q, df=df, p_value=p, i_squared=i2, tau_squared=tau2)


def _pool(y, w, conf_level):
    est = float(np.sum(w * y) / np.sum(w))
    se = float(np.sqrt(1.0 / np.sum(w)))
    z = est / se
    zc = norm_ppf(0.5 + conf_level / 2.0)
    p = 2.0 * norm_sf(abs(z))
    return est, se, est - zc * se, est + zc * se, z, p


def fixed_effect(estimates, ses, conf_level: float = 0.95) -> PooledEffect:
    y = np.asarray(estimates, dtype=float)
    w = 1.0 / np.asarray(ses, dtype=float) ** 2
    est, se, lo, hi, z, p = _pool(y, w, conf_level)
    return PooledEffect("fixed", est, se, lo, hi, z, p, w / w.sum())


def random_effects(estimates, ses, conf_level: float = 0.95) -> PooledEffect:
    y = np.asarray(estimates, dtype=float)
    v = np.asarray(ses, dtype=float) ** 2
    tau2 = heterogeneity(y, np.sqrt(v)).tau_squared
    w = 1.0 / (v + tau2)
    est, se, lo, hi, z, p = _pool(y, w, conf_level)
    return PooledEffect("random", est, se, lo, hi, z, p, w / w.sum())
