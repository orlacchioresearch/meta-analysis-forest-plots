"""Per-study effect sizes for meta-analysis (NumPy + stdlib).

* Binary outcomes -> log odds ratio and log risk ratio from a 2x2 table, with
  a Haldane-Anscombe 0.5 continuity correction when a cell is zero.
* Continuous outcomes -> standardized mean difference (Hedges' g) with the
  small-sample bias correction.

Each returns the effect on its analysis scale (log for ratios) and its standard
error, which is what the pooling routines consume.
"""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class EffectSize:
    estimate: float       # on the analysis scale (log OR / log RR / SMD)
    se: float
    label: str


def log_odds_ratio(events_t, n_t, events_c, n_c) -> EffectSize:
    """Log odds ratio and its SE from treatment/control event counts."""
    a, b = events_t, n_t - events_t
    c, d = events_c, n_c - events_c
    if min(a, b, c, d) == 0:                          # continuity correction
        a, b, c, d = a + 0.5, b + 0.5, c + 0.5, d + 0.5
    log_or = math.log((a * d) / (b * c))
    se = math.sqrt(1 / a + 1 / b + 1 / c + 1 / d)
    return EffectSize(log_or, se, "log OR")


def log_risk_ratio(events_t, n_t, events_c, n_c) -> EffectSize:
    """Log risk ratio and its SE."""
    a, c = events_t, events_c
    if a == 0 or c == 0:
        a, c = a + 0.5, c + 0.5
        n_t, n_c = n_t + 1, n_c + 1
    rr = (a / n_t) / (c / n_c)
    se = math.sqrt(1 / a - 1 / n_t + 1 / c - 1 / n_c)
    return EffectSize(math.log(rr), se, "log RR")


def hedges_g(mean_t, sd_t, n_t, mean_c, sd_c, n_c) -> EffectSize:
    """Standardized mean difference (Hedges' g) with small-sample correction."""
    df = n_t + n_c - 2
    sp = math.sqrt(((n_t - 1) * sd_t ** 2 + (n_c - 1) * sd_c ** 2) / df)
    smd = (mean_t - mean_c) / sp
    j = 1.0 - 3.0 / (4 * df - 1)                      # bias correction factor
    g = j * smd
    se = math.sqrt((n_t + n_c) / (n_t * n_c) + g ** 2 / (2 * (n_t + n_c)))
    return EffectSize(g, se, "Hedges' g")
