"""End-to-end odds-ratio meta-analysis of the synthetic trials.

Computes a per-study log odds ratio, pools by fixed-effect and random-effects
(DerSimonian-Laird) models, summarizes heterogeneity (Q, I^2, tau^2), and draws
forest and funnel plots.
"""
from __future__ import annotations

import logging
import math
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from .effect_sizes import log_odds_ratio
    from .meta import fixed_effect, heterogeneity, random_effects
    from .plots import forest_plot, funnel_plot
except ImportError:
    from effect_sizes import log_odds_ratio
    from meta import fixed_effect, heterogeneity, random_effects
    from plots import forest_plot, funnel_plot

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "studies.csv"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
Z = 1.959963984540054


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    RESULTS.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)

    df = pd.read_csv(DATA)
    effects = [log_odds_ratio(r.events_treatment, r.n_treatment,
                              r.events_control, r.n_control)
               for r in df.itertuples()]
    y = np.array([e.estimate for e in effects])
    se = np.array([e.se for e in effects])

    per_study = df.copy()
    per_study["odds_ratio"] = np.round(np.exp(y), 3)
    per_study["or_ci_low"] = np.round(np.exp(y - Z * se), 3)
    per_study["or_ci_high"] = np.round(np.exp(y + Z * se), 3)
    per_study.to_csv(RESULTS / "per_study_effects.csv", index=False)

    fe = fixed_effect(y, se)
    re = random_effects(y, se)
    het = heterogeneity(y, se)

    pd.DataFrame([
        {"model": "fixed", "odds_ratio": round(math.exp(fe.estimate), 3),
         "ci_low": round(math.exp(fe.ci_lower), 3),
         "ci_high": round(math.exp(fe.ci_upper), 3), "p_value": round(fe.p_value, 5)},
        {"model": "random", "odds_ratio": round(math.exp(re.estimate), 3),
         "ci_low": round(math.exp(re.ci_lower), 3),
         "ci_high": round(math.exp(re.ci_upper), 3), "p_value": round(re.p_value, 5)},
    ]).to_csv(RESULTS / "pooled_effects.csv", index=False)

    pd.DataFrame([{"Q": round(het.q, 3), "df": het.df, "p_value": round(het.p_value, 4),
                   "I_squared_percent": round(het.i_squared, 1),
                   "tau_squared": round(het.tau_squared, 4)}]
                 ).to_csv(RESULTS / "heterogeneity.csv", index=False)

    forest_plot(df["study"], y, y - Z * se, y + Z * se, fe.weights,
                re.estimate, re.ci_lower, re.ci_upper, FIGURES / "forest_plot.png")
    funnel_plot(y, se, re.estimate, FIGURES / "funnel_plot.png")

    print("\n=== Pooled odds ratio ===")
    print(f"Fixed effect : OR {math.exp(fe.estimate):.3f} "
          f"({math.exp(fe.ci_lower):.3f}–{math.exp(fe.ci_upper):.3f}), p={fe.p_value:.4g}")
    print(f"Random effect: OR {math.exp(re.estimate):.3f} "
          f"({math.exp(re.ci_lower):.3f}–{math.exp(re.ci_upper):.3f}), p={re.p_value:.4g}")
    print(f"\nHeterogeneity: Q={het.q:.2f} (df={het.df}, p={het.p_value:.3f}), "
          f"I²={het.i_squared:.1f}%, tau²={het.tau_squared:.4f}")


if __name__ == "__main__":
    main()
