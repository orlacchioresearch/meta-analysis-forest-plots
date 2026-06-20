"""Deterministically generate synthetic trials for a binary-outcome meta-analysis.

Ten randomized trials of a treatment vs. control with a binary adverse outcome.
A common (log) odds ratio is drawn per study around the true effect with modest
between-study heterogeneity, then events are sampled. Re-running reproduces the
CSV exactly.

True effect:  OR = 0.60 (log OR ≈ -0.51), between-study SD (tau) ≈ 0.20.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

SEED = 20260620
N_STUDIES = 10
TRUE_LOG_OR = np.log(0.60)
TAU = 0.20


def generate() -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    rows = []
    for i in range(N_STUDIES):
        study_log_or = rng.normal(TRUE_LOG_OR, TAU)
        p_c = rng.uniform(0.20, 0.45)                    # control event rate
        odds_c = p_c / (1 - p_c)
        odds_t = odds_c * np.exp(study_log_or)
        p_t = odds_t / (1 + odds_t)
        n_t = int(rng.integers(60, 320))
        n_c = int(rng.integers(60, 320))
        e_t = int(rng.binomial(n_t, p_t))
        e_c = int(rng.binomial(n_c, p_c))
        rows.append({"study": f"Trial {i + 1}", "year": int(rng.integers(2014, 2026)),
                     "events_treatment": e_t, "n_treatment": n_t,
                     "events_control": e_c, "n_control": n_c})
    return pd.DataFrame(rows).sort_values("year").reset_index(drop=True)


def main() -> None:
    out = Path(__file__).resolve().parent / "studies.csv"
    df = generate()
    df.to_csv(out, index=False)
    print(f"Wrote {out}: {len(df)} studies.")


if __name__ == "__main__":
    main()
