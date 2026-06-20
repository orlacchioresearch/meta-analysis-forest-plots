# Meta-Analysis & Forest Plots

[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](#)
[![Deps](https://img.shields.io/badge/deps-numpy%20%7C%20pandas%20%7C%20matplotlib-informational)](#)
[![Tests](https://github.com/orlacchioresearch/meta-analysis-forest-plots/actions/workflows/tests.yml/badge.svg)](https://github.com/orlacchioresearch/meta-analysis-forest-plots/actions/workflows/tests.yml)

Fixed-effect and random-effects meta-analysis with effect-size calculation,
heterogeneity statistics, and forest / funnel plots — implemented from scratch
in NumPy on a synthetic set of trials.

> **Scope.** All data is synthetic and clearly labelled as such. A portfolio /
> demonstration project, not a systematic-review tool. For real evidence
> synthesis use `metafor` (R), RevMan, or `PythonMeta`, and follow PRISMA.

## What it does

**Effect sizes (`src/effect_sizes.py`)** Log odds ratio and log risk ratio from 2×2 tables (with a Haldane-Anscombe
continuity correction for zero cells), and the standardized mean difference
(**Hedges' g**) with small-sample correction.

**Pooling (`src/meta.py`)** **Fixed-effect** inverse-variance pooling and **random-effects**
(DerSimonian-Laird) pooling, each with a confidence interval and z-test, plus
heterogeneity: **Cochran's Q** (chi-square p-value), **I²**, and **tau²**. The
normal and chi-square functions are built from scratch in
`src/special_functions.py` (no SciPy).

**Plots (`src/plots.py`)** Forest plot (study effects sized by weight, with a pooled diamond) and a funnel
plot for small-study-effect inspection.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python data/generate_studies.py    # (re)build the synthetic trials
python -m src.meta_analysis         # or: python src/meta_analysis.py
                                    # -> results/ + figures/

pip install -r requirements-dev.txt && python -m pytest -q   # run the tests
```

## Example results (bundled synthetic data)

Ten trials of a treatment with a binary adverse outcome, generated with a true
OR of 0.60 and modest between-study heterogeneity:

| Model | Pooled OR | 95% CI | p |
| ----- | --------- | ------ | --- |
| Fixed effect | 0.65 | 0.57 – 0.74 | 2 × 10⁻¹⁰ |
| Random effects | 0.66 | 0.53 – 0.82 | 1 × 10⁻⁴ |

Heterogeneity: **Q = 23.0** (df = 9, p = 0.006), **I² = 61%**, **tau² = 0.07** —
moderate heterogeneity, which correctly widens the random-effects interval
relative to the fixed-effect one.

## Figures

| Forest plot | Funnel plot |
| --- | --- |
| ![Forest plot](figures/forest_plot.png) | ![Funnel plot](figures/funnel_plot.png) |

## Repository structure

```text
├── README.md
├── requirements.txt / requirements-dev.txt   <- pinned dependencies
├── data/
│   ├── studies.csv                            <- synthetic 2x2 trial data
│   └── generate_studies.py                    <- deterministic data generator
├── src/
│   ├── effect_sizes.py                         <- log OR / log RR / Hedges' g
│   ├── meta.py                                 <- fixed / random pooling + Q, I², tau²
│   ├── plots.py                                <- forest and funnel plots
│   ├── special_functions.py                    <- normal / chi-square (no SciPy)
│   └── meta_analysis.py                        <- end-to-end pipeline + main()
├── tests/                                      <- pytest unit + integration tests
├── figures/                                    <- generated forest / funnel plots
└── results/                                    <- generated effect / pooling tables
```

## Notes & limitations

- DerSimonian-Laird is the classic random-effects estimator; REML and
  Hartung-Knapp adjustments are often preferred now and are out of scope here.
- I² and tau² are point estimates; with few studies they are imprecise and
  should be read with their uncertainty in mind.
- The funnel plot is shown for completeness; formal small-study-effect tests
  (Egger's, Begg's) are not included.
