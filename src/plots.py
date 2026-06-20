"""Forest and funnel plots for a meta-analysis (matplotlib)."""
from __future__ import annotations

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def forest_plot(labels, log_est, log_lo, log_hi, weights, pooled_log,
                pooled_lo, pooled_hi, output, exponentiate=True,
                effect_name="Odds ratio") -> None:
    """Forest plot; effects shown on the natural scale when exponentiate=True."""
    f = np.exp if exponentiate else (lambda x: x)
    est, lo, hi = f(np.asarray(log_est)), f(np.asarray(log_lo)), f(np.asarray(log_hi))
    p_est, p_lo, p_hi = f(pooled_log), f(pooled_lo), f(pooled_hi)
    k = len(labels)
    ypos = np.arange(k, 0, -1)

    fig, ax = plt.subplots(figsize=(8, 0.6 * k + 2.5))
    ref = 1.0 if exponentiate else 0.0
    ax.axvline(ref, color="grey", lw=0.8, ls="--")
    sizes = 100 * np.asarray(weights) / np.max(weights)
    for y, e, l, h, s in zip(ypos, est, lo, hi, sizes):
        ax.plot([l, h], [y, y], color="#333333", lw=1.2, zorder=1)
        ax.scatter([e], [y], s=s, color="#1f77b4", zorder=2)
    # pooled diamond
    yd = 0
    ax.fill([p_lo, p_est, p_hi, p_est], [yd, yd + 0.3, yd, yd - 0.3],
            color="#C0392B", zorder=3)
    ax.set_yticks(np.r_[ypos, yd])
    ax.set_yticklabels(list(labels) + ["Pooled (random)"])
    if exponentiate:
        ax.set_xscale("log")
    ax.set_xlabel(effect_name)
    ax.set_title("Forest plot")
    ax.set_ylim(-1, k + 1)
    fig.tight_layout()
    fig.savefig(output, dpi=200)
    plt.close(fig)


def funnel_plot(log_est, ses, pooled_log, output) -> None:
    """Funnel plot of effect vs. standard error with pseudo-95% CI bounds."""
    est = np.asarray(log_est)
    se = np.asarray(ses)
    fig, ax = plt.subplots(figsize=(6.5, 6))
    ax.scatter(est, se, color="#1f77b4", zorder=3)
    ax.axvline(pooled_log, color="#C0392B", lw=1.2, label="pooled effect")
    se_line = np.linspace(0, se.max() * 1.05, 50)
    ax.plot(pooled_log - 1.96 * se_line, se_line, color="grey", ls="--")
    ax.plot(pooled_log + 1.96 * se_line, se_line, color="grey", ls="--",
            label="pseudo 95% CI")
    ax.invert_yaxis()
    ax.set_xlabel("Effect (log scale)")
    ax.set_ylabel("Standard error")
    ax.set_title("Funnel plot")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output, dpi=200)
    plt.close(fig)
