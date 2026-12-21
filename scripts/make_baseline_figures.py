"""Figures for reports/baselines.md (learning curves, GP Efficiency parity, GP calibration).

    python -m scripts.make_baseline_figures
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

RESULTS = Path("reports/results")
FIG = Path("reports/figures")
PRED = Path("data/predictions/mmgp_gp_heldout.npz")

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
COLORS = {"mean": "#257de0", "op_cubic_ridge": "#f47230", "pca_ridge": "#00b894", "pca_mlp": "#f2a600", "mmgp_gp": "#ee7fac"}
MARKERS = {"mean": "o", "op_cubic_ridge": "s", "pca_ridge": "^", "pca_mlp": "D", "mmgp_gp": "v"}
LABEL = {"mean": "Mean", "op_cubic_ridge": "Omega, P cubic ridge", "pca_ridge": "PCA + ridge",
         "pca_mlp": "PCA + MLP", "mmgp_gp": "MMGP-style GP"}

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 11, "axes.titlecolor": INK, "legend.frameon": False,
})


def learning_curves():
    curves = json.loads((RESULTS / "curves.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), constrained_layout=True)
    for ax, key, title in [(axes[0], "total_error", "total_error (mean of six RRMSEs)"),
                           (axes[1], "rrmse_Efficiency", "Efficiency RRMSE")]:
        for name in LABEL:
            if name not in curves:
                continue
            ns = sorted(int(n) for n in curves[name])
            vals = [[r["metrics"][key] for r in curves[name][str(n)]] for n in ns]
            mu = np.array([np.mean(v) for v in vals])
            sd = np.array([np.std(v) for v in vals])
            ax.plot(ns, mu, color=COLORS[name], lw=2, marker=MARKERS[name], ms=6, mec="white", mew=1, label=LABEL[name])
            if any(len(v) > 1 for v in vals):
                ax.fill_between(ns, mu - sd, mu + sd, color=COLORS[name], alpha=0.2, lw=0)
        if key == "total_error":
            ax.axhline(0.0014, color=INK2, lw=1, ls="--")
            ax.text(7, 0.0014 * 1.08, "MMGP leaderboard 0.0014 (hidden test, n = 1000)", color=INK2, fontsize=8.5)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks([6, 11, 21, 44, 86, 172, 354, 700])
        ax.set_xticklabels(["6", "11", "21", "44", "86", "172", "354", "700"])
        ax.minorticks_off()
        ax.set_xlabel("training samples (nested subsets of train)")
        ax.set_ylabel("RRMSE on heldout (150)")
        ax.set_title(title, loc="left")
    axes[0].legend(loc="lower left", fontsize=9)
    fig.savefig(FIG / "16_learning_curves.png", dpi=150)
    plt.close(fig)


def gp_efficiency_parity():
    z = np.load(PRED)
    j = 2  # Efficiency
    y, m, s = z["scalars_true"][:, j], z["scalars"][:, j], z["scalars_std"][:, j]
    inside = np.abs(y - m) <= 1.96 * s
    fig, ax = plt.subplots(figsize=(5.6, 5.2), constrained_layout=True)
    lo, hi = min(y.min(), m.min()), max(y.max(), m.max())
    pad = 0.03 * (hi - lo)
    ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color=INK2, lw=1, ls="--", zorder=1)
    for ok, col, lab in [(True, "#257de0", "true value inside 95% interval"), (False, "#f47230", "outside")]:
        k = inside == ok
        ax.errorbar(y[k], m[k], yerr=1.96 * s[k], fmt="o", ms=4, color=col, ecolor=col, elinewidth=1, alpha=0.85,
                    mec="white", mew=0.5, label=f"{lab} ({k.sum()})", zorder=2)
    ax.set_xlim(lo - pad, hi + pad)
    ax.set_ylim(lo - pad, hi + pad)
    ax.set_aspect("equal")
    ax.set_xlabel("true Efficiency")
    ax.set_ylabel("GP prediction (± 1.96 σ)")
    ax.set_title(f"MMGP-style GP, heldout Efficiency: {100 * inside.mean():.0f}% inside 95% interval", loc="left", fontsize=10)
    ax.legend(loc="upper left", fontsize=8.5)
    fig.savefig(FIG / "17_gp_efficiency_pred_vs_true.png", dpi=150)
    plt.close(fig)


def gp_calibration():
    z = np.load(PRED)
    levels = np.linspace(0.05, 0.99, 40)
    fig, ax = plt.subplots(figsize=(5.4, 5.0), constrained_layout=True)
    ax.plot([0, 1], [0, 1], color=INK2, lw=1, ls="--")
    names = ["Massflow", "Compression_ratio", "Efficiency"]
    cols = ["#257de0", "#f47230", "#00b894"]
    for j, (n, c) in enumerate(zip(names, cols)):
        y, m, s = z["scalars_true"][:, j], z["scalars"][:, j], z["scalars_std"][:, j]
        r = np.abs(y - m) / s
        cov = [np.mean(r <= norm.ppf(0.5 + l / 2)) for l in levels]
        ax.plot(levels, cov, color=c, lw=2, label=n.replace("_", " "))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.set_xlabel("nominal coverage of central interval")
    ax.set_ylabel("observed coverage on heldout (150)")
    ax.set_title("GP calibration (scalars); on the diagonal = calibrated", loc="left", fontsize=10)
    ax.legend(loc="upper left", fontsize=9)
    fig.savefig(FIG / "18_gp_calibration.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    if (RESULTS / "curves.json").exists():
        learning_curves()
    if PRED.exists():
        gp_efficiency_parity()
        gp_calibration()
