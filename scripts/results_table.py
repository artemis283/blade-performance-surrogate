"""Markdown results table from reports/results/main.json (train+val -> heldout)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ORDER = ["mean", "op_cubic_ridge", "pca_ridge", "pca_mlp", "mmgp_gp"]
LABEL = {
    "mean": "Mean predictor",
    "op_cubic_ridge": "Omega, P only: cubic ridge",
    "pca_ridge": "PCA + ridge",
    "pca_mlp": "PCA + MLP",
    "mmgp_gp": "MMGP-style GP",
}
COLS = [
    ("rrmse_Density", "Density", "{:.4f}"),
    ("rrmse_Pressure", "Pressure", "{:.4f}"),
    ("rrmse_Temperature", "Temperature", "{:.4f}"),
    ("rrmse_Massflow", "Massflow", "{:.4f}"),
    ("rrmse_Compression_ratio", "Compression ratio", "{:.4f}"),
    ("rrmse_Efficiency", "Efficiency", "{:.4f}"),
    ("total_error", "**total_error**", "{:.4f}"),
    ("r2_Efficiency", "Eff. R²", "{:.3f}"),
    ("pct_rmse_range_Efficiency", "Eff. %RMSE/range", "{:.2f}"),
    ("train_time_s", "Train time (s)", "{:.0f}"),
]


def fmt(agg, key, f, n_seeds):
    v = agg[key]
    s = f.format(v["mean"])
    if n_seeds > 1 and key != "train_time_s":
        s += " ± " + f.format(v["std"])
    return s


def table(main: dict) -> str:
    head = "| Model | " + " | ".join(c[1] for c in COLS) + " |"
    sep = "|---|" + "---:|" * len(COLS)
    rows = [head, sep]
    for name in ORDER:
        if name not in main:
            continue
        agg, n = main[name]["aggregate"], main[name]["n_seeds"]
        label = LABEL[name] + (f" ({n} seeds)" if n > 1 else "")
        rows.append(f"| {label} | " + " | ".join(fmt(agg, k, f, n) for k, _, f in COLS) + " |")
    return "\n".join(rows)


if __name__ == "__main__":
    path = Path(sys.argv[1] if len(sys.argv) > 1 else "reports/results/main.json")
    print(table(json.loads(path.read_text())))
