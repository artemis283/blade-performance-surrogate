"""Evaluation metrics for Rotor37 surrogates (numpy only).

PLAID / MMGP leaderboard metric (Casenave et al., arXiv 2305.12871, Sec. 4.2):

    RRMSE_f = sqrt( 1/n * sum_i  ||U_ref^i - U_pred^i||_2^2 / (N_i * ||U_ref^i||_inf^2) )
    RRMSE_s = sqrt( 1/n * sum_i  |w_ref^i - w_pred^i|^2 / |w_ref^i|^2 )

    total_error = mean of the six RRMSEs
                  (Density, Pressure, Temperature, Massflow, Compression_ratio, Efficiency)

Rolls-Royce style scalar metrics: R^2 and RMSE as a percentage of the range of
the reference (test) values.
"""

from __future__ import annotations

import numpy as np

R_GAS = 287.0  # J/(kg K); Density == Pressure / (R_GAS * Temperature) exactly in Rotor37

FIELD_NAMES = ("Density", "Pressure", "Temperature")
SCALAR_NAMES = ("Massflow", "Compression_ratio", "Efficiency")
TOTAL_ERROR_KEYS = tuple(f"rrmse_{k}" for k in FIELD_NAMES + SCALAR_NAMES)


def rrmse_field(ref: np.ndarray, pred: np.ndarray) -> float:
    """Field RRMSE. ref, pred: (n_samples, n_nodes). Normalised per sample by max|ref|^2."""
    ref = np.asarray(ref, dtype=np.float64)
    pred = np.asarray(pred, dtype=np.float64)
    if ref.shape != pred.shape or ref.ndim != 2:
        raise ValueError(f"expected matching (n_samples, n_nodes) arrays, got {ref.shape} and {pred.shape}")
    mse = np.mean((ref - pred) ** 2, axis=1)  # (1/N_i) ||.||_2^2
    scale = np.max(np.abs(ref), axis=1) ** 2  # ||U_ref^i||_inf^2
    return float(np.sqrt(np.mean(mse / scale)))


def rrmse_scalar(ref: np.ndarray, pred: np.ndarray) -> float:
    """Scalar RRMSE. ref, pred: (n_samples,). Normalised per sample by ref^2."""
    ref = np.asarray(ref, dtype=np.float64).ravel()
    pred = np.asarray(pred, dtype=np.float64).ravel()
    if ref.shape != pred.shape:
        raise ValueError(f"shape mismatch {ref.shape} vs {pred.shape}")
    return float(np.sqrt(np.mean((ref - pred) ** 2 / ref**2)))


def r2_score(ref: np.ndarray, pred: np.ndarray) -> float:
    """Coefficient of determination 1 - SS_res / SS_tot (SS_tot about the mean of ref)."""
    ref = np.asarray(ref, dtype=np.float64).ravel()
    pred = np.asarray(pred, dtype=np.float64).ravel()
    ss_res = np.sum((ref - pred) ** 2)
    ss_tot = np.sum((ref - ref.mean()) ** 2)
    return float(1.0 - ss_res / ss_tot)


def pct_rmse_range(ref: np.ndarray, pred: np.ndarray) -> float:
    """RMSE as a percentage of the range (max - min) of the reference values."""
    ref = np.asarray(ref, dtype=np.float64).ravel()
    pred = np.asarray(pred, dtype=np.float64).ravel()
    rmse = np.sqrt(np.mean((ref - pred) ** 2))
    return float(100.0 * rmse / (ref.max() - ref.min()))


def density_from(pressure: np.ndarray, temperature: np.ndarray) -> np.ndarray:
    """Ideal-gas density used for Density predictions: rho = P / (287 T)."""
    return np.asarray(pressure, dtype=np.float64) / (R_GAS * np.asarray(temperature, dtype=np.float64))


def total_error(rrmses: dict) -> float:
    """Mean of the six RRMSEs (keys rrmse_<name> or bare names)."""
    vals = []
    for key in TOTAL_ERROR_KEYS:
        bare = key.removeprefix("rrmse_")
        vals.append(rrmses[key] if key in rrmses else rrmses[bare])
    return float(np.mean(vals))


def evaluate(
    ref_scalars: np.ndarray,
    pred_scalars: np.ndarray,
    ref_fields: dict,
    pred_fields: dict,
    scalar_names=SCALAR_NAMES,
) -> dict:
    """All metrics for one model on one evaluation set.

    ref_scalars, pred_scalars: (n, 3) in the order of `scalar_names`.
    ref_fields: {"Density", "Pressure", "Temperature"} -> (n, n_nodes).
    pred_fields: must contain Pressure and Temperature; Density is derived from
    them (P / 287 T) unless explicitly given.
    """
    pred_fields = dict(pred_fields)
    if "Density" not in pred_fields:
        pred_fields["Density"] = density_from(pred_fields["Pressure"], pred_fields["Temperature"])
    out = {}
    for name in FIELD_NAMES:
        out[f"rrmse_{name}"] = rrmse_field(ref_fields[name], pred_fields[name])
    for j, name in enumerate(scalar_names):
        out[f"rrmse_{name}"] = rrmse_scalar(ref_scalars[:, j], pred_scalars[:, j])
        out[f"r2_{name}"] = r2_score(ref_scalars[:, j], pred_scalars[:, j])
        out[f"pct_rmse_range_{name}"] = pct_rmse_range(ref_scalars[:, j], pred_scalars[:, j])
    out["total_error"] = total_error(out)
    return out


def interval_coverage(ref: np.ndarray, mean: np.ndarray, std: np.ndarray, z: float = 1.959964) -> float:
    """Fraction of ref values inside mean +/- z*std (default: central 95% Gaussian interval)."""
    ref, mean, std = (np.asarray(a, dtype=np.float64) for a in (ref, mean, std))
    return float(np.mean(np.abs(ref - mean) <= z * std))


def evaluate_scalars(ref_scalars: np.ndarray, pred_scalars: np.ndarray, scalar_names=SCALAR_NAMES) -> dict:
    """Scalar-only metrics (for models without field outputs): RRMSE, R^2, %RMSE/range per scalar,
    plus scalar_mean_rrmse = mean of the three scalar RRMSEs (NOT comparable to total_error)."""
    out = {}
    for j, name in enumerate(scalar_names):
        out[f"rrmse_{name}"] = rrmse_scalar(ref_scalars[:, j], pred_scalars[:, j])
        out[f"r2_{name}"] = r2_score(ref_scalars[:, j], pred_scalars[:, j])
        out[f"pct_rmse_range_{name}"] = pct_rmse_range(ref_scalars[:, j], pred_scalars[:, j])
    out["scalar_mean_rrmse"] = float(np.mean([out[f"rrmse_{n}"] for n in scalar_names]))
    return out
