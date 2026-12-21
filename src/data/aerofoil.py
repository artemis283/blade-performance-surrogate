"""Aerofoil "3D spiral" sequences for the 1D-CNN models (numpy only).

The aerofoil block of the structured O-grid (rings 27..100 -> 74 x 216 nodes;
see structured_grid() in rotor37.py and reports/EDA.md) is flattened ring by
ring, hub to tip, into one sequence of x/y/z points, as in Forrester et al.
(GT2026, Sec. 5.1), who treat the aerofoil as a three-dimensional spiral.
"""

from __future__ import annotations

import numpy as np

AEROFOIL_RINGS = (27, 101)  # half-open: rings 27..100 inclusive -> 74 rings


def aerofoil_index(ogrid: np.ndarray, rings=AEROFOIL_RINGS) -> np.ndarray:
    """(n_rings, n_around) node indices of the aerofoil block."""
    return ogrid[rings[0] : rings[1]]


def resample_grid(values: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Linearly resample (..., R, A, C) grid data to (..., shape[0], shape[1], C).

    Spanwise (rings) is open; chordwise (around the blade) is periodic. Interpolation
    is in grid-index space, which follows the mesh lines (the mesh is regenerated
    per blade, so grid index ~ normalised arc length).
    """
    R, A = values.shape[-3], values.shape[-2]
    r_new, a_new = shape
    # spanwise: open
    rq = np.linspace(0, R - 1, r_new)
    r0 = np.clip(np.floor(rq).astype(int), 0, R - 2)
    wr = (rq - r0)[:, None, None]
    v = values[..., r0, :, :] * (1 - wr) + values[..., r0 + 1, :, :] * wr
    # chordwise: periodic
    aq = np.arange(a_new) * (A / a_new)
    a0 = np.floor(aq).astype(int) % A
    a1 = (a0 + 1) % A
    wa = (aq - np.floor(aq))[:, None]
    return v[..., a0, :] * (1 - wa) + v[..., a1, :] * wa


def spiral(points: np.ndarray, ogrid: np.ndarray, rings=AEROFOIL_RINGS, resample=None) -> np.ndarray:
    """points (n, n_nodes, 3) -> (n, L, 3) with L = n_rings * n_around, ring by ring (hub -> tip)."""
    g = points[:, aerofoil_index(ogrid, rings)]  # (n, R, A, 3)
    if resample is not None:
        g = resample_grid(g, tuple(resample))
    return g.reshape(len(points), -1, 3)


def field_spiral(field: np.ndarray, ogrid: np.ndarray, rings=AEROFOIL_RINGS, resample=None) -> np.ndarray:
    """field (n, n_nodes) -> (n, L) on the same aerofoil sequence as spiral()."""
    g = field[:, aerofoil_index(ogrid, rings)][..., None]
    if resample is not None:
        g = resample_grid(g, tuple(resample))
    return g.reshape(len(field), -1)


# ----------------------------------------------------------------------------- coordinate scaling


class PerBladeMinMax:
    """Paper's scaling: each blade, each axis independently, mapped to [-1, 1].

    (The paper says "normalised, on a per-blade basis, to values in the interval
    [-1, 1]"; per-axis is our reading.) Stateless. Note it removes each blade's
    absolute position and size, which the EDA found to be real signal.
    """

    name = "per_blade_minmax"

    def fit(self, X):
        return self

    def transform(self, X):
        lo = X.min(axis=1, keepdims=True)
        hi = X.max(axis=1, keepdims=True)
        return 2.0 * (X - lo) / (hi - lo) - 1.0

    def state(self):
        return {}


class GlobalStandardizer:
    """One standardisation for all blades: per-axis mean/std over all training points."""

    name = "global_std"

    def fit(self, X):
        self.mean_ = X.reshape(-1, 3).mean(axis=0)
        self.std_ = X.reshape(-1, 3).std(axis=0)
        return self

    def transform(self, X):
        return (X - self.mean_) / self.std_

    def state(self):
        return {"mean": self.mean_.tolist(), "std": self.std_.tolist()}


def coord_scaler(name: str):
    return {"global_std": GlobalStandardizer, "per_blade_minmax": PerBladeMinMax}[name]()


class ColumnZScore:
    """z-score per column (per sequence position) across training samples (paper's physics scaling)."""

    def fit(self, F):
        self.mean_ = F.mean(axis=0)
        self.std_ = F.std(axis=0)
        self.std_[self.std_ == 0] = 1.0
        return self

    def transform(self, F):
        return (F - self.mean_) / self.std_
