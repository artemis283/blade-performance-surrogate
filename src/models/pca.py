"""Plain PCA in numpy (no sklearn needed), for n_samples << n_features."""

from __future__ import annotations

import numpy as np


class PCA:
    """Centred PCA via the eigendecomposition of the Gram matrix X X^T.

    Fit on (n, d) data with n << d (e.g. 850 x 89,319 flattened coordinates).
    n_components is capped at n - 1.
    """

    def __init__(self, n_components: int):
        self.n_components = n_components

    def fit(self, X: np.ndarray) -> "PCA":
        X = np.asarray(X).reshape(len(X), -1)
        self.mean_ = X.mean(axis=0, dtype=np.float64)
        Xc = X - self.mean_
        gram = Xc @ Xc.T
        evals, evecs = np.linalg.eigh(gram)
        order = np.argsort(evals)[::-1]
        evals, evecs = np.clip(evals[order], 0.0, None), evecs[:, order]
        k = min(self.n_components, len(X) - 1)
        s = np.sqrt(evals[:k])
        self.components_ = (Xc.T @ evecs[:, :k] / s).T  # (k, d), orthonormal rows
        self.explained_variance_ = evals[:k] / (len(X) - 1)
        self.explained_variance_ratio_ = evals[:k] / evals.sum()
        self.n_components_ = k
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X).reshape(len(X), -1)
        return (X - self.mean_) @ self.components_.T

    def inverse_transform(self, Z: np.ndarray) -> np.ndarray:
        return self.mean_ + np.asarray(Z) @ self.components_

    def inverse_std(self, Z_std: np.ndarray) -> np.ndarray:
        """Per-feature std of the reconstruction, assuming independent coefficient errors."""
        return np.sqrt(np.asarray(Z_std) ** 2 @ self.components_**2)
