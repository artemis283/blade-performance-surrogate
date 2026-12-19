"""Baseline surrogates for Rotor37 (numpy + scikit-learn + PyTorch).

Every model is a `Surrogate` = shared pre/post-processing + a regressor:

  inputs   : [geometry PCA coefficients (32)] + [Omega, P]
  targets  : [Massflow, Compression_ratio, Efficiency]
             + PCA coefficients of Pressure (64) + PCA coefficients of Temperature (64)
  outputs  : scalars, Pressure and Temperature fields (decoded from PCA);
             Density is derived downstream as P / (287 T).

All PCA bases are fitted on the training samples of each run only.
"""

from __future__ import annotations

import copy
import time

import numpy as np

from .pca import PCA

SCALAR_NAMES = ("Massflow", "Compression_ratio", "Efficiency")


def target_groups(n_p: int, n_t: int) -> dict:
    """Column slices of the target matrix, by output."""
    return {
        "Massflow": slice(0, 1),
        "Compression_ratio": slice(1, 2),
        "Efficiency": slice(2, 3),
        "Pressure": slice(3, 3 + n_p),
        "Temperature": slice(3 + n_p, 3 + n_p + n_t),
    }


class Standardizer:
    def fit(self, X):
        self.mean_ = X.mean(axis=0)
        self.scale_ = X.std(axis=0)
        self.scale_[self.scale_ == 0] = 1.0
        return self

    def transform(self, X):
        return (X - self.mean_) / self.scale_

    def inverse(self, Z):
        return Z * self.scale_ + self.mean_


class Surrogate:
    def __init__(self, regressor, use_geometry: bool = True, n_geom_modes: int = 32, n_field_modes: int = 64):
        self.regressor = regressor
        self.use_geometry = use_geometry
        self.n_geom_modes = n_geom_modes
        self.n_field_modes = n_field_modes

    # data: dict with points (n,N,3), inputs (n,2), scalars (n,3), Pressure (n,N), Temperature (n,N)
    def features(self, data) -> np.ndarray:
        parts = []
        if self.use_geometry:
            parts.append(self.geom_pca.transform(data["points"]))
        parts.append(np.asarray(data["inputs"], dtype=np.float64))
        return np.hstack(parts)

    def fit_preprocessing(self, data):
        """Fit the geometry and field PCA bases on the training samples."""
        t0 = time.perf_counter()
        if self.use_geometry:
            self.geom_pca = PCA(self.n_geom_modes).fit(data["points"])
        self.field_pca = {f: PCA(self.n_field_modes).fit(data[f]) for f in ("Pressure", "Temperature")}
        self.groups = target_groups(self.field_pca["Pressure"].n_components_, self.field_pca["Temperature"].n_components_)
        self.preprocess_time_s = time.perf_counter() - t0
        return self

    def with_regressor(self, regressor) -> "Surrogate":
        """Shallow copy sharing the fitted PCA bases, with a different (unfitted) regressor."""
        other = copy.copy(self)
        other.regressor = regressor
        return other

    def fit_regressor(self, X, Y, X_val=None, Y_val=None):
        t0 = time.perf_counter()
        self.regressor.fit(X, Y, self.groups, X_val=X_val, Y_val=Y_val)
        self.fit_time_s = self.preprocess_time_s + time.perf_counter() - t0
        return self

    def fit(self, data, val_data=None):
        self.fit_preprocessing(data)
        X, Y = self.features(data), self.targets(data)
        Xv = Yv = None
        if val_data is not None:
            Xv, Yv = self.features(val_data), self.targets(val_data)
        return self.fit_regressor(X, Y, Xv, Yv)

    def targets(self, data) -> np.ndarray:
        return np.hstack(
            [np.asarray(data["scalars"], dtype=np.float64)]
            + [self.field_pca[f].transform(data[f]) for f in ("Pressure", "Temperature")]
        )

    def predict(self, data) -> dict:
        Y, Ystd = self.regressor.predict(self.features(data))
        out = {"scalars": Y[:, :3]}
        for f in ("Pressure", "Temperature"):
            out[f] = self.field_pca[f].inverse_transform(Y[:, self.groups[f]])
        if Ystd is not None:
            out["scalars_std"] = Ystd[:, :3]
            out["coef_std"] = {f: Ystd[:, self.groups[f]] for f in ("Pressure", "Temperature")}
            out["coef_mean"] = {f: Y[:, self.groups[f]] for f in ("Pressure", "Temperature")}
            for f in ("Pressure", "Temperature"):
                out[f + "_std"] = self.field_pca[f].inverse_std(Ystd[:, self.groups[f]])
        return out


# ----------------------------------------------------------------------------- regressors


class MeanRegressor:
    """Predicts the training mean of every target (field PCA coefs -> mean field)."""

    def params(self):
        return {}

    def fit(self, X, Y, groups, **_):
        self.mean_ = Y.mean(axis=0)

    def predict(self, X):
        return np.tile(self.mean_, (len(X), 1)), None


class RidgeRegressor:
    """Standardise -> optional polynomial features -> ridge, one alpha per target group."""

    def __init__(self, alphas: dict | float = 1.0, degree: int = 1):
        self.alphas = alphas
        self.degree = degree

    def params(self):
        a = self.alphas if isinstance(self.alphas, dict) else {"all": self.alphas}
        return {"degree": self.degree, **{f"alpha_{k}": v for k, v in a.items()}}

    def _poly(self, Xs):
        if self.degree == 1:
            return Xs
        from sklearn.preprocessing import PolynomialFeatures

        return PolynomialFeatures(self.degree, include_bias=False).fit_transform(Xs)

    def fit(self, X, Y, groups, **_):
        from sklearn.linear_model import Ridge

        self.xs = Standardizer().fit(X)
        F = self._poly(self.xs.transform(X))
        self.fs = Standardizer().fit(F)
        F = self.fs.transform(F)
        self.ys = Standardizer().fit(Y)
        alpha = np.empty(Y.shape[1])
        for g, sl in groups.items():
            alpha[sl] = self.alphas[g] if isinstance(self.alphas, dict) else self.alphas
        self.model = Ridge(alpha=alpha).fit(F, self.ys.transform(Y))

    def predict(self, X):
        F = self.fs.transform(self._poly(self.xs.transform(X)))
        return self.ys.inverse(self.model.predict(F)), None


class MLPRegressor:
    """Small fully-connected net on standardised inputs/targets, early stopping on a validation set.

    If no validation set is given, trains for a fixed `epochs` (e.g. the best epoch found in tuning).
    """

    def __init__(self, hidden=256, depth=3, lr=1e-3, weight_decay=1e-5, batch_size=64,
                 max_epochs=3000, patience=200, epochs=None, seed=0):
        self.hidden, self.depth, self.lr, self.weight_decay = hidden, depth, lr, weight_decay
        self.batch_size, self.max_epochs, self.patience, self.epochs, self.seed = batch_size, max_epochs, patience, epochs, seed

    def params(self):
        return {k: getattr(self, k) for k in ("hidden", "depth", "lr", "weight_decay", "batch_size", "max_epochs", "patience", "epochs", "seed")}

    def _net(self, d_in, d_out):
        import torch.nn as nn

        layers, d = [], d_in
        for _ in range(self.depth):
            layers += [nn.Linear(d, self.hidden), nn.GELU()]
            d = self.hidden
        layers.append(nn.Linear(d, d_out))
        return nn.Sequential(*layers)

    def fit(self, X, Y, groups, X_val=None, Y_val=None):
        import torch

        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        self.xs, self.ys = Standardizer().fit(X), Standardizer().fit(Y)
        Xt = torch.tensor(self.xs.transform(X), dtype=torch.float32)
        Yt = torch.tensor(self.ys.transform(Y), dtype=torch.float32)
        self.net = self._net(X.shape[1], Y.shape[1])
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        use_val = X_val is not None and self.epochs is None
        if use_val:
            Xv = torch.tensor(self.xs.transform(X_val), dtype=torch.float32)
            Yv = torch.tensor(self.ys.transform(Y_val), dtype=torch.float32)
        n_epochs = self.max_epochs if use_val else (self.epochs or self.max_epochs)
        best, best_state, best_epoch, wait = np.inf, None, n_epochs, 0
        self.history = []
        for epoch in range(1, n_epochs + 1):
            self.net.train()
            perm = rng.permutation(len(Xt))
            for i in range(0, len(perm), self.batch_size):
                idx = perm[i : i + self.batch_size]
                opt.zero_grad()
                loss = torch.mean((self.net(Xt[idx]) - Yt[idx]) ** 2)
                loss.backward()
                opt.step()
            if use_val:
                self.net.eval()
                with torch.no_grad():
                    vloss = torch.mean((self.net(Xv) - Yv) ** 2).item()
                self.history.append(vloss)
                if vloss < best:
                    best, best_state, best_epoch, wait = vloss, copy.deepcopy(self.net.state_dict()), epoch, 0
                else:
                    wait += 1
                    if wait >= self.patience:
                        break
        if use_val:
            self.net.load_state_dict(best_state)
        self.best_epoch_ = best_epoch

    def predict(self, X):
        import torch

        self.net.eval()
        with torch.no_grad():
            Z = self.net(torch.tensor(self.xs.transform(X), dtype=torch.float32)).numpy().astype(np.float64)
        return self.ys.inverse(Z), None


class GPRegressor:
    """MMGP-style Gaussian processes (scikit-learn).

    One GP per output scalar; one GP per field with all of the field's PCA
    coefficients as a multi-output target sharing one kernel (as in MMGP).
    Kernel: C * Matern-5/2 with anisotropic (ARD) lengthscales + White noise.
    Hyperparameters maximise the log marginal likelihood (L-BFGS-B), from the
    default start plus `n_restarts` random starts (log-uniform within bounds);
    the best of the 1 + n_restarts optima is kept.

    Inputs are standardised. Scalar targets are standardised. Field PCA
    coefficients are centred and divided by ONE common scale per field, so
    the likelihood (and the shared noise level) is dominated by the leading
    modes, which carry most of the field error. (Per-column standardisation
    was ~5-10% worse on validation.)

    The (group, start) optimisations are independent and run in parallel
    with joblib (`n_jobs`).
    """

    def __init__(self, n_restarts: int = 10, seed: int = 0, n_jobs: int = 8):
        self.n_restarts, self.seed, self.n_jobs = n_restarts, seed, n_jobs

    def params(self):
        return {"kernel": "C*Matern52(ARD)+White", "n_restarts": self.n_restarts, "seed": self.seed,
                "optimizer": "fmin_l_bfgs_b", "scalar_target_scaling": "standardise",
                "field_target": "multi-output shared kernel, one scale per field"}

    @staticmethod
    def _kernel(d):
        from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

        return (ConstantKernel(1.0, (1e-3, 1e3)) * Matern(length_scale=np.full(d, 3.0), length_scale_bounds=(1e-2, 1e5), nu=2.5)
                + WhiteKernel(1e-3, (1e-10, 1.0)))

    @staticmethod
    def _fit_one(Xs, y, start, seed):
        import warnings

        from sklearn.exceptions import ConvergenceWarning
        from sklearn.gaussian_process import GaussianProcessRegressor

        kernel = GPRegressor._kernel(Xs.shape[1])
        if start > 0:
            # Random starts in a plausible region (inputs and targets are standardised).
            # Drawing from the full bounds sends every start to the trivial
            # "all noise" optimum (observed on Rotor37: 10/10 restarts wasted).
            rng = np.random.default_rng([seed, start])
            d = Xs.shape[1]
            theta = np.log(np.concatenate([
                [rng.uniform(0.3, 3.0)],                # constant (variance)
                np.exp(rng.uniform(np.log(0.5), np.log(50.0), d)),  # lengthscales
                [np.exp(rng.uniform(np.log(1e-6), np.log(1e-2)))],  # noise
            ]))
            kernel = kernel.clone_with_theta(theta)
        t0 = time.perf_counter()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            gp = GaussianProcessRegressor(kernel, normalize_y=False, n_restarts_optimizer=0).fit(Xs, y)
        return gp, float(gp.log_marginal_likelihood_value_), time.perf_counter() - t0

    def fit(self, X, Y, groups, **_):
        from joblib import Parallel, delayed

        self.xs = Standardizer().fit(X)
        Xs = self.xs.transform(X)
        self.groups = groups
        self.y_mean, self.y_scale = {}, {}
        ys = {}
        for g, sl in groups.items():
            y = Y[:, sl]
            self.y_mean[g] = y.mean(axis=0)
            self.y_scale[g] = y.std(axis=0) if y.shape[1] == 1 else np.full(y.shape[1], (y - y.mean(0)).std())
            yn = (y - self.y_mean[g]) / self.y_scale[g]
            ys[g] = yn[:, 0] if yn.shape[1] == 1 else yn
        jobs = [(g, r) for g in groups for r in range(self.n_restarts + 1)]
        # longest jobs (multi-output fields) first
        jobs.sort(key=lambda j: -np.ndim(ys[j[0]]))
        res = Parallel(n_jobs=self.n_jobs)(delayed(self._fit_one)(Xs, ys[g], r, self.seed) for g, r in jobs)
        self.gps, self.lml, self.fit_times, self.kernels = {}, {}, {}, {}
        for (g, r), (gp, lml, t) in zip(jobs, res):
            self.lml.setdefault(g, []).append(lml)
            self.fit_times[g] = self.fit_times.get(g, 0.0) + t
            if lml >= max(self.lml[g]):
                self.gps[g] = gp
        for g, gp in self.gps.items():
            self.kernels[g] = str(gp.kernel_)

    def predict(self, X):
        Xs = self.xs.transform(X)
        n_out = max(sl.stop for sl in self.groups.values())
        Y, S = np.empty((len(X), n_out)), np.empty((len(X), n_out))
        for g, sl in self.groups.items():
            m, s = self.gps[g].predict(Xs, return_std=True)
            width = sl.stop - sl.start
            m = m.reshape(len(X), width)
            s = np.broadcast_to(s.reshape(len(X), -1), (len(X), width))
            Y[:, sl] = m * self.y_scale[g] + self.y_mean[g]
            S[:, sl] = s * self.y_scale[g]
        return Y, S
