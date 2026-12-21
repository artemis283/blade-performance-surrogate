"""Fit the GP surrogate on ALL 1,000 Rotor37 training samples and save it under models/.

    python -m scripts.train_final --name gp_v1 --gp-restarts 3

Writes models/<name>/model.joblib (gitignored) and models/<name>/metadata.json,
and logs the fit to MLflow (experiment "rotor37-leaderboard").
Also extracts the test-set INPUTS (no outputs exist) to
data/processed/rotor37_test_inputs.npz if not already there.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import platform
import time
from pathlib import Path

import joblib
import numpy as np

from src.data.rotor37 import save_test_inputs_npz
from src.models.baselines import GPRegressor, Surrogate
from src.tracking import git_info, hardware_info, log_run

PROCESSED = Path("data/processed")
TEST_NPZ = PROCESSED / "rotor37_test_inputs.npz"


def load_all_train():
    z = np.load(PROCESSED / "rotor37_train.npz")
    fn = list(z["field_names"])
    data = {
        "ids": z["sample_ids"],
        "points": z["points"],
        "inputs": z["input_scalars"],
        "scalars": z["output_scalars"],
        **{f: z["fields"][:, :, fn.index(f)] for f in ("Density", "Pressure", "Temperature")},
    }
    meta = {"input_scalar_names": list(z["input_scalar_names"]), "output_scalar_names": list(z["output_scalar_names"])}
    return data, meta, z["connectivity"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="gp_v1")
    ap.add_argument("--gp-restarts", type=int, default=3)
    ap.add_argument("--raw", default="data/raw")
    args = ap.parse_args()

    train, names, conn = load_all_train()
    assert len(train["ids"]) == 1000 and np.array_equal(train["ids"], np.arange(1000))
    if not TEST_NPZ.exists():
        save_test_inputs_npz(args.raw, TEST_NPZ, ref_connectivity=conn)

    model = Surrogate(GPRegressor(n_restarts=args.gp_restarts), use_geometry=True, n_geom_modes=32, n_field_modes=64)
    t0 = time.perf_counter()
    model.fit(train)
    train_time = time.perf_counter() - t0
    print(f"trained on {len(train['ids'])} samples in {train_time:.0f}s")

    out_dir = Path("models") / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out_dir / "model.joblib", compress=3)

    import sklearn
    import torch

    meta = {
        "name": args.name,
        "created": dt.datetime.now().isoformat(timespec="seconds"),
        **git_info(),
        "training_data": "Rotor37 PLAID train_1000 split (sample ids 0-999), data/processed/rotor37_train.npz",
        "inputs": ["32 geometry PCA coefficients of raw node coordinates (29,773 x 3)", *names["input_scalar_names"]],
        "outputs": {"scalars": names["output_scalar_names"], "fields": ["Pressure", "Temperature"],
                    "derived": "Density = Pressure / (287 * Temperature)"},
        "hyperparameters": {"n_geom_modes": 32, "n_field_modes": 64, **model.regressor.params()},
        "fitted_kernels": model.regressor.kernels,
        "log_marginal_likelihoods": model.regressor.lml,
        "train_time_s": train_time,
        "hardware": hardware_info(),
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "scikit-learn": sklearn.__version__,
                     "joblib": joblib.__version__, "torch": torch.__version__},
        "load": "joblib.load('models/%s/model.joblib') -> src.models.baselines.Surrogate; .predict(data) with keys points (n,29773,3) and inputs (n,2) [Omega, P]" % args.name,
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=1, default=float))
    log_run(experiment="rotor37-leaderboard", model_name="mmgp_gp", run_name=f"{args.name}-fit-all-1000",
            params={"use_geometry": True, "n_geom_modes": 32, "n_field_modes": 64, **model.regressor.params()},
            metrics={}, train_size=len(train["ids"]), split="train_1000->test(hidden)", train_time_s=train_time,
            tags={"model_dir": str(out_dir)}, artifacts={"metadata.json": meta})
    print("saved", out_dir)


if __name__ == "__main__":
    main()
