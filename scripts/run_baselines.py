"""Run Rotor37 baselines: tuning (train -> val), main (train+val -> heldout), learning curves.

    python -m scripts.run_baselines --stage tune
    python -m scripts.run_baselines --stage main
    python -m scripts.run_baselines --stage curves

Every fit is logged to MLflow (./mlruns). Summaries go to reports/results/*.json;
GP held-out predictions with predictive std go to data/predictions/ (gitignored).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from src.eval.metrics import interval_coverage
from src.eval.protocol import Rotor37Data, score
from src.models.baselines import GPRegressor, MeanRegressor, MLPRegressor, RidgeRegressor, Surrogate
from src.tracking import log_run

RESULTS = Path("reports/results")
PRED_DIR = Path("data/predictions")
ALPHAS = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0]
GROUPS = ("Massflow", "Compression_ratio", "Efficiency", "Pressure", "Temperature")
MLP_GRID = [dict(hidden=h, depth=d, weight_decay=w) for h in (128, 256) for d in (2, 3) for w in (1e-4, 1e-2)]
MLP_SEEDS_MAIN = (0, 1, 2, 3, 4)
MLP_SEEDS_CURVES = (0, 1, 2)
GP_RESTARTS = 10
MODES = dict(n_geom_modes=32, n_field_modes=64)


def group_error(m: dict, g: str) -> float:
    return m[f"rrmse_{g}"]


def prep(use_geometry: bool, train: dict, *others):
    s = Surrogate(MeanRegressor(), use_geometry=use_geometry, **MODES).fit_preprocessing(train)
    out = [s, s.features(train), s.targets(train)]
    for d in others:
        out += [s.features(d), s.targets(d)]
    return out


def tune_ridge(use_geometry, degree, train, val):
    """Per-output alpha chosen on val. Returns (alphas, per-alpha val metrics)."""
    s, X, Y, Xv, Yv = prep(use_geometry, train, val)
    table = {}
    for a in ALPHAS:
        m = s.with_regressor(RidgeRegressor(a, degree)).fit_regressor(X, Y)
        table[a] = score(m.predict(val), val)
    best = {g: min(ALPHAS, key=lambda a: group_error(table[a], g)) for g in GROUPS}
    return best, table


def ridge_model(name):
    return {"op_cubic_ridge": (False, 3), "pca_ridge": (True, 1)}[name]


def fit_and_score(model_name, surrogate_or_reg, train, test, use_geometry=True, val=None):
    s = Surrogate(surrogate_or_reg, use_geometry=use_geometry, **MODES)
    t0 = time.perf_counter()
    s.fit(train, val_data=val)
    train_time = time.perf_counter() - t0
    pred = s.predict(test)
    return s, pred, score(pred, test), train_time


def model_params(s: Surrogate) -> dict:
    return {"use_geometry": s.use_geometry, "n_geom_modes": s.n_geom_modes if s.use_geometry else 0,
            "n_field_modes": s.n_field_modes, **s.regressor.params()}


def gp_calibration(pred: dict, test: dict, s: Surrogate) -> dict:
    out = {}
    names = ("Massflow", "Compression_ratio", "Efficiency")
    for j, n in enumerate(names):
        out[f"cov95_{n}"] = interval_coverage(test["scalars"][:, j], pred["scalars"][:, j], pred["scalars_std"][:, j])
        out[f"cov68_{n}"] = interval_coverage(test["scalars"][:, j], pred["scalars"][:, j], pred["scalars_std"][:, j], z=1.0)
    for f in ("Pressure", "Temperature"):
        true_coef = s.field_pca[f].transform(test[f])
        out[f"cov95_{f}_pca_coefs"] = interval_coverage(true_coef, pred["coef_mean"][f], pred["coef_std"][f])
        out[f"cov95_{f}_nodes"] = interval_coverage(test[f], pred[f], pred[f + "_std"])
    return out


def save_gp_predictions(path, pred, test):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path, sample_ids=test["ids"], scalars=pred["scalars"], scalars_std=pred["scalars_std"],
        scalars_true=test["scalars"],
        Pressure=pred["Pressure"].astype(np.float32), Pressure_std=pred["Pressure_std"].astype(np.float32),
        Temperature=pred["Temperature"].astype(np.float32), Temperature_std=pred["Temperature_std"].astype(np.float32),
    )


# --------------------------------------------------------------------------- stages


def stage_tune(D: Rotor37Data):
    train, val = D.subset(D.ids("train")), D.subset(D.ids("val"))
    exp, split, out = "rotor37-baselines-tuning", "train->val", {}

    for name in ("op_cubic_ridge", "pca_ridge"):
        geo, deg = ridge_model(name)
        best, table = tune_ridge(geo, deg, train, val)
        for a, m in table.items():
            log_run(experiment=exp, model_name=name, params={"degree": deg, "alpha_all": a, "use_geometry": geo, **MODES},
                    metrics=m, train_size=len(train["ids"]), split=split, train_time_s=float("nan"), run_name=f"{name}-alpha{a:g}")
        s, pred, m, t = fit_and_score(name, RidgeRegressor(best, deg), train, val, use_geometry=geo)
        log_run(experiment=exp, model_name=name, params=model_params(s), metrics=m, train_size=len(train["ids"]),
                split=split, train_time_s=t, run_name=f"{name}-tuned")
        out[name] = {"alphas": best, "val": m}
        print(name, best, round(m["total_error"], 5))

    mlp = []
    for cfg in MLP_GRID:
        s, pred, m, t = fit_and_score("pca_mlp", MLPRegressor(**cfg, seed=0), train, val, val=val)
        log_run(experiment=exp, model_name="pca_mlp", params={**model_params(s), "best_epoch": s.regressor.best_epoch_},
                metrics=m, train_size=len(train["ids"]), split=split, train_time_s=t)
        mlp.append({"cfg": cfg, "best_epoch": s.regressor.best_epoch_, "val": m, "time": t})
        print("mlp", cfg, s.regressor.best_epoch_, round(m["total_error"], 5), f"{t:.0f}s")
    best = min(mlp, key=lambda r: r["val"]["total_error"])
    out["pca_mlp"] = {**best, "grid": mlp}

    s, pred, m, t = fit_and_score("mmgp_gp", GPRegressor(n_restarts=GP_RESTARTS), train, val)
    m.update(gp_calibration(pred, val, s))
    log_run(experiment=exp, model_name="mmgp_gp", params=model_params(s), metrics=m, train_size=len(train["ids"]),
            split=split, train_time_s=t, artifacts={"kernels.json": s.regressor.kernels, "lml.json": s.regressor.lml})
    out["mmgp_gp"] = {"val": m, "time": t, "kernels": s.regressor.kernels, "lml": s.regressor.lml}
    print("gp", round(m["total_error"], 5), f"{t:.0f}s")

    # PCA reconstruction floor on val (true fields projected on the 64-mode bases)
    s = Surrogate(MeanRegressor(), **MODES).fit_preprocessing(train)
    out["pca_floor_val"] = {f"rrmse_{f}": float(np.sqrt(np.mean(np.mean((val[f] - s.field_pca[f].inverse_transform(
        s.field_pca[f].transform(val[f]))) ** 2, 1) / np.max(np.abs(val[f]), 1) ** 2))) for f in ("Pressure", "Temperature")}
    (RESULTS / "tuning.json").write_text(json.dumps(out, indent=1, default=float))


def stage_tune_gp(D: Rotor37Data):
    """Re-fit only the GP on train -> val (e.g. after changing restarts); updates tuning.json."""
    train, val = D.subset(D.ids("train")), D.subset(D.ids("val"))
    s, pred, m, t = fit_and_score("mmgp_gp", GPRegressor(n_restarts=GP_RESTARTS), train, val)
    m.update(gp_calibration(pred, val, s))
    log_run(experiment="rotor37-baselines-tuning", model_name="mmgp_gp", params=model_params(s), metrics=m,
            train_size=len(train["ids"]), split="train->val", train_time_s=t,
            artifacts={"kernels.json": s.regressor.kernels, "lml.json": s.regressor.lml})
    path = RESULTS / "tuning.json"
    out = json.loads(path.read_text())
    if "mmgp_gp_restarts_full_bounds" not in out:
        out["mmgp_gp_restarts_full_bounds"] = out.get("mmgp_gp")
    out["mmgp_gp"] = {"val": m, "time": t, "kernels": s.regressor.kernels, "lml": s.regressor.lml}
    path.write_text(json.dumps(out, indent=1, default=float))
    print("gp", round(m["total_error"], 5), f"{t:.0f}s", {g: [round(x) for x in v] for g, v in s.regressor.lml.items()})


def configured(name, tuned, seed=0, fixed_epochs=True):
    if name == "mean":
        return MeanRegressor(), True
    if name in ("op_cubic_ridge", "pca_ridge"):
        geo, deg = ridge_model(name)
        return RidgeRegressor(tuned[name]["alphas"], deg), geo
    if name == "pca_mlp":
        cfg = tuned["pca_mlp"]["cfg"]
        return MLPRegressor(**cfg, seed=seed, epochs=tuned["pca_mlp"]["best_epoch"] if fixed_epochs else None), True
    if name == "mmgp_gp":
        return GPRegressor(n_restarts=GP_RESTARTS, seed=seed), True
    raise KeyError(name)


def stage_main(D: Rotor37Data, models, tag: str = ""):
    tuned = json.loads((RESULTS / "tuning.json").read_text())
    train, test = D.subset(D.ids("train+val")), D.subset(D.ids("heldout"))
    exp, split = "rotor37-baselines-main", "train+val->heldout"
    path = RESULTS / "main.json"
    out = json.loads(path.read_text()) if path.exists() else {}
    for name in models:
        seeds = MLP_SEEDS_MAIN if name == "pca_mlp" else (0,)
        runs = []
        for seed in seeds:
            reg, geo = configured(name, tuned, seed)
            s, pred, m, t = fit_and_score(name, reg, train, test, use_geometry=geo)
            extra = {}
            if name == "mmgp_gp":
                m.update(gp_calibration(pred, test, s))
                save_gp_predictions(PRED_DIR / f"mmgp_gp{tag}_heldout.npz", pred, test)
                extra = {"kernels.json": s.regressor.kernels, "lml.json": s.regressor.lml}
            log_run(experiment=exp, model_name=name, params=model_params(s), metrics=m, train_size=len(train["ids"]),
                    split=split, train_time_s=t, artifacts=extra, run_name=f"{name}{tag}-seed{seed}")
            runs.append({"seed": seed, "metrics": m, "train_time_s": t})
            print(name, seed, round(m["total_error"], 6), f"{t:.0f}s")
        keys = runs[0]["metrics"].keys()
        agg = {k: {"mean": float(np.mean([r["metrics"][k] for r in runs])), "std": float(np.std([r["metrics"][k] for r in runs]))} for k in keys}
        agg["train_time_s"] = {"mean": float(np.mean([r["train_time_s"] for r in runs])), "std": float(np.std([r["train_time_s"] for r in runs]))}
        if len(runs) > 1:
            log_run(experiment=exp, model_name=name, params={**model_params(s), "seeds": str(seeds), "aggregate": "mean"},
                    metrics={k: v["mean"] for k, v in agg.items() if k != "train_time_s"} | {f"{k}_std": v["std"] for k, v in agg.items() if k != "train_time_s"},
                    train_size=len(train["ids"]), split=split, train_time_s=agg["train_time_s"]["mean"], run_name=f"{name}-mean-over-seeds")
        out[name + tag] = {"runs": runs, "aggregate": agg, "n_seeds": len(runs)}
        path.write_text(json.dumps(out, indent=1, default=float))


def stage_curves(D: Rotor37Data, models):
    tuned = json.loads((RESULTS / "tuning.json").read_text())
    test, val = D.subset(D.ids("heldout")), D.subset(D.ids("val"))
    exp, split = "rotor37-baselines-learning-curves", "nested_within_train->heldout"
    path = RESULTS / "curves.json"
    out = json.loads(path.read_text()) if path.exists() else {}
    for subset in D.splits["nested_training_sets_within_train"]:
        train = D.subset(D.ids(subset))
        n = len(train["ids"])
        for name in models:
            seeds = MLP_SEEDS_CURVES if name == "pca_mlp" else (0,)
            res = []
            for seed in seeds:
                t_extra = 0.0
                if name in ("op_cubic_ridge", "pca_ridge"):
                    geo, deg = ridge_model(name)
                    t0 = time.perf_counter()
                    alphas, _ = tune_ridge(geo, deg, train, val)  # re-tuned on val for each size
                    t_extra = time.perf_counter() - t0
                    reg = RidgeRegressor(alphas, deg)
                    s, pred, m, t = fit_and_score(name, reg, train, test, use_geometry=geo)
                elif name == "pca_mlp":
                    reg, geo = configured(name, tuned, seed, fixed_epochs=False)  # early stopping on val
                    s, pred, m, t = fit_and_score(name, reg, train, test, use_geometry=geo, val=val)
                else:
                    reg, geo = configured(name, tuned, seed)
                    s, pred, m, t = fit_and_score(name, reg, train, test, use_geometry=geo)
                    if name == "mmgp_gp":
                        m.update(gp_calibration(pred, test, s))
                log_run(experiment=exp, model_name=name, params={**model_params(s), "subset": subset}, metrics=m,
                        train_size=n, split=split, train_time_s=t, run_name=f"{name}-{subset}-n{n}-seed{seed}")
                res.append({"seed": seed, "metrics": m, "train_time_s": t, "tune_time_s": t_extra})
            out.setdefault(name, {})[str(n)] = res
            print(subset, n, name, round(float(np.mean([r["metrics"]["total_error"] for r in res])), 6))
            path.write_text(json.dumps(out, indent=1, default=float))


def main():
    global GP_RESTARTS
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["tune", "tune_gp", "main", "curves"], required=True)
    ap.add_argument("--models", nargs="+", default=["mean", "op_cubic_ridge", "pca_ridge", "pca_mlp", "mmgp_gp"])
    ap.add_argument("--gp-restarts", type=int, default=None, help=f"override GP random restarts (default {GP_RESTARTS})")
    ap.add_argument("--tag", default="", help="suffix for result keys / run names / prediction files (main stage)")
    args = ap.parse_args()
    if args.gp_restarts is not None:
        GP_RESTARTS = args.gp_restarts
    RESULTS.mkdir(parents=True, exist_ok=True)
    D = Rotor37Data()
    if args.stage == "tune":
        stage_tune(D)
    elif args.stage == "tune_gp":
        stage_tune_gp(D)
    elif args.stage == "main":
        stage_main(D, args.models, args.tag)
    else:
        stage_curves(D, args.models)


if __name__ == "__main__":
    main()
