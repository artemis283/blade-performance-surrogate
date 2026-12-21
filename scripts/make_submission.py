"""Build the Rotor37 leaderboard submission from a saved model (does NOT submit).

    python -m scripts.make_submission --name gp_v1

Format (from the competition's "Submission information" page): a pickle of a
list with one dict per test sample, in the order of problem.get_split('test')
(ids 1000..1199). Each dict has keys Density, Pressure, Temperature (1D float
arrays of length n_nodes) and Massflow, Compression_ratio, Efficiency (floats).

Writes:
  submissions/<name>.pkl                       (gitignored)
  data/predictions/<name>_test.npz             (predictions + predictive std, gitignored)
  reports/results/submission_checks_<name>.json
  reports/figures/19_<name>_test_vs_train_distributions.png
  reports/figures/20_<name>_test_pressure_spotcheck.png
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.eval.metrics import density_from
from src.tracking import log_run

PROCESSED = Path("data/processed")
FIELDS = ("Density", "Pressure", "Temperature")
SCALARS = ("Massflow", "Compression_ratio", "Efficiency")
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
C_TRAIN, C_TEST = "#257de0", "#f47230"


def build_records(pred: dict) -> list[dict]:
    n = len(pred["scalars"])
    dens = density_from(pred["Pressure"], pred["Temperature"])
    recs = []
    for i in range(n):
        r = {"Density": np.asarray(dens[i], np.float64),
             "Pressure": np.asarray(pred["Pressure"][i], np.float64),
             "Temperature": np.asarray(pred["Temperature"][i], np.float64)}
        for j, s in enumerate(SCALARS):
            r[s] = float(pred["scalars"][i, j])
        recs.append(r)
    return recs


def validate_records(recs, n_expected, n_nodes) -> dict:
    assert isinstance(recs, list) and len(recs) == n_expected, "wrong number of samples"
    for r in recs:
        assert set(r) == set(FIELDS) | set(SCALARS), f"wrong keys {sorted(r)}"
        for f in FIELDS:
            assert r[f].shape == (n_nodes,) and np.all(np.isfinite(r[f])), f
        for s in SCALARS:
            assert isinstance(r[s], float) and np.isfinite(r[s]), s
    rel = max(float(np.max(np.abs(r["Density"] - r["Pressure"] / (287.0 * r["Temperature"])) / r["Density"])) for r in recs)
    return {"n_samples": len(recs), "keys": sorted(recs[0]), "field_length": n_nodes,
            "all_finite": True, "density_max_rel_deviation_from_P_over_287T": rel}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="gp_v1")
    args = ap.parse_args()
    name = args.name

    model = joblib.load(Path("models") / name / "model.joblib")
    meta = json.loads((Path("models") / name / "metadata.json").read_text())
    zt = np.load(PROCESSED / "rotor37_test_inputs.npz")
    ztr = np.load(PROCESSED / "rotor37_train.npz")
    assert list(zt["input_scalar_names"]) == list(ztr["input_scalar_names"]) == ["Omega", "P"]
    ids = zt["sample_ids"]
    assert np.array_equal(ids, np.arange(1000, 1200)), "test ids must be 1000..1199 in problem order"
    assert np.array_equal(zt["connectivity"], ztr["connectivity"]), "test mesh topology differs from training"
    test = {"points": zt["points"], "inputs": zt["input_scalars"]}

    pred = model.predict(test)
    recs = build_records(pred)
    checks = {"model": name, "git_commit_model": meta.get("git_commit"), "sample_ids": "1000..1199 ascending (= problem.get_split('test'))"}
    checks.update(validate_records(recs, 200, ztr["points"].shape[1]))

    # --- inputs inside the training design?
    tr_in, te_in = ztr["input_scalars"], zt["input_scalars"]
    checks["inputs"] = {n: {"train_min": float(tr_in[:, j].min()), "train_max": float(tr_in[:, j].max()),
                            "test_min": float(te_in[:, j].min()), "test_max": float(te_in[:, j].max()),
                            "test_inside_train_range": bool(te_in[:, j].min() >= tr_in[:, j].min() and te_in[:, j].max() <= tr_in[:, j].max())}
                        for j, n in enumerate(["Omega", "P"])}
    # geometry: test PCA coefficients vs the training spread
    gtr = model.geom_pca.transform(ztr["points"])
    gte = model.geom_pca.transform(zt["points"])
    z = np.abs(gte - gtr.mean(0)) / gtr.std(0)
    checks["geometry_pcs"] = {"max_abs_z_test": float(z.max()), "max_abs_z_train": float((np.abs(gtr - gtr.mean(0)) / gtr.std(0)).max()),
                              "test_inside_train_range_all_pcs": float(np.mean((gte >= gtr.min(0)) & (gte <= gtr.max(0))))}
    # --- outputs within training ranges
    sc_tr = ztr["output_scalars"]
    checks["scalars"] = {}
    for j, s in enumerate(SCALARS):
        p = pred["scalars"][:, j]
        lo, hi = sc_tr[:, j].min(), sc_tr[:, j].max()
        checks["scalars"][s] = {"train_min": float(lo), "train_max": float(hi), "pred_min": float(p.min()), "pred_max": float(p.max()),
                                "frac_inside_train_range": float(np.mean((p >= lo) & (p <= hi))),
                                "train_mean": float(sc_tr[:, j].mean()), "pred_mean": float(p.mean()),
                                "train_std": float(sc_tr[:, j].std()), "pred_std": float(p.std()),
                                "mean_pred_sigma": float(pred["scalars_std"][:, j].mean())}
    fn = list(ztr["field_names"])
    checks["fields"] = {}
    dens = np.stack([r["Density"] for r in recs])
    pf = {"Density": dens, "Pressure": pred["Pressure"], "Temperature": pred["Temperature"]}
    for f in FIELDS:
        tr = ztr["fields"][:, :, fn.index(f)]
        lo, hi = tr.min(0), tr.max(0)  # per-node training envelope
        span = hi - lo
        inside = (pf[f] >= lo) & (pf[f] <= hi)
        near = (pf[f] >= lo - 0.05 * span) & (pf[f] <= hi + 0.05 * span)
        checks["fields"][f] = {"frac_node_values_inside_per_node_train_envelope": float(inside.mean()),
                               "frac_inside_envelope_plus_5pct": float(near.mean()),
                               "pred_global_min": float(pf[f].min()), "pred_global_max": float(pf[f].max()),
                               "train_global_min": float(tr.min()), "train_global_max": float(tr.max())}

    # --- write submission + predictions
    Path("submissions").mkdir(exist_ok=True)
    sub = Path("submissions") / f"{name}.pkl"
    with open(sub, "wb") as fh:
        pickle.dump(recs, fh)
    with open(sub, "rb") as fh:  # re-read and validate what will be uploaded
        checks["reloaded_file"] = validate_records(pickle.load(fh), 200, ztr["points"].shape[1])
    checks["file"] = str(sub)
    checks["file_size_mb"] = sub.stat().st_size / 1e6
    Path("data/predictions").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(f"data/predictions/{name}_test.npz", sample_ids=ids, scalars=pred["scalars"], scalars_std=pred["scalars_std"],
                        Pressure=pred["Pressure"].astype(np.float32), Pressure_std=pred["Pressure_std"].astype(np.float32),
                        Temperature=pred["Temperature"].astype(np.float32), Temperature_std=pred["Temperature_std"].astype(np.float32))

    # --- figures
    plt.rcParams.update({"font.size": 9.5, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                         "axes.grid": True, "grid.color": GRID, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.4), constrained_layout=True)
    for j, s in enumerate(SCALARS):
        ax = axes[0, j]
        bins = np.histogram_bin_edges(np.r_[sc_tr[:, j], pred["scalars"][:, j]], 30)
        ax.hist(sc_tr[:, j], bins, density=True, histtype="step", lw=2, color=C_TRAIN, label="train (1,000, true)")
        ax.hist(pred["scalars"][:, j], bins, density=True, histtype="step", lw=2, color=C_TEST, label="test (200, predicted)")
        ax.set_title(s.replace("_", " "), loc="left")
        ax.set_yticks([])
    for j, f in enumerate(FIELDS):
        ax = axes[1, j]
        tr = ztr["fields"][:, :, fn.index(f)].mean(1)
        te = pf[f].mean(1)
        bins = np.histogram_bin_edges(np.r_[tr, te], 30)
        ax.hist(tr, bins, density=True, histtype="step", lw=2, color=C_TRAIN)
        ax.hist(te, bins, density=True, histtype="step", lw=2, color=C_TEST)
        ax.set_title(f"{f}: blade-mean per sample", loc="left")
        ax.set_yticks([])
    axes[0, 0].legend(loc="upper left", fontsize=8.5)
    fig.savefig(f"reports/figures/19_{name}_test_vs_train_distributions.png", dpi=150)
    plt.close(fig)

    # spot-check: 2 test samples vs their nearest training sample (standardised geometry PCs + Omega, P)
    ogrid = np.load(PROCESSED / "rotor37_grid.npz")["ogrid"]
    ftr = np.hstack([gtr, tr_in])
    fte = np.hstack([gte, te_in])
    mu, sd = ftr.mean(0), ftr.std(0)
    d = (((fte[:, None, :] - ftr[None]) / sd) ** 2).sum(-1)
    picks = [int(np.argmin(d.min(1))), int(np.argmax(d.min(1)))]  # closest and least-covered test sample
    ptr = ztr["fields"][:, :, fn.index("Pressure")]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.6), constrained_layout=True)
    for row, i in enumerate(picks):
        k = int(np.argmin(d[i]))
        imgs = [pred["Pressure"][i][ogrid], ptr[k][ogrid]]
        vmin, vmax = min(a.min() for a in imgs), max(a.max() for a in imgs)
        titles = [f"test {ids[i]}: predicted Pressure", f"nearest train {k}: true Pressure (dist {np.sqrt(d[i, k]):.1f})"]
        for col in range(2):
            ax = axes[row, col]
            im = ax.imshow(imgs[col] / 1e3, origin="lower", aspect="auto", cmap="Blues", vmin=vmin / 1e3, vmax=vmax / 1e3)
            ax.set_title(titles[col], loc="left", fontsize=9.5)
            ax.set_xlabel("j (around blade; 0 = trailing edge)")
            ax.set_ylabel("ring k (0 = hub)")
            ax.grid(False)
        fig.colorbar(im, ax=axes[row, :], label="kPa", shrink=0.9)
    fig.savefig(f"reports/figures/20_{name}_test_pressure_spotcheck.png", dpi=150)
    plt.close(fig)
    checks["spotcheck_test_ids"] = [int(ids[i]) for i in picks]

    out = Path("reports/results") / f"submission_checks_{name}.json"
    out.write_text(json.dumps(checks, indent=1, default=float))
    flat = {"density_max_rel_dev": checks["density_max_rel_deviation_from_P_over_287T"],
            **{f"frac_in_range_{s}": v["frac_inside_train_range"] for s, v in checks["scalars"].items()},
            **{f"frac_in_envelope_{f}": v["frac_node_values_inside_per_node_train_envelope"] for f, v in checks["fields"].items()}}
    log_run(experiment="rotor37-leaderboard", model_name="mmgp_gp", run_name=f"{name}-submission-file",
            params={"model_dir": f"models/{name}", "n_test": 200}, metrics=flat, train_size=1000,
            split="train_1000->test(hidden)", train_time_s=meta["train_time_s"], artifacts={"submission_checks.json": checks})
    print(json.dumps({k: checks[k] for k in ("n_samples", "density_max_rel_deviation_from_P_over_287T", "inputs", "geometry_pcs")}, indent=1, default=float))
    print("wrote", sub, f"({checks['file_size_mb']:.1f} MB)")


if __name__ == "__main__":
    main()
