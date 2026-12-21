"""Run a 1D-CNN experiment (CNN-Base or CNN-Physics CLIP + SVR) from a YAML config.

    python -m scripts.run_cnn1d --config configs/cnn_base.yaml --stage tune
    python -m scripts.run_cnn1d --config configs/cnn_base.yaml --stage main
    python -m scripts.run_cnn1d --config configs/cnn_base.yaml --stage curves
    python -m scripts.run_cnn1d --config configs/cnn_base.yaml --stage all

Stages (splits from data/processed/splits.json; the PLAID test set is never used):
  tune   : fit on train (700), select epochs (CNN-Base) or SVR C/epsilon (CLIP) on val
  main   : fit on train+val (850), score on heldout (150), all seeds
  curves : fit on nested_training_sets_within_train, score on heldout

Interrupted runs resume: each (stage, subset, seed) checkpoints to
runs/<name>/... every few epochs, and finished runs are skipped (their results
are kept in reports/results/cnn1d/<name>/<stage>.json).
Override any config value with --set key.sub=value (YAML-parsed).
"""

from __future__ import annotations

import argparse
import copy
import json
import shutil
import time
from pathlib import Path

import numpy as np
import yaml

from src.eval.metrics import evaluate_scalars
from src.eval.protocol import Rotor37Data
from src.tracking import log_run
from src.train.cnn1d import (GPUEnergyMeter, Prepared, SVRHead, device_info, embed, predict_cnn_base,
                             select_device, train_clip, train_cnn_base)

SCALARS = ("Massflow", "Compression_ratio", "Efficiency")


def load_config(path, overrides=()):
    cfg = yaml.safe_load(Path(path).read_text())
    for o in overrides:
        key, val = o.split("=", 1)
        d = cfg
        *parents, leaf = key.split(".")
        for k in parents:
            d = d.setdefault(k, {})
        d[leaf] = yaml.safe_load(val)
    return cfg


def flatten(d, prefix=""):
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, key + "."))
        else:
            out[key] = v if not isinstance(v, (list, tuple)) else str(list(v))
    return out


class Experiment:
    def __init__(self, cfg, stage_filter=None):
        self.cfg = cfg
        self.name = cfg["name"]
        self.kind = cfg["model"]
        assert self.kind in ("cnn_base", "clip_svr"), self.kind
        self.D = Rotor37Data(cfg["data"].get("processed_dir", "data/processed"))
        self.ogrid = np.load(Path(cfg["data"].get("processed_dir", "data/processed")) / "rotor37_grid.npz")["ogrid"]
        self.device = select_device(cfg.get("device", "auto"))
        self.results_dir = Path("reports/results/cnn1d") / self.name
        self.runs_dir = Path(cfg.get("runs_dir", "runs")) / self.name
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.seeds = list(cfg["eval"]["seeds"])
        print(f"[{self.name}] model={self.kind} device={self.device}")

    # -------------------------------------------------------------- helpers
    def subset(self, split):
        ids = self.D.ids(split)
        lim = self.cfg["data"].get("limit_train")
        if lim and split in ("train", "train+val") or (lim and split.startswith("train_")):
            ids = ids[: int(lim)]
        return self.D.subset(ids)

    def _results(self, stage):
        p = self.results_dir / f"{stage}.json"
        return p, (json.loads(p.read_text()) if p.exists() else {})

    def _log(self, stage, subset, seed, n_train, split, metrics, params, t, energy, extra_artifacts=None):
        hist = {k: v for k, v in (extra_artifacts or {}).items()}
        log_run(experiment=self.cfg.get("mlflow_experiment", "rotor37-cnn1d"), model_name=self.kind,
                run_name=f"{self.name}-{stage}-{subset}-seed{seed}",
                params={**flatten(self.cfg), "stage": stage, "subset": subset, "seed": seed, **params},
                metrics={**metrics, **({"energy_wh": energy["energy_wh"]} if energy.get("energy_wh") is not None else {}),
                         **({"gpu_mean_power_w": energy["mean_power_w"]} if energy.get("mean_power_w") is not None else {})},
                train_size=n_train, split=split, train_time_s=t,
                tags={"config_name": self.name, **device_info(self.device),
                      "energy_measured": str(energy.get("energy_wh") is not None)},
                artifacts={"config.json": self.cfg, **hist})

    def _fit_one(self, train, val, test, seed, ckpt, mode, tuned=None):
        """Train one model. mode: 'tune' (val used for selection), 'fixed' (no val)."""
        prep = Prepared(self.cfg, self.ogrid, train)
        out = {}
        with GPUEnergyMeter() as meter:
            t0 = time.perf_counter()
            if self.kind == "cnn_base":
                fixed = None if mode == "tune" else int(tuned["epochs"]) if tuned else None
                r = train_cnn_base(self.cfg, prep, train, val if mode == "tune" else None, seed, self.device, ckpt, fixed_epochs=fixed)
                pred = predict_cnn_base(r["model"], prep, test, self.device)
                out.update(best_epoch=r["best_epoch"], history=r["history"])
            else:
                r = train_clip(self.cfg, prep, train, seed, self.device, ckpt, val=val)
                emb_norm = self.cfg.get("svr", {}).get("embedding", "raw") == "normalized"
                Ztr = embed(r["model"].encoder, prep, train, self.device, emb_norm)
                Zte = embed(r["model"].encoder, prep, test, self.device, emb_norm)
                svr_cfg = self.cfg.get("svr", {})
                if mode == "tune":
                    out["svr_grid"] = self._svr_grid(Ztr, train, Zte, test, svr_cfg)
                    C = [out["svr_grid"]["best"][s]["C"] for s in SCALARS]
                    eps = [out["svr_grid"]["best"][s]["epsilon"] for s in SCALARS]
                else:
                    C = tuned["C"] if tuned else svr_cfg.get("C", 1.0)
                    eps = tuned["epsilon"] if tuned else svr_cfg.get("epsilon", 0.1)
                head = SVRHead(C=C, epsilon=eps, degree=svr_cfg.get("degree", 2), gamma=svr_cfg.get("gamma", "scale"),
                               coef0=svr_cfg.get("coef0", 1.0)).fit(Ztr, train["inputs"], train["scalars"])
                pred = head.predict(Zte, test["inputs"])
                out.update(history=r["history"], C=C, epsilon=eps)
            t = time.perf_counter() - t0
        out["metrics"] = evaluate_scalars(test["scalars"], pred)
        out["train_time_s"] = t
        out["energy"] = {"energy_wh": meter.energy_wh, "mean_power_w": meter.mean_power_w}
        return out

    @staticmethod
    def _svr_grid(Ztr, train, Zv, val, svr_cfg):
        grid = {}
        best = {}
        for C in svr_cfg.get("C_grid", [0.1, 1.0, 10.0, 100.0]):
            for eps in svr_cfg.get("epsilon_grid", [0.01, 0.1]):
                h = SVRHead(C=C, epsilon=eps, degree=svr_cfg.get("degree", 2), gamma=svr_cfg.get("gamma", "scale"),
                            coef0=svr_cfg.get("coef0", 1.0)).fit(Ztr, train["inputs"], train["scalars"])
                m = evaluate_scalars(val["scalars"], h.predict(Zv, val["inputs"]))
                grid[f"C={C},eps={eps}"] = m
                for s in SCALARS:
                    if s not in best or m[f"rrmse_{s}"] < best[s]["rrmse"]:
                        best[s] = {"C": C, "epsilon": eps, "rrmse": m[f"rrmse_{s}"]}
        return {"grid": grid, "best": best}

    def _run(self, stage, subset_name, train, val, test, split, mode, tuned=None):
        path, res = self._results(stage)
        res.setdefault(subset_name, {})
        for seed in self.seeds:
            if str(seed) in res[subset_name]:
                print(f"  skip {stage}/{subset_name}/seed{seed} (done)")
                continue
            print(f"[{self.name}] {stage} {subset_name} seed {seed}: train {len(train['ids'])}, score {len(test['ids'])}")
            ckpt = self.runs_dir / stage / subset_name / f"seed{seed}"
            out = self._fit_one(train, val, test, seed, ckpt, mode, tuned)
            hist = out.pop("history")
            self._log(stage, subset_name, seed, len(train["ids"]), split, out["metrics"],
                      {k: out[k] for k in ("best_epoch", "C", "epsilon") if k in out}, out["train_time_s"], out["energy"],
                      {"history.json": hist, **({"svr_grid.json": out["svr_grid"]} if "svr_grid" in out else {})})
            res[subset_name][str(seed)] = out
            path.write_text(json.dumps(res, indent=1, default=float))
            if not self.cfg["train"].get("keep_checkpoints", False):
                shutil.rmtree(ckpt, ignore_errors=True)  # results saved; checkpoint only needed to resume
            m = out["metrics"]
            print(f"  -> Eff RRMSE {m['rrmse_Efficiency']:.5f}  R2 {m['r2_Efficiency']:.3f}  "
                  f"scalar_mean_rrmse {m['scalar_mean_rrmse']:.5f}  {out['train_time_s']:.0f}s"
                  + (f"  {out['energy']['energy_wh']:.2f} Wh" if out['energy']['energy_wh'] is not None else ""))
        self._aggregate(stage, res)
        return res

    def _aggregate(self, stage, res):
        summ = {}
        for subset, runs in res.items():
            if subset == "summary" or not runs:
                continue
            ms = [r["metrics"] for r in runs.values()]
            summ[subset] = {k: {"mean": float(np.mean([m[k] for m in ms])), "std": float(np.std([m[k] for m in ms])),
                                "n_seeds": len(ms)} for k in ms[0]}
            summ[subset]["train_time_s"] = {"mean": float(np.mean([r["train_time_s"] for r in runs.values()]))}
        (self.results_dir / f"{stage}_summary.json").write_text(json.dumps(summ, indent=1))

    def tuned(self):
        p = self.results_dir / "tune.json"
        if not p.exists():
            return None
        res = json.loads(p.read_text())["train"]
        if self.kind == "cnn_base":
            return {"epochs": int(np.median([r["best_epoch"] for r in res.values()]))}
        # SVR: per scalar, the (C, eps) with the lowest val RRMSE averaged over seeds
        grids = [r["svr_grid"]["grid"] for r in res.values()]
        C, eps = [], []
        for s in SCALARS:
            key = min(grids[0], key=lambda k: np.mean([g[k][f"rrmse_{s}"] for g in grids]))
            c, e = key.split(",")
            C.append(float(c.split("=")[1]))
            eps.append(float(e.split("=")[1]))
        return {"C": C, "epsilon": eps}

    # -------------------------------------------------------------- stages
    def stage_tune(self):
        self._run("tune", "train", self.subset("train"), self.D.subset(self.D.ids("val")), self.D.subset(self.D.ids("val")),
                  "train->val", "tune")
        (self.results_dir / "tuned.json").write_text(json.dumps(self.tuned(), indent=1))
        print("tuned:", self.tuned())

    def stage_main(self):
        tuned = self.tuned()
        if tuned is None:
            print("  WARNING: no tune results; using config defaults (epochs / SVR C, epsilon)")
        self._run("main", "train+val", self.subset("train+val"), None, self.D.subset(self.D.ids("heldout")),
                  "train+val->heldout", "fixed", tuned)

    def stage_curves(self):
        tuned = self.tuned()
        val, test = self.D.subset(self.D.ids("val")), self.D.subset(self.D.ids("heldout"))
        for subset in self.D.splits["nested_training_sets_within_train"]:
            train = self.subset(subset)
            if len(train["ids"]) < int(self.cfg["eval"].get("min_curve_size", 2)):
                continue
            # CNN-Base: early stopping on val (as for the MLP baseline); CLIP: fixed epochs + tuned SVR
            mode = "tune" if self.kind == "cnn_base" else "fixed"
            self._run("curves", f"n{len(train['ids'])}", train, val, test, "nested_within_train->heldout", mode, tuned)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--stage", choices=["tune", "main", "curves", "all"], required=True)
    ap.add_argument("--set", nargs="*", default=[], help="override config values, e.g. train.epochs=3")
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    exp = Experiment(cfg)
    stages = ["tune", "main", "curves"] if args.stage == "all" else [args.stage]
    for s in stages:
        getattr(exp, f"stage_{s}")()


if __name__ == "__main__":
    main()
