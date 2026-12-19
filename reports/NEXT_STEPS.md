# Baselines step 1: status and how to resume

Branch: `baselines/step1`. Paused on 2026-12-19 while the GP was re-running on validation. That run was stopped before it saved anything.

## Done (results saved)

- **Metrics:** `src/eval/metrics.py`, with tests in `tests/test_metrics.py` (9 passing).
- **Tracking:** `src/tracking.py` logs to a local MLflow store in `mlruns/`. It uses a SQLite file (`mlruns/mlflow.db`) because MLflow 3.18 refuses the plain-file store. `mlruns/` is gitignored.
- **Tuning (train 700 → val 150):** results in `reports/results/tuning.json`.
  - Ridge alphas are chosen per output.
  - MLP grid: best is hidden 128, depth 2, weight decay 1e-2, best epoch 59.
  - The GP has a **first-pass** val score of total_error 0.0021, with 95% coverage of 94–96%.
- **Main (train+val 850 → heldout 150):** results in `reports/results/main.json` for mean, op_cubic_ridge, pca_ridge and pca_mlp (5 seeds):

| Model | total_error |
|---|---|
| Mean predictor | 0.0221 |
| Omega, P only: cubic ridge | 0.0082 |
| PCA + ridge | 0.0055 |
| PCA + MLP | 0.0046 ± 0.0001 |

  `python -m scripts.results_table` prints the full per-output table.

## Known issue being fixed

In the first GP tuning run, all 10 random restarts were drawn from the full hyperparameter bounds. Every one converged to the trivial "all noise" optimum, so the default start always won (see the `lml` lists in `tuning.json`).

`GPRegressor._fit_one` in `src/models/baselines.py` now draws restarts from a plausible range: lengthscales 0.5–50, variance 0.3–3, noise 1e-6–1e-2, all on standardised data. This change is committed but has **not been run yet**.

## What's left to run

Run everything from the repo root with the env's Python:

```bash
cd blade-performance-surrogate
PY=/opt/anaconda3/envs/blade-surrogate/bin/python
export PYTHONWARNINGS=ignore

# 1. Re-tune the GP on train -> val with the new restarts (~20-30 min on M1 Max).
#    Check that restarts now reach different, non-trivial optima (printed lml lists).
$PY -m scripts.run_baselines --stage tune_gp

# 2. GP main run: train+val (850) -> heldout (~20-40 min). Adds mmgp_gp to main.json and
#    writes held-out predictions + predictive std to data/predictions/mmgp_gp_heldout.npz (gitignored).
$PY -m scripts.run_baselines --stage main --models mmgp_gp

# 3. Show the results table (review before making plots).
$PY -m scripts.results_table

# 4. Learning curves on the nested subsets (6..700) -> heldout, all 5 models (~30-45 min,
#    mostly the GP at n=354 and n=700). Writes reports/results/curves.json.
$PY -m scripts.run_baselines --stage curves
```

Then:

5. Write a plotting script for the figures in `reports/figures/`:
   - learning curves of total_error and Efficiency RRMSE against training size, one line per model;
   - GP predicted vs true Efficiency with ±1.96σ error bars, from `data/predictions/mmgp_gp_heldout.npz`;
   - the calibration numbers, already computed as the `cov95_*` and `cov68_*` metrics.
6. Write `reports/baselines.md`:
   - the results table;
   - the learning curves;
   - GP calibration;
   - a discussion: best model per output, the gap to MMGP's 0.0014, and the 64-mode PCA floor (Pressure 0.0015 and Temperature 0.0005 on val, the error from projecting the true fields onto the PCA basis).
7. Commit and push.

Notes:

- `main.json` and `curves.json` are updated in place: models already in them are kept, and re-running a model overwrites its entry.
- Never load the 200 PLAID test samples.
- The Rolls-Royce 1D CNN and deep mesh models belong to the next stage, not this one.
