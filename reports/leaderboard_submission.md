# Rotor37 leaderboard submission: gp-v1

- **Branch:** `leaderboard/gp-v1`.
- **Model:** the MMGP-style GP baseline from `reports/baselines.md`, refitted on all 1,000 training samples.
  - **Inputs:** 32 geometry PCA modes, plus `Omega` and `P`.
  - **Fields:** Pressure and Temperature, each through 64 PCA modes.
  - **Kernel:** C × Matern-5/2 with one lengthscale per input (ARD), plus White noise.
- **Team name:** Artemis.
- **Status:** the submission file is built but **not submitted**; it will be submitted manually.

## 1. Restarts: 3 instead of 10 (a deliberate cost and energy decision)

Both runs use the main protocol: train on train+val (850), score on heldout (150). Everything else is the same.

| Metric | 10 restarts | 3 restarts | Change |
|---|---:|---:|---:|
| RRMSE Density | 0.004480 | 0.004480 | 0.00% |
| RRMSE Pressure | 0.004462 | 0.004462 | 0.00% |
| RRMSE Temperature | 0.001002 | 0.001002 | 0.00% |
| RRMSE Massflow | 0.000769 | 0.000769 | 0.00% |
| RRMSE Compression ratio | 0.000756 | 0.000756 | −0.00% |
| RRMSE Efficiency | 0.000930 | 0.000930 | −0.00% |
| **total_error** | **0.002066** | **0.002066** | **−0.00%** |
| Efficiency R² | 0.9916 | 0.9916 | 0.00% |
| Efficiency %RMSE/range | 1.850 | 1.850 | −0.00% |
| Efficiency 95% coverage | 95.3% | 95.3% | 0 |
| **Training time** | **1,686 s** | **693 s** | **−59%** |

Training ran on CPU (Apple M1 Max), with restarts in parallel on 8 cores. Both runs are in MLflow, experiment `rotor37-baselines-main`, as `mmgp_gp-seed0` and `mmgp_gp_r3-seed0`.

**Why the results are identical:**
- Restarts are drawn from a plausible hyperparameter range.
- Nearly all of them converge to the same optimum as the default starting point.
- So extra restarts change nothing: every per-output error is identical to better than 0.01%.

**Decision:** use 3 restarts from now on. This cuts GP training time and energy by about 60% at no measurable cost in accuracy. The paper (MMGP §4.2) used 10.

When the model was refitted on all 1,000 samples, all 4 starts per output again reached the same optimum, to within 6 log-likelihood units out of about 67,600 (see `models/gp_v1/metadata.json`).

## 2. Submission rules (checked 2026-12-21)

**Sources:**
- The Hugging Face Space PLAIDcompetitions/Rotor37Benchmark. Its Files tab only holds a Dockerfile for the generic `huggingface/competitions` app.
- The app's Competition, Dataset, Rules and Submission-information pages.
- The PLAID docs "PLAID Benchmarks" page.
- The official github.com/PLAID-lib/plaid-benchmarks repository, file `MMGP/Rotor37/run_rotor37.py`.
- The `plaid` library itself has **no submission helper**.

**File format:**
- A **pickle (`.pkl`)** of a Python **list of 200 dicts**, one per test sample.
- The list follows the order of `problem.get_split('test')`, which is ids **1000 to 1199 in ascending order**.
- Each dict has exactly six keys:
  - `Density`, `Pressure`, `Temperature`: 1D float arrays of length 29,773, in mesh node order.
  - `Massflow`, `Compression_ratio`, `Efficiency`: floats.
- There are no sample ids in the file; position in the list identifies each sample.

**Outputs:**
- All six outputs are required, **including Density**, which is scored as its own term.

**Scoring:**
- The published scoring function is identical to `src/eval/metrics.py`.
- Ranking is by `total_error`, the mean of the six RRMSEs.

**How to submit:**
- Log in to Hugging Face, then log in again inside the competition app (bottom-left).
- Upload the file under "New submission".
- The leaderboard name is your team name, which you can change.
- Adding contact details to the submission description is optional; only do it if you want the organisers to recognise you.

**Limits:**
- **1 submission per day.**
- Predictions must be computed on your own resources.

**Visibility:**
- The test set is split into hidden public and private subsets.
- The **public leaderboard is visible to everyone** and scores the public subset only.
- The private leaderboard is visible only to admins.
- Admins may change the scoring or reset the leaderboard at any time.
- There is no end date and there are no prizes.

**Context:**
- The public leaderboard on 2026-12-21 ranged from 0.0004 (rank 1) to MMGP at 0.0014 (rank 9). Baburu (0.0020) and Stealth (0.0023) sit at ranks 11–12.
- MMGP's benchmark script differs from the paper and from this model:
  - 40 geometry modes;
  - 80 field modes, after per-node MinMax scaling;
  - one joint GP for the three scalars;
  - Density modelled by its own GP;
  - GPy with 5 restarts.
- Those differences are candidates for a gp-v2, to be validated on our held-out split before submitting.

## 3. Training on all 1,000 samples

| | |
|---|---|
| Training data | PLAID `train_1000` split, ids 0–999 (train + val + heldout) |
| Preprocessing fitted on | all 1,000 samples: geometry PCA (32), field PCAs (64 each), input standardisation |
| GPs | 3 scalar GPs, plus 2 multi-output field GPs; 3 random restarts plus the default start |
| **Training time** | **946 s** (about 16 min, M1 Max CPU, 8 parallel workers) |
| Saved model | `models/gp_v1/model.joblib` (75 MB, gitignored) plus `models/gp_v1/metadata.json` |
| Metadata | git commit `a339b56`, date, hyperparameters, fitted kernels, log-likelihoods, library versions, hardware |
| MLflow | experiment `rotor37-leaderboard`, runs `gp_v1-fit-all-1000` and `gp_v1-submission-file` |

To load the model, call `joblib.load("models/gp_v1/model.joblib")`, which returns a `src.models.baselines.Surrogate`. Then call `.predict({"points": (n, 29773, 3), "inputs": (n, 2) [Omega, P]})`.
- Normals are not used.
- The pickle depends on the library versions recorded in the metadata, so loading it needs scikit-learn 1.9.1 and numpy 2.4.6.

The test inputs (coordinates, `Omega`, `P`) were read with `save_test_inputs_npz`. It raises an error if a test sample contains any output, or if its mesh differs from the training mesh. Neither happened. No test outputs exist in the release.

## 4. Sanity checks before writing the file

All results are in `reports/results/submission_checks_gp_v1.json`.

| Check | Result |
|---|---|
| Shapes and order | 200 records; ids 1000–1199 ascending, matching `problem.get_split('test')`; fields of length 29,773; 6 keys each ✅ |
| NaN or Inf | none, checked both in memory and after reloading the written `.pkl` ✅ |
| Density = P / (287 T) | holds exactly: max relative deviation 0.0 ✅ |
| Test mesh topology | identical connectivity to training ✅ |
| Test `Omega` range | 1620.45–1799.55, inside the training range 1620.09–1799.91 ✅ |
| Test `P` range | 358,845–376,655 Pa, inside the training range 358,809–376,691 ✅ |
| Test geometry | 99.8% of the 32 PCA coefficients fall inside the training range; max \|z\| 3.99 for test vs 3.94 for training ✅ |
| Massflow | predicted 18.14–20.51, 100% inside the training range; mean 19.50 vs 19.51 in training ✅ |
| Compression ratio | predicted 1.854–2.101, 100% inside; mean 1.983 vs 1.984 ✅ |
| Efficiency | predicted 0.8484–0.8928, 99% inside: 2 samples are up to 0.0014 above the training maximum of 0.8914 (see below) ✅ |
| Fields, within the per-node training envelope | Density 99.7%, Pressure 99.7%, Temperature 99.9%; ≥ 99.93% within the envelope plus 5% ✅ |
| Field variability | spread of predicted Pressure across test samples: median 3.21 kPa per node, vs 3.24 kPa in training |
| Predictions vs mean field | predictions differ from the training mean field by about 2% (relative RMS), so they are not collapsing to the mean ✅ |

The two Efficiency predictions above the training maximum are only 0.0014 over it. That is within 2σ of the GP's typical uncertainty for Efficiency, which averages 0.0007.

![Predicted test vs training distributions](figures/19_gp_v1_test_vs_train_distributions.png)

*Figure 19: Predicted test outputs (200) against true training outputs (1,000). The top row shows the scalars; the bottom row shows the blade-average of each field per sample. The distributions match.*

![Pressure spot-check](figures/20_gp_v1_test_pressure_spotcheck.png)

*Figure 20: Predicted Pressure for two test samples, unwrapped to the 133 × 216 O-grid (`field[ogrid]`), next to the nearest training sample's true Pressure. Nearness is measured on the standardised geometry PCs plus `Omega` and `P`. Test 1189 is the test sample closest to the training data, and test 1018 the farthest. The shock position, tip-leakage region and suction-side low-pressure region all match.*

## 5. Submission file

- **File:** `submissions/gp_v1.pkl` (143 MB, gitignored).
- **To regenerate it:** `python -m scripts.make_submission --name gp_v1`. This uses the saved model and re-runs all the checks above.
- **To retrain from scratch:** `python -m scripts.train_final --name gp_v1 --gp-restarts 3`, about 16 minutes.

**How to submit:**
1. Open https://huggingface.co/spaces/PLAIDcompetitions/Rotor37Benchmark and log in to Hugging Face.
2. Log in to the competition as well, using the login at the bottom-left of the app.
3. Set the team name to **Artemis**. Remember this name appears on the public leaderboard.
4. Go to **New submission** and upload `submissions/gp_v1.pkl`. Use a description such as "gp-v1: MMGP-style GP, 32 geometry / 64 field PCA modes". Add contact details only if you want the organisers to recognise you.
5. Check **My submissions** and the public leaderboard for the score. You can make only one submission per day.

## 6. Leaderboard result

*(To be filled in after submitting.)*

- Submission date:
- Public total_error:
- Per-output RRMSE (Density / Pressure / Temperature / Massflow / Compression_ratio / Efficiency):
- Public rank:
- Comparison with our local held-out total_error of **0.0021** (850 → 150), and with the expected small gain from training on 1,000 samples (about 0.0019 extrapolated from the learning curve):
- Notes:
