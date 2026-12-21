# 1D-CNN (Forrester et al., GT2026) on Rotor37: implementation and smoke test

These are pipeline checks only. None of these numbers are results.

## What was implemented

| Part | File | Notes |
|---|---|---|
| Aerofoil "3D spiral" | `src/data/aerofoil.py` | O-grid rings 27–100 (74 × 216 = 15,984 points × xyz), flattened ring by ring from hub to tip. The `data.resample: [101, 300]` option interpolates along the grid lines (spanwise open, chordwise periodic) |
| Coordinate scaling | same | `global_std`: per-axis mean/std over all training points (default). `per_blade_minmax`: the paper's per-blade [-1, 1], which we read as per axis |
| Physics field | same | surface Pressure on the same 15,984-point sequence, z-scored per column with training statistics |
| Geometry encoder | `src/models/cnn1d.py` | Figure 6: Conv1d with kernel 3 and stride 2, channels 32 → 1024 (6 layers), then 1024 → FC → 128 |
| CNN-Base | same | encoder + MLP head (256, 256) on [embedding, `Omega`, `P`] → 3 standardised scalars, trained with MSE |
| CNN-Physics (CLIP) | same | encoder + a single linear physics projection (15,984 → 128), symmetric InfoNCE, learnable temperature (initial 0.07, not weight-decayed) |
| Stage 2 | `src/train/cnn1d.py` | frozen encoder; one SVR per scalar, poly-2 kernel, on standardised [embedding, `Omega`, `P`]. C and epsilon chosen per scalar on val |
| Runner | `scripts/run_cnn1d.py` + `configs/*.yaml` | stages tune / main / curves / all, 5 seeds, MLflow logging, resume, `--set` overrides |
| Engineering | `src/train/cnn1d.py` | device order CUDA → MPS → CPU; atomic checkpoint every N epochs, with exact resume (unit-tested); `nvidia-smi` power sampling integrated to Wh |
| Tests | `tests/test_cnn1d.py` | 9 tests, all passing: Figure 6 length halving, model shapes, hand-checked CLIP loss, spiral order, resampling, scalers, SVR, checkpoint-resume equivalence, CLIP training |

### Adaptations and interpretations (the paper does not specify these)

**How the conv output becomes the 1024 vector.**
- After the last conv layer there are 1024 channels × about 250 positions (about 470 in the paper).
- Figure 6 then shows a 1024 vector followed by 128.
- We use global average pooling. Flattening would need about 0.5 billion weights at the paper's input size.

**Activation and normalisation.**
- We use LeakyReLU(0.2) with BatchNorm after each conv. This follows BezierGAN, which the paper cites as its inspiration.
- Padding is 1, so each layer halves the length, as in Figure 6 (30,100 → 15,050 → 7,525).

**Inconsistencies in the paper.**
- Figure 6 shows 30,100 input points, but the text says 30,300 (101 × 300).
- The figure's physics vector also has 30,100 entries, but the text describes an 85 × 100 = 8,500 exit-plane enthalpy grid.

**Physics field.** We use surface Pressure, because Rotor37 has no exit-plane enthalpy.

**Operating point.** `Omega` and `P` are extra inputs to the head and the SVR. The paper had a single operating point.

**SVR settings.**
- The paper used MATLAB `fitrsvm` defaults with a polynomial-2 kernel.
- We use scikit-learn `SVR(kernel="poly", degree=2, gamma="scale", coef0=1)` on standardised inputs and targets.
- C and epsilon are tuned on val. On standardised targets, MATLAB's defaults correspond to roughly C ≈ 1 and epsilon ≈ 0.1.

**Epochs.**
- CNN-Base: the tune stage early-stops on val (patience 20), and the main stage trains for the median best epoch.
- CLIP: always 100 epochs, as in the paper.

**Comparison with the GP.** These models have no field outputs, so they are compared with the GP on the scalar metrics only (RRMSE, R² and %RMSE/range).

## Smoke test (laptop, Apple M1 Max, MPS)

The smoke configs use 50 training samples, 4 epochs and 2 seeds, and run all three stages. Everything ran end to end for both models in **1 min 58 s**: 28 fits per model.

Checked:
- Results JSONs, summaries and tuned settings are written.
- Every fit is logged to MLflow (experiment `rotor37-cnn1d-smoke`) with device `mps`, train time, git commit and `energy_measured=False`, since there's no NVIDIA GPU.
- Finished runs are skipped when re-run.
- Checkpoints are deleted after each run.

With 4 epochs the networks barely move, so a slightly longer learnability check was run: 300 training samples, 30 epochs, 1 seed, scored on val.

| Model | Training | Val Efficiency RRMSE | Val Efficiency R² | Time (MPS) |
|---|---|---:|---:|---:|
| CNN-Base | val MSE 1.04 → 0.13 | 0.0056 | 0.76 | 65 s |
| CNN-Physics (CLIP) + SVR | CLIP loss 4.67 → 0.28; geometry → pressure retrieval on val 55% (chance 0.7%) | 0.0055 | 0.77 | 70 s |

Both models learn. These are not results: they use 300 samples, 30 of the 100 epochs and one seed.

**Fixes made after the smoke test:**
- The CLIP temperature is now excluded from weight decay, as in CLIP.
- The SVR C grid is extended to 1000, because C = 100, the old maximum, was chosen.

**Rough cost of a full run:**
- MPS throughput is about 0.008 s per sample-epoch, so one 850-sample, 100-epoch fit takes about 11 min on the laptop.
- A full config (50 fits) would take about 3 h on MPS.
- On a GPU it should be several times faster. This is not measured yet; the energy numbers will come from the GPU runs.

## Next

Run the four configs on a GPU machine, following `docs/gpu_setup.md`. The configs are `cnn_base`, `clip_svr`, `cnn_base_perblade` and `clip_svr_perblade`.
