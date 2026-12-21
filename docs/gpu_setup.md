# Running the 1D-CNN experiments on a GPU machine

The GPU machines are wiped between sessions, so setup is scripted end to end. The process has three parts:
- **Laptop:** push the data.
- **GPU machine:** run one setup script, which can also start the experiments.
- **Laptop:** fetch the results before the machine is wiped.

Nothing on the GPU machine needs sudo.

## Requirements

| | |
|---|---|
| GPU machine | Linux x86_64 with an NVIDIA GPU and driver (`nvidia-smi` works), plus `git`, `curl` and internet access |
| Disk | about 5 GB: Miniforge, the Python env and 1.1 GB of data |
| GPU memory | estimated under 4 GB at batch size 32 and 15,984 points (an estimate, not measured on a GPU yet) |
| Laptop | SSH access to the GPU machine (`ssh user@gpu-host` works) |

- **Data:** only `data/processed/` is copied (`rotor37_train.npz`, `rotor37_grid.npz`, `splits.json`).
  - This is public Rotor37 data: Safran, CC-BY-SA 4.0.
  - The GPU machine never needs the raw PLAID files, plaid or pyCGNS.
  - The 200 hidden-output test samples are not copied.
- **Python packages:** `requirements-gpu.txt`, which pins numpy, scipy, scikit-learn, torch, mlflow, PyYAML and pytest.
  - The PyPI `torch==2.16.0` wheel on Linux includes CUDA. If the driver is too old for it, `torch.cuda.is_available()` will be `False` in step 6 of the setup script.

## 1. Laptop: push data and the setup script

```bash
cd blade-performance-surrogate
bash scripts/gpu_push.sh user@gpu-host
```

This does three things:
- writes `data/processed/SHA256SUMS`;
- rsyncs the three data files and the checksum file to `~/rotor37_data/` on the GPU machine;
- copies `scripts/gpu_setup.sh` to the GPU machine's home directory.

## 2. GPU machine: one command

```bash
ssh user@gpu-host
bash gpu_setup.sh --run          # or without --run to set up only
```

`gpu_setup.sh` runs these steps:
1. Shows the GPU (`nvidia-smi`).
2. Installs Miniforge in `~/miniforge3`, if conda isn't already there. This is a user-level install.
3. Clones `https://github.com/artemis283/blade-performance-surrogate.git`, branch `models/cnn1d`, into `~/blade-performance-surrogate`, or pulls if it's already there.
4. Creates the conda env `blade-surrogate` (Python 3.11) and runs `pip install -r requirements-gpu.txt`.
5. Links `~/rotor37_data/*` into `data/processed/` and verifies the SHA-256 checksums.
6. Checks that CUDA is visible and runs the unit tests (`pytest`).
7. With `--run`, starts `scripts/gpu_run_all.sh` in the background with `nohup`. Its log is `logs/run_all.log`, plus one log per config in `logs/<config>.log`.

You can override settings through environment variables: `BRANCH`, `WORKDIR`, `DATA_DIR`, `ENV_NAME` and `REPO_URL`. For example: `BRANCH=main bash gpu_setup.sh`.

Follow progress with:

```bash
tail -f ~/blade-performance-surrogate/logs/run_all.log
tail -f ~/blade-performance-surrogate/logs/clip_svr.log
watch -n 5 nvidia-smi
```

### What gets run

`scripts/gpu_run_all.sh` runs these configs in order, each with all three stages:

| Config | Model | Coordinates |
|---|---|---|
| `configs/cnn_base.yaml` | CNN-Base | global standardisation (default) |
| `configs/clip_svr.yaml` | CNN-Physics (CLIP) + SVR | global standardisation |
| `configs/cnn_base_perblade.yaml` | CNN-Base | per-blade [-1, 1] (paper) |
| `configs/clip_svr_perblade.yaml` | CNN-Physics (CLIP) + SVR | per-blade [-1, 1] |

The three stages are:

| Stage | Train on | Score on | Purpose |
|---|---|---|---|
| tune | train (700) | val | 5 seeds; picks epochs (CNN-Base) or SVR C/epsilon (CLIP) |
| main | train+val (850) | heldout | 5 seeds |
| curves | nested subsets (6–700) | heldout | 5 seeds each |

Each config is 50 fits: 5 tune, 5 main and 40 learning-curve fits (8 subsets × 5 seeds).

To run only some configs, or a single stage:

```bash
CONFIGS="configs/clip_svr.yaml" bash scripts/gpu_run_all.sh
python -m scripts.run_cnn1d --config configs/clip_svr.yaml --stage main
python -m scripts.run_cnn1d --config configs/clip_svr.yaml --stage main --set train.batch_size=128
```

### Interruptions

- **Within a session:** just re-run the same command.
  - Finished (stage, subset, seed) runs are skipped. Their results are in `reports/results/cnn1d/<config>/<stage>.json`.
  - An interrupted run resumes from its last checkpoint, saved every 5 epochs in `runs/<config>/...`.
  - A checkpoint is deleted once its run's results are saved.
- **Across sessions (machine wiped):** fetch the results (step 3), then commit `reports/results/cnn1d/` and push. A fresh machine's clone then already has those results and skips the finished runs. Anything that was still mid-run when the machine was wiped restarts from the beginning.

### Energy

On CUDA, each run samples `nvidia-smi` power draw every second and integrates it into watt-hours. This is GPU board power only: no CPU, RAM or cooling.
- The result is logged to MLflow as `energy_wh` and `gpu_mean_power_w`, and stored in the results JSON.
- On a Mac (MPS) or CPU, energy isn't measured, and the run is tagged `energy_measured=False`.

## 3. Laptop: fetch the results before the machine is wiped

```bash
bash scripts/gpu_fetch.sh user@gpu-host
git add reports/results/cnn1d && git commit -m "CNN1D results from GPU session" && git push
```

This copies:

| From the GPU machine | To the laptop | Committed? |
|---|---|---|
| `reports/results/cnn1d/` (results and summaries for every run) | `reports/results/cnn1d/` | yes |
| `logs/` | `logs/` | no (gitignored) |
| the GPU machine's MLflow store | `mlruns_remote/<host>_<timestamp>/` | no (gitignored) |

To view a session's MLflow runs:

```bash
mlflow ui --backend-store-uri sqlite:///mlruns_remote/<host>_<timestamp>/mlflow.db
```

- Metrics, parameters and tags all show up.
- The artifact links (configs and training histories) point to paths on the GPU machine. The same information is in `reports/results/cnn1d/` and in `mlruns_remote/<...>/artifacts/`.

The GPU machine also writes `results_bundle.tar.gz` at the end of `gpu_run_all.sh`. It's a single-file backup, if you'd rather `scp` one file.

## Notes

- **Device:** chosen automatically, in the order CUDA, Apple MPS, CPU. Set `device: cuda` or `cpu` in a config, or pass `--set device=cpu`, to force one.
- **Smoke tests:** `configs/smoke_*.yaml` (50 samples, 4 epochs, 2 seeds) log to the separate MLflow experiment `rotor37-cnn1d-smoke`. Use them to check the pipeline, not for results.
- **Never use the PLAID test set:** no test samples are copied or loaded on the GPU machine.
