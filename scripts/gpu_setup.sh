#!/usr/bin/env bash
# One-shot setup (and optional launch) on a FRESH Linux GPU machine. No sudo needed.
#
#   bash gpu_setup.sh            # set up and verify only
#   bash gpu_setup.sh --run      # set up, verify, then start all experiments in the background
#
# Expects the processed data in $DATA_DIR (default ~/rotor37_data), copied there
# from the laptop with scripts/gpu_push.sh. See docs/gpu_setup.md.
set -euo pipefail

REPO_URL="${REPO_URL:-https://github.com/artemis283/blade-performance-surrogate.git}"
BRANCH="${BRANCH:-models/cnn1d}"
WORKDIR="${WORKDIR:-$HOME/blade-performance-surrogate}"
DATA_DIR="${DATA_DIR:-$HOME/rotor37_data}"
ENV_NAME="${ENV_NAME:-blade-surrogate}"
CONDA_HOME="${CONDA_HOME:-$HOME/miniforge3}"

step() { printf '\n=== %s\n' "$*"; }

step "1/7 GPU"
if command -v nvidia-smi >/dev/null; then
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
else
  echo "WARNING: nvidia-smi not found; training will fall back to CPU and energy will not be measured."
fi

step "2/7 conda (Miniforge, user-level install in $CONDA_HOME)"
if ! command -v conda >/dev/null && [ ! -x "$CONDA_HOME/bin/conda" ]; then
  curl -fsSL -o /tmp/miniforge.sh "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-$(uname -m).sh"
  bash /tmp/miniforge.sh -b -p "$CONDA_HOME"
fi
# shellcheck disable=SC1091
source "$( { command -v conda >/dev/null && conda info --base; } || echo "$CONDA_HOME")/etc/profile.d/conda.sh"

step "3/7 repository ($BRANCH)"
if [ -d "$WORKDIR/.git" ]; then
  git -C "$WORKDIR" fetch origin && git -C "$WORKDIR" checkout "$BRANCH" && git -C "$WORKDIR" pull --ff-only origin "$BRANCH"
else
  git clone --branch "$BRANCH" "$REPO_URL" "$WORKDIR"
fi
cd "$WORKDIR"
git log --oneline -1

step "4/7 Python env '$ENV_NAME' (Python 3.11, requirements-gpu.txt)"
if ! conda env list | grep -qE "^$ENV_NAME\s"; then
  conda create -y -q -n "$ENV_NAME" python=3.11
fi
conda activate "$ENV_NAME"
pip install -q --upgrade pip
pip install -q -r requirements-gpu.txt

step "5/7 data ($DATA_DIR -> data/processed)"
mkdir -p data/processed
for f in rotor37_train.npz rotor37_grid.npz splits.json SHA256SUMS; do
  [ -f "$DATA_DIR/$f" ] || { echo "ERROR: missing $DATA_DIR/$f (run scripts/gpu_push.sh on the laptop first)"; exit 1; }
  ln -sf "$DATA_DIR/$f" "data/processed/$f"
done
(cd "$DATA_DIR" && sha256sum -c SHA256SUMS)

step "6/7 checks (CUDA, unit tests)"
python - <<'EOF'
import torch
from src.train.cnn1d import select_device
print("torch", torch.__version__, "| CUDA available:", torch.cuda.is_available(), "| device:", select_device())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
EOF
python -m pytest -q tests

step "7/7 launch"
if [ "${1:-}" = "--run" ]; then
  mkdir -p logs
  nohup bash scripts/gpu_run_all.sh > logs/run_all.log 2>&1 &
  echo "started (pid $!). Follow with:  tail -f $WORKDIR/logs/run_all.log"
else
  echo "setup done. Start the experiments with:"
  echo "  cd $WORKDIR && conda activate $ENV_NAME && nohup bash scripts/gpu_run_all.sh > logs/run_all.log 2>&1 &"
fi
