#!/usr/bin/env bash
# Run every 1D-CNN experiment config (all stages: tune -> main -> curves), one after another.
# Safe to re-run: finished runs are skipped and interrupted ones resume from checkpoints.
#   CONFIGS="configs/clip_svr.yaml" bash scripts/gpu_run_all.sh   # run a subset
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONWARNINGS=ignore MLFLOW_DISABLE_AGENT_HINT=1
CONFIGS="${CONFIGS:-configs/cnn_base.yaml configs/clip_svr.yaml configs/cnn_base_perblade.yaml configs/clip_svr_perblade.yaml}"
mkdir -p logs
for cfg in $CONFIGS; do
  name=$(basename "$cfg" .yaml)
  echo "=== $(date -Is) start $name"
  if python -u -m scripts.run_cnn1d --config "$cfg" --stage all >> "logs/$name.log" 2>&1; then
    echo "=== $(date -Is) done  $name"
  else
    echo "=== $(date -Is) FAILED $name (see logs/$name.log); continuing"
  fi
done
tar czf results_bundle.tar.gz reports/results/cnn1d mlruns logs
echo "=== $(date -Is) all done; bundle: $(pwd)/results_bundle.tar.gz"
