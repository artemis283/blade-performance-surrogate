#!/usr/bin/env bash
# LAPTOP: copy results back from a GPU machine before it is wiped.
#   bash scripts/gpu_fetch.sh user@gpu-host
# - reports/results/cnn1d/ and logs/ are merged into this repo (results JSONs are committed,
#   so a later session on a fresh machine skips runs that already finished)
# - the remote MLflow store goes to mlruns_remote/<host>_<timestamp>/ (gitignored)
set -euo pipefail
HOST="${1:?usage: gpu_fetch.sh user@host}"
REMOTE="${REMOTE_DIR:-blade-performance-surrogate}"
cd "$(dirname "$0")/.."
STAMP="$(echo "$HOST" | tr -c 'a-zA-Z0-9\n' '_')_$(date +%Y%m%d_%H%M)"
mkdir -p reports/results/cnn1d logs "mlruns_remote/$STAMP"
rsync -avP "$HOST:$REMOTE/reports/results/cnn1d/" reports/results/cnn1d/
rsync -avP "$HOST:$REMOTE/logs/" "logs/"
rsync -avP "$HOST:$REMOTE/mlruns/" "mlruns_remote/$STAMP/"
echo "MLflow UI for this session:  mlflow ui --backend-store-uri sqlite:///mlruns_remote/$STAMP/mlflow.db"
