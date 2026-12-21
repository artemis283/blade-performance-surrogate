#!/usr/bin/env bash
# LAPTOP: copy the processed Rotor37 data and the setup script to a GPU machine.
#   bash scripts/gpu_push.sh user@gpu-host
set -euo pipefail
HOST="${1:?usage: gpu_push.sh user@host}"
cd "$(dirname "$0")/.."
FILES="rotor37_train.npz rotor37_grid.npz splits.json"
(cd data/processed && shasum -a 256 $FILES > SHA256SUMS)
ssh "$HOST" 'mkdir -p ~/rotor37_data'
rsync -avP $(for f in $FILES SHA256SUMS; do echo "data/processed/$f"; done) "$HOST:rotor37_data/"
scp scripts/gpu_setup.sh "$HOST:"
echo "now on the GPU machine:  bash gpu_setup.sh --run"
