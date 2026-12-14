#!/usr/bin/env bash
# Main paper configuration: COD10K + CAMO, 352 x 352, 100 epochs.
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON=${PYTHON:-python}
DATA_ROOT=${DATA_ROOT:-/data/COD}
SAVE_DIR=${SAVE_DIR:-runs/deenet_r50_eb4_352}
"$PYTHON" train.py \
  --config configs/deenet_r50_eb4_352.json \
  --data-root "$DATA_ROOT" \
  --save-dir "$SAVE_DIR" \
  --epochs 100 --batch-size 12 --lr 1e-4 --min-lr 1e-5 \
  --eval-every 5 --num-workers 8 \
  --val-fraction 0.1 --val-seed 42 \
  --gate-mode mul --device auto
