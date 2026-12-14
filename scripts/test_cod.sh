#!/usr/bin/env bash
# Evaluate the selected checkpoint and save native-resolution predictions.
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON=${PYTHON:-python}
DATA_ROOT=${DATA_ROOT:-/data/COD}
CKPT=${CKPT:-runs/deenet_r50_eb4_352/best.pth}
"$PYTHON" test.py --config configs/deenet_r50_eb4_352.json \
  --checkpoint "$CKPT" --data-root "$DATA_ROOT" \
  --save-preds preds/deenet --out reports/deenet_metrics.json \
  --device auto
