#!/usr/bin/env bash
# Structure, metric, validation split and end-to-end synthetic smoke test.
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON=${PYTHON:-python}
RUN_DIR=$(mktemp -d "${TMPDIR:-/tmp}/deenet-smoke.XXXXXX")
trap 'rm -rf "$RUN_DIR"' EXIT

"$PYTHON" tests/test_model_shapes.py
"$PYTHON" tests/test_datasets_metrics.py
"$PYTHON" tools/make_toy_dataset.py \
  --out "$RUN_DIR/toy" --n-train 8 --n-test 4 --size 128
"$PYTHON" train.py \
  --config configs/debug_cpu.json \
  --data-root "$RUN_DIR/toy" \
  --train-root "$RUN_DIR/toy/train" \
  --save-dir "$RUN_DIR/run" \
  --epochs 1 --batch-size 2 --num-workers 0 \
  --eval-every 1 --device auto
"$PYTHON" test.py \
  --config configs/debug_cpu.json \
  --checkpoint "$RUN_DIR/run/best.pth" \
  --data-root "$RUN_DIR/toy" \
  --datasets cam --batch-size 1 --num-workers 0 \
  --device auto --out "$RUN_DIR/metrics.json"
