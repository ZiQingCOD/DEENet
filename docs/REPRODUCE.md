# Reproduction guide

## 1. Environment

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 2. Data

Arrange CAMO, COD10K and NC4K as shown in `README.md`. For the nested COD10K
package, use:

```bash
python train.py \
  --config configs/deenet_cod10k_nested.json \
  --data-root /path/to/COD10K_package \
  --save-dir runs/deenet_nested
```

## 3. Validation-only model selection

The default main configuration uses a deterministic 10% holdout from the
training source. The split seed is 42.

```bash
python train.py \
  --config configs/deenet_r50_eb4_352.json \
  --data-root /path/to/COD \
  --save-dir runs/deenet \
  --val-fraction 0.1 \
  --val-seed 42 \
  --device auto
```

The training source is 4,040 images in the provided package. At this fraction,
the expected split is 3,636 train and 404 validation images. Test partitions are
never loaded by the training script.

## 4. Full and controlled runs

```bash
python train.py ... --gate-mode mul
python train.py ... --gate-mode constant --gate-value 0.5
python train.py ... --gate-mode permute
python train.py ... --gate-mode add --no-gradient-channel
```

Use separate result directories for every run. Do not overwrite a completed run.

## 5. Final evaluation

```bash
python test.py \
  --config configs/deenet_r50_eb4_352.json \
  --checkpoint runs/deenet/best.pth \
  --data-root /path/to/COD \
  --save-preds preds/deenet \
  --out reports/deenet_metrics.json
```

Each test set should be evaluated once with the selected checkpoint.

## 6. Archive every reported result

- `config_resolved.json`
- `train_log.csv`
- `best.pth` and `last.pth`
- `summary.json`
- JSON and per-image CSV metrics
- saved prediction masks
- environment version list
- split manifest

Archive the release with a DOI or immutable tag before submission.
