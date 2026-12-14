# DEENet

Reference PyTorch implementation for **Gradient-guided edge-semantic fusion
network for camouflaged object detection**.

DEENet uses Sobel responses from an edge feature as a spatial selection signal
inside semantic fusion. The response is both the 65th input channel of a
five-group convolution and a multiplicative gate on the channel-mixed fusion
increment. A neighbour connection decoder combines three semantic levels and
gates the final mask with the learned edge probability.

## Authors

- Chuang Li
- Dongju Shi
- Chunyu Han (corresponding author, hanchunyu@mdjmu.edu.cn)

All authors are affiliated with the School of Health Management, Mudanjiang
Medical University, Mudanjiang, Heilongjiang, China.

## Method overview

```text
image -> Res2Net-50 -> EEM -> edge feature f_e
      -> EfficientNet-B4 -> SFE -> E3/E4/E5

f_e -> Sobel -> gradient gate G_w
E3/E4/E5 + G_w -> GIT -> F3/F4/F5 -> NCD -> mask + edge
```

The implementation includes:

- EEM with low-frequency attention and high-frequency AttnConv branches.
- SFE with verified EfficientNet-B4 channel counts of 56, 160 and 1792.
- GIT with the required 65-to-65 grouped convolution and 1x1 compression.
- NCD with probability-domain edge gating and logit-stable output.
- Weighted IoU, weighted BCE and edge MSE losses.
- S-alpha, weighted F-beta, E-phi and MAE implemented without OpenCV.
- Deterministic validation splitting from the training source.
- Parameter-matched constant-gate, permuted-gate and no-gradient-channel
  controls for mechanism isolation.
- CPU, CUDA and Apple MPS device selection.

## Installation

```bash
git clone https://github.com/ZiQingCOD/DEENet.git
cd DEENet
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Python 3.10 or newer is recommended.

## Quick smoke test

The synthetic workflow does not require COD data and runs on CPU:

```bash
bash scripts/smoke_test.sh
```

The script runs all structural and metric tests, creates a tiny dataset, trains
one epoch with a held-out validation split, and evaluates the saved checkpoint.

## Data layout

The loader supports the standard separate dataset layout:

```text
data/COD/
|-- CAMO/
|   |-- Imgs/Train/*.jpg    GT/Train/*.png
|   `-- Imgs/Test/*.jpg     GT/Test/*.png
|-- COD10K/
|   |-- Imgs/Train/*.jpg    GT/Train/*.png
|   `-- Imgs/Test/*.jpg     GT/Test/*.png
`-- NC4K/
    |-- Imgs/*.jpg          GT/*.png
    `-- Instance/*.png
```

It also supports the nested `COD10K/Train/{Imgs,GT,Edge}` and
`COD10K/Test/{CAMO,COD10K,CHAMELEON,NC4K}` package through
`configs/deenet_cod10k_nested.json`.

## Training

The main configuration uses a 352 x 352 input, batch size 12, 100 epochs,
Adam (beta1 = 0.9, beta2 = 0.99) and cosine annealing from 1e-4 to 1e-5.

```bash
python train.py \
  --config configs/deenet_r50_eb4_352.json \
  --data-root /path/to/COD \
  --save-dir runs/deenet \
  --device auto
```

`configs/deenet_r50_eb4_352.json` sets
`data.validation_from_train.fraction` to 0.1. The split is deterministic and
contains only training-source images. Test partitions are not read during
training or model selection. `best.pth` is created only from validation
metrics; without a validation loader, training saves `last.pth` only.

The split can be overridden without editing JSON:

```bash
python train.py ... --val-fraction 0.1 --val-seed 42
```

## Gate controls

Use the same training configuration and change only the GIT gate:

```bash
# Full multiplicative spatial gate
python train.py ... --gate-mode mul

# Constant gate with identical grouped convolution and parameter count
python train.py ... --gate-mode constant --gate-value 0.5

# Spatially permuted gate that preserves each map's value histogram
python train.py ... --gate-mode permute

# Keep the 65-channel path but set the gradient input channel to zero
python train.py ... --gate-mode add --no-gradient-channel
```

These controls address the attribution question left open in the manuscript:
whether gains arise from spatial gradient selection or from grouped channel
coding.

## Evaluation

```bash
python test.py \
  --config configs/deenet_r50_eb4_352.json \
  --checkpoint runs/deenet/best.pth \
  --data-root /path/to/COD \
  --save-preds preds/deenet \
  --out reports/deenet_metrics.json \
  --device auto
```

Metrics are computed at native ground-truth resolution. Saved masks are
8-bit probability maps and can be recomputed independently:

```bash
python -m metrics.sod_metrics \
  --pred preds/deenet/CAMO \
  --gt /path/to/COD/CAMO/GT/Test \
  --save-csv reports/camo_recomputed.csv
```

## Reported results

The manuscript reports the following single-run aggregate values:

| Dataset | S-alpha | F-beta-omega | E-phi | MAE |
|---|---:|---:|---:|---:|
| CAMO-Test | 0.850 | 0.789 | 0.908 | 0.055 |
| COD10K-Test | 0.829 | 0.707 | 0.911 | 0.031 |
| NC4K-Test | 0.862 | 0.795 | 0.916 | 0.039 |

The table is a bounded comparison. Baseline values are literature reports and
were not retrained in this repository. The manuscript also reports the negative
boundary that ZoomNet is stronger on three COD10K-Test metrics.

## Reproduction boundary

This repository is a cleaned reference implementation. It does not contain the
original training checkpoints, 100-epoch logs or per-image prediction set used
for the manuscript table. The automatic tests and synthetic run verify software
paths, not exact reproduction of the reported aggregate values.

Before publishing a result, preserve and release:

1. resolved configuration and source-data split manifest;
2. `best.pth` and `last.pth`;
3. complete `train_log.csv`;
4. saved native-resolution predictions;
5. per-image metrics;
6. gate-control runs and source data for threshold curves.

## Verification

```bash
python tests/test_model_shapes.py
python tests/test_datasets_metrics.py
python -m pytest -q tests
```

The release was checked on Apple MPS with PyTorch 2.15.0, torchvision 0.29.2,
NumPy 2.4.6 and Pillow 13.0.0. The test suite covers model shapes, gate controls,
metric bounds, dataset layouts, augmentation determinism, checkpoint-safe RNG
metadata and train/validation separation.

## Data and licensing

CAMO, COD10K and NC4K remain subject to their original dataset licences. The
code in this repository is released under the MIT License. Pretrained backbone
weights retain their original licences.

## Citation

```bibtex
@article{li2026deenet,
  title   = {Gradient-guided edge-semantic fusion network for camouflaged object detection},
  author  = {Li, Chuang and Shi, Dongju and Han, Chunyu},
  journal = {Manuscript},
  year    = {2026},
  url     = {https://github.com/ZiQingCOD/DEENet}
}
```
