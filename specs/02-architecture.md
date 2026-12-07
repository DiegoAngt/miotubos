# Architecture

## Principles

- **One partition for everything.** `annotations/particion_vt/` is the only
  source of train, validation and test. No script creates its own split.
- **Thin scripts, logic in `common/`.** What lives in `scripts/` only reads
  arguments and calls functions. What the models share lives in `common/`.
- **Fair comparison.** The three segmentation networks use the same data, the
  same loss, the same crops and the same evaluation; only the architecture
  changes.
- **Test is looked at once.** Weights and threshold are chosen with validation.
- **Original data is never touched.** Everything generated goes to `data/` or `results/`.

## Folders

```
scripts/           entry points; run with python -m from the repo root
  segmentacion/      split, train, evaluate, predict_subset, count_cnn
  yolo/              train_yolo, predict_yolo, review_yolo, evaluate_yolo_counts
  summarize_counts.py
models/            one architecture per file; blocks.py holds the shared pieces
  weights/           initial YOLO11n-seg weights (COCO)
common/            shared code
  config.py          paths, seed and default hyperparameters
  data.py            label checks, grouped partition, crops
  training.py        loss, metrics and training loop
  counts.py          count summaries
  yolo/              YOLO data, training, annotations, counting and evaluation
tests/             unit tests for the YOLO flow
exploration/       loose exploration scripts
annotations/       what is shared through git: partition and reviewed annotations
  particion_vt/      train.txt, val.txt, test.txt, excluded.csv
  yolo_revision_20/  20 images re-annotated in LabelMe, with a hash manifest
results/           one folder per model: weights, history and metrics
  _old/              exploratory runs from the previous partition (not in git)
specs/             these documents
docs/              brief, reports and presentation
vt/                original dataset (not in git)
subset_10GB/       unannotated images for prediction (not in git)
data/              generated datasets (not in git)
```

## Data

| Set | Contents | Use |
| --- | --- | --- |
| `vt/` | 306 grayscale images of 2592×1944 px, with polygons (`labels/`), binary masks (`masks_png/`) and COCO. The annotations are **partial**: not every visible myotube is marked. | Training and evaluation. |
| `annotations/yolo_revision_20/` | 20 `vt` images re-annotated by the team with the labels `miotubo` and `hueco` (hole). | Training and evaluating the count. |
| `subset_10GB/` | 3113 unannotated images. A time series: the same wells every 3 hours, from 13 to 19 August 2024. | Prediction only. |

Of the 306 `vt` images, 243 are used. 63 are excluded: 34 with an empty mask,
28 with an invalid label and 1 with a polygon larger than 70 % of the image.
The list and the reason are in `annotations/particion_vt/excluded.csv`.

## Partition

`common/data.py` groups images by the second code in their name
(`4bbba11f-...` in `ec2161d7-4bbba11f-..._B2_02_04_Best.png`, or `cell3` in
`499a7cf6-cell3.png`) and assigns whole groups with seed 42: each group goes
to the part that is furthest below its 70/15/15 target.

Result: 164 training, 42 validation and 37 test images, in 64 groups.

What that code identifies is not confirmed; it is an assumption. Grouping this
way also keeps together 19 images that are exact copies of another image
under a different name.

## Semantic segmentation flow

```
vt/images + vt/masks_png
        │  revisar_etiquetas()  → drops invalid pairs
        ▼
annotations/particion_vt/{train,val,test}.txt
        │
        ├─ train ─► random 256 px crops centred on annotations ─► training
        ├─ val ───► fixed crops ─► best epoch (Dice) and best threshold
        └─ test ──► fixed crops ─► Dice, precision, recall (once)
```

- **Input:** one grayscale channel, scaled to 0–1 by dividing by 255. No other normalisation and no augmentation.
- **Crops:** 256×256 px, four per image. In training they are picked at random around an annotated pixel; in validation and test they are always the same.
- **Loss:** 0.5 · BCE (positive weight 5) + 0.5 · (1 − Dice).
- **Optimizer:** Adam, learning rate 0.001.
- **Selection:** the epoch with the best validation Dice at threshold 0.5 is saved; then `evaluate.py` picks the threshold with the best validation Dice.
- **Metrics:** per-pixel Dice, precision and recall. IoU is not computed: it is a function of Dice (IoU = Dice / (2 − Dice)).
- **Full image:** `predict_subset.py` slides 256 px windows with a stride of 128 and averages the probabilities where they overlap.

### Models

All three have the same depth (two downsampling levels) and the same channels
(16, 32, 64), so the only difference is the architecture.

| Model | What sets it apart | Parameters |
| --- | --- | ---: |
| `encoder_decoder` | No skip connections. | 105 233 |
| `unet` | The decoder also receives the encoder outputs. | 116 753 |
| `unet_residual` | Same as `unet`, with residual blocks and GroupNorm. | 122 209 |

The baseline is Otsu on the blurred crop, marking the dark side as myotube,
followed by a fixed 5 px opening and closing. It is measured on the same test
crops as the networks.

## YOLO counting flow

```
vt/labels ─► 512 px crops ─► YOLO11n-seg (pretraining)
                                        │
annotations/yolo_revision_20 ─► full image at 1024 px ─► fine-tuning
                                        │
subset_10GB ─► 512 px crops with 50 % overlap ─► mask merging ─► count per image
                                        │
                              conteo_manual.csv ─► count error (MAE, RMSE, bias)
```

- **Model:** Ultralytics YOLO11n-seg, the version pinned in `requirements-yolo.txt`.
- **Annotation:** LabelMe polygons. `hueco` is subtracted from the mask of its myotube. `tejido` (tissue; proposed, not yet agreed) marks large sheets that are segmented but not counted.
- **Count:** only the `miotubo` class. Instances touching the image border are counted and reported separately.
- **Validation:** against a manual count made by a person, not against mAP.

## What each run leaves behind

| File | Contents |
| --- | --- |
| `results/<model>/best_<model>.pt` | Weights of the best validation epoch. |
| `results/<model>/history.csv` | Training loss, validation loss and validation Dice per epoch. |
| `results/<model>/curves.png` | Plot of those curves. |
| `results/<model>/test_metrics.json` | Chosen threshold and metrics on validation and test. |
| `results/<model>/test_examples.jpg` | Image, annotation, probability and prediction. |
| `results/test_metrics.csv` | Table with the three models and the baseline. |
| `results/yolo*/…` | Ultralytics runs with weights, curves and metrics. |
| `results/yolo_counts/…` | Counts per image, review views and manual count (not in git). |

## Environment

Python with PyTorch; Ultralytics and Shapely for YOLO. Runs on CUDA, MPS or CPU.
The defaults in `common/config.py` (10 epochs, batch 2) are meant for an 8 GB
Mac; on an NVIDIA GPU pass `--epochs`, `--batch` and `--workers`.
