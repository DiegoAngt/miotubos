# Requirements

Source: `docs/pdf/MyotubesAug_2026.pdf` ("Segmentación de miotubos en imágenes
de microscopía"). The number in parentheses is the section of the brief.

## Goal of the challenge (2)

Design, implement and evaluate a **reproducible** system that segments
myotubes in grayscale microscopy images, comparing at least one simple
baseline against a deep learning method. Preprocessing, partition,
architecture, loss and metrics must be justified, and the errors analysed
visually.

The brief values an experimentally sound solution over an isolated high
score (6).

## Task

| Id | Requirement | Type |
| --- | --- | --- |
| T1 | Binary semantic segmentation: the input is an image, the output is a mask of the same resolution with 1 = myotube and 0 = background (4.2). | Mandatory |
| T2 | Instance segmentation, separating each myotube. If done, it is evaluated with instance-level metrics, not only global IoU (4.2). | Extension |
| T3 | Myotube count per image and prediction on `subset_10GB/`. Not in the brief; it is the extension the team chose on top of T2. | Team extension |

## Data (3)

| Id | Requirement |
| --- | --- |
| D1 | The original images and labels in `vt/` are not modified. |
| D2 | `vt/verification/` is for inspection only; it is neither input nor target. |
| D3 | Every image exclusion, label correction or change to the original set is stated explicitly (6). |
| D4 | Initial audit: dimensions, intensity range, empty masks, foreground percentage and instances per image (4.1). |

## Partition (4.3)

| Id | Requirement |
| --- | --- |
| P1 | Three mutually exclusive parts, created before any tuning. Starting proportion: 70 % training, 15 % validation, 15 % test. |
| P2 | Fixed seed, and the file names of each part saved in the repository. |
| P3 | Images from the same plate, well, day or biological sample stay in the same part. |

## Models

| Id | Requirement |
| --- | --- |
| M1 | A reproducible baseline without deep learning (for example blur, Otsu, morphology). It does not need to be good: it is the reference (4.4). |
| M2 | At least one deep model; a 2D U-Net built from the team's own blocks is suggested (4.5). |
| M3 | A loss that handles class imbalance; BCE + Dice is suggested (4.5). |
| M4 | General-purpose libraries only (PyTorch, NumPy, OpenCV...). Automated training platforms such as Roboflow, Label Studio or AutoML are not allowed (1). |

## Training and evaluation

| Id | Requirement |
| --- | --- |
| E1 | Record seed, partition, batch size, crop size, optimizer, learning rate, epochs, loss, augmentations and hardware (4.7). |
| E2 | Save the best model according to a validation metric defined before looking at test (4.7). |
| E3 | The binarisation threshold is chosen with validation only, never with test (4.5). |
| E4 | Report on test at least IoU, Dice, precision and recall. Do not use global accuracy as the main metric (4.8). **How we meet it:** we report Dice, precision and recall. IoU is not reported separately because it is a function of Dice (IoU = Dice / (2 − Dice)) and ranks the models identically. |
| E5 | Qualitative examples with image, real mask, probability and predicted mask (4.8). |
| E6 | Analysis of representative errors: weak edges, small structures, joined myotubes, noise, false positives (4.8). |
| E7 | Document all preprocessing. Normalisation statistics are computed on training only. Masks are not interpolated bilinearly (4.6). |
| E8 | If crops are used, define how the full-image prediction is rebuilt (4.6). |

## Deliverables (5)

1. Repository with runnable code, dependencies and a reproduction guide.
2. Fixed partition file and a documented seed.
3. Classical baseline and deep model implemented.
4. Training and validation curves, final test metrics and a quantitative comparison.
5. Panel of qualitative predictions and failure analysis.
6. Short technical report: problem statement, data, methodology, results, limitations and future work.

## Guiding questions the report must answer (2)

- Which preprocessing steps improve or degrade the segmentation?
- How does the imbalance between background and myotube affect training?
- How well does the model generalise to unseen images?
- In which images and structures do false positives and false negatives occur?
- Is the semantic formulation enough for the biological goal, or do instances need to be separated?
