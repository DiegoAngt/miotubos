# Objectives

What must be achieved to close the challenge and how it is checked. The ids in
the "Requirement" column are those of [01-requirements.md](01-requirements.md).

## Objective 1. Semantic segmentation evaluated correctly (mandatory)

| What must exist | How it is checked | Requirement |
| --- | --- | --- |
| A fixed, grouped 70/15/15 partition in the repository. | `annotations/particion_vt/` has the three lists; `cargar_division()` fails if a group appears in two parts. | P1, P2, P3 |
| Three networks trained on train only. | `python -m scripts.segmentacion.train <model>` for each. | M2, M3 |
| Weights and threshold chosen with validation only. | `evaluate.py` picks the threshold on validation before measuring test. | E2, E3 |
| Dice, precision and recall on test, next to the baseline. IoU is derived from Dice when needed (IoU = Dice / (2 − Dice)). | `results/test_metrics.csv`. | E4, M1 |
| Panel with image, real mask, probability and prediction. | `results/<model>/test_examples.jpg`. | E5 |
| The networks beat the baseline on test. | Compare the rows of `results/test_metrics.csv`. | M1 |

## Objective 2. Reproducibility (mandatory)

| What must exist | How it is checked | Requirement |
| --- | --- | --- |
| Anyone on the team can repeat the results from a clean clone plus `vt/`. | Follow the README from start to finish on another machine. | Deliverable 1 |
| Exclusions are stated. | `annotations/particion_vt/excluded.csv` and a section in the report. | D3 |
| Hyperparameters and hardware are recorded. | README and report. | E1 |
| A dependency list for segmentation. | `requirements.txt`, plus `requirements-yolo.txt` for YOLO. | Deliverable 1 |

## Objective 3. Analysis and report (mandatory)

| What must exist | Requirement |
| --- | --- |
| Error analysis with examples: weak edges, small structures, joined myotubes, false positives. | E6 |
| An answer to the five guiding questions. | Section 2 of the brief |
| Stated limitations: partial annotations, the grouping assumption, few reviewed images, counting without an expert. | Section 6 of the brief |
| Report and presentation with the new test metrics instead of the validation ones. | Deliverables 4 and 6 |

## Objective 4. Myotube counting (team extension)

| What must exist | How it is checked |
| --- | --- |
| A written criterion for what counts as one myotube. | Agreed by the team, preferably with the professor. |
| Annotations reviewed under that criterion, spread across the new partition. | In `annotations/`, with a manifest. |
| YOLO retrained on the new partition, with the threshold chosen on validation. | Per-class metrics on the reviewed test images. |
| Count error measured against a manual count. | `evaluate_yolo_counts.py` on a pilot counted by a person. |
| Prediction of the 10 GB subset, per well and per hour. | Only if the count error is acceptable. |

## Known gaps against the brief

- **No data augmentation or normalisation** beyond dividing by 255. The brief proposes them as decisions to explore (4.6), not as an obligation; the report must justify not using them.
- **Simple baseline:** blur, Otsu and a fixed 5 px opening and closing. Its parameters were not tuned.
- **Metrics on crops, not on the full image.** They are measured on crops centred on annotations because unannotated background is not reliable.
- **No separate IoU:** the brief asks for IoU and Dice (4.8). Only Dice is reported because one is computed from the other (IoU = Dice / (2 − Dice)) and both rank the models the same way.
- **Underestimated precision:** a real myotube that nobody annotated counts as a false positive.

## Open decisions

| Decision | Who | What it blocks |
| --- | --- | --- |
| Counting criterion: "connected network = one myotube" or `miotubo` + `tejido`. | Team and professor | All of objective 4. |
| What the second code in the `vt` file names identifies. | Professor | Confirms or changes the partition. |
| What is delivered from the 10 GB subset: count, area, per well or total. | Professor | The shape of the final result. |
| Whether a manual count by shape, without an expert, is acceptable validation. | Professor | How the count error is reported. |

## Out of scope

- Confirming biologically what a myotube is: it requires nuclear staining.
- Fusion index or other measures that depend on nuclei.
- Guaranteeing generalisation to other microscopes or cultures.
