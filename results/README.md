# Experiment results

Whole-sensor masking improved the original CNN–Transformer's performance with a sensor missing. The released C192 then exposed a large zero-shot gap between UCI HAR and USC-HAD. Adapting to three USC-HAD development participants improved performance on a fixed 11-person USC-HAD evaluation subset.

[Machine-readable summary](summary.json) · [Reproduction guide](../docs/REPRODUCIBILITY.md)

## UCI HAR sensor-masking experiment

The UCI HAR split uses 5,970 training windows from 17 participants, 1,382 validation windows from four participants and 2,947 official test windows from nine participants. Every sensor mode uses the same test windows. Values are macro-F1 percentages, shown as mean ± sample standard deviation across seeds 42, 43 and 44.

| Model | Parameters | Both sensors | Accelerometer only | Gyroscope only |
| --- | ---: | ---: | ---: | ---: |
| M0 MLP | 107,334 | 89.24 ± 0.41 | 83.52 ± 0.03 | 73.68 ± 2.68 |
| M1 CNN | 13,894 | 90.54 ± 0.29 | 85.86 ± 1.28 | 75.58 ± 1.49 |
| M2 CNN–GRU | 38,854 | 89.23 ± 0.68 | 86.85 ± 0.55 | 78.06 ± 2.71 |
| M3-clean CNN–Transformer | 169,638 | 91.31 ± 1.55 | 63.77 ± 7.31 | 32.34 ± 12.41 |
| M3-aug CNN–Transformer | 169,638 | 91.99 ± 0.62 | 87.94 ± 1.46 | 80.23 ± 1.36 |

M3-clean and M3-aug shared their 96-wide architecture, within-seed initialization and training-slot order, and the budget of 16,800 updates over 60 epochs. M3-clean received three complete-input views per window. M3-aug received one complete view and one view for each single sensor. The paired mean single-sensor macro-F1 rose from 48.06% to 84.08%, a gain of **36.03 ± 9.18 percentage points**. The full-input change was +0.68 ± 2.10 points, with mixed directions across the three seeds. M0–M2 use augmented training and serve as architecture comparators. [Per-seed architecture scores](evidence/uci-architecture-comparators.csv) · [Matched M3 scores](evidence/uci-m3-sensor-conditions.csv) · [Paired effects](evidence/uci-paired-m3.json)

## Frozen C192 evaluation

The 1,417,958-parameter C192 release uses the `m3-structure-v2` augmented checkpoint at seed 42. It was fixed before its evaluation. The official UCI HAR test set had already been used for the first-round benchmark. USC-HAD provides an external zero-shot evaluation of the same frozen weights and UCI training-set standardization. [Frozen checkpoint manifest](../experiments/m3/C192/reports/frozen-evaluation-2026-11-30/model-freeze.json)

Each cell shows **accuracy / macro-F1** in percent.

| Evaluation | Participants / windows | Both sensors | Accelerometer only | Gyroscope only |
| --- | ---: | ---: | ---: | ---: |
| UCI HAR official test | 9 / 2,947 | 91.21 / 91.03 | 86.73 / 86.69 | 78.11 / 78.13 |
| USC-HAD external zero-shot | 14 / 5,911 | 65.89 / 63.06 | 61.19 / 56.08 | 48.71 / 49.08 |

The USC-HAD protocol used the native right-front-hip axes, six mapped activities, and all 420 selected trials. Signals were filtered, downsampled from 100 to 50 Hz and segmented into non-overlapping 128-sample windows. The USC-HAD sleeping or lying-in-bed activity maps to the UCI lying-down label. Device, placement and acquisition differences are bundled in this comparison. Dual-sensor macro-F1 fell by 27.97 percentage points. Of 1,395 level-walking windows, the model labelled 1,086 as downstairs, and walking recall was 17.28%. [USC-HAD dataset and paper](https://sipi.usc.edu/had/) · [Preparation code](../scripts/prepare_usc_had.py)

## USC-HAD adaptation

Adaptation used labelled data from USC-HAD participants 1–3 (1,056 windows). Leave-one-participant-out development predictions drove fitting choices and configuration selection. Participants 4–14 contributed 4,855 held-out windows for repeated research comparisons. The final dual-sensor route combines two cross-dataset gait specialists, then adjusts the relative probabilities of level walking, upstairs and downstairs. The final single-sensor routes use the stride specialist. [Development selection](evidence/usc-adaptation-selection.json)

| Sensor mode | Correct / total windows | Accuracy | Macro-F1 |
| --- | ---: | ---: | ---: |
| Both sensors | 4,413 / 4,855 | **90.90%** | **89.88%** |
| Accelerometer only | 3,776 / 4,855 | 77.78% | **78.64%** |
| Gyroscope only | 3,428 / 4,855 | 70.61% | 70.37% |

The 90% target concerns pooled window accuracy on this fixed adaptation benchmark. Seven of 11 held-out participants individually reached 90%, and their accuracies ranged from 76.29% to 99.33%. The lowest class recall was standing at 70.10%, with 210 standing windows misclassified as sitting. Walking recall was 85.87%, with 168 level-walking windows misclassified as downstairs. The earlier target fine-tune achieved the highest observed accelerometer-only accuracy at **77.82%** (3,778 / 4,855), paired with 75.44% macro-F1. The final accelerometer route reached 78.64% macro-F1 at 77.78% accuracy. [Scores and participant-bootstrap intervals](summary.json)

The progression below uses the same 4,855 held-out windows throughout. The first two rows isolate standing rotation with the frozen release weights. Later rows incorporate changes to the checkpoint, training data or routing.

| Dual-sensor stage | Correct windows | Accuracy | Macro-F1 |
| --- | ---: | ---: | ---: |
| Frozen C192, native axes | 3,078 | 63.40% | 60.74% |
| Frozen C192, standing rotation | 3,386 | 69.74% | 68.62% |
| UCI-validation-selected C192, standing rotation | 3,693 | 76.07% | 74.46% |
| Target fine-tuning and UCI replay | 3,958 | 81.52% | 80.86% |
| Cross-dataset gait training | 4,294 | 88.44% | 87.66% |
| Confidence-weighted gait routing | 4,413 | 90.90% | 89.88% |

## Locked follow-up checks

The December 4 evaluations fixed the model artifacts, sample sets, preprocessing, and interpretation before scoring. Both use all six model outputs. [Final report](../docs/FINAL_REPORT.pdf)

### Frozen C192 on two new RealWorld participants

The same release model used in the UCI and USC-HAD checks scored RealWorld HAR waist recordings from participants 14 and 15. The recorded source and replay manifests excluded both. For each paired session, the pipeline trimmed five seconds per edge, interpolated both streams to a 50 Hz grid, applied median and 20 Hz low-pass filters, and cut non-overlapping 128-sample windows. Windows crossing interpolation gaps longer than 100 ms were excluded. This retained 1,246 of 2,781 windows across all six classes. The pooled results describe this two-person cohort.

| Input | Accuracy | Macro-F1 |
| --- | ---: | ---: |
| Both sensors | 68.70% | 68.52% |
| Accelerometer only | 56.66% | 51.64% |
| Gyroscope only | 53.21% | 53.90% |

Mean single-sensor macro-F1 was **52.77%**. The check fell below the original transfer reference values of 90% dual-sensor and 75% mean single-sensor macro-F1. Individual dual-sensor macro-F1 was 59.55% and 75.02%. [Dataset](https://www.uni-mannheim.de/dws/research/projects/activity-recognition/dataset/dataset-realworld/) · [Window preparation](../scripts/evaluate_frozen_realworld.py)

### Adapted routes on previously unused circular-walking trials

The December 3 adapted routes scored 110 previously unused trials from the same 11 USC-HAD holdout participants. The two activities are counterclockwise and clockwise walking in the source labels. A prediction of walking counted as a hit. The dual-sensor recall floor was fixed at 80.87% per direction, five percentage points below the earlier straight-walking recall on this cohort.

| Input | Counterclockwise, 778 windows | Clockwise, 828 windows |
| --- | ---: | ---: |
| Both sensors | 67.99% (529) | 83.33% (690) |
| Accelerometer only | 61.70% (480) | 66.79% (553) |
| Gyroscope only | 38.43% (299) | 60.27% (499) |

The dual-sensor route reached the floor on clockwise trials. The most common miss in both directions was downstairs. These new trials test one activity variation within the existing evaluation cohort. [USC-HAD activity definitions](https://sipi.usc.edu/had/mi_ubicomp_sagaware12.pdf)

## Evidence and metric conventions

Accuracy counts correctly classified windows divided by all evaluated windows. Macro-F1 weights each of the six activity classes equally. Where reported, USC-HAD 95% confidence intervals resample participants to account for the dependence among windows from the same person. The first-round standard deviations describe variation across training seeds.

The summary reports metrics as fractions, with percentage-point differences labelled separately. Its provenance records name the original experiment artifacts and give their SHA-256 digests. The four files in `evidence/` are byte-for-byte copies of small aggregate and selection records. Source paths without a repository copy identify original training-workspace artifacts. The reproduction guide describes the released model bundle and the additional local dependencies of the adaptation workflow. [Summary and manifest](summary.json) · [Reproduction guide](../docs/REPRODUCIBILITY.md)

