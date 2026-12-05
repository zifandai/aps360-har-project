# Robust Smartphone Activity Recognition with a Compact CNN–Transformer

**Zifan Dai** · University of Toronto APS360 · Fall 2026

A mask-aware CNN–Transformer recognizes six activities from a 2.56-second inertial window, with both sensors or with either the accelerometer or gyroscope alone. The project tests whole-sensor dropout on UCI HAR, measures how the frozen model transfers to USC-HAD, and evaluates adaptation using a small labeled target cohort.

[Final report (PDF)](docs/FINAL_REPORT.pdf) · [Results and evidence](results/README.md) · [Reproduce the experiments](docs/REPRODUCIBILITY.md) · [Final report writing guide](docs/FINAL_REPORT_GUIDE.md) · [Try the demo](#demo)

![Evaluation overview. Frozen C192 full-sensor macro-F1 was 91.03% on UCI HAR and 63.06% on the full USC-HAD zero-shot evaluation. Adaptation reached 90.90% window accuracy on a separate, fixed 11-subject USC-HAD development holdout.](project_assets/final-evaluation.png)

## Results

### Does sensor-dropout training help?

On the UCI HAR official test split, the 96-dimensional M3 was trained with and without simulated whole-sensor absence. Each of the three pairs shared initialization, training order, and 16,800 optimizer updates. Mean single-sensor macro-F1 increased from **48.06% to 84.08%**, a paired gain of **36.03 ± 9.18 percentage points** across seeds. The full-input difference was **+0.68 ± 2.10 points** with mixed directions across seeds. The augmented model scored **91.99%** full-input macro-F1. The simple MLP baseline reached **89.24%** with full input.

### How well does a frozen model transfer?

A single C192 checkpoint (`aug`, seed 42, `m3-structure-v2`) ran on both datasets with the same UCI training normalization. The full-sensor macro-F1 drop was **27.97 points** under the new acquisition protocol. In USC-HAD, 1,086 of 1,395 level-walking windows were classified as downstairs.

| Test dataset | Participants / windows | Both sensors | Accelerometer only | Gyroscope only |
| --- | ---: | ---: | ---: | ---: |
| UCI HAR official test | 9 / 2,947 | **91.03%** | 86.69% | 78.13% |
| USC-HAD zero-shot | 14 / 5,911 | **63.06%** | 56.08% | 49.08% |
| RealWorld HAR zero-shot | 2 / 1,246 | **68.52%** | 51.64% | 53.90% |

*Macro-F1 across the six classes. Sensor modes use the same windows within each row.*

The RealWorld check used two participants absent from prior training and replay. The [locked follow-up checks](results/README.md#locked-follow-up-checks) also evaluate new circular-walking trials in USC-HAD.

### What improves after adaptation?

USC-HAD subjects 1–3 supplied 1,056 labeled windows for calibration, fitting, and leave-one-subject-out selection. The fixed holdout comprised subjects 4–14. It was scored repeatedly during development. The final dual-sensor route combines a six-class prediction with confidence-weighted gait specialists trained with source-domain replay.

| Final adapted route on USC-HAD | Correct windows | Accuracy | Macro-F1 |
| --- | ---: | ---: | ---: |
| Both sensors | 4,413 / 4,855 | **90.90%** | **89.88%** |
| Accelerometer only | 3,776 / 4,855 | 77.78% | 78.64% |
| Gyroscope only | 3,428 / 4,855 | 70.61% | 70.37% |

Seven of the 11 held-out participants reached 90% accuracy with both sensors. Standing remained the hardest class, at 70.10% recall. An earlier adapted model had the highest observed accelerometer-only accuracy of 77.82%, with 75.44% macro-F1. [Machine-readable results and scope](results/summary.json)

## Demo

**Run the frozen C192 locally.** Install the [Python dependencies](requirements.txt). Download `c192-frozen-model.zip` from the [C192 demo release](https://github.com/zifandai/aps360-har-project/releases/tag/c192-demo-v1.0.1) and extract its two files to `checkpoints/c192/`. From the repository root, start the app.

```sh
python -m aps360_har.local_app --checkpoint checkpoints/c192/checkpoint.pt --preprocessing checkpoints/c192/preprocessing.json --port 0 --open-browser
```

Select **Run example** to inspect all sensor modes, or import a [128 × 6 CSV](aps360_har/web/template.csv). The included recording is labeled *Walking*. Its current gyroscope-only prediction is *Walking downstairs*. Scores are uncalibrated, and exported CSVs are processed on the local machine.

**Capture an input on iPhone.** Open the [HTTPS capture page](https://aps360-c192-iphone-capture.blushthrush9.chatgpt.site) in Safari, permit motion access, and export a six-axis CSV. The [capture source and instructions](demo/iphone-capture/) describe placement, signal units, and the handoff to the predictor. Initial phone trials showed device-specific errors. The demo uses the frozen checkpoint reported in the transfer table.

## Implementation and data

C192 appends two availability bits to the six synchronized axes. Two 1D convolutions produce 32 tokens of width 192. Three Transformer encoder layers, mean pooling, and a six-way classifier complete the 1.42M-parameter model. See the [C192 configuration](experiments/m3/C192/architecture.json). The [experiment package](aps360_har/) includes the MLP, CNN, CNN–GRU, the paired M3 configurations, and C192. The [research scripts](scripts/) cover preprocessing, training analyses, and domain adaptation.

The UCI HAR protocol uses disjoint train, validation, and test participants. USC-HAD provides a different device and acquisition protocol. Adaptation uses source replay from UCI HAR, RealWorld HAR, MotionSense, and PAMAP2. The [reproduction notes](docs/REPRODUCIBILITY.md) describe the splits, artifact requirements, and scoring commands. [References](references.bib) · [Original proposal](proposal.pdf)

The frozen evaluation and the adapted holdout describe specific protocols. Generalization to new placements, devices, or populations needs a fresh, prespecified evaluation. The prototype is intended for opt-in educational use.
