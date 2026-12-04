# APS360 Final Report Writing Guide

**Author** Zifan Dai

**Proposed report title** *Robust Smartphone Activity Recognition with a Compact CNN–Transformer*

**Results through** December 3, 2026

Organize the English report around three questions. Does training with an entire sensor stream masked improve single-sensor recognition? What errors does the frozen model make under a new collection protocol? Which errors improve after adaptation with a small amount of labeled target-domain data? Use consistent names for model architectures and checkpoints throughout. [Project and demo instructions](../README.md) · [Results and evidence](../results/README.md)

## Submission and four-page plan

Use the course LaTeX template and submit a PDF. The main text has a four-page limit, including figures and tables. References may extend beyond those pages. A five-page main text incurs a 20% deduction, and a main text longer than five pages receives zero credit. Submit before the Final Deliverable deadline on Quercus, which records the official submission time. You can resubmit before the deadline. Submissions up to 24 hours late incur a separate 20% deduction, and submissions more than 24 hours late are ineligible. Include the title information required by the course.

| Page | Content |
| --- | --- |
| 1 | Motivation, testable objectives, five related works, and a model overview figure. |
| 2 | Data statistics, a labeled input example, preprocessing, model design and training, and a reproducible MLP baseline. |
| 3 | Paired UCI comparisons, evaluation of the frozen model on new data, and held-out results after target-domain adaptation. |
| 4 | Representative predictions, error analysis, limitations, project difficulty, ethics, and follow-up evaluation. |
| After the main text | References. Cite every dataset, method, and external code source used in the report. |

## Rubric checklist (13 criteria, 60 points)

| Criterion | Points | Evidence to include |
| --- | ---: | --- |
| Introduction | 2 | Define the six-class smartphone activity recognition task and its practical use. Explain why learning local and longer-range temporal patterns is appropriate. |
| Illustration / Figure | 2 | Show the six signal channels, availability mask, CNN–Transformer, and six-class output in a legible overview. |
| Background & Related Work | 2 | Discuss at least five related works and connect them to this project's data, temporal modeling, missing modalities, and cross-domain evaluation. |
| Data Processing | 4 | Document data sources, reproducible cleaning and formatting, participant-disjoint splits, statistics, and a real input example. |
| Architecture | 4 | Specify layers, dimensions, activations, training settings, and checkpoint selection for the main reported models. Explain how the adaptation components are connected. |
| Baseline Model | 4 | Describe the simple MLP's inputs, architecture, and training. Include comparable results that show what the baseline establishes. |
| Quantitative Results | 4 | Define the metrics and report all three sensor modes, paired differences, and variability. Identify the model, sample, and scope of each comparison. |
| Qualitative Results | 4 | Show actual outputs. Explain how and why the examples were selected, and relate correct and incorrect predictions to the aggregate results. |
| Evaluate Model on New Data | 10 | Document when the model was frozen, which new USC-HAD samples had no role in tuning, and whether performance met expectations. |
| Discussion | 8 | Interpret the training intervention, cross-domain performance drop, unexpected results, limitations, and lessons learned. |
| Ethical Considerations | 2 | Give a concrete example of potential misuse. Discuss the relevant data and model limitations and practical mitigations. |
| Project Difficulty / Quality | 6 | Describe design and validation work beyond the course labs. Explain the difficulty of the task in light of the observed performance. |
| Structure, Grammar & Mechanics | 8 | Use the course LaTeX template, write concise English, cite all figures, tables, and references in the text, and keep names, units, and metrics consistent. |

## Page 1 — Research questions, related work, and overview figure

Motivate the task with an activity log in which one IMU stream is unavailable. The system maps a 2.56-second window to one of six activities (walking on level ground, walking upstairs, walking downstairs, sitting, standing, or lying down). The CNN learns short-term motion patterns, while self-attention combines information from different parts of the window. The original proposal targets at least 90% macro-F1 with both sensors and at least 75% mean macro-F1 across the two single-sensor modes under the UCI protocol.

Discuss at least five relevant works in the body of the report. Give each one a sentence connecting it to a specific design or evaluation choice.

1. Anguita et al. define the UCI HAR six-class task and its waist-mounted smartphone protocol and provide a conventional baseline. [Anguita et al., 2013](https://www.esann.org/sites/default/files/proceedings/legacy/es2013-84.pdf)
2. DeepConvLSTM combines convolutions and recurrent layers for wearable activity recognition, motivating the CNN–GRU comparator. [Ordóñez & Roggen, 2016](https://doi.org/10.3390/s16010115)
3. ModDrop drops modalities during training, motivating the experiment that masks entire sensor streams. [Neverova et al., 2016](https://doi.org/10.1109/TPAMI.2015.2461544)
4. EmbraceNet addresses missing modalities through its fusion architecture and provides context for the availability mask and training strategy. [Choi & Lee, 2019](https://doi.org/10.1016/j.inffus.2019.02.010)
5. HART and MobileHART study device and environmental heterogeneity, providing context for evaluation under a different collection protocol. [Ek et al., 2023](https://doi.org/10.1007/s00779-023-01776-3)

Label the dimensions `6×128 → 8×128 → 32×192 → 6` and show the three availability masks. Use the caption to explain the three training views and how the available sensors determine the input at inference. If including the adaptation route, add a small branch after the six-class output to show that the gait component redistributes probability among the three gait classes. [Original Transformer paper](https://papers.nips.cc/paper_files/paper/2017/hash/3f5ee243547dee91fbd053c1c4a845aa-Abstract.html)

## Page 2 — Data, training, and baseline

- **UCI HAR.** The dataset contains 50 Hz smartphone IMU recordings from 30 participants. Its original 128-sample windows overlap by 50%. Describe verification of both layers of the data archive, dimensions, numeric values, label ranges, and duplicate windows. Align triaxial total acceleration, triaxial angular velocity, labels, and participant IDs by official row. Reserve participants 5, 15, 21, and 29 from the official training split for validation. The training, validation, and test splits have 17, 4, and 9 participants and 5,970, 1,382, and 2,947 windows, respectively. Standardize each axis with the training mean and population standard deviation, then zero any missing stream and append `[1,1]`, `[1,0]`, or `[0,1]`. For a labeled example, plot zero-based row 150 of the official training files, an upstairs window from participant 1. Label the sensor axes, time, standardized values, and activity. [UCI HAR dataset](https://doi.org/10.24432/C54S4K)
- **USC-HAD.** Preserve the native XYZ order of the right-front-hip MotionNode and map sleeping or lying in bed to lying down. Apply a three-point median filter and a third-order causal 20 Hz low-pass filter to the 100 Hz recordings before downsampling to 50 Hz. Trim one second from each end of each trial and extract non-overlapping 128-sample windows. Use g and rad/s, then apply the frozen UCI standardization. The full zero-shot evaluation covers 14 participants, 420 trials, and 5,911 windows. [USC-HAD dataset and publication](https://sipi.usc.edu/had/)
- **Frozen C192.** Broadcast the mask over time. Use two ReLU Conv1d layers with channels 8→64→192, kernel size 5, stride 2, and padding 2. Add sinusoidal positional encodings, three pre-norm Transformer layers with four heads, FFN width 768, and dropout 0.1. Follow temporal mean pooling with a 192→96→6 classifier with ReLU and hidden-layer dropout 0.3. The model has 1,417,958 trainable parameters. The released checkpoint uses seed 42, cross-entropy, Adam, learning rate 0.001, weight decay 0.0001, and batch size 64. Training uses equal proportions of the three sensor views and retains the final epoch after 60 epochs and 16,800 updates.
- **Original M3 pair and M0 baseline.** The original M3 (B0) has convolutional widths 32→96, two encoder layers, four heads, FFN width 192, and a 96→32→6 classifier. Within each seed (42, 43, and 44), match the clean and augmented runs on initialization, training order, and update count. Clean training uses three full-input views per window. Augmented training uses one full-input view and two single-sensor views. M0 flattens the signal and mask to 770 inputs and uses a 770→128→64→6 MLP with ReLU and hidden-layer dropout 0.3. It uses Adam with the same learning rate, weight decay, and batch size, with a 60-epoch cap and patience of eight epochs. Select the checkpoint by mean validation macro-F1 across the three modes.
- **Target-domain adaptation.** Identify the starting C192 checkpoint selected on UCI validation and describe how the USC-HAD development participants were used for standing-based rotation calibration and fine-tuning. Describe UCI training replay and the auxiliary sources from RealWorld waist, MotionSense front-pocket, and PAMAP2 chest recordings. The final dual-sensor route averages two cross-dataset gait heads and uses confidence-weighted mixing to adjust the relative probabilities of the three gait classes. Identify the model versions and route used for each sensor mode. [RealWorld HAR](https://www.uni-mannheim.de/dws/research/projects/activity-recognition/dataset/dataset-realworld/) · [MotionSense](https://github.com/mmalekzadeh/motion-sense#citation) · [PAMAP2](https://archive.ics.uci.edu/dataset/231/pamap2+physical+activity+monitoring) · [Results and configuration index](../results/README.md)

## Page 3 — Quantitative results and evaluation on new data

Use three compact tables or one table with three blocks. Identify the dataset, checkpoint, and units for each block. Macro-F1 weights the six classes equally. Mean single-sensor macro-F1 weights the accelerometer-only and gyroscope-only scores equally. Accuracy is the number of correct windows divided by the total number of windows. Calculate percentage-point differences before rounding. Use the sample standard deviation across seeds to describe training variability and participant-level bootstrap intervals to describe variability across participants.

- **Paired UCI sensor-masking experiment.** Report three-mode macro-F1 for M0, M3-clean, and M3-aug on the same official test set of 9 participants and 2,947 windows. Include M1 CNN and M2 CNN–GRU if space permits. Mean single-sensor macro-F1 for the original M3 rose from 48.06% to 84.08%, for a paired difference of **+36.03 ± 9.18 pp**. With both sensors, the paired difference was +0.68 ± 2.10 pp, with the direction varying across seeds. Attribute the intervention result to the original M3.
- **Frozen C192 on new data.** Document that the weights, standardization, axis order, and label mapping were fixed before external scoring. The full USC-HAD sample had no role in training or tuning that checkpoint. The official UCI test participants are disjoint from the training and validation participants, and the test split was used previously for the original M3 comparisons. With both sensors, macro-F1 dropped from **91.03%** on UCI to **63.06%** on the full USC-HAD sample, a difference of −27.97 pp. The participant-bootstrap 95% interval on USC-HAD is 53.93%–72.30%. Discuss whether the observed performance met expectations for cross-device generalization.
- **USC-HAD held-out adaptation results.** Use the 1,056 windows from participants 1–3 for leave-one-participant-out development and model selection. In each round, lock the configuration before scoring the 4,855 windows from participants 4–14. This fixed holdout was used across multiple development rounds. The final dual-sensor combination achieved **90.90% accuracy and 89.88% macro-F1** (4,413 correct windows). Include the accelerometer-only and gyroscope-only results, and identify the separate earlier checkpoint that yielded the highest observed accelerometer-only accuracy of 77.82%. The pooled window accuracy reached the 90% development target, and 7 of 11 participants reached 90% individually. The Windows demo uses the frozen C192 checkpoint. [All modes and sources](../results/README.md)

## Page 4 — Prediction examples, discussion, and ethics

Define three cases based on aggregate confusion patterns. Sort the paired dual-sensor predictions by participant, trial file, and starting sample, and take the first qualifying row for each case. Match the two sets of predictions on those same identifiers. All three examples below are from USC-HAD participant 4 and start at sample 100 of the original 100 Hz recording.

| True activity and trial | Frozen C192 | Final adapted combination |
| --- | --- | --- |
| Sitting, `a8t1.mat` | Sitting | Sitting |
| Walking on level ground, `a1t1.mat` | Walking downstairs | Walking on level ground |
| Standing, `a9t1.mat` | Sitting | Sitting |

Relate these examples to the aggregate errors. In the full zero-shot evaluation, the model labeled 1,086 of 1,395 level-walking windows as downstairs. On the adaptation holdout, recall was 85.87% for level walking and 70.10% for standing. Label the evaluation sample in each caption. An iPhone pilot recording can illustrate the demo workflow and a high-scoring error. State the size of the pilot when describing it. [Prediction and prototype evidence](../results/README.md)

Explain how whole-stream masking improved original M3 performance with one sensor, how device and placement differences may affect frozen C192, and why adaptation may help gait and stationary activities differently. Several collection conditions changed together, so frame each possible cause according to the available evidence. Explain how participant-disjoint evaluation, matched training interventions, alignment of sensor units and orientation, and sensor-specific gait fusion extend beyond the course labs. For follow-up evaluation, freeze the adaptation procedure and run a one-time blind evaluation with new participants or devices.

An employer could use IMU predictions to infer when employees take breaks. Misclassifications and limited population coverage could lead to unfair decisions. Discuss the fixed wearing position, differences in mobility, and uncalibrated model scores. The prototype supports voluntary educational use, with offline processing and user-controlled CSV sharing. [Demo scope and usage](../README.md)

## Final checks

- [ ] Cover all 13 rubric criteria. Discuss five relevant works and include real examples of both model inputs and outputs.
- [ ] Label the model, metric, participant count, and window count in every results table. Explain what each interval or seed-based variability measure represents.
- [ ] Present the initial frozen USC-HAD evaluation and transfer drop before discussing the repeatedly scored adaptation holdout.
- [ ] Cite the datasets, methods, and external code used. After compilation, check the four-page limit, numbering, units, links, and figure legibility. Verify the final PDF in Quercus.
