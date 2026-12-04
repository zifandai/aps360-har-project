# Reproducing the APS360 experiments

Zifan Dai · APS360

Use [Results](../results/README.md) for the reported scores and [the project README](../README.md) for the demo. The commands below assume Windows PowerShell and start at the repository root.

## Set up Python

```powershell
py -3.12 -m venv .venv
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install -r requirements.txt 'numpy==2.3.5'
& $python -c "import numpy, torch; print(numpy.__version__, torch.__version__, torch.cuda.is_available())"
```

If your installation exposes Python 3.12 as `python` on PATH, `python -m venv .venv` also creates the environment. The original UCI runs used Windows, Python 3.12.14, NumPy 2.3.5 and PyTorch 2.7.1+cu128 on an NVIDIA RTX 5070 Laptop GPU. Install a compatible PyTorch build for CUDA and use `--device cuda` to follow the published training protocol. `--device cpu` supports a CPU run. Keep the same environment across the paired runs. NumPy 2.3.5 also matches the noise and preprocessing metadata recorded in the frozen UCI checkpoint.

## Prepare UCI HAR and train

```powershell
& $python -m aps360_har prepare
```

The loader downloads and verifies both layers of the official [UCI HAR archive](https://doi.org/10.24432/C54S4K). The 5,970 training windows come from 17 people. Validation uses 1,382 windows from four official training subjects (5, 15, 21, 29). The official test split retains 2,947 windows from nine disjoint subjects. `data/uci_har/manifest.csv` preserves source row, subject and label, and `data/uci_har/preprocessing.json` records partition counts, archive digests and training statistics.

Each 50 Hz window contains 128 samples. The six inputs are total acceleration (including gravity) on XYZ in `g` and angular velocity on XYZ in `rad/s`. Apply per-axis normalization from the training split, zero the missing sensor's three axes after standardization and supply availability bits in accelerometer, gyroscope order. The three test modes use the same original windows. See [data preparation](../aps360_har/data.py) and [model definitions](../aps360_har/models.py).

Run the M0 MLP baseline at seed 42, then inspect `runs/m0/aug/42/uci-v1/`.

```powershell
& $python -m aps360_har train --model m0 --seed 42 --device cuda
& $python -m aps360_har evaluate --model m0 --seed 42 --device cuda --split test
```

Run the matched M3-clean and M3-aug experiment at seeds 42, 43 and 44.

```powershell
& $python -m aps360_har train --model pair --device cuda
& $python -m aps360_har evaluate --model pair --device cuda --split test
```

M3-clean processes three complete views per training window. M3-aug processes one complete view and one view of each single-sensor condition. The pair shares initialization, training-slot order, 60 epochs and 16,800 optimizer updates per seed. M0, M1 and M2 select a checkpoint on mean validation macro-F1 across the three conditions, with a 60-epoch cap and patience of eight epochs.

Run all 15 baseline and M3 configurations to generate the first-round summary tables. The training command skips completed runs with the same configuration.

```powershell
& $python -m aps360_har train --model core --device cuda
& $python -m aps360_har evaluate --model core --device cuda --split test
& $python -m aps360_har report --split test
```

Find the summary in `runs/reports/uci-v1/test/`. Individual runs also save configuration, training history, a learning curve, metrics and predictions. For a quick end-to-end check, add `--smoke` to all three commands and use `--split validation` for evaluation and reporting.

To train the three wider candidates, run the following after the first-round training command. A separate experiment directory keeps newly trained checkpoints apart from the demo files.

```powershell
$structureDir = 'checkpoints/structure-recheck'
& $python -m aps360_har train --model m3 --variant all --device cuda --experiments-dir $structureDir
& $python -m aps360_har evaluate --model m3 --variant all --device cuda --split validation --experiments-dir $structureDir
& $python -m aps360_har report-variants --experiments-dir $structureDir
```

## Recheck the frozen C192

Download `c192-frozen-model.zip` from the [C192 demo release](https://github.com/zifandai/aps360-har-project/releases/tag/c192-demo-v1.0.1) and extract it into `checkpoints/c192/`. It contains the weights and preprocessing used by the Windows 1.0.1 demo. See the [freeze manifest](../experiments/m3/C192/reports/frozen-evaluation-2026-11-30/model-freeze.json) for the exact C192 · aug · seed 42 · m3-structure-v2 artifact.

| File inside the ZIP | Expected SHA-256 |
| --- | --- |
| `checkpoint.pt` | `62867a4f8063573eddf6e9fe8651c64a84f219971812d06379503c4a05e5d4ef` |
| `preprocessing.json` | `3df67cc25fd4b30d04b71698209bcb13f98ce2d6b2dc8a20a9635fd7f83c4b31` |

```powershell
Expand-Archive -LiteralPath .\c192-frozen-model.zip -DestinationPath .\checkpoints\c192
Get-FileHash -Algorithm SHA256 .\checkpoints\c192\checkpoint.pt, .\checkpoints\c192\preprocessing.json
& $python -m aps360_har.local_app --checkpoint checkpoints/c192/checkpoint.pt --preprocessing checkpoints/c192/preprocessing.json --open-browser
```

For frozen evaluation, place the verified files at the manifest's paths. Keep the UCI recheck in its own data directory so the preparation step writes a separate normalization file.

```powershell
$frozenRun = 'experiments/m3/C192/runs/aug/42/m3-structure-v2'
New-Item -ItemType Directory -Force -Path $frozenRun, 'data/uci_har' | Out-Null
Copy-Item checkpoints/c192/checkpoint.pt "$frozenRun/checkpoint.pt"
Copy-Item checkpoints/c192/preprocessing.json data/uci_har/preprocessing.json
& $python -m aps360_har evaluate --model m3 --variant C192 --condition aug --seed 42 --run-id m3-structure-v2 --device cpu --split test --data-dir data/uci-recheck
```

The UCI evaluator checks that the downloaded dataset, generated manifest and preprocessing match the identities in the archived checkpoint. For a fingerprint mismatch, confirm the Windows setup and NumPy version above and compare the generated files to the digests in the freeze manifest. Results are written beside the checkpoint.

## Reproduce the USC-HAD frozen evaluation

Copy the manifest to a fresh output directory and run the evaluator from the repository root. It downloads and verifies the [USC-HAD archive](https://sipi.usc.edu/had/) if the cache is empty. Cache files are `data/usc_had/USC-HAD.zip`, `windows.npz` and `coverage.json`.

```powershell
$frozenPublic = 'experiments/m3/C192/reports/frozen-evaluation-2026-11-30'
$uscOutput = Join-Path $env:TEMP ('aps360-usc-frozen-' + [guid]::NewGuid())
New-Item -ItemType Directory $uscOutput | Out-Null
Copy-Item "$frozenPublic/model-freeze.json" $uscOutput
& $python -m scripts.evaluate_frozen_usc --report-dir $uscOutput --device cpu
```

The evaluator preserves native XYZ axes and converts right-front-hip MotionNode signals to the model's units. From six activities across 14 people and 420 trials, it produces 5,911 non-overlapping windows. The pipeline applies median and 20 Hz low-pass filtering, converts 100 Hz to 50 Hz, trims one second at each trial edge and uses the frozen UCI training normalization. The source class “sleeping or lying on a bed” maps to lying down. Check `usc-had-protocol.json`, `usc-had-coverage.json`, `usc-had-predictions.csv` and `usc-had-metrics.json` in the output directory.

The CPU recheck matched the published USC-HAD scores to two decimal places. Full-input macro-F1 varied by about 0.0016 percentage points from the original CUDA result.

## Target-domain adaptation artifacts

The latest adapted USC-HAD workflow develops candidates on subjects 1–3 and scores the locked routes on subjects 4–14 (4,855 windows). The same held-out cohort was used for successive engineering comparisons. The source demo runs the original frozen C192.

The recorded adaptation pipeline uses a separate UCI-validation SWA checkpoint, standing calibration, target-domain fine-tuning with source replay, and sensor-specific routing with confidence-weighted gait refinement. The exact route evaluation expects the corresponding historical checkpoints, out-of-fold probabilities, recursive selection manifests and prepared datasets at the paths the scripts specify. The frozen release contains the original C192 only. Published result files support auditing the reported metrics independently of those training artifacts. See [adaptation code](../scripts/adapt_c192_usc.py), [gait refinement](../scripts/adapt_usc_confidence_gait.py) and [route evaluation](../scripts/evaluate_usc_mode_ensemble.py).

The additional sources were [RealWorld HAR](https://www.uni-mannheim.de/dws/research/projects/activity-recognition/dataset/dataset-realworld/) waist recordings, [MotionSense](https://github.com/mmalekzadeh/motion-sense) front-pocket recordings and [PAMAP2](https://archive.ics.uci.edu/dataset/231/pamap2+physical+activity+monitoring) chest IMU recordings. The adaptation experiments use documented subsets and coverage records. To verify the MotionSense archive and prepare the PAMAP2 windows, place the original PAMAP2 ZIP in `data/pamap2-uci.zip` and run the following.

```powershell
& $python -m aps360_har prepare --motionsense --data-dir data/source-recheck
& $python -m scripts.prepare_pamap2 --archive data/pamap2-uci.zip --output-dir data/pamap2
```

The frozen RealWorld evaluator downloads waist recordings into `data/realworld_har/` by default. It requires paired coverage for all 15 participants. Run it with the same frozen model files as the USC-HAD check using a separate output directory.

```powershell
$realWorldOutput = Join-Path $env:TEMP ('aps360-realworld-frozen-' + [guid]::NewGuid())
New-Item -ItemType Directory -Path $realWorldOutput | Out-Null
Copy-Item "$frozenPublic/model-freeze.json" $realWorldOutput
& $python -m scripts.evaluate_frozen_realworld --report-dir $realWorldOutput --device cpu
```

Source archives are obtained from their dataset providers. Keep the dataset, subject, trial and window identifiers when comparing outcomes. The in-repo [CSV example attribution](../aps360_har/web/example-attribution.txt) and [bibliography](../references.bib) record source credits.
