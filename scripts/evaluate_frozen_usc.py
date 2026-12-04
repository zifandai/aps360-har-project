"""Score the official USC-HAD selection using the frozen release C192."""

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from aps360_har.data import CLASS_NAMES, WINDOW_LENGTH
from aps360_har.frozen_evaluation import load_frozen_model, score_windows
from aps360_har.storage import write_json
from scripts.prepare_usc_had import ARCHIVE_SHA256, prepare


REPORT = Path("experiments/m3/C192/reports/frozen-evaluation-2026-11-30")


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-dir", type=Path, default=REPORT)
    parser.add_argument("--cache-dir", type=Path, default=Path("data/usc_had"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    report = args.report_dir
    freeze = json.loads((report / "model-freeze.json").read_text(encoding="utf-8"))
    metrics_path = report / "usc-had-metrics.json"
    if metrics_path.exists():
        parser.error(f"Evaluation already completed at {metrics_path}.")

    windows_path = args.cache_dir / "windows.npz"
    coverage_path = args.cache_dir / "coverage.json"
    if not windows_path.is_file() or not coverage_path.is_file():
        prepare(args.cache_dir)
    coverage = json.loads(coverage_path.read_text(encoding="utf-8"))
    if coverage["sha256"] != ARCHIVE_SHA256 or sha256(args.cache_dir / "USC-HAD.zip") != ARCHIVE_SHA256:
        raise ValueError("USC-HAD source archive does not match the verified distribution.")
    if coverage["processed_trials_with_windows"] != 420:
        raise ValueError("Expected all 420 selected trials to contribute windows.")

    device = torch.device(args.device)
    model, preprocessing = load_frozen_model(freeze, device)
    with np.load(windows_path, allow_pickle=False) as data:
        windows = data["windows"]
        targets = data["targets"]
        subjects = data["subjects"]
        if windows.shape != (coverage["window_count"], WINDOW_LENGTH, 6):
            raise ValueError("Unexpected prepared window shape.")
        if sorted(set(subjects)) != list(range(1, 15)):
            raise ValueError("Unexpected prepared participant coverage.")
        by_class = dict(zip(CLASS_NAMES, np.bincount(targets, minlength=len(CLASS_NAMES)).tolist()))
        if by_class != coverage["windows_by_class"]:
            raise ValueError("Prepared labels disagree with dataset coverage.")
        provenance = list(zip(subjects, data["source_files"], data["trial_ids"], data["start_samples_100hz"], strict=True))

    # Record the transform, coverage and prepared data before model predictions.
    protocol_path = report / "usc-had-protocol.json"
    protocol = {
        "dataset": "USC-HAD",
        "dataset_page": "https://sipi.usc.edu/had/",
        "selection": "All 14 subjects and all five trials of each of the six preselected activities.",
        "preprocessing": {key: value for key, value in coverage.items() if key != "trials"},
        "per_trial_coverage": "usc-had-coverage.json",
        "windows_npz_sha256": sha256(windows_path),
        "checkpoint_sha256": freeze["checkpoint_sha256"],
        "preprocessing_sha256": freeze["preprocessing_sha256"],
        "interval": "Percentile 95% CI, 2000 resamples of participants with replacement, seed 2026.",
    }
    if protocol_path.exists():
        previous = json.loads(protocol_path.read_text(encoding="utf-8"))
        if {key: previous[key] for key in protocol} != protocol:
            raise ValueError("The saved USC-HAD protocol differs from the prepared experiment.")
    else:
        write_json(protocol_path, {**protocol, "frozen_at": datetime.now().astimezone().isoformat()})
    write_json(report / "usc-had-coverage.json", coverage)
    conditions, predictions_sha256 = score_windows(
        model, preprocessing, windows, targets, subjects, device, report / "usc-had-predictions.csv",
        ("subject_id", "source_mat", "trial_id", "start_sample_100hz"), provenance,
    )
    write_json(metrics_path, {
        "model_version": freeze["model_version"],
        "checkpoint_sha256": freeze["checkpoint_sha256"],
        "preprocessing_sha256": freeze["preprocessing_sha256"],
        "dataset_sha256": ARCHIVE_SHA256,
        "device": str(device),
        "pytorch": torch.__version__,
        "numpy": np.__version__,
        "class_names": CLASS_NAMES,
        "subjects": 14,
        "trials": 420,
        "window_count": len(windows),
        "windows_by_class": by_class,
        "predictions_sha256": predictions_sha256,
        "conditions": conditions,
    })
    print(f"USC-HAD: 14 subjects, 420 trials, {len(windows)} windows.")
    for mode, stats in conditions.items():
        print(f"{mode}: macro-F1={stats['macro_f1']:.4f}, accuracy={stats['accuracy']:.4f}")


if __name__ == "__main__":
    main()

