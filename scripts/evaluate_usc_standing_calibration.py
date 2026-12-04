"""Compare frozen C192 with and without a standing calibration on USC-HAD."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from aps360_har.calibration import StandingCalibration
from aps360_har.data import CLASS_NAMES, CLEAN_CONDITIONS, UCI_HAR_SHA256, _read_partitions
from aps360_har.frozen_evaluation import load_frozen_model, score_windows
from aps360_har.local_app.inference import (
    PROJECT,
    STANDING_CALIBRATION_CHECKPOINT,
    STANDING_CALIBRATION_CHECKPOINT_SHA256,
    STANDING_CALIBRATION_MODEL_VERSION,
)
from aps360_har.storage import write_json
from scripts.evaluate_frozen_usc import sha256


REPORTS = PROJECT / "experiments/m3/C192/reports"
FROZEN = REPORTS / "frozen-evaluation-2026-11-30"
FIT_SUBJECTS = (1, 2, 3)
TEST_SUBJECTS = tuple(range(4, 15))


def paired_macro_f1(native: dict, calibrated: dict) -> dict:
    subject_ids = tuple(map(str, TEST_SUBJECTS))
    matrices = [
        np.array([conditions["per_subject"][subject]["confusion_matrix"] for subject in subject_ids])
        for conditions in (native, calibrated)
    ]
    rng = np.random.default_rng(2026)
    samples = rng.integers(0, len(subject_ids), (5_000, len(subject_ids)))
    boot_scores = []
    for matrix in matrices:
        pools = matrix[samples].sum(axis=1)
        numerator = 2 * pools.diagonal(axis1=1, axis2=2)
        denominator = pools.sum(axis=1) + pools.sum(axis=2)
        f1 = np.divide(numerator, denominator, out=np.zeros_like(numerator, dtype=float), where=denominator != 0)
        boot_scores.append(f1.mean(axis=1))
    delta = np.asarray([
        100 * (calibrated["per_subject"][subject]["macro_f1"] - native["per_subject"][subject]["macro_f1"])
        for subject in subject_ids
    ])
    return {
        "macro_f1_change_pp": 100 * (calibrated["macro_f1"] - native["macro_f1"]),
        "paired_subject_bootstrap_ci95_pp": np.quantile(100 * (boot_scores[1] - boot_scores[0]), [0.025, 0.975]).tolist(),
        "subjects_improved": int(np.sum(delta > 0)),
        "subject_macro_f1_changes_pp": dict(zip(subject_ids, delta.tolist(), strict=True)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--weights", choices=("validation-best", "published"), default="validation-best",
        help="use the recommended UCI validation checkpoint or reproduce the published-weight comparison",
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    report_name = "usc-standing-calibration-v2" if args.weights == "validation-best" else "usc-standing-calibration-v1"
    output = (args.output_dir or REPORTS / report_name).resolve()
    if output.exists():
        parser.error(f"Output directory already exists: {output}")

    device = torch.device(args.device)
    freeze = json.loads((FROZEN / "model-freeze.json").read_text(encoding="utf-8"))
    if args.weights == "validation-best":
        freeze.update(
            model_version=STANDING_CALIBRATION_MODEL_VERSION,
            checkpoint=STANDING_CALIBRATION_CHECKPOINT.relative_to(PROJECT).as_posix(),
            checkpoint_sha256=STANDING_CALIBRATION_CHECKPOINT_SHA256,
        )
    checkpoint = freeze["checkpoint"]
    for key in ("checkpoint", "preprocessing"):
        freeze[key] = str(PROJECT / freeze[key])
    model, preprocessing = load_frozen_model(freeze, device)
    protocol = json.loads((FROZEN / "usc-had-protocol.json").read_text(encoding="utf-8"))
    archive = PROJECT / "data/uci_har.zip"
    external = PROJECT / "data/usc_had/windows.npz"
    if sha256(archive) != UCI_HAR_SHA256 or sha256(external) != protocol["windows_npz_sha256"]:
        parser.error("The UCI or prepared USC-HAD data differ from the published evaluation inputs.")

    train = _read_partitions(archive)["train"]
    standing = CLASS_NAMES.index("STANDING")
    reference = np.median(np.median(train.signals[train.labels == standing, :3], axis=2), axis=0)
    with np.load(external, allow_pickle=False) as data:
        windows, targets, subjects = (data[key] for key in ("windows", "targets", "subjects"))
        if tuple(np.unique(subjects)) != FIT_SUBJECTS + TEST_SUBJECTS:
            parser.error("Unexpected USC-HAD subject coverage.")
        fits = [
            np.median(np.median(windows[(subjects == subject) & (targets == standing), :, :3], axis=1), axis=0)
            for subject in FIT_SUBJECTS
        ]
        observed = np.median(np.array(fits), axis=0)
        test = np.isin(subjects, TEST_SUBJECTS)
        provenance = tuple(zip(
            subjects[test], data["source_files"][test], data["trial_ids"][test], data["start_samples_100hz"][test],
            strict=True,
        ))
    calibration = StandingCalibration.fit(
        label="USC-HAD right-hip standing calibration (subjects 1-3)",
        preprocessing_sha256=preprocessing.sha256,
        observed_acceleration_g=observed,
        reference_acceleration_g=reference,
        checkpoint_sha256=freeze["checkpoint_sha256"],
    )
    native = windows[test]
    fields = ("subject_id", "source_mat", "trial_id", "start_sample_100hz")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".usc-calibration-", dir=output.parent) as temporary:
        stage = Path(temporary) / "report"
        stage.mkdir()
        write_json(stage / "calibration-profile.json", {
            **calibration.as_dict(),
            "model_version": freeze["model_version"],
            "fit_subjects": FIT_SUBJECTS,
            "reference": "UCI training subjects, standing only",
            "observed_acceleration_g": observed.tolist(),
            "reference_acceleration_g": reference.tolist(),
        })
        uncorrected, native_sha256 = score_windows(
            model, preprocessing, native, targets[test], subjects[test], device,
            stage / "native-predictions.csv", fields, provenance,
        )
        corrected, corrected_sha256 = score_windows(
            model, preprocessing, calibration.apply(native), targets[test], subjects[test], device,
            stage / "calibrated-predictions.csv", fields, provenance,
        )
        changes = {mode: paired_macro_f1(uncorrected[mode], corrected[mode]) for mode in CLEAN_CONDITIONS}
        write_json(stage / "metrics.json", {
            "evaluation": "Exploratory calibration on previously evaluated USC-HAD corpus",
            "weights": args.weights,
            "checkpoint": checkpoint,
            "model_version": freeze["model_version"],
            "checkpoint_sha256": freeze["checkpoint_sha256"],
            "preprocessing_sha256": preprocessing.sha256,
            "windows_npz_sha256": protocol["windows_npz_sha256"],
            "fit_subjects": FIT_SUBJECTS,
            "fit_label": CLASS_NAMES[standing],
            "test_subjects": TEST_SUBJECTS,
            "window_count": len(native),
            "class_names": CLASS_NAMES,
            "rotation_angle_degrees": float(np.degrees(np.arccos(np.clip((calibration.rotation.trace() - 1) / 2, -1, 1)))),
            "device": str(device),
            "paired_interval": {"unit": "subject", "samples": 5000, "seed": 2026, "level": 0.95},
            "native": {"conditions": uncorrected, "prediction_sha256": native_sha256},
            "calibrated": {"conditions": corrected, "prediction_sha256": corrected_sha256},
            "paired": changes,
        })
        stage.rename(output)
    for mode in CLEAN_CONDITIONS:
        print(f"{mode}: {uncorrected[mode]['macro_f1']:.2%} -> {corrected[mode]['macro_f1']:.2%} "
              f"({changes[mode]['macro_f1_change_pp']:+.2f} pp)")
    print(f"{len(native)} windows. Results: {output}")


if __name__ == "__main__":
    main()

