"""Predict an activity from one UCI HAR validation window or a sensor CSV."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from aps360_har.calibration import StandingCalibration
from aps360_har.data import CHANNELS, CLASS_NAMES, WINDOW_LENGTH
from aps360_har.local_app.__main__ import read_browser_csv
from aps360_har.local_app.inference import (
    CHECKPOINT, CHECKPOINT_SHA256, MODEL_VERSION, PREPROCESSING, PREDICTION_MODES, PROJECT,
    STANDING_CALIBRATION_CHECKPOINT, STANDING_CALIBRATION_CHECKPOINT_SHA256,
    STANDING_CALIBRATION_MODEL_VERSION, CpuPredictor, Standardization,
)
from scripts.diagnose_m3_ensembles import validation_partition


def read_validation_window(index: int) -> tuple[np.ndarray, str]:
    partition, _ = validation_partition(PROJECT)
    if not 0 <= index < len(partition.labels):
        raise ValueError(f"--index must be between 0 and {len(partition.labels) - 1}.")
    activity = CLASS_NAMES[partition.labels[index]]
    source_row = partition.source_rows[index]
    return partition.signals[index], f"Validation window {index} (UCI row {source_row}), actual {activity}"


def read_csv_window(
    path: Path, *, calibration: StandingCalibration | None = None,
) -> tuple[np.ndarray, str]:
    standardization = Standardization.load(PREPROCESSING)
    if calibration is None:
        window = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2, encoding="utf-8-sig")
        if window.shape != (WINDOW_LENGTH, len(CHANNELS)) or not np.isfinite(window).all():
            raise ValueError("The CSV must have a header followed by 128 rows of six finite sensor values.")
    else:
        if calibration.preprocessing_sha256 != standardization.sha256:
            raise ValueError("The calibration profile does not match the predictor's preprocessing.")
        # A device-specific transform requires an explicit sensor axis order.
        window = calibration.apply(read_browser_csv(path.read_bytes()))
    return standardization.apply(window), f"CSV {path}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict one activity window with the trained C192 model on CPU.")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--index", type=int, default=79, help="zero-based validation window (default 79)")
    source.add_argument("--csv", type=Path, help="sensor CSV with a header, then 128 rows in accelerometer XYZ, gyro XYZ order")
    parser.add_argument("--calibration-profile", type=Path,
                        help="standing calibration profile for this CSV's device and placement (requires --csv)")
    parser.add_argument("--condition", choices=PREDICTION_MODES, default="all",
                        help="sensor availability (default all three conditions)")
    args = parser.parse_args()

    if args.calibration_profile is not None and args.csv is None:
        parser.error("--calibration-profile requires --csv.")

    try:
        calibration = StandingCalibration.load(args.calibration_profile) if args.calibration_profile else None
        checkpoint = CHECKPOINT
        expected_sha256 = None
        model_version = MODEL_VERSION
        if calibration is not None:
            expected_sha256 = calibration.checkpoint_sha256 or CHECKPOINT_SHA256
            if expected_sha256 == STANDING_CALIBRATION_CHECKPOINT_SHA256:
                checkpoint = STANDING_CALIBRATION_CHECKPOINT
                model_version = STANDING_CALIBRATION_MODEL_VERSION
            elif expected_sha256 != CHECKPOINT_SHA256:
                raise ValueError("The calibration profile refers to an unsupported C192 checkpoint.")
        if args.csv is None:
            window, description = read_validation_window(args.index)
        else:
            window, description = read_csv_window(args.csv, calibration=calibration)
        predictor = CpuPredictor.load(checkpoint, expected_sha256=expected_sha256)
        if calibration is not None and predictor.preprocessing_sha256 != calibration.preprocessing_sha256:
            raise ValueError("The calibration profile does not match the checkpoint's preprocessing.")
        results = predictor.predict(window, args.condition)
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))
    print(description)
    if calibration is not None:
        print(f"Applied standing calibration {calibration.label}")
        print(f"Model {model_version}")
    for result in results:
        print(f"{result.condition:<9} {result.activity} ({result.score:.1%})")


if __name__ == "__main__":
    main()
