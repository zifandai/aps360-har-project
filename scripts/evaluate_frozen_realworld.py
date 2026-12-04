"""Evaluate the frozen Windows C192 checkpoint on RealWorld HAR waist data."""

import argparse
from datetime import datetime
import json
from pathlib import Path

import numpy as np
import torch

from aps360_har.data import CLASS_NAMES, WINDOW_LENGTH
from aps360_har.frozen_evaluation import load_frozen_model, score_windows
from aps360_har.realworld_source import load_realworld
from aps360_har.storage import write_json


REPORT = Path("experiments/m3/C192/reports/frozen-evaluation-2026-11-30")
STEP_MS = 20
EDGE_TRIM_MS = 5_000
MAX_GAP_MS = 100
STANDARD_GRAVITY = 9.80665
# Third-order Butterworth at 20 Hz on the 50 Hz grid, as in iPhone capture.
LOWPASS_B = np.array([0.5276243825019432, 1.5828731475058295, 1.5828731475058295, 0.5276243825019432])
LOWPASS_A = np.array([1, 1.7600418803431688, 1.1828932620378305, 0.2780599176345464])


def resample(source, grid):
    time = source[:, 0]
    right = np.searchsorted(time, grid, side="left").clip(1, time.size - 1)
    left = right - 1
    brackets = time[right] - time[left]
    usable = ((brackets <= MAX_GAP_MS) | (grid == time[right]) | (grid == time[left]))
    weight = (grid - time[left]) / brackets
    values = (1 - weight[:, None]) * source[left, 1:] + weight[:, None] * source[right, 1:]
    return values, usable


def condition_signal(values):
    padded = np.pad(values, ((1, 1), (0, 0)), mode="edge")
    left, middle, right = padded[:-2], padded[1:-1], padded[2:]
    median = np.maximum(np.minimum(left, middle), np.minimum(np.maximum(left, middle), right))
    smoothed = np.empty_like(median)
    b0, b1, b2, b3 = LOWPASS_B
    _, a1, a2, a3 = LOWPASS_A
    first = median[0]
    delay_1 = (1 - b0) * first
    delay_2 = (b2 + b3 - a2 - a3) * first
    delay_3 = (b3 - a3) * first
    for index, current in enumerate(median):
        filtered = b0 * current + delay_1
        delay_1 = b1 * current - a1 * filtered + delay_2
        delay_2 = b2 * current - a2 * filtered + delay_3
        delay_3 = b3 * current - a3 * filtered
        smoothed[index] = filtered
    return smoothed


def make_windows(recording):
    acceleration = recording.acceleration
    gyroscope = recording.gyroscope
    start = max(acceleration[0, 0], gyroscope[0, 0]) + EDGE_TRIM_MS
    stop = min(acceleration[-1, 0], gyroscope[-1, 0]) - EDGE_TRIM_MS
    grid = np.arange(start, stop + 1, STEP_MS)
    candidates = grid.size // WINDOW_LENGTH
    if candidates == 0:
        return np.empty((0, WINDOW_LENGTH, 6)), np.empty(0, dtype=np.int64), 0
    acc_xyz, acc_usable = resample(acceleration, grid)
    gyro_xyz, gyro_usable = resample(gyroscope, grid)
    values = np.column_stack((acc_xyz / STANDARD_GRAVITY, gyro_xyz))
    usable = acc_usable & gyro_usable
    # Do not carry filter state across a gap that failed the interpolation rule.
    transitions = np.flatnonzero(np.diff(np.r_[False, usable, False]))
    for contiguous_start, contiguous_stop in transitions.reshape(-1, 2):
        values[contiguous_start:contiguous_stop] = condition_signal(values[contiguous_start:contiguous_stop])
    complete = candidates * WINDOW_LENGTH
    valid_windows = usable[:complete].reshape(candidates, WINDOW_LENGTH).all(axis=1)
    return (
        values[:complete].reshape(candidates, WINDOW_LENGTH, 6)[valid_windows],
        grid[:complete:WINDOW_LENGTH][valid_windows].astype(np.int64),
        candidates,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-dir", type=Path, default=REPORT)
    parser.add_argument("--cache-dir", type=Path, default=Path("data/realworld_har"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    report = args.report_dir
    freeze = json.loads((report / "model-freeze.json").read_text(encoding="utf-8"))
    protocol_path = report / "realworld-protocol.json"
    predictions_path = report / "realworld-predictions.csv"
    metrics_path = report / "realworld-metrics.json"
    if metrics_path.exists():
        parser.error(f"Evaluation already completed at {metrics_path}.")

    device = torch.device(args.device)
    model, preprocessing = load_frozen_model(freeze, device)
    protocol = {
        "dataset": "RealWorld HAR (2016), Mannheim University",
        "dataset_url": "https://www.uni-mannheim.de/dws/research/projects/activity-recognition/dataset/dataset-realworld/",
        "requested_subject_ids": list(range(1, 16)),
        "sensor_position": "waist",
        "input_units": "native Android total acceleration m/s^2 divided by 9.80665, gyroscope rad/s",
        "axes": "Device-frame XYZ retained for both sensors. No learned transform or score-based axis selection.",
        "timestamp_alignment": "Linear interpolation on the intersection of the sensor timestamps.",
        "resample_step_ms": STEP_MS,
        "max_interpolation_bracket_ms": MAX_GAP_MS,
        "trim_each_trial_edge_ms": EDGE_TRIM_MS,
        "window_samples": WINDOW_LENGTH,
        "stride_samples": WINDOW_LENGTH,
        "filter": "Three-point median then causal third-order 20 Hz Butterworth over contiguous valid grid points.",
        "quality_policy": "Score only complete windows valid for both sensors. Report missing sources and excluded windows.",
        "labels": dict(zip(("walking", "climbingup", "climbingdown", "sitting", "standing", "lying"), CLASS_NAMES)),
        "normalization": "Original UCI training mean and standard deviation, no RealWorld statistics fitted.",
        "missing_sensor_modes": "Apply the published masks to the same windows after standardization.",
        "primary_metrics": ["macro_f1", "accuracy", "per_class_recall", "confusion_matrix", "per_subject"],
        "interval": "Percentile 95% CI, 2000 resamples of participants with replacement, seed 2026.",
    }
    if protocol_path.exists():
        previous = json.loads(protocol_path.read_text(encoding="utf-8"))
        if {key: previous[key] for key in protocol} != protocol:
            parser.error("The saved external evaluation protocol differs from this code.")
    else:
        write_json(protocol_path, {**protocol, "frozen_at": datetime.now().astimezone().isoformat()})

    source = load_realworld(args.cache_dir)
    write_json(report / "realworld-source-manifest.json", source.manifest)
    observed_subjects = {recording.subject_id for recording in source.recordings}
    missing_subjects = sorted(set(protocol["requested_subject_ids"]) - observed_subjects)
    if missing_subjects:
        raise RuntimeError(f"RealWorld downloads lack recordings for participants {missing_subjects}.")
    window_parts, subjects, labels, session_ids, start_times = [], [], [], [], []
    coverage = []
    for recording in source.recordings:
        windows, times, candidates = make_windows(recording)
        count = len(windows)
        coverage.append({
            "subject_id": recording.subject_id,
            "activity": recording.activity,
            "session": recording.session,
            "candidate_windows": candidates,
            "accepted_windows": count,
        })
        if count:
            window_parts.append(windows)
            subjects.extend([recording.subject_id] * count)
            labels.extend([recording.label] * count)
            session_ids.extend([recording.session] * count)
            start_times.extend(times.tolist())
    if sorted(set(labels)) != list(range(len(CLASS_NAMES))):
        raise ValueError("External evaluation requires accepted windows for every class.")

    targets = np.asarray(labels)
    participants = np.asarray(subjects)
    conditions, predictions_sha256 = score_windows(
        model, preprocessing, np.concatenate(window_parts), targets, participants, device, predictions_path,
        ("subject_id", "session", "start_epoch_ms"), zip(subjects, session_ids, start_times, strict=True),
    )
    result = {
        "model_version": freeze["model_version"],
        "checkpoint_sha256": freeze["checkpoint_sha256"],
        "preprocessing_sha256": freeze["preprocessing_sha256"],
        "device": str(device),
        "pytorch": torch.__version__,
        "numpy": np.__version__,
        "class_names": CLASS_NAMES,
        "windows_by_class": dict(zip(CLASS_NAMES, np.bincount(targets).tolist())),
        "subject_count": int(np.unique(participants).size),
        "window_count": len(targets),
        "coverage": coverage,
        "predictions_sha256": predictions_sha256,
        "conditions": conditions,
    }
    write_json(metrics_path, result)
    print(f"RealWorld: {result['subject_count']} subjects, {len(targets)} windows")
    for mode, metrics in conditions.items():
        print(f"{mode}: macro-F1 {metrics['macro_f1']:.4f}, accuracy {metrics['accuracy']:.4f}")


if __name__ == "__main__":
    main()

