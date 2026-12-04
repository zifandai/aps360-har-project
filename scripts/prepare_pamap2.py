from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

from aps360_har.data import CHANNELS, CLASS_NAMES, WINDOW_LENGTH
from scripts.prepare_usc_had import OUTPUT_HZ, SOURCE_HZ, lowpass_coefficients, verify_filter


URL = "https://archive.ics.uci.edu/static/public/231/pamap2+physical+activity+monitoring.zip"
DATASET_URL = "https://archive.ics.uci.edu/dataset/231/pamap2+physical+activity+monitoring"
ARCHIVE_SHA256 = "76b3580bd5a804121f507717cb498c66a312ef5c774f4a78ac470e6558add352"
PROTOCOL_MEMBER = re.compile(r"PAMAP2_Dataset/Protocol/subject(10[1-9])\.dat")
EXPECTED_SUBJECTS = set(range(101, 110))
LABELS = {4: 0, 12: 1, 13: 2, 2: 3, 3: 4, 1: 5}
USE_COLS = (0, 1, 21, 22, 23, 27, 28, 29)
GRAVITY_M_S2 = 9.80665
TIMESTAMP_ATOL_SECONDS = 0.0001
DECIMATION = SOURCE_HZ // OUTPUT_HZ
MIN_NATIVE_ROWS = (WINDOW_LENGTH - 1) * DECIMATION + 1


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def eligible_runs(data: np.ndarray):
    """Get zero-based half-open bounds of finite, equally spaced same-label runs."""
    timestamp, activity = data[:, :2].T
    wanted = np.isin(activity, list(LABELS))
    finite = np.isfinite(timestamp) & np.isfinite(data[:, 2:]).all(axis=1)
    valid = wanted & finite
    consecutive = np.isclose(np.diff(timestamp), 1 / SOURCE_HZ, atol=TIMESTAMP_ATOL_SECONDS, rtol=0)
    consecutive_label = valid[:-1] & valid[1:] & (activity[:-1] == activity[1:])
    connected = consecutive & consecutive_label
    starts = np.flatnonzero(valid & ~np.r_[False, connected])
    ends = np.flatnonzero(valid & ~np.r_[connected, False]) + 1
    return (
        zip(starts, ends, strict=True),
        int(wanted.sum()),
        int((wanted & ~finite).sum()),
        int((consecutive_label & ~consecutive).sum()),
    )


def filtered_windows(data: np.ndarray, numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    """Filter one isolated run at 100 Hz and return non-overlapping windows at 50 Hz."""
    padded = np.pad(data, ((1, 1), (0, 0)), mode="edge")
    left, middle, right = padded[:-2], padded[1:-1], padded[2:]
    median = np.maximum(np.minimum(left, middle), np.minimum(np.maximum(left, middle), right))
    b0, b1, b2, b3 = numerator
    _, a1, a2, a3 = denominator
    first = median[0]
    delay_1 = (1 - b0) * first
    delay_2 = (b2 + b3 - a2 - a3) * first
    delay_3 = (b3 - a3) * first
    filtered = np.empty_like(median)
    for index, sample in enumerate(median):
        output = b0 * sample + delay_1
        delay_1 = b1 * sample - a1 * output + delay_2
        delay_2 = b2 * sample - a2 * output + delay_3
        delay_3 = b3 * sample - a3 * output
        filtered[index] = output

    grid = filtered[::DECIMATION]
    usable = len(grid) // WINDOW_LENGTH * WINDOW_LENGTH
    windows = grid[:usable].reshape(-1, WINDOW_LENGTH, len(CHANNELS)).astype(np.float32)
    windows[:, :, :3] /= GRAVITY_M_S2
    return windows


def prepare(archive_path: Path, output: Path) -> None:
    archive_sha = sha256(archive_path)
    if archive_sha != ARCHIVE_SHA256:
        raise ValueError(f"The UCI PAMAP2 archive SHA-256 did not match: {archive_sha}.")

    numerator, denominator = lowpass_coefficients()
    verify_filter(numerator, denominator)
    parts: dict[str, list[np.ndarray]] = {
        "windows": [], "targets": [], "subjects": [], "trial_ids": [], "activity_ids": [],
        "source_files": [], "start_samples_100hz": [], "start_time_seconds": [],
    }
    files, segments = [], []
    with (
        ZipFile(archive_path) as outer,
        outer.open("PAMAP2_Dataset.zip") as stream,
        ZipFile(stream) as archive,
    ):
        members = [
            (int(match[1]), member) for member in archive.namelist()
            if (match := PROTOCOL_MEMBER.fullmatch(member))
        ]
        if len(members) != len(EXPECTED_SUBJECTS) or {subject for subject, _ in members} != EXPECTED_SUBJECTS:
            raise ValueError("Expected one official Protocol file for each subject 101–109.")

        for subject, member in sorted(members):
            with archive.open(member) as source:
                data = np.loadtxt(source, usecols=USE_COLS, ndmin=2)
            runs, labeled, nonfinite, discontinuities = eligible_runs(data)
            window_counts: Counter[str] = Counter()
            run_count = 0
            contributed = 0
            for trial, (start, end) in enumerate(runs, start=1):
                run_count += 1
                if end - start < MIN_NATIVE_ROWS:
                    continue
                activity = int(data[start, 1])
                target = LABELS[activity]
                label = CLASS_NAMES[target]
                windows = filtered_windows(data[start:end, 2:], numerator, denominator)
                count = len(windows)
                starts = start + np.arange(count) * DECIMATION * WINDOW_LENGTH
                parts["windows"].append(windows)
                parts["start_samples_100hz"].append(starts)
                parts["start_time_seconds"].append(data[starts, 0])
                for name, value in (
                    ("subjects", subject), ("targets", target), ("trial_ids", trial),
                    ("activity_ids", activity), ("source_files", member),
                ):
                    parts[name].append(np.repeat(value, count))
                contributed += 1
                window_counts[label] += count
                segments.append({
                    "subject_id": subject, "activity_id": activity, "trial_id": trial,
                    "source_file": member, "start_row": int(start), "end_row_exclusive": int(end),
                    "start_time_seconds": float(data[start, 0]), "target_label": label,
                    "window_count": count,
                })

            files.append({
                "subject_id": subject, "source_file": member, "rows": len(data),
                "rows_with_target_label": labeled, "rows_with_other_labels": len(data) - labeled,
                "nonfinite_rows_with_target_label": nonfinite,
                "nonconsecutive_pairs_within_valid_target_labels": discontinuities,
                "eligible_runs": run_count, "eligible_runs_with_windows": contributed,
                "windows_by_class": dict(window_counts), "window_count": window_counts.total(),
            })
            print(f"PAMAP2 subject {subject}: {window_counts.total()} windows", flush=True)

    if not parts["windows"]:
        raise ValueError("No usable PAMAP2 windows in the official Protocol files.")
    result = {name: np.concatenate(arrays) for name, arrays in parts.items()}
    windows = result["windows"]
    if not np.isfinite(windows).all() or set(result["targets"]) != set(range(len(CLASS_NAMES))):
        raise ValueError("PAMAP2 windows are nonfinite or do not cover all six shared classes.")

    manifest = {
        "source": URL, "documentation": DATASET_URL, "license": "CC BY 4.0",
        "source_sha256": archive_sha, "source_bytes": archive_path.stat().st_size,
        "dataset_partition": "Protocol; Optional sessions excluded",
        "sensor": "Chest Colibri IMU, native signed XYZ. No waist/hip alignment or learned normalization.",
        "columns_1_based": [column + 1 for column in USE_COLS],
        "accelerometer_range_g": 16,
        "acceleration_input_units": "m/s^2", "acceleration_divisor_m_s2_per_g": GRAVITY_M_S2,
        "channels": list(CHANNELS), "units": ["g"] * 3 + ["rad/s"] * 3,
        "sampling_source_hz": SOURCE_HZ, "sampling_output_hz": OUTPUT_HZ,
        "window_samples": WINDOW_LENGTH, "stride_samples": WINDOW_LENGTH,
        "timestamp_interval_tolerance_seconds": TIMESTAMP_ATOL_SECONDS,
        "filter": "3-point median then causal third-order 20 Hz Butterworth, reset per finite same-label run, then 2:1 decimation",
        "lowpass_numerator": numerator.tolist(), "lowpass_denominator": denominator.tolist(),
        "class_mapping": {activity: CLASS_NAMES[target] for activity, target in LABELS.items()},
        "window_provenance": "One-based eligible-run trial IDs per file and zero-based raw .dat row offsets before decimation",
        "windows_by_class": dict(zip(CLASS_NAMES, np.bincount(result["targets"]).tolist(), strict=True)),
        "window_count": len(windows),
        "contributing_subjects": np.unique(result["subjects"]).tolist(),
        "files": files, "segments_with_windows": segments,
    }
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as temp_dir:
        temp = Path(temp_dir)
        arrays_path = temp / "windows.npz"
        manifest_path = temp / "coverage.json"
        np.savez_compressed(arrays_path, **result)
        manifest["windows_sha256"] = sha256(arrays_path)
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        arrays_path.replace(output / arrays_path.name)
        manifest_path.replace(output / manifest_path.name)
    print(f"{len(windows)} windows; {manifest['windows_by_class']}; directory={output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare official PAMAP2 Protocol chest IMU windows offline.")
    parser.add_argument("--archive", type=Path, default=Path("data/pamap2-uci.zip"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/pamap2"))
    args = parser.parse_args()
    prepare(args.archive, args.output_dir)
