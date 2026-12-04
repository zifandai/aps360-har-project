from __future__ import annotations

from collections import Counter
import hashlib
import itertools
import json
import math
from pathlib import Path
import re
import struct
from urllib.request import urlopen
from zipfile import ZipFile
import zlib

import numpy as np


URL = "https://sipi.usc.edu/had/USC-HAD.zip"
ARCHIVE_SHA256 = "7b9c1ff39aa5a7055656aa2dbdbb17283a9f1abcf467a8605ec5315b67111341"
TRIAL_PATTERN = re.compile(r"USC-HAD/Subject(\d+)/a(\d+)t(\d+)\.mat")
LABELS = {
    1: (0, "WALKING", "walking forward"),
    4: (1, "WALKING_UPSTAIRS", "walking upstairs"),
    5: (2, "WALKING_DOWNSTAIRS", "walking downstairs"),
    8: (3, "SITTING", "sitting"),
    9: (4, "STANDING", "standing"),
    10: (5, "LAYING", "sleeping or lying on a bed"),
}
SOURCE_HZ = 100
OUTPUT_HZ = 50
WINDOW_SAMPLES = 128
EDGE_SECONDS = 1


def acquire_archive(archive_path: Path) -> None:
    if not archive_path.exists():
        with urlopen(URL, timeout=30) as response:
            raw = response.read()
        if hashlib.sha256(raw).hexdigest() != ARCHIVE_SHA256:
            raise ValueError("The official download did not match the verified archive SHA-256.")
        archive_path.write_bytes(raw)
    elif hashlib.sha256(archive_path.read_bytes()).hexdigest() != ARCHIVE_SHA256:
        raise ValueError("The cached archive did not match the verified archive SHA-256.")


def read_item(raw: bytes, offset: int) -> tuple[int, bytes, int]:
    tag, size = struct.unpack_from("<II", raw, offset)
    if tag >> 16:
        length = tag >> 16
        if length > 4:
            raise ValueError("Invalid MATLAB compact item.")
        return tag & 65535, raw[offset + 4 : offset + 4 + length], offset + 8
    start = offset + 8
    end = start + size
    if end > len(raw):
        raise ValueError("Truncated MATLAB item.")
    return tag, raw[start:end], start + ((size + 7) // 8) * 8


def read_trial(raw: bytes) -> tuple[np.ndarray, str, str]:
    if not raw.startswith(b"MATLAB 5.0 MAT-file") or raw[126:128] != b"IM":
        raise ValueError("Expected the official little-endian MATLAB v5 format.")
    offset = 128
    fields: dict[str, tuple[int, bytes, tuple[int, ...]]] = {}
    while offset < len(raw):
        code, length = struct.unpack_from("<II", raw, offset)
        if code != 15:
            raise ValueError("Expected compressed MATLAB v5 matrices.")
        offset += 8
        matrix = zlib.decompress(raw[offset : offset + length])
        offset += length
        matrix_type, body, _ = read_item(matrix, 0)
        if matrix_type != 14:
            raise ValueError("Expected a MATLAB matrix within the compressed item.")
        _, _, pos = read_item(body, 0)
        _, shape, pos = read_item(body, pos)
        dimensions = tuple(x[0] for x in struct.iter_unpack("<i", shape))
        _, field, pos = read_item(body, pos)
        name = field.decode("ascii")
        kind, values, _ = read_item(body, pos)
        if name in fields:
            raise ValueError(f"Duplicate MATLAB field {name}.")
        fields[name] = kind, values, dimensions

    kind, values, dimensions = fields["sensor_readings"]
    if kind != 9 or len(dimensions) != 2 or dimensions[1] != 6:
        raise ValueError(f"Expected a double matrix with six columns, got {kind}, {dimensions}.")
    window = np.frombuffer(values, dtype="<f8").reshape(dimensions, order="F")
    if not np.isfinite(window).all():
        raise ValueError("Trial contains non-finite IMU values.")
    location = fields["sensor_location"][1].decode("utf-8")
    orientation = fields["sensor_orientation"][1].decode("utf-8")
    return window, location, orientation


def lowpass_coefficients() -> tuple[np.ndarray, np.ndarray]:
    # Prewarp 20 Hz at the native 100 Hz. Apply the bilinear transform
    # to the analog third-order Butterworth prototype (s+1)(s^2+s+1).
    warp = math.tan(math.pi * 20 / SOURCE_HZ)
    difference = np.array([1.0, -1.0])
    scaled_sum = warp * np.array([1.0, 1.0])
    numerator = np.convolve(np.convolve(scaled_sum, scaled_sum), scaled_sum)
    quadratic = (
        np.convolve(difference, difference)
        + np.convolve(difference, scaled_sum)
        + np.convolve(scaled_sum, scaled_sum)
    )
    denominator = np.convolve(difference + scaled_sum, quadratic)
    return numerator / denominator[0], denominator / denominator[0]


def exact_grid_windows(raw: np.ndarray, numerator: np.ndarray, denominator: np.ndarray):
    edge = EDGE_SECONDS * SOURCE_HZ
    decimation = SOURCE_HZ // OUTPUT_HZ
    # Remove single-sample spikes by median over each contiguous source trial.
    padded = np.pad(raw, ((1, 1), (0, 0)), mode="edge")
    left, middle, right = padded[:-2], padded[1:-1], padded[2:]
    median = np.maximum(np.minimum(left, middle), np.minimum(np.maximum(left, middle), right))
    b0, b1, b2, b3 = numerator
    _, a1, a2, a3 = denominator
    # Set filter state to the steady-state constant response at trial start.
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

    retained = filtered[edge : len(filtered) - edge : decimation]
    retained[:, 3:] = np.deg2rad(retained[:, 3:])
    count = len(retained) // WINDOW_SAMPLES
    starts = edge + np.arange(count, dtype=np.int64) * decimation * WINDOW_SAMPLES
    windows = retained[:count * WINDOW_SAMPLES].reshape(count, WINDOW_SAMPLES, 6)
    return windows.astype(np.float32), starts


def verify_filter(numerator: np.ndarray, denominator: np.ndarray) -> None:
    for freq, expected in ((0, 1), (20, 2**-0.5), (50, 0)):
        z = np.exp(-2j * np.pi * freq / SOURCE_HZ) ** np.arange(4)
        gain = abs((numerator @ z) / (denominator @ z))
        if not math.isclose(float(gain), expected, rel_tol=1e-10, abs_tol=1e-10):
            raise AssertionError(f"Invalid Butterworth response at {freq} Hz: {gain}")


def prepare(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    archive_path = root / "USC-HAD.zip"
    acquire_archive(archive_path)
    numerator, denominator = lowpass_coefficients()
    verify_filter(numerator, denominator)
    expected = set(itertools.product(range(1, 15), LABELS, range(1, 6)))
    parts = {"windows": [], "subjects": [], "targets": [], "trial_ids": [],
             "activity_ids": [], "source_files": [], "start_samples_100hz": []}
    records, seen = [], set()
    with ZipFile(archive_path) as archive:
        for member in sorted(archive.namelist()):
            match = TRIAL_PATTERN.fullmatch(member)
            if match is None:
                continue
            subject, activity, trial = map(int, match.groups())
            if activity not in LABELS:
                continue
            key = subject, activity, trial
            if key not in expected or key in seen:
                raise ValueError(f"Unexpected or repeated source trial: {key}")
            seen.add(key)
            source_data, location, orientation = read_trial(archive.read(member))
            windows, starts = exact_grid_windows(source_data, numerator, denominator)
            target, label, description = LABELS[activity]
            count = len(windows)
            records.append({
                "subject_id": subject, "activity_id": activity, "trial_id": trial,
                "target_label": label, "source_label": description, "member": member,
                "sensor_location": location, "sensor_orientation": orientation,
                "source_samples": len(source_data), "accepted_windows": count,
            })
            if count:
                parts["windows"].append(windows)
                parts["start_samples_100hz"].append(starts)
                for name, value in (("subjects", subject), ("targets", target), ("trial_ids", trial),
                                    ("activity_ids", activity), ("source_files", member)):
                    parts[name].append(np.repeat(value, count))
            if len(seen) % 60 == 0:
                print(f"Prepared {len(seen)}/{len(expected)} trials", flush=True)
    if seen != expected:
        raise ValueError(f"Missing expected source trials: {sorted(expected - seen)}")
    result = {name: np.concatenate(values) for name, values in parts.items()}
    windows = result["windows"]
    if set(result["targets"]) != set(range(6)) or len(set(result["subjects"])) != 14 or not np.isfinite(windows).all():
        raise AssertionError("Incomplete or invalid USC-HAD selection.")
    np.savez_compressed(root / "windows.npz", **result)
    manifest = {
        "source": URL, "sha256": ARCHIVE_SHA256,
        "sampling_source_hz": SOURCE_HZ, "sampling_output_hz": OUTPUT_HZ,
        "window_samples": WINDOW_SAMPLES, "stride_samples": WINDOW_SAMPLES,
        "removed_seconds_per_trial_edge": EDGE_SECONDS,
        "filter": "3-point median followed by causal third-order 20 Hz Butterworth at native 100 Hz, then every other sample",
        "lowpass_numerator": numerator.tolist(), "lowpass_denominator": denominator.tolist(),
        "input_axes": "Native USC-HAD device XYZ retained. C192 uses same channel order. No fitted or score-driven alignment.",
        "channels": ["total_acc_x", "total_acc_y", "total_acc_z", "body_gyro_x", "body_gyro_y", "body_gyro_z"],
        "units": ["g", "g", "g", "rad/s", "rad/s", "rad/s"],
        "normalization": "Physical units only. Apply the frozen UCI training standardizer downstream.",
        "outside_model_classes_excluded": [2, 3, 6, 7, 11, 12],
        "class_mapping": LABELS,
        "expected_subjects": list(range(1, 15)),
        "reported_subjects": sorted(map(int, set(result["subjects"]))),
        "expected_trials": len(expected),
        "processed_trials": len(records),
        "processed_trials_with_windows": sum(record["accepted_windows"] > 0 for record in records),
        "trial_counts_by_activity_id": dict(Counter(record["activity_id"] for record in records)),
        "windows_by_class": {label: int(np.count_nonzero(result["targets"] == index))
                             for index, label, _ in LABELS.values()},
        "windows_by_subject_id": {person: int(np.count_nonzero(result["subjects"] == person))
                                  for person in range(1, 15)},
        "window_count": len(windows),
        "trials": records,
    }
    (root / "coverage.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{len(windows)} windows; {manifest['windows_by_class']}; directory={root}", flush=True)

