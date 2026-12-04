"""Prepare the published WARD 1.0 waist accelerometer for research replay."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import struct
from zipfile import ZipFile
import zlib

import numpy as np

from aps360_har.data import CLASS_NAMES, WINDOW_LENGTH
from scripts.prepare_usc_had import read_item


URL = "https://people.eecs.berkeley.edu/~yang/software/WAR/WARD1.zip"
SHA256 = "6e216374d8df7a02838caa7e17dbdc76f1df4fed63d9c1e992460a13722f8b35"
DISTRIBUTION = "https://people.eecs.berkeley.edu/~yang/software/WAR/"
PROTOCOL = DISTRIBUTION + "WARDv1.pdf"
PAPER = "https://people.eecs.berkeley.edu/~yang/paper/JAISE08-AllenYang.pdf"
TRIAL = re.compile(r"WARD1\.0/Subject(\d+)/a(\d+)t(\d+)\.mat")
ACTIVITIES = {1: 4, 2: 3, 3: 5, 4: 0, 5: 0, 6: 0, 9: 1, 10: 2}
COUNTS_PER_G = 1024
OUTPUT_HZ = 50


def sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def matrix(blob: bytes) -> tuple[int, tuple[int, ...], str, bytes, int]:
    kind, contents, _ = read_item(blob, 0)
    if kind != 14:
        raise ValueError("Expected a MATLAB matrix.")
    _, flags, offset = read_item(contents, 0)
    mx = struct.unpack_from("<I", flags)[0] & 255
    _, dimensions, offset = read_item(contents, offset)
    shape = tuple(x[0] for x in struct.iter_unpack("<i", dimensions))
    _, name, offset = read_item(contents, offset)
    return mx, shape, name.decode("ascii"), contents, offset


def read_waist(raw: bytes) -> tuple[np.ndarray, int, int]:
    if not raw.startswith(b"MATLAB 5.0 MAT-file") or raw[126:128] != b"IM":
        raise ValueError("WARD requires a little-endian MATLAB 5 trial.")
    tag, size = struct.unpack_from("<II", raw, 128)
    if tag != 15 or len(raw) != 136 + size:
        raise ValueError("Expected one compressed WearableData variable.")
    code, shape, name, buf, pos = matrix(zlib.decompress(raw[136:]))
    if (code, shape, name) != (2, (1, 1), "WearableData"):
        raise ValueError("Unexpected WARD trial structure.")
    _, width_raw, pos = read_item(buf, pos)
    width = struct.unpack("<i", width_raw)[0]
    _, names, pos = read_item(buf, pos)
    fields = {}
    for i in range(0, len(names), width):
        field = names[i : i + width].split(b"\0")[0].decode("ascii")
        _, _, end = read_item(buf, pos)
        fields[field] = matrix(buf[pos:end])
        pos = end
    identifiers = []
    for field in ("Subject", "Class"):
        kind, shape, _, contents, offset = fields[field]
        tag, text, _ = read_item(contents, offset)
        if kind == 4:
            identifiers.append(int(text.decode("utf-16-le" if tag == 17 else "utf-8")))
        elif shape == (1, 1) and tag == 2 and len(text) == 1:
            # A few official files store a numeric uint8 class.
            identifiers.append(text[0])
        else:
            raise ValueError(f"Unsupported {field} identifier representation.")
    kind, shape, _, readings, offset = fields["Reading"]
    if kind != 1 or np.prod(shape) != 5:
        raise ValueError("Expected five sensor cells in WARD.")
    for _ in range(2):
        _, _, offset = read_item(readings, offset)
    wclass, shape, _, contents, offset = matrix(readings[offset:])
    dtype, values, _ = read_item(contents, offset)
    if wclass != 6 or dtype != 9 or len(shape) != 2 or shape[1] != 5:
        raise ValueError("Expected WARD waist rows with three accelerometer and two gyro readings.")
    rows = np.frombuffer(values, dtype="<f8").reshape(shape, order="F")
    return rows, identifiers[0], identifiers[1]


def finite_windows(data: np.ndarray, source_hz: int):
    finite = np.isfinite(data).all(axis=1)
    edges = np.flatnonzero(np.diff(np.r_[False, finite, False])).reshape(-1, 2)
    for start, end in edges:
        sample = data[start:end]
        # WARD stores sample order, without per-sample timestamps.
        size = (len(sample) - 1) * OUTPUT_HZ // source_hz + 1
        usable = (size // WINDOW_LENGTH) * WINDOW_LENGTH
        local = np.arange(usable) * (source_hz / OUTPUT_HZ)
        index = np.arange(len(sample))
        signal = np.stack([np.interp(local, index, channel) for channel in sample.T], axis=1)
        for i in range(0, usable, WINDOW_LENGTH):
            native_start = local[i]
            lo = int(np.floor(native_start))
            hi = int(np.ceil(local[i + WINDOW_LENGTH - 1])) + 1
            clip = np.mean((sample[lo:hi] <= -2048) | (sample[lo:hi] >= 2047))
            values = signal[i : i + WINDOW_LENGTH] / COUNTS_PER_G
            yield values.astype(np.float32), float(start + native_start), float(clip)


def prepare(archive: Path, output: Path, source_hz: int) -> None:
    if sha256(archive) != SHA256:
        raise ValueError("Unrecognized WARD 1.0 ZIP; expected the author's published archive.")
    columns = {k: [] for k in ("acceleration_g", "targets", "subjects", "trial_ids", "activity_ids",
                               "source_files", "source_sample_offsets", "native_clip_fraction")}
    coverage = []
    standing = []
    mismatch = []
    with ZipFile(archive) as archive_file:
        for member in sorted(archive_file.namelist()):
            match = TRIAL.fullmatch(member)
            if match is None:
                continue
            subject, activity, trial = map(int, match.groups())
            if activity not in ACTIVITIES:
                continue
            rows, subject_meta, activity_meta = read_waist(archive_file.read(member))
            if (subject_meta, activity_meta) != (subject, activity):
                mismatch.append({"source": member, "subject_folder": subject, "subject_metadata": subject_meta,
                                 "activity_filename": activity, "activity_metadata": activity_meta})
                continue
            acc = rows[:, :3]
            finite = np.isfinite(acc).all(axis=1)
            if activity == 1 and finite.any():
                standing.append(float(np.linalg.norm(np.median(acc[finite], axis=0)) / COUNTS_PER_G))
            count = 0
            for window, start, clip in finite_windows(acc, source_hz):
                row = (window, ACTIVITIES[activity], subject, trial, activity, member, start, clip)
                for field, value in zip(columns, row, strict=True):
                    columns[field].append(value)
                count += 1
            coverage.append({"source": member, "subject_id": subject, "trial_id": trial,
                             "source_activity_id": activity, "native_samples": len(acc),
                             "missing_accelerometer_samples": int((~finite).sum()), "windows": count})
    if set(columns["subjects"]) != set(range(1, 21)) or set(columns["targets"]) != set(range(6)):
        raise ValueError("WARD export must include all 20 participants and six selected labels.")
    output.mkdir(parents=True, exist_ok=True)
    windows_path = output / "windows.npz"
    np.savez_compressed(windows_path, **columns, modes=np.array(["acc_only"]), classes=np.array(CLASS_NAMES))
    counts = Counter(columns["targets"])
    report = {
        "dataset": "WARD 1.0", "url": URL, "archive_sha256": SHA256, "distribution": DISTRIBUTION,
        "research_use": "Publisher disallows commercial use without direct University of California consent.",
        "sampling_references": {"protocol_20_hz": PROTOCOL, "journal_30_hz": PAPER},
        "source_hz_assumption": source_hz, "sampling_note": "No timestamps in archive; rate is an explicit assumption.",
        "output_hz": OUTPUT_HZ, "window_samples": WINDOW_LENGTH, "stride_samples": WINDOW_LENGTH,
        "resampling": "Linear interpolation on each finite run; no interpolation across missing native rows or trials.",
        "site": "Front-center waist, sensor node 3", "axes": "WARD native XYZ", "counts_per_g_nominal": COUNTS_PER_G,
        "mode": "acc_only", "gyro": "Two source gyro axes; both excluded from export.",
        "standing_trial_gravity_norm_g_percentiles_5_50_95": np.quantile(standing, [.05, .5, .95]).tolist(),
        "activity_mapping": {i: CLASS_NAMES[j] for i, j in ACTIVITIES.items()},
        "activity_mapping_note": "Forward and circular walking source IDs remain distinguishable in the export.",
        "windows_by_label": {name: counts[i] for i, name in enumerate(CLASS_NAMES)},
        "expected_trial_slots": 20 * len(ACTIVITIES) * 5,
        "found_trial_files": len(coverage) + len(mismatch),
        "excluded_inconsistent_metadata": mismatch,
        "trials_parsed": len(coverage), "trials_contributing": sum(row["windows"] > 0 for row in coverage),
        "windows_sha256": sha256(windows_path), "trials": coverage,
    }
    (output / "coverage.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(report["windows_by_label"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("data/ward1.zip"))
    parser.add_argument("--source-hz", type=int, choices=(20, 30), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.archive, args.output_dir, args.source_hz)
