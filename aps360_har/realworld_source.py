"""Download the original Mannheim RealWorld HAR waist accelerometer and gyroscope data."""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
from http.client import HTTPException
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import tempfile
from time import sleep
from urllib.error import HTTPError, URLError
from urllib.request import urlopen
from zipfile import BadZipFile, ZipFile

import numpy as np


DATASET_PAGE = "https://www.uni-mannheim.de/dws/research/projects/activity-recognition/dataset/dataset-realworld/"
ARCHIVE_BASE = "https://www.uni-mannheim.de/media/Einrichtungen/dws/Files_Research/Projects/sensor/realworld/"
SUBJECTS = tuple(range(1, 16))
ACTIVITY_LABELS = {
    "walking": 0,
    "climbingup": 1,
    "climbingdown": 2,
    "sitting": 3,
    "standing": 4,
    "lying": 5,
}
_COLUMNS = ("id", "attr_time", "attr_x", "attr_y", "attr_z")


@dataclass(frozen=True)
class WaistRecording:
    """A paired session with `[epoch_ms, x, y, z]` samples in native Android units."""

    subject_id: int
    activity: str
    label: int
    session: str
    acceleration: np.ndarray
    gyroscope: np.ndarray


@dataclass(frozen=True)
class RealWorldSource:
    recordings: tuple[WaistRecording, ...]
    manifest: dict


@dataclass(frozen=True)
class _WaistStream:
    member: str
    samples: np.ndarray
    duplicate_timestamps: int

    def report(self) -> dict:
        intervals = np.diff(self.samples[:, 0])
        return {
            "member": self.member,
            "rows": len(self.samples),
            "duplicate_timestamps_removed": self.duplicate_timestamps,
            "median_interval_ms": float(np.median(intervals)),
            "p99_interval_ms": float(np.percentile(intervals, 99)),
            "max_interval_ms": float(intervals.max()),
        }


def _read_cached_archive(path: Path) -> bytes:
    raw = path.read_bytes()
    with ZipFile(BytesIO(raw)) as archive:
        if not archive.namelist():
            raise BadZipFile(f"Empty source archive: {path.name}")
    return raw


def _source_archive(url: str, path: Path, *, download: bool, timeout: float) -> bytes:
    if path.is_file():
        try:
            return _read_cached_archive(path)
        except BadZipFile:
            if not download:
                raise
    if not download:
        raise FileNotFoundError(f"Archive is not cached: {path.name}")

    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as temporary:
        pending = Path(temporary) / path.name
        for attempt in range(3):
            try:
                with urlopen(url, timeout=timeout) as response, pending.open("wb") as stream:
                    if not response.geturl().startswith("https://www.uni-mannheim.de/"):
                        raise ValueError("Source archive redirected away from the Mannheim HTTPS host.")
                    shutil.copyfileobj(response, stream)
                raw = _read_cached_archive(pending)
                pending.replace(path)
                return raw
            except (URLError, TimeoutError, BadZipFile, ConnectionError, HTTPException) as error:
                if attempt == 2 or isinstance(error, HTTPError) and error.code in (403, 404):
                    raise
                sleep(attempt + 1)


def _read_samples(data: bytes, member: str) -> _WaistStream:
    with BytesIO(data) as stream:
        header = stream.readline().decode("utf-8-sig").strip()
        if tuple(column.strip() for column in header.split(",")) != _COLUMNS:
            raise ValueError(f"Unexpected source columns: {header}")
        samples = np.loadtxt(stream, delimiter=",", usecols=(1, 2, 3, 4), ndmin=2)
    if len(samples) < 2 or not np.isfinite(samples).all():
        raise ValueError("Expected at least two finite XYZ sensor samples.")
    intervals = np.diff(samples[:, 0])
    if (intervals < 0).any():
        raise ValueError("Source timestamps go backwards.")
    duplicates = int(np.count_nonzero(intervals == 0))
    if duplicates:
        # Retain the last reading at each timestamp, keeping chronological order.
        samples = samples[np.r_[intervals != 0, True]]
    if len(samples) < 2:
        raise ValueError("Expected at least two distinct source timestamps.")
    return _WaistStream(member, samples, duplicates)


def _waist_members(archive: ZipFile, pattern: re.Pattern, prefix: str = ""):
    for member in archive.namelist():
        name = PurePosixPath(member.replace("\\", "/")).name
        source_member = f"{prefix}{member}"
        match = pattern.fullmatch(name)
        if match:
            yield str(int(match.group(1) or 1)), source_member, archive.read(member)
        elif name.lower().endswith(".zip"):
            with ZipFile(BytesIO(archive.read(member))) as nested:
                yield from _waist_members(nested, pattern, f"{source_member}!/")


def _load_sensor(
    cache: Path, subject: int, activity: str, sensor: str, *, download: bool, timeout: float,
) -> tuple[dict, dict[str, _WaistStream]]:
    filename = f"{sensor}_{activity}_csv.zip"
    path = cache / "archives" / f"s{subject}" / filename
    url = f"{ARCHIVE_BASE}s{subject}/data/{filename}"
    report = {"subject_id": subject, "activity": activity, "sensor": sensor, "url": url}
    try:
        raw = _source_archive(url, path, download=download, timeout=timeout)
    except (OSError, ValueError, BadZipFile, HTTPException) as error:
        missing = isinstance(error, FileNotFoundError) or (isinstance(error, HTTPError) and error.code == 404)
        status = "missing" if missing else "error"
        return {**report, "status": status, "error": str(error)}, {}

    report.update({"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)})
    sensor_name = "acc" if sensor == "acc" else "(?:gyr|gyroscope)"
    pattern = re.compile(rf"{sensor_name}_{activity}(?:_(\d+))?_waist\.csv", re.IGNORECASE)
    streams = {}
    failed_sessions = set()
    issues = []
    try:
        with ZipFile(BytesIO(raw)) as archive:
            for session, member, data in _waist_members(archive, pattern):
                if session in streams or session in failed_sessions:
                    issues.append({"session": session, "member": member, "error": "Duplicate waist session."})
                    failed_sessions.add(session)
                    streams.pop(session, None)
                    continue
                try:
                    streams[session] = _read_samples(data, member)
                except (ValueError, UnicodeError) as error:
                    issues.append({"session": session, "member": member, "error": str(error)})
                    failed_sessions.add(session)
    except (BadZipFile, OSError, RuntimeError) as error:
        issues.append({"error": str(error)})
    if not streams and not issues:
        issues.append({"error": "No matching waist CSV found in the source archive."})
    report["status"] = "partial" if streams and issues else "ok" if streams else "error"
    report["sessions"] = {name: stream.report() for name, stream in streams.items()}
    if issues:
        report["issues"] = issues
    return report, streams


def _write_manifest(cache: Path, subjects: tuple[int, ...], manifest: dict) -> None:
    name = "source_manifest.json"
    if subjects != SUBJECTS:
        name = "source_manifest_s" + "-".join(map(str, subjects)) + ".json"
    cache.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache) as temporary:
        pending = Path(temporary) / name
        pending.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        pending.replace(cache / name)


def load_realworld(
    cache_dir: Path, *, subjects: Sequence[int] = SUBJECTS, workers: int = 8,
    download: bool = True, timeout: float = 30,
) -> RealWorldSource:
    """Retrieve the official waist streams and record source hashes and unavailable sessions."""
    cache = Path(cache_dir)
    selected = tuple(sorted(set(subjects)))
    if not selected or not set(selected).issubset(SUBJECTS):
        raise ValueError("Select at least one RealWorld subject from 1 through 15.")
    if workers < 1:
        raise ValueError("The number of download workers must be positive.")
    if not np.isfinite(timeout) or timeout <= 0:
        raise ValueError("The request timeout must be finite and positive.")

    def load(task):
        return _load_sensor(cache, *task, download=download, timeout=timeout)

    tasks = [(subject, activity, sensor) for subject in selected for activity in ACTIVITY_LABELS for sensor in ("acc", "gyr")]
    recordings = []
    archive_reports = []
    pair_reports = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = pool.map(load, tasks)
        for (acc_report, accelerometers), (gyro_report, gyroscopes) in zip(results, results, strict=True):
            archive_reports.extend((acc_report, gyro_report))
            subject = acc_report["subject_id"]
            activity = acc_report["activity"]
            sessions = sorted(accelerometers.keys() | gyroscopes.keys(), key=int)
            for session in sessions or [None]:
                report = {"subject_id": subject, "activity": activity, "session": session}
                acceleration = accelerometers.get(session)
                gyroscope = gyroscopes.get(session)
                if acceleration is None or gyroscope is None:
                    pair_reports.append({**report, "status": "unmatched" if session else "unavailable"})
                    continue
                start = max(acceleration.samples[0, 0], gyroscope.samples[0, 0])
                end = min(acceleration.samples[-1, 0], gyroscope.samples[-1, 0])
                if end <= start:
                    pair_reports.append({**report, "status": "no_time_overlap"})
                    continue
                pair_reports.append({**report, "status": "paired", "overlap_ms": float(end - start)})
                recordings.append(WaistRecording(
                    subject, activity, ACTIVITY_LABELS[activity], session,
                    acceleration.samples, gyroscope.samples,
                ))

    manifest = {
        "dataset": DATASET_PAGE,
        "requested_subjects": list(selected),
        "downloads_enabled": download,
        "activity_labels": ACTIVITY_LABELS,
        "position": "waist",
        "timestamp_unit": "epoch millisecond",
        "axis_frame": "Android device XYZ",
        "acceleration_unit": "m/s^2 including gravity",
        "gyroscope_unit": "rad/s",
        "archives": archive_reports,
        "sessions": pair_reports,
    }
    _write_manifest(cache, selected, manifest)
    return RealWorldSource(tuple(recordings), manifest)
