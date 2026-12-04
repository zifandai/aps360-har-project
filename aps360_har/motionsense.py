"""Audit MotionSense windows before any cross-dataset alignment or training."""

import csv
import hashlib
import io
import json
import math
import random
import re
import shutil
import tempfile
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import NamedTuple
from urllib.request import urlopen
from zipfile import ZipFile


ARCHIVE_URL = (
    "https://raw.githubusercontent.com/mmalekzadeh/motion-sense/master/"
    "data/A_DeviceMotion_data.zip"
)
ARCHIVE_SHA256 = "bc632abddbb1e92db31daa7b740710bc8f756f90febe385e6f1dc32ff8d92285"
CLASSES = {
    "wlk": (1, "WALKING"),
    "ups": (2, "WALKING_UPSTAIRS"),
    "dws": (3, "WALKING_DOWNSTAIRS"),
    "sit": (4, "SITTING"),
    "std": (5, "STANDING"),
}
REQUIRED_FIELDS = tuple(
    f"{signal}.{axis}"
    for signal in ("gravity", "userAcceleration", "rotationRate")
    for axis in "xyz"
)
TRIAL_FILE = re.compile(r"A_DeviceMotion_data/([a-z]+)_(\d+)/sub_(\d+)\.csv")
WINDOW_LENGTH = 128
WINDOWS_PER_CLASS = 500
SELECTION_SEED = 42


class Window(NamedTuple):
    subject_id: int
    trial: int
    source_start: int
    label: int
    source_file: str


def _verify_archive(archive: Path) -> None:
    with archive.open("rb") as stream:
        actual_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual_sha256 != ARCHIVE_SHA256:
        raise ValueError(f"MotionSense archive SHA-256 mismatch for {archive}: {actual_sha256}")


def _download_archive(data_dir: Path) -> Path:
    archive = data_dir / "motionsense.zip"
    if archive.exists():
        _verify_archive(archive)
        return archive

    with tempfile.NamedTemporaryFile(dir=data_dir, suffix=".download", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        with urlopen(ARCHIVE_URL, timeout=90) as source, temporary.open("wb") as destination:
            shutil.copyfileobj(source, destination)
        _verify_archive(temporary)
        temporary.replace(archive)
    finally:
        temporary.unlink(missing_ok=True)
    return archive


def _candidate_windows(archive: Path) -> tuple[list[Window], int]:
    candidates = []
    discarded = 0
    with ZipFile(archive) as zip_file:
        for name in sorted(zip_file.namelist()):
            match = TRIAL_FILE.fullmatch(name)
            if match is None or match[1] not in CLASSES:
                continue
            label, _ = CLASSES[match[1]]
            trial, subject = int(match[2]), int(match[3])

            with zip_file.open(name) as source, io.TextIOWrapper(source, encoding="utf-8") as stream:
                rows = csv.reader(stream)
                header = next(rows, [])
                if any(field not in header for field in REQUIRED_FIELDS):
                    raise ValueError(f"MotionSense CSV is missing sensor fields: {name}")
                indices = [header.index(field) for field in REQUIRED_FIELDS]

                finite_window = True
                for row_index, row in enumerate(rows):
                    if finite_window:
                        try:
                            finite_window = all(math.isfinite(float(row[index])) for index in indices)
                        except (IndexError, ValueError):
                            finite_window = False
                    if (row_index + 1) % WINDOW_LENGTH == 0:
                        if finite_window:
                            start = row_index + 1 - WINDOW_LENGTH
                            candidates.append(Window(subject, trial, start, label, name))
                        else:
                            discarded += 1
                        finite_window = True
    return candidates, discarded


def _balanced_selection(candidates: list[Window]) -> list[Window]:
    groups = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for window in candidates:
        groups[window.label][window.subject_id][window.trial].append(window)

    rng = random.Random(SELECTION_SEED)
    selected = []
    for label in sorted(groups):
        subjects = list(sorted(groups[label]))
        rng.shuffle(subjects)
        subject_queue = deque()
        for subject in subjects:
            trials = list(sorted(groups[label][subject]))
            rng.shuffle(trials)
            trial_queue = deque()
            for trial in trials:
                windows = groups[label][subject][trial]
                rng.shuffle(windows)
                trial_queue.append(windows)
            subject_queue.append(trial_queue)

        for _ in range(WINDOWS_PER_CLASS):
            if not subject_queue:
                break
            trial_queue = subject_queue.popleft()
            windows = trial_queue.popleft()
            selected.append(windows.pop())
            if windows:
                trial_queue.append(windows)
            if trial_queue:
                subject_queue.append(trial_queue)
    return selected


def _alignment_status() -> dict:
    return {
        "mixed_training_allowed": False,
        "status": "paused_pending_alignment",
        "nominal_units": {"acceleration": "g", "angular_velocity": "rad/s"},
        "candidate_channels": [
            "gravity.x + userAcceleration.x",
            "gravity.y + userAcceleration.y",
            "gravity.z + userAcceleration.z",
            "rotationRate.x",
            "rotationRate.y",
            "rotationRate.z",
        ],
        "reason": (
            "MotionSense uses an iPhone in a front trouser pocket and Core Motion's fused "
            "signals. UCI HAR uses a waist-mounted Samsung phone with its own filtering. "
            "The sources establish nominal units, but give no verified mapping between "
            "the mounted device axes or equivalent signal preprocessing. Candidate windows "
            "are recorded with provenance until the mapping and preprocessing are validated."
        ),
        "references": {
            "motionsense_protocol": "https://github.com/mmalekzadeh/motion-sense#dataset-description",
            "uci_har_protocol": "https://www.esann.org/sites/default/files/proceedings/legacy/es2013-84.pdf",
            "uci_har_data_and_readme": "https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones",
            "sensingkit_fields": "https://www.sensingkit.org/documentation/ios/Classes/SKDeviceMotionData.html",
            "apple_acceleration": "https://developer.apple.com/documentation/coremotion/cmacceleration?language=objc",
            "apple_acceleration_components": "https://developer.apple.com/documentation/coremotion/cmdevicemotion/gravity?language=objc",
            "apple_rotation_units": "https://developer.apple.com/documentation/coremotion/getting-raw-gyroscope-events?language=objc",
        },
    }


def prepare_motionsense(data_dir: Path) -> dict:
    """Verify the archive and record train candidates without assigning them to the UCI split."""
    data_dir.mkdir(parents=True, exist_ok=True)
    archive = _download_archive(data_dir)
    candidates, discarded = _candidate_windows(archive)
    selected = _balanced_selection(candidates)

    manifest_path = data_dir / "motionsense_candidates.csv"
    with manifest_path.open("w", encoding="utf-8", newline="") as stream:
        manifest = csv.writer(stream)
        manifest.writerow(("source_dataset", *Window._fields))
        manifest.writerows(("MotionSense", *window) for window in selected)

    candidate_counts = Counter(window.label for window in candidates)
    selection_counts = Counter(window.label for window in selected)
    report = {
        "source_dataset": "MotionSense",
        "archive_url": ARCHIVE_URL,
        "archive_path": str(archive),
        "archive_bytes": archive.stat().st_size,
        "archive_sha256": ARCHIVE_SHA256,
        "source_fields": list(REQUIRED_FIELDS),
        "sampling_rate_hz": 50,
        "window_length": WINDOW_LENGTH,
        "window_stride": WINDOW_LENGTH,
        "source_start": "Zero-based data-row offset inside source_file, excluding the CSV header.",
        "label_encoding": "One-based source UCI HAR class identifiers.",
        "candidate_subjects": len({window.subject_id for window in candidates}),
        "discarded_nonfinite_or_invalid_windows": discarded,
        "candidate_count": len(candidates),
        "candidates_by_class": {name: candidate_counts[label] for label, name in CLASSES.values()},
        "selected_count": len(selected),
        "selected_by_class": {name: selection_counts[label] for label, name in CLASSES.values()},
        "selection_seed": SELECTION_SEED,
        "selection_windows_per_class": WINDOWS_PER_CLASS,
        "selection_method": "Round-robin across subjects and then trials, with seeded within-trial sampling.",
        "manifest_path": str(manifest_path),
        "alignment": _alignment_status(),
    }
    report_path = data_dir / "motionsense_audit.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report
