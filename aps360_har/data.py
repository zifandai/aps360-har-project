"""The fixed, subject-disjoint UCI HAR experiment data."""

import csv
import hashlib
import io
import json
import shutil
import tempfile
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np


UCI_HAR_URL = (
    "https://archive.ics.uci.edu/static/public/240/"
    "human+activity+recognition+using+smartphones.zip"
)
UCI_HAR_SHA256 = "c00b803081a5c797cd5e4b83700a9810b38d53d9d84e01917e090e1fdbc81031"
UCI_HAR_INNER_SHA256 = "2045e435c955214b38145fb5fa00776c72814f01b203fec405152dac7d5bfeb0"
CHANNELS = ("total_acc_x", "total_acc_y", "total_acc_z", "body_gyro_x", "body_gyro_y", "body_gyro_z")
CLASS_NAMES = ("WALKING", "WALKING_UPSTAIRS", "WALKING_DOWNSTAIRS", "SITTING", "STANDING", "LAYING")
WINDOW_LENGTH = 128
NOISE_SEED = 2026
_STD_MIN = 1e-8
TRAIN_CONDITIONS = ("clean", "aug")
CLEAN_CONDITIONS = ("clean", "acc_only", "gyro_only")
_NOISE_LEVELS = {"noise_01": 0.1, "noise_02": 0.2}
EVAL_CONDITIONS = (*CLEAN_CONDITIONS, *_NOISE_LEVELS)
_MASKS = {"clean": (1, 1), "acc_only": (1, 0), "gyro_only": (0, 1)}
_TRAIN_VIEWS = {"clean": ("clean", "clean", "clean"), "aug": CLEAN_CONDITIONS}
_SUBJECTS = {
    "train": (1, 3, 6, 7, 8, 11, 14, 16, 17, 19, 22, 23, 25, 26, 27, 28, 30),
    "validation": (5, 15, 21, 29),
    "test": (2, 4, 9, 10, 12, 13, 18, 20, 24),
}
_CLASS_COUNTS = {
    "train": (1011, 882, 804, 1038, 1111, 1124),
    "validation": (215, 191, 182, 248, 263, 283),
    "test": (496, 471, 420, 491, 532, 537),
}


@dataclass(frozen=True)
class HARPartition:
    """One row per original window, in the order of the official source files."""

    signals: np.ndarray
    labels: np.ndarray
    subjects: np.ndarray
    source_split: str
    source_rows: np.ndarray


class HARWindows:
    """Return NumPy inputs, zero-based labels and subject IDs for DataLoader to collate."""

    def __init__(
        self,
        partition: HARPartition,
        views: tuple[str, ...],
        noise: np.ndarray | None = None,
    ):
        self.partition = partition
        self.views = views
        self.noise = noise

    def __len__(self) -> int:
        return len(self.partition.labels) * len(self.views)

    def __getitem__(self, index: int) -> tuple[np.ndarray, int, int]:
        row_index, view_index = divmod(index, len(self.views))
        view = self.views[view_index]
        mask = _MASKS.get(view, _MASKS["clean"])
        signal = np.empty((len(CHANNELS) + len(mask), WINDOW_LENGTH), dtype=np.float32)
        signal[:6] = self.partition.signals[row_index]
        if self.noise is not None:
            signal[:6] += self.noise[row_index]
        if not mask[0]:
            signal[:3] = 0
        if not mask[1]:
            signal[3:6] = 0
        signal[6:] = np.asarray(mask, dtype=np.float32)[:, None]
        return signal, int(self.partition.labels[row_index]), int(self.partition.subjects[row_index])


@dataclass(frozen=True)
class HARData:
    partitions: dict[str, HARPartition]
    noise: dict[tuple[str, str], np.ndarray]
    archive_sha256: str
    inner_archive_sha256: str
    manifest_path: Path
    metadata_path: Path
    manifest_sha256: str
    preprocessing_sha256: str

    def dataset(self, split: str, condition: str) -> HARWindows:
        if split not in self.partitions:
            raise ValueError(f"Unknown UCI HAR split: {split}")
        allowed = TRAIN_CONDITIONS if split == "train" else EVAL_CONDITIONS
        if condition not in allowed:
            raise ValueError(f"Invalid condition {condition!r} for {split}; expected one of {allowed}")
        views = _TRAIN_VIEWS[condition] if split == "train" else (condition,)
        return HARWindows(self.partitions[split], views, self.noise.get((split, condition)))


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_uci_har(data_dir: Path) -> Path:
    """Fetch the pinned official archive, publishing it only after verification."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    archive_path = data_dir / "uci_har.zip"
    if archive_path.is_file() and _file_sha256(archive_path) == UCI_HAR_SHA256:
        return archive_path

    with tempfile.TemporaryDirectory(dir=data_dir) as temporary_dir:
        partial_path = Path(temporary_dir) / "uci_har.zip"
        with urllib.request.urlopen(UCI_HAR_URL, timeout=60) as response, partial_path.open("wb") as stream:
            shutil.copyfileobj(response, stream, length=1024 * 1024)
        observed_hash = _file_sha256(partial_path)
        if observed_hash != UCI_HAR_SHA256:
            raise ValueError(f"Unexpected SHA-256 for official UCI HAR download: {observed_hash}")
        partial_path.replace(archive_path)
    return archive_path


def _read_official_split(archive: zipfile.ZipFile, split: str, count: int) -> HARPartition:
    prefix = f"UCI HAR Dataset/{split}"
    with archive.open(f"{prefix}/y_{split}.txt") as stream:
        labels = np.loadtxt(stream, dtype=np.int64)
    with archive.open(f"{prefix}/subject_{split}.txt") as stream:
        subjects = np.loadtxt(stream, dtype=np.int64)
    if labels.shape != (count,) or subjects.shape != (count,):
        raise ValueError(f"Unexpected number of labels or subjects in {split}")
    if np.any((labels < 1) | (labels > len(CLASS_NAMES))):
        raise ValueError(f"Invalid UCI HAR activity labels in {split}")

    signals = np.empty((count, len(CHANNELS), WINDOW_LENGTH), dtype=np.float64)
    for index, channel in enumerate(CHANNELS):
        with archive.open(f"{prefix}/Inertial Signals/{channel}_{split}.txt") as stream:
            channel_signals = np.loadtxt(stream, dtype=np.float64)
        if channel_signals.shape != (count, WINDOW_LENGTH) or not np.isfinite(channel_signals).all():
            raise ValueError(f"Unexpected shape or non-finite values for {channel} in {split}")
        signals[:, index] = channel_signals
    return HARPartition(signals, labels - 1, subjects, split, np.arange(count, dtype=np.int64))


def _filter_subjects(partition: HARPartition, subjects: tuple[int, ...]) -> HARPartition:
    selected = np.isin(partition.subjects, subjects)
    return HARPartition(
        partition.signals[selected], partition.labels[selected], partition.subjects[selected],
        partition.source_split, partition.source_rows[selected],
    )


def _audit_partitions(partitions: dict[str, HARPartition]) -> int:
    seen = {}
    duplicate_groups = set()
    for split, partition in partitions.items():
        if tuple(np.unique(partition.subjects)) != _SUBJECTS[split]:
            raise ValueError(f"Unexpected subjects in {split}")
        if tuple(np.bincount(partition.labels, minlength=len(CLASS_NAMES))) != _CLASS_COUNTS[split]:
            raise ValueError(f"Unexpected class counts in {split}")
        for signal, label in zip(partition.signals, partition.labels):
            window_hash = hashlib.sha256(signal.tobytes()).digest()
            previous = seen.get(window_hash)
            if previous is None:
                seen[window_hash] = (split, label)
                continue
            if previous[1] != label:
                raise ValueError(f"An identical UCI HAR window has conflicting labels in {split}")
            if previous[0] != split:
                raise ValueError(f"An identical UCI HAR window occurs in {previous[0]} and {split}")
            # Record within-split duplicates without altering the official windows.
            duplicate_groups.add(window_hash)
    return len(duplicate_groups)


def _read_partitions(archive_path: Path) -> dict[str, HARPartition]:
    with zipfile.ZipFile(archive_path) as outer_archive:
        inner_archive_bytes = outer_archive.read("UCI HAR Dataset.zip")
    inner_hash = hashlib.sha256(inner_archive_bytes).hexdigest()
    if inner_hash != UCI_HAR_INNER_SHA256:
        raise ValueError(f"Unexpected SHA-256 for unpacked UCI HAR archive: {inner_hash}")
    with zipfile.ZipFile(io.BytesIO(inner_archive_bytes)) as archive:
        official_train = _read_official_split(archive, "train", 7352)
        official_test = _read_official_split(archive, "test", 2947)

    train = _filter_subjects(official_train, _SUBJECTS["train"])
    validation = _filter_subjects(official_train, _SUBJECTS["validation"])
    if len(train.labels) + len(validation.labels) != len(official_train.labels):
        raise ValueError("An official UCI HAR training row was not assigned to a subject split")
    return {"train": train, "validation": validation, "test": official_test}


def _atomic_write(path: Path, write):
    with tempfile.TemporaryDirectory(dir=path.parent) as temporary_dir:
        temp_path = Path(temporary_dir) / path.name
        result = write(temp_path)
        temp_path.replace(path)
        return result


def _make_noise(partitions: dict[str, HARPartition], noise_dir: Path) -> dict[tuple[str, str], np.ndarray]:
    noise_dir.mkdir(parents=True, exist_ok=True)
    noise_parameters = {
        (split, condition): sigma
        for split in ("validation", "test")
        for condition, sigma in _NOISE_LEVELS.items()
    }
    cached = {}
    for split, condition in noise_parameters:
        path = noise_dir / f"{split}_{condition}.npy"
        if path.is_file():
            try:
                array = np.load(path, allow_pickle=False)
            except (EOFError, OSError, ValueError):
                continue
            if array.shape == partitions[split].signals.shape and array.dtype == np.float32 and np.isfinite(array).all():
                cached[split, condition] = array
    if len(cached) == len(noise_parameters):
        return cached

    rng = np.random.default_rng(NOISE_SEED)
    noise = {}
    for (split, condition), sigma in noise_parameters.items():
        array = rng.normal(0.0, sigma, size=partitions[split].signals.shape).astype(np.float32)
        noise[split, condition] = array
        _atomic_write(noise_dir / f"{split}_{condition}.npy", lambda path: np.save(path, array))
    return noise


def _write_manifest(path: Path, partitions: dict[str, HARPartition]) -> str:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow((
            "source_split", "source_row", "subject_id", "label", "assigned_split",
            "condition", "view_type", "mask", "noise_seed", "position",
        ))
        for split, partition in partitions.items():
            conditions = _TRAIN_VIEWS if split == "train" else {view: (view,) for view in EVAL_CONDITIONS}
            for condition, views in conditions.items():
                for row, (source_row, subject, label) in enumerate(zip(
                    partition.source_rows, partition.subjects, partition.labels,
                )):
                    for view_index, view in enumerate(views):
                        mask = _MASKS.get(view, _MASKS["clean"])
                        writer.writerow((
                            partition.source_split, source_row, subject, label + 1, split,
                            condition, view, f"[{mask[0]},{mask[1]}]", NOISE_SEED if view in _NOISE_LEVELS else "",
                            row * len(views) + view_index,
                        ))
    return _file_sha256(path)


def _write_preprocessing(path: Path, metadata: dict) -> str:
    path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return _file_sha256(path)


def prepare_uci_har(data_dir: Path) -> HARData:
    """Verify and load UCI HAR, standardize from train, and persist its protocol."""
    archive_path = download_uci_har(data_dir)
    partitions = _read_partitions(archive_path)
    duplicate_groups = _audit_partitions(partitions)
    train_signals = partitions["train"].signals
    channel_mean = train_signals.mean(axis=(0, 2))
    channel_std = np.maximum(train_signals.std(axis=(0, 2)), _STD_MIN)
    standardized = {}
    for split, partition in partitions.items():
        normalized = (partition.signals - channel_mean[None, :, None]) / channel_std[None, :, None]
        standardized[split] = HARPartition(
            normalized.astype(np.float32), partition.labels, partition.subjects,
            partition.source_split, partition.source_rows,
        )

    output_dir = archive_path.parent / "uci_har"
    output_dir.mkdir(parents=True, exist_ok=True)
    noise_dir = output_dir / f"noise_v1_seed_{NOISE_SEED}_numpy_{np.__version__}"
    noise = _make_noise(standardized, noise_dir)
    manifest_path = output_dir / "manifest.csv"
    manifest_hash = _atomic_write(manifest_path, lambda path: _write_manifest(path, standardized))
    metadata = {
        "source_url": UCI_HAR_URL,
        "download_sha256": UCI_HAR_SHA256,
        "inner_zip_sha256": UCI_HAR_INNER_SHA256,
        "channels": CHANNELS,
        "mask_order": ["accelerometer", "gyroscope"],
        "class_names": CLASS_NAMES,
        "manifest_source_row_base": 0,
        "manifest_label_base": 1,
        "model_label_base": 0,
        "window_length": WINDOW_LENGTH,
        "exact_duplicate_groups": duplicate_groups,
        "splits": {
            split: {"subjects": _SUBJECTS[split], "windows": int(len(partition.labels)), "class_counts": _CLASS_COUNTS[split]}
            for split, partition in standardized.items()
        },
        "standardization": {
            "fit_split": "train", "ddof": 0, "std_min": _STD_MIN,
            "mean": channel_mean.tolist(), "std": channel_std.tolist(),
        },
        "training_views": _TRAIN_VIEWS,
        "eval_conditions": EVAL_CONDITIONS,
        "noise": {
            "seed": NOISE_SEED, "numpy_version": np.__version__, "cache_dir": noise_dir.name,
            "partition_order": ["validation", "test"], "condition_standard_deviations": _NOISE_LEVELS,
        },
    }
    metadata_path = output_dir / "preprocessing.json"
    metadata_hash = _atomic_write(metadata_path, lambda path: _write_preprocessing(path, metadata))
    return HARData(
        standardized, noise, UCI_HAR_SHA256, UCI_HAR_INNER_SHA256, manifest_path, metadata_path,
        manifest_hash, metadata_hash,
    )
