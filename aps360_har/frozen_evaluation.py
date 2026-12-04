"""Use the published C192 model and training statistics for frozen evaluation."""

import csv
import hashlib

import numpy as np
import torch

from .data import CLASS_NAMES, CLEAN_CONDITIONS, _MASKS
from .local_app.inference import CpuPredictor, Standardization
from .metrics import classification_metrics
from .storage import atomic_path


def load_frozen_model(freeze, device):
    from pathlib import Path

    preprocessing = Standardization.load(Path(freeze["preprocessing"]))
    if preprocessing.sha256 != freeze["preprocessing_sha256"]:
        raise ValueError("Preprocessing differs from the frozen evaluation.")
    predictor = CpuPredictor.load(Path(freeze["checkpoint"]), expected_sha256=freeze["checkpoint_sha256"])
    if predictor.preprocessing_sha256 != preprocessing.sha256:
        raise ValueError("Frozen checkpoint and UCI normalization do not match.")
    return predictor.model.to(device), preprocessing


def subject_interval(stats):
    matrices = np.asarray([data["confusion_matrix"] for data in stats["per_subject"].values()])
    if len(matrices) < 2:
        return None
    samples = np.random.default_rng(2026).integers(0, len(matrices), size=(2_000, len(matrices)))
    pooled = matrices[samples].sum(axis=1)
    numerator = 2 * pooled.diagonal(axis1=1, axis2=2)
    denominator = pooled.sum(axis=1) + pooled.sum(axis=2)
    scores = np.divide(numerator, denominator, out=np.zeros_like(numerator, dtype=float), where=denominator != 0)
    return np.quantile(scores.mean(axis=1), [0.025, 0.975]).tolist()


def score_windows(model, preprocessing, windows, targets, participants, device, predictions_path, fields, provenance):
    """Score identical external windows under the three deployed sensor masks."""
    rows = tuple(provenance)
    if len(rows) != len(windows) or len(targets) != len(windows) or len(participants) != len(windows):
        raise ValueError("Each external window needs labels, subjects and source metadata.")
    if sorted(set(targets)) != list(range(len(CLASS_NAMES))):
        raise ValueError("External evaluation requires accepted windows for every class.")
    signal = preprocessing.apply(windows.reshape(-1, 6)).T.reshape(windows.shape).transpose(0, 2, 1)
    if not np.isfinite(signal).all():
        raise ValueError("Non-finite data after frozen UCI standardization.")
    signal = torch.from_numpy(signal.astype(np.float32))
    conditions = {}
    with torch.inference_mode(), atomic_path(predictions_path) as pending, pending.open(
        "w", encoding="utf-8", newline=""
    ) as file:
        writer = csv.writer(file)
        writer.writerow(("condition", *fields, "label", "prediction", "score"))
        for condition in CLEAN_CONDITIONS:
            mask = torch.tensor([_MASKS[condition]], device=device, dtype=torch.bool)
            available = mask.repeat_interleave(3, dim=1).unsqueeze(-1)
            predictions, scores = [], []
            for batch in signal.split(256):
                batch = batch.to(device).masked_fill(~available, 0)
                logits = model(batch, mask.expand(len(batch), -1))
                if not logits.isfinite().all():
                    raise ValueError("C192 produced non-finite logits.")
                score, label = logits.softmax(dim=1).max(dim=1)
                predictions.extend(label.cpu().tolist())
                scores.extend(score.cpu().tolist())
            stats = classification_metrics(targets, predictions, participants)
            conditions[condition] = {**stats, "subject_bootstrap_macro_f1_ci95": subject_interval(stats)}
            writer.writerows(
                (condition, *row, CLASS_NAMES[label], CLASS_NAMES[prediction], f"{score:.8f}")
                for row, label, prediction, score in zip(rows, targets, predictions, scores, strict=True)
            )
    with predictions_path.open("rb") as file:
        return conditions, hashlib.file_digest(file, "sha256").hexdigest()

