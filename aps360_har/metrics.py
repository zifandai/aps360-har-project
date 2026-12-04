"""Fixed-class evaluation and paired missing-sensor comparisons."""

from typing import Any

import numpy as np
from numpy.typing import ArrayLike


NUM_CLASSES = 6
PRIMARY_CONDITIONS = ("clean", "acc_only", "gyro_only")
SINGLE_SENSOR_KEYS = ("acc_only", "gyro_only", "single_sensor_mean")


def _integer_vector(values: ArrayLike, name: str) -> np.ndarray:
    array = np.asarray(values)
    if array.ndim != 1 or not np.issubdtype(array.dtype, np.integer):
        raise ValueError(f"{name} must be a one-dimensional array of integers.")
    return array


def _class_counts(targets: np.ndarray, predictions: np.ndarray) -> dict[str, Any]:
    indices = NUM_CLASSES * targets + predictions
    confusion = np.bincount(indices, minlength=NUM_CLASSES**2).reshape(
        NUM_CLASSES, NUM_CLASSES
    )
    correct = confusion.diagonal()
    support = confusion.sum(axis=1)
    predicted = confusion.sum(axis=0)
    recall = np.divide(
        correct, support, out=np.zeros(NUM_CLASSES), where=support != 0
    )
    denominator = support + predicted
    f1 = np.divide(
        2 * correct,
        denominator,
        out=np.zeros(NUM_CLASSES),
        where=denominator != 0,
    )
    return {
        "sample_count": targets.size,
        "accuracy": float(correct.sum() / targets.size),
        "macro_f1": float(f1.mean()),
        "per_class_recall": recall.tolist(),
        "confusion_matrix": confusion.tolist(),
    }


def classification_metrics(
    targets: ArrayLike,
    predictions: ArrayLike,
    subjects: ArrayLike | None = None,
) -> dict[str, Any]:
    """Score classes 0–5, with confusion rows as targets and columns as predictions."""
    targets = _integer_vector(targets, "targets")
    predictions = _integer_vector(predictions, "predictions")
    if targets.size == 0 or targets.shape != predictions.shape:
        raise ValueError("Targets and predictions must be nonempty and have the same length.")
    for array in (targets, predictions):
        if np.any(array < 0) or np.any(array >= NUM_CLASSES):
            raise ValueError("Class IDs must be in the range 0–5.")

    targets = targets.astype(np.int64, copy=False)
    predictions = predictions.astype(np.int64, copy=False)
    metrics = _class_counts(targets, predictions)
    if subjects is not None:
        subjects = _integer_vector(subjects, "subjects")
        if subjects.shape != targets.shape:
            raise ValueError("Subjects and targets must have the same length.")
        metrics["per_subject"] = {}
        for subject in np.unique(subjects):
            selected = subjects == subject
            subject_targets = targets[selected]
            subject_predictions = predictions[selected]
            subject_metrics = _class_counts(subject_targets, subject_predictions)
            subject_metrics["errors"] = int(
                np.count_nonzero(subject_targets != subject_predictions)
            )
            metrics["per_subject"][str(subject)] = subject_metrics

    return metrics


def _f1_by_condition(metrics: dict[str, Any]) -> dict[str, float]:
    scores = {
        condition: float(metrics[condition]["macro_f1"])
        for condition in PRIMARY_CONDITIONS
    }
    if any(not 0 <= score <= 1 for score in scores.values()):
        raise ValueError("Macro-F1 scores must be between 0 and 1.")
    scores["single_sensor_mean"] = (scores["acc_only"] + scores["gyro_only"]) / 2
    return scores


def _drop_from_full(scores: dict[str, float]) -> dict[str, float]:
    return {
        condition: 100 * (scores["clean"] - scores[condition])
        for condition in SINGLE_SENSOR_KEYS
    }


def _sample_summary(values: list[float]) -> dict[str, float | None]:
    return {
        "mean": float(np.mean(values)),
        "sample_std": float(np.std(values, ddof=1)) if len(values) > 1 else None,
    }


def paired_metrics(
    clean_by_seed: dict[int, dict[str, Any]],
    aug_by_seed: dict[int, dict[str, Any]],
) -> dict[str, Any]:
    """Summarize paired differences; each seed contributes one matched training pair."""
    if not clean_by_seed or clean_by_seed.keys() != aug_by_seed.keys():
        raise ValueError("Clean and augmented training must have the same nonempty set of seeds.")

    per_seed = {}
    for seed in sorted(clean_by_seed):
        clean = _f1_by_condition(clean_by_seed[seed])
        aug = _f1_by_condition(aug_by_seed[seed])
        per_seed[str(seed)] = {
            "clean_model_f1": clean,
            "aug_model_f1": aug,
            "aug_minus_clean_pp": {
                condition: 100 * (aug[condition] - score)
                for condition, score in clean.items()
            },
            "clean_training_drop_pp": _drop_from_full(clean),
            "aug_training_drop_pp": _drop_from_full(aug),
        }

    fields = {
        "aug_minus_clean_pp": PRIMARY_CONDITIONS + ("single_sensor_mean",),
        "clean_training_drop_pp": SINGLE_SENSOR_KEYS,
        "aug_training_drop_pp": SINGLE_SENSOR_KEYS,
    }
    summary = {
        field: {
            condition: _sample_summary(
                [run[field][condition] for run in per_seed.values()]
            )
            for condition in conditions
        }
        for field, conditions in fields.items()
    }
    return {"per_seed": per_seed, "summary": summary}
