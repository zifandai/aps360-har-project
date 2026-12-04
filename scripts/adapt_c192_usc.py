"""Adapt C192 on USC-HAD subjects 1–3 and evaluate the locked 4–14 split."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch import nn

from aps360_har.calibration import StandingCalibration
from aps360_har.data import CLASS_NAMES, UCI_HAR_SHA256, _read_partitions
from aps360_har.frozen_evaluation import score_windows
from aps360_har.local_app.inference import (
    PREPROCESSING, PROJECT, STANDING_CALIBRATION_CHECKPOINT,
    STANDING_CALIBRATION_CHECKPOINT_SHA256, STANDING_CALIBRATION_MODEL_VERSION,
    CpuPredictor, Standardization,
)
from aps360_har.storage import write_json
from aps360_har.training import configure_device, environment
from scripts.evaluate_frozen_usc import sha256
from scripts.evaluate_usc_standing_calibration import FIT_SUBJECTS, TEST_SUBJECTS


REPORTS = PROJECT / "experiments/m3/C192/reports"
OUTPUT = REPORTS / "usc-target-adaptation-v1"
BASELINE = REPORTS / "usc-standing-calibration-v2"
EXTERNAL = PROJECT / "data/usc_had/windows.npz"
SOURCE = PROJECT / "data/uci_har.zip"
BASE_SEED = 2026
BATCH = 64
EPOCH_CHECKPOINTS = (4, 8, 12)


@dataclass(frozen=True)
class Recipe:
    name: str
    full_backbone: bool
    backbone_lr: float
    head_lr: float
    replay_per_batch: int
    augment: bool


RECIPES = (
    Recipe("last-block-target", False, 0.0002, 0.0010, 0, True),
    Recipe("last-block-replay", False, 0.00015, 0.0010, 16, True),
    Recipe("full-target", True, 0.00015, 0.0008, 0, True),
    Recipe("full-replay", True, 0.00015, 0.0008, 16, True),
)


def load_target_split(subject_ids: tuple[int, ...], *, with_provenance=False):
    with np.load(EXTERNAL, allow_pickle=False) as data:
        subjects = data["subjects"]
        if tuple(np.unique(subjects)) != FIT_SUBJECTS + TEST_SUBJECTS:
            raise ValueError("Unexpected USC-HAD subject coverage.")
        mask = np.isin(subjects, subject_ids)
        provenance = None
        if with_provenance:
            provenance = tuple(zip(
                subjects[mask], data["source_files"][mask], data["trial_ids"][mask],
                data["start_samples_100hz"][mask], strict=True,
            ))
        return data["windows"][mask], data["targets"][mask], subjects[mask], provenance


def fit_rotation(windows, labels, subjects, reference, preprocessing):
    standing = CLASS_NAMES.index("STANDING")
    observed = np.median([
        np.median(np.median(windows[(subjects == person) & (labels == standing), :, :3], axis=1), axis=0)
        for person in np.unique(subjects)
    ], axis=0)
    return StandingCalibration.fit(
        label="USC-HAD right-hip standing calibration from adaptation participants",
        preprocessing_sha256=preprocessing.sha256,
        observed_acceleration_g=observed,
        reference_acceleration_g=reference,
    )


def augment_windows(windows, rng):
    """Joint frame rotations and moderate gain and timing changes in physical units."""
    count, samples, _ = windows.shape
    kwargs = {"device": windows.device, "generator": rng}
    axis_angle = (0.12 * torch.randn(count, 3, **kwargs)).clamp(-0.30, 0.30)
    x, y, z = axis_angle.unbind(dim=1)
    zeros = torch.zeros_like(x)
    skew = torch.stack((zeros, -z, y, z, zeros, -x, -y, x, zeros), dim=1).reshape(count, 3, 3)
    radians = torch.linalg.vector_norm(axis_angle, dim=1)[:, None, None]
    rotation = (
        torch.eye(3, device=windows.device)
        + torch.sinc(radians / torch.pi) * skew
        + 0.5 * torch.sinc(radians / (2 * torch.pi)).square() * (skew @ skew)
    )
    raw = (windows.reshape(count, samples * 2, 3) @ rotation.transpose(1, 2)).reshape_as(windows)
    gains = (0.13 * torch.randn(count, 2, 1, 1, **kwargs)).clamp(-0.3, 0.3).exp()
    acceleration = raw[:, :, :3]
    center = acceleration.mean(dim=1, keepdim=True)
    raw = torch.cat((center + (acceleration - center) * gains[:, 0], raw[:, :, 3:] * gains[:, 1]), dim=2)
    steps = torch.arange(samples, device=windows.device)[None]
    rate = 1 + 0.15 * (2 * torch.rand(count, 1, **kwargs) - 1)
    source = ((steps - (samples - 1) / 2) * rate + (samples - 1) / 2).clamp(0, samples - 1)
    lo = source.long()
    hi = (lo + 1).clamp(max=samples - 1)
    row = torch.arange(count, device=windows.device)[:, None]
    return torch.lerp(raw[row, lo], raw[row, hi], (source - lo)[..., None])


def normalized_signal(windows, mean, std, mask):
    active = mask.repeat_interleave(3, dim=1)[:, None]
    return ((windows - mean) / std).masked_fill(~active, 0).transpose(1, 2)


def validation_accuracy(model, windows, labels, mean, std):
    model.eval()
    correct = 0
    with torch.inference_mode():
        for raw, target in zip(windows.split(256), labels.split(256), strict=True):
            mask = torch.ones((len(raw), 2), dtype=torch.bool, device=raw.device)
            predicted = model(normalized_signal(raw, mean, std, mask), mask).argmax(dim=1)
            correct += int((predicted == target).sum())
    return correct / len(labels)


def train_model(initial, recipe, epochs, target, labels, source, source_labels, mean, std, seed, validation=None):
    torch.manual_seed(seed)
    device = target.device
    rng = torch.Generator(device=device).manual_seed(seed)
    model = initial().to(device)
    model.requires_grad_(recipe.full_backbone)
    if not recipe.full_backbone:
        model.encoder[-1].requires_grad_(True)
    model.classifier.requires_grad_(True)
    backbone = [param for name, param in model.named_parameters()
                if param.requires_grad and not name.startswith("classifier.")]
    optimizer = torch.optim.AdamW([
        {"params": backbone, "lr": recipe.backbone_lr},
        {"params": model.classifier.parameters(), "lr": recipe.head_lr},
    ], weight_decay=0.0001)
    loss_function = nn.CrossEntropyLoss(label_smoothing=0.02)
    fold_scores = {}
    for epoch in range(1, epochs + 1):
        model.train()
        shuffled = torch.randperm(len(target), device=device, generator=rng)
        for rows in shuffled.split(BATCH):
            raw, truth = target[rows], labels[rows]
            if recipe.replay_per_batch:
                replay = torch.randint(len(source_labels), (recipe.replay_per_batch,), device=device, generator=rng)
                raw, truth = torch.cat((raw, source[replay])), torch.cat((truth, source_labels[replay]))
            if recipe.augment:
                raw = augment_windows(raw, rng)
            draw = torch.rand(len(raw), device=device, generator=rng)
            mask = torch.stack((draw >= 0.10, (draw < 0.10) | (draw >= 0.20)), dim=1)
            predicted = model(normalized_signal(raw, mean, std, mask), mask)
            loss = loss_function(predicted, truth)
            if not loss.isfinite():
                raise RuntimeError("Adaptation produced a non-finite loss.")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        if validation is not None and epoch in EPOCH_CHECKPOINTS:
            fold_scores[epoch] = validation_accuracy(model, *validation, mean, std)
    return model, fold_scores


def fit(output: Path, device: torch.device, preprocessing: Standardization, baseline: dict):
    if output.exists():
        raise FileExistsError(f"Adaptation output already exists: {output}")
    if sha256(SOURCE) != UCI_HAR_SHA256:
        raise ValueError("Unexpected UCI HAR archive digest.")
    uci = _read_partitions(SOURCE)["train"]
    standing = CLASS_NAMES.index("STANDING")
    reference = np.median(np.median(uci.signals[uci.labels == standing, :3], axis=2), axis=0)
    target, labels, people, _ = load_target_split(FIT_SUBJECTS)
    if set(people) != set(FIT_SUBJECTS):
        raise ValueError("Adaptation requires three calibration participants.")
    source = torch.as_tensor(np.ascontiguousarray(uci.signals.transpose(0, 2, 1)), dtype=torch.float32, device=device)
    source_labels = torch.as_tensor(uci.labels, dtype=torch.long, device=device)
    mean = torch.as_tensor(preprocessing.mean, dtype=torch.float32, device=device)
    std = torch.as_tensor(preprocessing.std, dtype=torch.float32, device=device)
    checkpoint_state = torch.load(STANDING_CALIBRATION_CHECKPOINT, weights_only=True, map_location="cpu")
    if sha256(STANDING_CALIBRATION_CHECKPOINT) != STANDING_CALIBRATION_CHECKPOINT_SHA256:
        raise ValueError("Unexpected parent checkpoint digest.")

    def initial():
        from aps360_har.models import build_model
        state = checkpoint_state["config"]
        model = build_model(state["experiment"]["model"], state["architecture"])
        model.load_state_dict(checkpoint_state["selected_model"])
        return model

    def target_tensors(raw, target_labels):
        return (torch.as_tensor(raw, dtype=torch.float32, device=device),
                torch.as_tensor(target_labels, dtype=torch.long, device=device))

    scores = {recipe.name: {epoch: {} for epoch in EPOCH_CHECKPOINTS} for recipe in RECIPES}
    for person in FIT_SUBJECTS:
        tune = people != person
        orientation = fit_rotation(target[tune], labels[tune], people[tune], reference, preprocessing)
        train_x, train_y = target_tensors(orientation.apply(target[tune]), labels[tune])
        validation = target_tensors(orientation.apply(target[~tune]), labels[~tune])
        for recipe in RECIPES:
            model, fold = train_model(
                initial, recipe, max(EPOCH_CHECKPOINTS), train_x, train_y, source, source_labels,
                mean, std, BASE_SEED + person, validation=validation,
            )
            del model
            for epoch, accuracy in fold.items():
                scores[recipe.name][epoch][str(person)] = accuracy
            print(f"Validation subject {person}, {recipe.name}: "
                  + ", ".join(f"epoch {epoch} {value:.2%}" for epoch, value in fold.items()), flush=True)

    candidates = [(recipe, epoch) for recipe in RECIPES for epoch in EPOCH_CHECKPOINTS]
    chosen, epochs = max(candidates, key=lambda pair: (
        np.mean(list(scores[pair[0].name][pair[1]].values())), -pair[1],
    ))
    orientation = fit_rotation(target, labels, people, reference, preprocessing)
    train_x, train_y = target_tensors(orientation.apply(target), labels)
    model, _ = train_model(
        initial, chosen, epochs, train_x, train_y, source, source_labels, mean, std, BASE_SEED,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".usc-adapt-", dir=output.parent) as temporary:
        stage = Path(temporary) / "selected"
        stage.mkdir()
        checkpoint = stage / "checkpoint.pt"
        torch.save({
            "config": checkpoint_state["config"],
            "selected_model": {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()},
            "complete": True,
            "best_epoch": epochs,
            "adaptation": asdict(chosen),
        }, checkpoint)
        write_json(stage / "calibration-profile.json", {
            **orientation.as_dict(), "checkpoint_sha256": sha256(checkpoint),
        })
        write_json(stage / "selection.json", {
            "protocol": "USC-HAD subjects 1-3 train and leave-one-subject-out selection; subjects 4-14 held out.",
            "model_version": f"{STANDING_CALIBRATION_MODEL_VERSION} + USC adaptation ({chosen.name})",
            "parent_checkpoint_sha256": STANDING_CALIBRATION_CHECKPOINT_SHA256,
            "checkpoint_sha256": sha256(checkpoint),
            "preprocessing_sha256": preprocessing.sha256,
            "prepared_data_sha256": baseline["windows_npz_sha256"],
            "fit_subjects": FIT_SUBJECTS,
            "fit_windows": len(target),
            "test_subjects": TEST_SUBJECTS,
            "source_replay_split": "UCI train only",
            "recipe": asdict(chosen),
            "epochs": epochs,
            "seed": BASE_SEED,
            "selected_mean_validation_accuracy": float(np.mean(list(scores[chosen.name][epochs].values()))),
            "mean_validation_accuracy_definition": "Unweighted mean of three held-person dual-sensor accuracies.",
            "all_recipes": [asdict(recipe) for recipe in RECIPES],
            "cross_validation_scores": scores,
            "environment": environment(device),
        })
        stage.rename(output)
    print(f"Locked {chosen.name}, {epochs} epochs. Selection: {output / 'selection.json'}", flush=True)


def evaluate(output: Path, device: torch.device, preprocessing: Standardization, baseline: dict):
    metrics_path = output / "metrics.json"
    if metrics_path.exists():
        raise FileExistsError(f"Test results already exist: {metrics_path}")
    selected = json.loads((output / "selection.json").read_text(encoding="utf-8"))
    calibration = StandingCalibration.load(output / "calibration-profile.json")
    if (tuple(selected["test_subjects"]) != TEST_SUBJECTS
        or tuple(selected["fit_subjects"]) != FIT_SUBJECTS
        or selected["preprocessing_sha256"] != preprocessing.sha256
        or selected["prepared_data_sha256"] != baseline["windows_npz_sha256"]
        or calibration.preprocessing_sha256 != preprocessing.sha256
        or calibration.checkpoint_sha256 != selected["checkpoint_sha256"]):
        raise ValueError("The locked checkpoint, calibration and split do not match.")
    predictor = CpuPredictor.load(output / "checkpoint.pt", expected_sha256=selected["checkpoint_sha256"])
    if predictor.preprocessing_sha256 != preprocessing.sha256:
        raise ValueError("Unexpected checkpoint preprocessing.")
    raw, targets, participants, provenance = load_target_split(TEST_SUBJECTS, with_provenance=True)
    if len(raw) != baseline["window_count"]:
        raise ValueError("Test population differs from the standing-calibration comparison.")
    conditions, prediction_sha256 = score_windows(
        predictor.model.to(device), preprocessing, calibration.apply(raw), targets, participants, device,
        output / "predictions.csv", ("subject_id", "source_mat", "trial_id", "start_sample_100hz"), provenance,
    )
    clean = conditions["clean"]
    correct = int(np.trace(np.asarray(clean["confusion_matrix"])))
    accuracy = clean["accuracy"]
    write_json(metrics_path, {
        "model_version": selected["model_version"],
        "checkpoint_sha256": selected["checkpoint_sha256"],
        "prepared_data_sha256": selected["prepared_data_sha256"],
        "test_subjects": TEST_SUBJECTS,
        "window_count": len(raw),
        "class_names": CLASS_NAMES,
        "predictions_sha256": prediction_sha256,
        "dual_sensor_correct": correct,
        "dual_sensor_accuracy_target": 0.80,
        "dual_sensor_target_met": accuracy >= 0.80,
        "dual_sensor_accuracy_gain_pp": 100 * (accuracy - baseline["calibrated"]["conditions"]["clean"]["accuracy"]),
        "conditions": conditions,
        "environment": environment(device),
    })
    print(f"USC-HAD locked test: {correct}/{len(raw)}, dual-sensor accuracy {accuracy:.2%}, "
          f"macro-F1 {clean['macro_f1']:.2%}.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("fit", "evaluate"), required=True)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    device = configure_device(args.device)
    baseline = json.loads((BASELINE / "metrics.json").read_text(encoding="utf-8"))
    if sha256(EXTERNAL) != baseline["windows_npz_sha256"]:
        parser.error("Prepared USC-HAD archive differs from the locked report.")
    preprocessing = Standardization.load(PREPROCESSING)
    if preprocessing.sha256 != baseline["preprocessing_sha256"]:
        parser.error("UCI normalization differs from the locked report.")
    stage = fit if args.stage == "fit" else evaluate
    stage(args.output_dir.resolve(), device, preprocessing, baseline)


if __name__ == "__main__":
    main()

