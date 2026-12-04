"""Select diverse-source C192 replay recipes using only USC-HAD development subjects."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import torch
from torch import nn

from aps360_har.data import CLASS_NAMES, CLEAN_CONDITIONS, UCI_HAR_SHA256, _MASKS, _read_partitions
from aps360_har.local_app.inference import (
    PREPROCESSING, PROJECT, STANDING_CALIBRATION_CHECKPOINT, STANDING_CALIBRATION_CHECKPOINT_SHA256,
    Standardization,
)
from aps360_har.models import build_model
from aps360_har.realworld_source import load_realworld
from aps360_har.storage import write_json
from aps360_har.training import configure_device, environment
from scripts.adapt_c192_usc import (
    BASELINE, BASE_SEED, EXTERNAL, FIT_SUBJECTS, REPORTS, SOURCE, TEST_SUBJECTS,
    augment_windows, fit_rotation, load_target_split, normalized_signal,
)
from scripts.evaluate_frozen_realworld import make_windows
from scripts.evaluate_frozen_usc import sha256
from scripts.prepare_usc_had import (
    ARCHIVE_SHA256, TRIAL_PATTERN, exact_grid_windows, lowpass_coefficients, read_trial,
)


OUTPUT = REPORTS / "usc-diverse-source-replay-v1"
EPOCHS = (6, 12, 20)
REALWORLD_SUBJECTS = tuple(range(1, 9))


@dataclass(frozen=True)
class Recipe:
    name: str
    realworld_per_batch: int
    strong_augmentation: bool
    circular_walk_per_batch: int = 0


RECIPES = (
    Recipe("uci-replay", 0, False),
    Recipe("uci-realworld-replay", 24, False),
    Recipe("uci-realworld-wide-replay", 24, True),
)
CIRCULAR_RECIPES = (
    Recipe("uci-circle-replay", 0, False, 12),
    Recipe("uci-realworld-circle-replay", 24, False, 12),
)


def circular_walk_windows():
    """Read clockwise and counterclockwise walking from development participants only."""
    archive_path = EXTERNAL.with_name("USC-HAD.zip")
    if sha256(archive_path) != ARCHIVE_SHA256:
        raise ValueError("Unexpected circular walking source archive.")
    arrays, people, records = [], [], []
    numerator, denominator = lowpass_coefficients()
    with ZipFile(archive_path) as archive:
        for member in sorted(archive.namelist()):
            match = TRIAL_PATTERN.fullmatch(member)
            if not match:
                continue
            person, activity, _ = map(int, match.groups())
            if person not in FIT_SUBJECTS or activity not in (2, 3):
                continue
            raw, _, _ = read_trial(archive.read(member))
            windows, _ = exact_grid_windows(raw, numerator, denominator)
            arrays.append(windows)
            people.extend([person] * len(windows))
            records.append({"member": member, "windows": len(windows)})
    if len(records) != 30 or tuple(sorted(set(people))) != FIT_SUBJECTS:
        raise ValueError("Incomplete circular walking development sessions.")
    return np.concatenate(arrays), np.asarray(people), records


def realworld_windows(reference, preprocessing):
    cache = PROJECT / "data/realworld_har"
    source = load_realworld(cache, subjects=REALWORLD_SUBJECTS, download=False)
    arrays, labels, people, records = [], [], [], []
    for recording in source.recordings:
        windows, _, _ = make_windows(recording)
        if not len(windows):
            continue
        arrays.append(windows)
        labels.extend([recording.label] * len(windows))
        people.extend([recording.subject_id] * len(windows))
        records.append({
            "subject_id": recording.subject_id, "activity": recording.activity,
            "session": recording.session, "windows": len(windows),
        })
    raw, labels, people = np.concatenate(arrays), np.asarray(labels), np.asarray(people)
    counts = {}
    excluded = []
    for person in np.unique(people):
        group = people == person
        if not np.any(group & (labels == CLASS_NAMES.index("STANDING"))):
            excluded.append(int(person))
            continue
        orientation = fit_rotation(raw[group], labels[group], people[group], reference, preprocessing)
        raw[group] = orientation.apply(raw[group])
        counts[str(person)] = dict(Counter(CLASS_NAMES[value] for value in labels[group]))
    accepted = ~np.isin(people, excluded)
    raw, labels, people = raw[accepted], labels[accepted], people[accepted]
    records = [record for record in records if record["subject_id"] not in excluded]
    if set(labels) != set(range(len(CLASS_NAMES))):
        raise ValueError("RealWorld replay does not cover all six classes.")
    return raw, labels, people, {
        "source": source.manifest, "recordings": records,
        "accepted_windows": len(raw), "by_subject_and_activity": counts,
        "excluded_subjects_missing_standing": excluded,
        "alignment": "Per-source-participant standing direction aligned to UCI training reference.",
    }


def broad_augmentation(raw, rng, vertical, *, free_heading=False):
    """Apply the same extra rotation to both sensors and vary gain without scaling gravity."""
    count, samples, _ = raw.shape
    kwargs = {"device": raw.device, "generator": rng}
    if free_heading:
        axis = vertical.expand(count, -1)
        angle = (2 * torch.rand(count, 1, **kwargs) - 1) * torch.pi
    else:
        axis = torch.nn.functional.normalize(torch.randn(count, 3, **kwargs), dim=1)
        angle = (torch.randn(count, 1, **kwargs) * 0.23).clamp(-0.55, 0.55)
    axis = axis[:, None]
    c, s = angle.cos()[:, None], angle.sin()[:, None]
    vectors = raw.reshape(count, samples * 2, 3)
    vectors = (vectors * c + torch.cross(axis.expand_as(vectors), vectors, dim=2) * s
               + axis * (axis * vectors).sum(dim=2, keepdim=True) * (1 - c))
    raw = vectors.reshape_as(raw)
    acceleration, gyro = raw.split(3, dim=2)
    center = acceleration.mean(dim=1, keepdim=True)
    gain = (torch.randn(count, 2, 1, **kwargs) * 0.20).clamp(-0.46, 0.46).exp()
    return torch.cat((center + (acceleration - center) * gain[:, :1], gyro * gain[:, 1:]), dim=2)


def grouped_probabilities(people, labels):
    counts = Counter(zip(people.tolist(), labels.tolist(), strict=True))
    people_per_label = Counter(label for _, label in counts)
    return np.asarray([1 / (counts[person, label] * people_per_label[label])
                       for person, label in zip(people, labels, strict=True)], dtype=np.float32)


def predict(model, raw, mean, std):
    model.eval()
    predictions = []
    with torch.inference_mode():
        for mode in CLEAN_CONDITIONS:
            parts = []
            for batch in raw.split(256):
                mask = torch.tensor(_MASKS[mode], device=raw.device, dtype=torch.bool).expand(len(batch), -1)
                parts.append(model(normalized_signal(batch, mean, std, mask), mask).float().cpu().numpy())
            predictions.append(np.concatenate(parts))
    return np.stack(predictions, axis=1)


def train(state, recipe, epochs, target, uci, realworld, weights, mean, std, vertical, seed,
          validation=None, circular_walk=None):
    torch.manual_seed(seed)
    raw, labels = target
    device = raw.device
    rng = torch.Generator(device=device).manual_seed(seed)
    config = state["config"]
    model = build_model(config["experiment"]["model"], config["architecture"]).to(device)
    model.load_state_dict(state["selected_model"])
    optimizer = torch.optim.AdamW([
        {"params": [p for name, p in model.named_parameters() if not name.startswith("classifier.")], "lr": 0.00015},
        {"params": model.classifier.parameters(), "lr": 0.0008},
    ], weight_decay=0.0001)
    objective = nn.CrossEntropyLoss(label_smoothing=0.02, reduction="none")
    snapshots = {}
    for epoch in range(1, epochs + 1):
        model.train()
        for rows in torch.randperm(len(raw), generator=rng, device=device).split(56):
            usc_raw = raw[rows]
            if recipe.strong_augmentation:
                usc_raw = broad_augmentation(usc_raw, rng, vertical)
            source_rows = torch.randint(len(uci[0]), (16,), generator=rng, device=device)
            windows = [usc_raw, uci[0][source_rows]]
            targets = [labels[rows], uci[1][source_rows]]
            if recipe.realworld_per_batch:
                auxiliary_rows = torch.multinomial(weights, recipe.realworld_per_batch, True, generator=rng)
                source_raw = realworld[0][auxiliary_rows]
                if recipe.strong_augmentation:
                    source_raw = broad_augmentation(source_raw, rng, vertical, free_heading=True)
                windows.append(source_raw)
                targets.append(realworld[1][auxiliary_rows])
            if recipe.circular_walk_per_batch:
                walk_rows = torch.randint(len(circular_walk), (recipe.circular_walk_per_batch,),
                                          device=device, generator=rng)
                windows.append(circular_walk[walk_rows])
                targets.append(torch.full_like(walk_rows, CLASS_NAMES.index("WALKING")))
            window = augment_windows(torch.cat(windows), rng)
            draw = torch.rand(len(window), generator=rng, device=device)
            mask = torch.stack((draw >= 0.15, (draw < 0.15) | (draw >= 0.30)), dim=1)
            loss = objective(model(normalized_signal(window, mean, std, mask), mask), torch.cat(targets))
            # Keep the target domain the strongest signal even when replay batches use both sources.
            loss = (loss[:len(rows)].sum() + 0.65 * loss[len(rows):].sum()) / len(window)
            if not loss.isfinite():
                raise RuntimeError("Non-finite source replay loss.")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        if validation is not None and epoch in EPOCHS:
            snapshots[epoch] = predict(model, validation, mean, std)
    return model, snapshots


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--with-circular-walk", action="store_true")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if output.exists():
        parser.error(f"Output already exists: {output}")
    device = configure_device(args.device)
    baseline = json.loads((BASELINE / "metrics.json").read_text(encoding="utf-8"))
    preprocessing = Standardization.load(PREPROCESSING)
    if (sha256(EXTERNAL) != baseline["windows_npz_sha256"]
        or sha256(SOURCE) != UCI_HAR_SHA256
        or preprocessing.sha256 != baseline["preprocessing_sha256"]
        or sha256(STANDING_CALIBRATION_CHECKPOINT) != STANDING_CALIBRATION_CHECKPOINT_SHA256):
        raise ValueError("Expected locked source archives, normalization and initialization.")
    state = torch.load(STANDING_CALIBRATION_CHECKPOINT, weights_only=True, map_location="cpu")
    uci_train = _read_partitions(SOURCE)["train"]
    standing = CLASS_NAMES.index("STANDING")
    reference = np.median(np.median(uci_train.signals[uci_train.labels == standing, :3], axis=2), axis=0)

    def signal(value):
        return torch.as_tensor(value, dtype=torch.float32, device=device)

    def tensor_pair(windows, labels):
        return signal(windows), torch.as_tensor(labels, dtype=torch.long, device=device)

    uci = tensor_pair(np.ascontiguousarray(uci_train.signals.transpose(0, 2, 1)), uci_train.labels)
    auxiliary, aux_labels, aux_people, manifest = realworld_windows(reference, preprocessing)
    print(f"RealWorld: {len(auxiliary)} windows and {len(np.unique(aux_people))} participants.", flush=True)
    realworld = tensor_pair(auxiliary, aux_labels)
    weights = signal(grouped_probabilities(aux_people, aux_labels))
    mean, std, vertical = signal(preprocessing.mean), signal(preprocessing.std), signal(reference / np.linalg.norm(reference))
    recipes = CIRCULAR_RECIPES if args.with_circular_walk else RECIPES
    circular = circular_walk_windows() if args.with_circular_walk else None

    raw, labels, people, _ = load_target_split(FIT_SUBJECTS)
    oof = {f"{recipe.name}-{epoch}": np.empty((len(labels), 3, len(CLASS_NAMES)), dtype=np.float32)
           for recipe in recipes for epoch in EPOCHS}
    profiles = {}
    for person in FIT_SUBJECTS:
        training = people != person
        profile = fit_rotation(raw[training], labels[training], people[training], reference, preprocessing)
        profiles[str(person)] = profile.as_dict()
        transformed = profile.apply(raw)
        circle_train = signal(profile.apply(circular[0][circular[1] != person])) if circular else None
        for recipe in recipes:
            _, snapshots = train(
                state, recipe, max(EPOCHS), tensor_pair(transformed[training], labels[training]),
                uci, realworld, weights, mean, std, vertical, BASE_SEED + person, signal(transformed[~training]),
                circular_walk=circle_train,
            )
            for epoch, logits in snapshots.items():
                oof[f"{recipe.name}-{epoch}"][~training] = logits
                acc = (logits.argmax(axis=2) == labels[~training, None]).mean(axis=0)
                print(f"Dev {person}, {recipe.name} epoch {epoch}: {acc.round(5).tolist()}", flush=True)

    scores = {key: (np.stack([(logits[people == p].argmax(axis=2) == labels[people == p, None]).mean(axis=0)
                             for p in FIT_SUBJECTS])).tolist() for key, logits in oof.items()}
    choices = [(recipe, epoch, f"{recipe.name}-{epoch}") for recipe in recipes for epoch in EPOCHS]
    selected = {mode: max(choices, key=lambda choice: (np.asarray(scores[choice[2]])[:, i].mean(), -choice[1]))
                for i, mode in enumerate(CLEAN_CONDITIONS)}
    profile = fit_rotation(raw, labels, people, reference, preprocessing)
    target = tensor_pair(profile.apply(raw), labels)
    circle_train = signal(profile.apply(circular[0])) if circular else None
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".usc-source-", dir=output.parent) as temporary:
        stage = Path(temporary) / "selected"
        stage.mkdir()
        checkpoints = {}
        for recipe, epochs, key in dict.fromkeys(selected.values()):
            model, _ = train(state, recipe, epochs, target, uci, realworld, weights, mean, std, vertical,
                             BASE_SEED, circular_walk=circle_train)
            weight_file = stage / f"{key}.pt"
            torch.save({
                "config": state["config"], "complete": True, "best_epoch": epochs,
                "selected_model": {name: value.detach().cpu() for name, value in model.state_dict().items()},
                "adaptation": asdict(recipe),
            }, weight_file)
            checkpoints[key] = {"file": weight_file.name, "sha256": sha256(weight_file)}
        write_json(stage / "realworld-training-source.json", manifest)
        write_json(stage / "calibration-profile.json", profile.as_dict())
        np.savez_compressed(stage / "development-logits.npz", labels=labels, subjects=people, **oof)
        write_json(stage / "selection.json", {
            "protocol": "USC-HAD 1–3 leave-one-subject-out selection and refit; 4–14 excluded.",
            "fit_subjects": FIT_SUBJECTS, "test_subjects": TEST_SUBJECTS, "fit_windows": len(labels),
            "source_replay_uci": "Official training partition only",
            "source_replay_realworld_participants": np.unique(aux_people).tolist(),
            "circular_walk_training_source": circular[2] if circular else None,
            "prepared_data_sha256": baseline["windows_npz_sha256"],
            "parent_checkpoint_sha256": STANDING_CALIBRATION_CHECKPOINT_SHA256,
            "preprocessing_sha256": preprocessing.sha256, "seed": BASE_SEED,
            "development_scores_mode_order": CLEAN_CONDITIONS,
            "development_scores_subject_order": FIT_SUBJECTS,
            "development_accuracy_by_subject": scores, "calibration_by_fold": profiles,
            "selected_by_mode": {mode: key for mode, (_, _, key) in selected.items()},
            "checkpoints": checkpoints, "environment": environment(device),
        })
        stage.rename(output)
    print(f"Selected checkpoints: {output / 'selection.json'}", flush=True)


if __name__ == "__main__":
    main()
