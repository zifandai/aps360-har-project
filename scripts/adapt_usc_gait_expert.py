"""Fit a three-class, frame-invariant gait expert on multiple source cohorts."""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from torch import nn

from aps360_har.data import CLEAN_CONDITIONS, _read_partitions
from aps360_har.motionsense import REQUIRED_FIELDS, TRIAL_FILE, _verify_archive
from aps360_har.realworld_source import load_realworld
from aps360_har.storage import write_json
from scripts.adapt_c192_usc import BASE_SEED, FIT_SUBJECTS, PROJECT, REPORTS, SOURCE, load_target_split
from scripts.evaluate_frozen_realworld import make_windows
from scripts.evaluate_frozen_usc import sha256
from scripts.evaluate_usc_mode_ensemble import (
    BY_NAME, OUTPUT as BASE_ROUTES, development_predictions,
)


OUTPUT = REPORTS / "usc-gait-expert-v1"
GAIT_IDS = {"wlk": 0, "ups": 1, "dws": 2}
RECIPES = {
    "matched-usc": (0.0, 0.00),
    "waist-sources": (0.65, 0.12),
    "pocket-and-waist-sources": (0.85, 0.18),
    "source-heavy": (1.40, 0.22),
}
MIXES = (1 / 3, 2 / 3, 1.0)
TORCH_THREADS = 3


def style_channels(raw, mode):
    """Keep amplitudes, time ordering and vertical/horizontal motion without fixed XYZ."""
    channels = []
    acceleration, gyro = raw[:, :, :3], raw[:, :, 3:]
    a_mean = acceleration.mean(axis=1, keepdims=True)
    vertical = a_mean / np.maximum(np.linalg.norm(a_mean, axis=2, keepdims=True), 1e-5)
    if mode != "gyro_only":
        a = acceleration - a_mean
        a_vertical = (a * vertical).sum(axis=2)
        a_horizontal = np.linalg.norm(a - a_vertical[:, :, None] * vertical, axis=2)
        channels.extend((a_vertical, a_horizontal, np.linalg.norm(acceleration, axis=2)))
    if mode != "acc_only":
        gyro_center = gyro - gyro.mean(axis=1, keepdims=True)
        channels.append(np.linalg.norm(gyro, axis=2))
        if mode == "clean":
            g_vertical = (gyro_center * vertical).sum(axis=2)
            channels.extend((np.abs(g_vertical), np.linalg.norm(
                gyro_center - g_vertical[:, :, None] * vertical, axis=2)))
        else:
            _, eig = np.linalg.eigh(gyro_center.transpose(0, 2, 1) @ gyro_center)
            components = gyro_center @ eig
            channels.extend(np.abs(components.transpose(2, 0, 1)))
    return np.stack(channels, axis=2).astype(np.float64)


def gait_features(raw, mode):
    x = style_channels(raw, mode)
    x -= x.mean(axis=1, keepdims=True)
    std = np.maximum(x.std(axis=1, keepdims=True), 1e-6)
    normed = x / std
    n = x.shape[1]
    derivative = np.diff(normed, axis=1)
    quantiles = np.quantile(normed, [0.02, 0.10, 0.25, 0.50, 0.75, 0.90, 0.98], axis=1).transpose(1, 0, 2)
    asymmetry = (normed ** 3).mean(axis=1)
    kurtosis = (normed ** 4).mean(axis=1)
    autocorrelation = np.stack([(normed[:, lag:] * normed[:, :-lag]).mean(axis=1)
                                for lag in (1, 2, 4, 8, 12, 16, 20, 24, 29, 34, 40, 48, 56)], axis=1)
    spectrum = np.abs(np.fft.rfft(normed * np.hanning(n)[None, :, None], n=256, axis=1)) ** 2
    spectrum /= np.maximum(spectrum.sum(axis=1, keepdims=True), 1e-8)
    hz = np.fft.rfftfreq(256, 0.02)
    bands = np.stack([spectrum[:, (hz >= lo) & (hz < hi)].sum(axis=1)
                      for lo, hi in zip((0.4, 0.8, 1.2, 1.6, 2.0, 2.4, 3, 4, 5.5, 8, 12, 17),
                                        (0.8, 1.2, 1.6, 2.0, 2.4, 3, 4, 5.5, 8, 12, 17, 24), strict=True)], axis=1)
    return np.concatenate([item.reshape(len(raw), -1) for item in (
        np.log(std), quantiles, asymmetry, kurtosis, derivative.std(axis=1), autocorrelation, bands,
    )], axis=1).astype(np.float32)


def motion_sense():
    path = PROJECT / "data/motionsense.zip"
    _verify_archive(path)
    arrays, labels, people = [], [], []
    with ZipFile(path) as archive:
        for member in sorted(archive.namelist()):
            match = TRIAL_FILE.fullmatch(member)
            if not match or match[1] not in GAIT_IDS:
                continue
            stream = io.BytesIO(archive.read(member))
            header = stream.readline().decode().strip().split(",")
            columns = [header.index(field) for field in REQUIRED_FIELDS]
            data = np.loadtxt(stream, dtype=np.float32, delimiter=",", usecols=columns)
            count = len(data) // 128
            window = np.column_stack((data[:, :3] + data[:, 3:6], data[:, 6:]))[:count * 128].reshape(count, 128, 6)
            window = window[np.isfinite(window).all(axis=(1, 2))]
            arrays.append(window)
            labels.extend([GAIT_IDS[match[1]]] * len(window))
            people.extend([int(match[3])] * len(window))
    return np.concatenate(arrays), np.asarray(labels), np.asarray(people)


def realworld_source(subjects=tuple(range(1, 9))):
    dataset = load_realworld(PROJECT / "data/realworld_har", subjects=subjects, download=False)
    arrays, labels, people = [], [], []
    for item in dataset.recordings:
        if item.label > 2:
            continue
        raw, _, _ = make_windows(item)
        arrays.append(raw)
        labels.extend([item.label] * len(raw))
        people.extend([item.subject_id] * len(raw))
    return np.concatenate(arrays), np.asarray(labels), np.asarray(people)


def model(size):
    return nn.Sequential(nn.Linear(size, 96), nn.LayerNorm(96), nn.GELU(), nn.Dropout(0.2),
                         nn.Linear(96, 48), nn.GELU(), nn.Dropout(0.15), nn.Linear(48, 3))


def class_groups(labels):
    return [torch.from_numpy(np.flatnonzero(labels == class_id)) for class_id in range(3)]


def fit_target(target, target_y, sources, recipe, seed):
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    scale, mixup = RECIPES[recipe]
    sources = [] if scale == 0 else sources[:2] if recipe == "waist-sources" else sources
    target_x = torch.from_numpy(target)
    source_tensors = [torch.from_numpy(values) for values, _ in sources]
    source_groups = [class_groups(labels) for _, labels in sources]
    target_groups = class_groups(target_y)
    batch_labels = torch.arange(3).repeat_interleave(24)
    blocks = [target_x, *source_tensors]
    means = torch.stack([block.mean(0) for block in blocks])
    variances = torch.stack([block.var(0, unbiased=False) for block in blocks])
    mean = means.mean(0)
    std = (variances.mean(0) + means.var(0, unbiased=False)).sqrt().clamp_min(0.02)
    estimator = model(target_x.shape[1])
    optimizer = torch.optim.AdamW(estimator.parameters(), lr=0.0013, weight_decay=0.003)
    objective = nn.CrossEntropyLoss(label_smoothing=0.03)

    def sample(x, groups):
        return x[torch.cat([rows[torch.randint(len(rows), (24,), generator=rng)] for rows in groups])]

    for step in range(240):
        if step == 160:
            optimizer.param_groups[0]["lr"] *= 0.4
        train = sample(target_x, target_groups)
        aux = [sample(x, groups) for x, groups in zip(source_tensors, source_groups, strict=True)]
        mix = ((1 - mixup) * train + mixup * aux[step % len(aux)]) if aux else train
        joined = (torch.cat((mix, *aux)) - mean) / std
        prediction = estimator(joined.clamp(-9, 9))
        chunks = prediction.split(len(batch_labels))
        loss = objective(chunks[0], batch_labels)
        if aux:
            loss += (scale / len(aux)) * sum(objective(value, batch_labels) for value in chunks[1:])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return {"state": estimator.eval().state_dict(), "mean": mean, "std": std}


def predict_features(features, fitted):
    network = model(features.shape[1]).eval()
    network.load_state_dict(fitted["state"])
    with torch.inference_mode():
        standardized = ((torch.from_numpy(features) - fitted["mean"]) / fitted["std"]).clamp(-9, 9)
        return network(standardized).softmax(dim=1).numpy()


def apply_expert(base, specialist, weight):
    refined = base.copy()
    p_gait = base[:, :3].sum(axis=1, keepdims=True)
    refined[:, :3] = (1 - weight) * base[:, :3] + weight * p_gait * specialist
    return refined


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if output.exists():
        parser.error(f"Output already exists: {output}")
    torch.set_num_threads(TORCH_THREADS)
    base = json.loads((BASE_ROUTES / "selection.json").read_text(encoding="utf-8"))
    raw, truth, people, _ = load_target_split(FIT_SUBJECTS)
    base_inputs = {name: development_predictions(BY_NAME[name], truth, people)
                   for name in {entry for route in base["routes"].values() for entry in route["weights"]}}
    uci = _read_partitions(SOURCE)["train"]
    uci_gait = uci.labels < 3
    source = [(uci.signals[uci_gait].transpose(0, 2, 1), uci.labels[uci_gait], uci.subjects[uci_gait]),
              realworld_source(), motion_sense()]
    coverage = [{"windows": len(a), "class_count": np.bincount(y).tolist(), "subject_count": int(np.unique(p).size)}
                for a, y, p in source]
    print(f"Gait training source coverage UCI, RealWorld, MotionSense: {coverage}", flush=True)
    picked, configurations, all_scores, combined = {}, {}, {}, []
    for i, mode in enumerate(CLEAN_CONDITIONS):
        x = gait_features(raw, mode)
        source_features = [(gait_features(a, mode), y) for a, y, _ in source]
        base_probability = sum(weight * base_inputs[name][:, i] for name, weight in base["routes"][mode]["weights"].items())
        all_oof = []
        for recipe in RECIPES:
            folds = np.empty((len(truth), 3), dtype=np.float32)
            for hold in FIT_SUBJECTS:
                fit = (people != hold) & (truth < 3)
                held = people == hold
                trained = fit_target(x[fit], truth[fit], source_features, recipe, BASE_SEED + hold)
                folds[held] = predict_features(x[held], trained)
            for weight in MIXES:
                probability = apply_expert(base_probability, folds, weight)
                by_person = [float((probability[people == p].argmax(1) == truth[people == p]).mean())
                             for p in FIT_SUBJECTS]
                gait_only = float((folds[truth < 3].argmax(1) == truth[truth < 3]).mean())
                all_oof.append((float(np.mean(by_person)), gait_only, recipe, weight, by_person, probability))
        ranked = sorted(all_oof, key=lambda row: (row[0], row[1], -row[3]), reverse=True)
        _, _, recipe, weight, _, probability = ranked[0]
        picked[mode] = fit_target(x[truth < 3], truth[truth < 3], source_features, recipe, BASE_SEED)
        configurations[mode] = {"recipe": recipe, "gait_weight": weight}
        all_scores[mode] = [{"mean_subject_accuracy": s, "gait_head_accuracy": ga, "recipe": r,
                             "gait_weight": w, "subject_accuracies": person}
                            for s, ga, r, w, person, _ in ranked]
        combined.append(probability)
        print(f"{mode}: {all_scores[mode][0]}", flush=True)
    output.mkdir(parents=True)
    checkpoint = output / "checkpoint.pt"
    torch.save(picked, checkpoint)
    np.savez_compressed(output / "oof.npz", probabilities=np.stack(combined, axis=1), targets=truth,
                        subjects=people, modes=CLEAN_CONDITIONS)
    write_json(output / "selection.json", {
        "fit_subjects": FIT_SUBJECTS, "gait_classes": ["WALKING", "WALKING_UPSTAIRS", "WALKING_DOWNSTAIRS"],
        "input_sources": dict(zip(("uci_train", "realworld_waist", "motionsense_gait"), coverage, strict=True)),
        "base_routes": str(BASE_ROUTES.relative_to(REPORTS)), "base_routes_sha256": sha256(BASE_ROUTES / "selection.json"),
        "checkpoint_sha256": sha256(checkpoint), "per_mode": configurations, "all_scores": all_scores,
        "method": "Only internal probabilities among the three locomotion classes can change.",
    })


if __name__ == "__main__":
    main()
