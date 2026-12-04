"""Train a gait specialist using direction-invariant stride and sensor-coupling features."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from aps360_har.data import CLEAN_CONDITIONS, _read_partitions
from aps360_har.storage import write_json
from scripts.adapt_c192_usc import BASE_SEED, FIT_SUBJECTS, REPORTS, SOURCE, load_target_split
from scripts.adapt_usc_gait_expert import fit_target, gait_features, motion_sense, predict_features, realworld_source
from scripts.evaluate_frozen_usc import sha256
from scripts.evaluate_usc_mode_ensemble import BY_NAME, development_predictions


OUTPUT = REPORTS / "usc-stride-specialist-v1"
BASE = REPORTS / "usc-sensor-routes-v2"
RECIPES = ("matched-usc", "waist-sources", "pocket-and-waist-sources", "source-heavy")
REALWORLD = tuple(range(1, 14))


def stride_features(raw, mode):
    """Describe timing and coupling after removing the arbitrary horizontal heading."""
    features = [gait_features(raw, mode)]
    fields = []
    if mode != "gyro_only":
        acceleration = raw[:, :, :3].astype(np.float64)
        average = acceleration.mean(1, keepdims=True)
        vertical = average / np.maximum(np.linalg.norm(average, axis=2, keepdims=True), 1e-6)
        acceleration -= average
        down = (acceleration * vertical).sum(2, keepdims=True)
        horizontal = acceleration - down * vertical
        fields.extend((acceleration, horizontal, down))
    if mode != "acc_only":
        gyro = raw[:, :, 3:].astype(np.float64)
        gyro -= gyro.mean(1, keepdims=True)
        fields.append(gyro)
    if mode == "clean":
        lateral_rotation = np.cross(gyro, vertical)
        hor_scale = np.sqrt((horizontal ** 2).sum(2).mean(1)).clip(1e-6)
        rot_scale = np.sqrt((lateral_rotation ** 2).sum(2).mean(1)).clip(1e-6)
        unit_a = horizontal / hor_scale[:, None, None]
        unit_rot = lateral_rotation / rot_scale[:, None, None]
        cross = []
        for lag in (-30, -20, -12, -8, -4, 0, 4, 8, 12, 20, 30):
            if lag < 0:
                paired = unit_a[:, :lag] * unit_rot[:, -lag:]
            elif lag > 0:
                paired = unit_a[:, lag:] * unit_rot[:, :-lag]
            else:
                paired = unit_a * unit_rot
            cross.append(paired.sum(2).mean(1))
        features.append(np.stack(cross, axis=1))
        fields.append(lateral_rotation)

    for field in fields:
        covariance = field.transpose(0, 2, 1) @ field
        shape = np.linalg.eigvalsh(covariance).clip(0)
        features.append(shape / shape.sum(1, keepdims=True).clip(1e-8))
        power = (field ** 2).sum(2)
        features.append(np.quantile(power / power.mean(1, keepdims=True).clip(1e-8),
                                    [0.1, 0.5, 0.9, 0.98], axis=1).T)
        # Vector autocorrelation is invariant to rotation and preserves sequential waveform shape.
        period = range(12, 69)
        correlation = np.stack([(field[:, lag:] * field[:, :-lag]).sum(2).mean(1)
                                 for lag in period], axis=1)
        correlation /= power.mean(1, keepdims=True).clip(1e-8)
        regions = (slice(0, 9), slice(9, 19), slice(19, 31), slice(31, 44), slice(44, None))
        features.append(np.stack([correlation[:, region].max(1) for region in regions], axis=1))
        frequency = np.fft.rfftfreq(256, d=0.02)
        projected = np.fft.rfft(field * np.hanning(field.shape[1])[None, :, None], n=256, axis=1)
        power = (np.abs(projected) ** 2).sum(2)
        cadence = frequency[(frequency >= .78) & (frequency < 4.3)][
            power[:, (frequency >= .78) & (frequency < 4.3)].argmax(1)]
        relative = frequency[None, :] / cadence[:, None]
        available = power.sum(1).clip(1e-8)
        features.append(np.stack([(power * ((relative >= low) & (relative < high))).sum(1) / available
                                  for low, high in ((.40, .75), (.75, 1.25), (1.25, 1.7), (1.7, 2.3),
                                                    (2.3, 3.3), (3.3, 5), (5, 8))], axis=1))
    return np.concatenate(features, axis=1).astype(np.float32)


def adjust_style(raw, acceleration_gain, gyro_gain, rate):
    center = raw[:, :, :3].mean(1, keepdims=True)
    acceleration = center + (raw[:, :, :3] - center) * acceleration_gain
    values = np.concatenate((acceleration, raw[:, :, 3:] * gyro_gain), axis=2)
    positions = ((np.arange(128) - 63.5) * rate + 63.5).clip(0, 127)
    lower = positions.astype(int)
    upper = (lower + 1).clip(max=127)
    return values[:, lower] + (positions - lower)[None, :, None] * (values[:, upper] - values[:, lower])


def combine(base, specialist, strength, pooled):
    output = base.copy()
    gait = base[:, :3]
    population = gait.sum(1, keepdims=True)
    if pooled == "arithmetic":
        output[:, :3] = (1 - strength) * gait + strength * population * specialist
    elif pooled == "log":
        ratio = (1 - strength) * np.log(gait.clip(1e-7)) + strength * np.log(specialist.clip(1e-7))
        scores = np.exp(ratio - ratio.max(1, keepdims=True))
        output[:, :3] = population * scores / scores.sum(1, keepdims=True)
    else:
        raise ValueError(f"Unknown gait probability pooling: {pooled}")
    return output


def accuracy(probability, labels, people):
    predicted = probability.argmax(1)
    return float(np.mean([(predicted[people == p] == labels[people == p]).mean() for p in FIT_SUBJECTS]))


def make_development(raw, labels, people, sources, mode, base_probability):
    x = stride_features(raw, mode)
    source_x = [(stride_features(windows, mode), target) for windows, target, _ in sources]
    # The two stress probes vary amplitude and cadence coherently and preserve sample alignment.
    stress = [stride_features(adjust_style(raw, *style), mode)
              for style in ((0.72, 1.38, 0.88), (1.38, 0.72, 1.12))]
    motions = labels < 3
    rows = []
    for recipe in RECIPES:
        oof = np.empty((len(raw), 3), dtype=np.float32)
        stress_votes = np.empty((len(stress), len(raw), 3), dtype=np.float32)
        for held in FIT_SUBJECTS:
            train, evaluation = (people != held) & motions, people == held
            weights = fit_target(x[train], labels[train], source_x, recipe, BASE_SEED + held)
            oof[evaluation] = predict_features(x[evaluation], weights)
            for i, view in enumerate(stress):
                stress_votes[i, evaluation] = predict_features(view[evaluation], weights)
        stress_accuracy = float(np.mean([accuracy(p[motions], labels[motions], people[motions])
                                         for p in stress_votes]))
        gait_accuracy = accuracy(oof[motions], labels[motions], people[motions])
        for pooling in ("arithmetic", "log"):
            for strength in (0.25, 0.5, 0.75):
                probability = combine(base_probability, oof, strength, pooling)
                rows.append(({
                    "recipe": recipe, "pooling": pooling, "strength": strength,
                    "mean_subject_accuracy": accuracy(probability, labels, people),
                    "standalone_gait_accuracy": gait_accuracy, "held_subject_stress_gait_accuracy": stress_accuracy,
                }, probability))
    rows.sort(key=lambda pair: (pair[0]["mean_subject_accuracy"],
                                pair[0]["held_subject_stress_gait_accuracy"], -pair[0]["strength"]), reverse=True)
    best, probability = rows[0]
    weights = fit_target(x[motions], labels[motions], source_x, best["recipe"], BASE_SEED)
    return weights, probability, [entry for entry, _ in rows]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if output.exists():
        parser.error(f"Output exists: {output}")
    torch.set_num_threads(3)
    raw, labels, people, _ = load_target_split(FIT_SUBJECTS)
    base_path = BASE / "selection.json"
    base = json.loads(base_path.read_text(encoding="utf-8"))
    names = {name for route in base["routes"].values() for name in route["weights"]}
    inputs = {name: development_predictions(BY_NAME[name], labels, people) for name in names}
    uci = _read_partitions(SOURCE)["train"]
    motion = uci.labels < 3
    sources = [(uci.signals[motion].transpose(0, 2, 1), uci.labels[motion], uci.subjects[motion]),
               realworld_source(REALWORLD), motion_sense()]
    coverage = {name: {"participants": sorted(set(person.tolist())), "windows": len(window),
                       "per_class": np.bincount(label).tolist()}
                for name, (window, label, person) in zip(("uci_train", "realworld_waist", "motionsense"), sources, strict=True)}
    print(coverage, flush=True)
    models, recipes, oof = {}, {}, []
    for i, mode in enumerate(CLEAN_CONDITIONS):
        baseline = sum(inputs[name][:, i] * weight for name, weight in base["routes"][mode]["weights"].items())
        weights, probability, search = make_development(raw, labels, people, sources, mode, baseline)
        models[mode], recipes[mode] = weights, search
        oof.append(probability)
        print(mode, search[0], flush=True)
    output.mkdir(parents=True)
    artifact = output / "checkpoint.pt"
    torch.save(models, artifact)
    np.savez_compressed(output / "oof.npz", probabilities=np.stack(oof, axis=1), subjects=people, targets=labels,
                        modes=CLEAN_CONDITIONS)
    write_json(output / "selection.json", {
        "fit_subjects": FIT_SUBJECTS, "source_coverage": coverage, "source_replay": "Labeled cohort data, gait only.",
        "base_routes": BASE.name, "base_routes_sha256": sha256(base_path), "checkpoint_sha256": sha256(artifact),
        "per_mode": {name: rows[0] for name, rows in recipes.items()}, "search": recipes,
        "selection": "Mean accuracy across development participants, then gait accuracy under paired scale and cadence stress.",
    })


if __name__ == "__main__":
    main()
