"""Select a dual-sensor gait expert invariant across phone and wearable training cohorts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from aps360_har.data import CLEAN_CONDITIONS, _read_partitions
from aps360_har.storage import write_json
from scripts.adapt_c192_usc import BASE_SEED, FIT_SUBJECTS, PROJECT, REPORTS, SOURCE, load_target_split
from scripts.adapt_usc_gait_expert import class_groups, motion_sense, realworld_source
from scripts.adapt_usc_stride import REALWORLD, accuracy, adjust_style, combine, stride_features
from scripts.evaluate_frozen_usc import sha256
from scripts.evaluate_usc_mode_ensemble import BY_NAME, development_predictions


OUTPUT = REPORTS / "usc-domain-gait-v1"
BASE = REPORTS / "usc-stride-routes-v1"
PAMAP2 = PROJECT / "data/pamap2/windows.npz"
RECIPES = {
    "balanced-replay": (0.0, False),
    "hard-cohort-replay": (0.0, True),
    "class-conditional-invariance": (0.25, True),
}


class ReverseGradient(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight):
        ctx.weight = weight
        return x.view_as(x)

    @staticmethod
    def backward(ctx, gradient):
        return -ctx.weight * gradient, None


class GaitNetwork(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(width, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(0.25),
                                     nn.Linear(128, 64), nn.GELU(), nn.Dropout(0.20))
        self.classifier = nn.Linear(64, 3)

    def forward(self, signal):
        return self.classifier(self.encoder(signal))


def sample_group(inputs, groups, rng, per_class):
    selected = [rows[torch.randint(len(rows), (per_class,), generator=rng)] for rows in groups]
    return inputs[torch.cat(selected)]


def train(domains, recipe, seed):
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    groups = [class_groups(labels) for _, labels in domains]
    raw = [torch.from_numpy(x) for x, _ in domains]
    means = torch.stack([value.mean(0) for value in raw])
    mean = means.mean(0)
    var = torch.stack([value.var(0, unbiased=False) for value in raw]).mean(0) + means.var(0, unbiased=False)
    std = var.sqrt().clamp_min(0.02)
    datasets = [((value - mean) / std).clamp(-9, 9) for value in raw]
    model = GaitNetwork(datasets[0].shape[1])
    discriminator = nn.Sequential(nn.Linear(67, 48), nn.GELU(), nn.Linear(48, len(domains)))
    optimizer = torch.optim.AdamW([*model.parameters(), *discriminator.parameters()], lr=0.0013, weight_decay=0.003)
    per_class = 20
    labels = torch.arange(3).repeat_interleave(per_class)
    participant_domains = torch.arange(len(domains)).repeat_interleave(len(labels))
    class_hint = F.one_hot(labels.repeat(len(domains)), num_classes=3)
    scale, hard = RECIPES[recipe]
    for step in range(280):
        if step == 200:
            optimizer.param_groups[0]["lr"] *= 0.35
        batches = [sample_group(x, i, rng, per_class) for x, i in zip(datasets, groups, strict=True)]
        x = torch.cat(batches)
        h = model.encoder(x)
        class_output = model.classifier(h).split(len(labels))
        losses = torch.stack([F.cross_entropy(scores, labels, label_smoothing=0.025) for scores in class_output])
        source_weight = (losses[1:].detach() / 0.45).softmax(0) if hard else 1 / (len(domains) - 1)
        objective = losses[0] + 0.9 * (source_weight * losses[1:]).sum()
        if scale:
            adversary = discriminator(torch.cat((ReverseGradient.apply(h, scale), class_hint), dim=1))
            objective += 0.35 * F.cross_entropy(adversary, participant_domains)
        optimizer.zero_grad(set_to_none=True)
        objective.backward()
        optimizer.step()
    return {"state": model.eval().state_dict(), "mean": mean, "std": std}


def predict(features, fitted):
    model = GaitNetwork(features.shape[1]).eval()
    model.load_state_dict(fitted["state"])
    x = (torch.from_numpy(features) - fitted["mean"]) / fitted["std"]
    with torch.inference_mode():
        return model(x.clamp(-9, 9)).softmax(1).numpy()


def load_sources(pamap):
    uci = _read_partitions(SOURCE)["train"]
    gait = uci.labels < 3
    with np.load(pamap, allow_pickle=False) as archive:
        gait_p = archive["targets"] < 3
        chest = archive["windows"][gait_p], archive["targets"][gait_p], archive["subjects"][gait_p]
    return {
        "uci_train": (uci.signals[gait].transpose(0, 2, 1), uci.labels[gait], uci.subjects[gait]),
        "realworld_waist": realworld_source(REALWORLD),
        "motionsense_pocket": motion_sense(),
        "pamap2_chest": chest,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pamap2", type=Path, default=PAMAP2)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--sensor-mode", choices=CLEAN_CONDITIONS, default="clean")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if output.exists():
        parser.error(f"Output already exists: {output}")
    torch.set_num_threads(3)
    raw, y, people, _ = load_target_split(FIT_SUBJECTS)
    mode = args.sensor_mode
    base_path = BASE / "selection.json"
    base = json.loads(base_path.read_text(encoding="utf-8"))
    baseline = sum(weight * development_predictions(BY_NAME[name], y, people)[:, BY_NAME[name].modes.index(mode)]
                   for name, weight in base["routes"][mode]["weights"].items())
    all_sources = load_sources(args.pamap2)
    metadata = {name: {"windows": len(labels), "people": np.unique(person).tolist(),
                       "per_class": np.bincount(labels).tolist()}
                for name, (_, labels, person) in all_sources.items()}
    print(f"Source coverage: {metadata}", flush=True)
    x = stride_features(raw, mode)
    gait = y < 3
    source_features = [(stride_features(window, mode), labels) for window, labels, _ in all_sources.values()]
    stress_views = ((0.8, 1.25, 0.91), (1.3, 0.8, 1.09), (1.0, 1.0, 0.81))
    stress_x = [stride_features(adjust_style(raw, *view), mode) for view in stress_views]
    candidates = []
    for key in RECIPES:
        nominal = np.empty((len(y), 3), dtype=np.float32)
        stress = np.empty((len(stress_x), len(y), 3), dtype=np.float32)
        for held in FIT_SUBJECTS:
            train_rows, dev_rows = (people != held) & gait, people == held
            fitted = train([(x[train_rows], y[train_rows]), *source_features], key, BASE_SEED + held)
            nominal[dev_rows] = predict(x[dev_rows], fitted)
            for i, perturbed in enumerate(stress_x):
                stress[i, dev_rows] = predict(perturbed[dev_rows], fitted)
        nominal_accuracy = accuracy(nominal[gait], y[gait], people[gait])
        stress_accuracy = float(np.mean([accuracy(p[gait], y[gait], people[gait]) for p in stress]))
        for pooling in ("arithmetic", "log"):
            for strength in (0.25, 0.5, 0.75):
                probability = combine(baseline, nominal, strength, pooling)
                score = accuracy(probability, y, people)
                candidates.append(({
                    "recipe": key, "pooling": pooling, "strength": strength, "nominal_gait_accuracy": nominal_accuracy,
                    "stress_gait_accuracy": stress_accuracy, "development_mean_subject_accuracy": score,
                    "selection_score": 0.9 * score + 0.1 * stress_accuracy,
                }, probability))
    candidates.sort(key=lambda pair: pair[0]["selection_score"], reverse=True)
    best, probabilities = candidates[0]
    fitted = train([(x[gait], y[gait]), *source_features], best["recipe"], BASE_SEED)
    output.mkdir(parents=True)
    state = output / "checkpoint.pt"
    torch.save(fitted, state)
    np.savez_compressed(output / "oof.npz", probabilities=probabilities[:, None], subjects=people, targets=y, modes=[mode])
    write_json(output / "selection.json", {
        "fit_subjects": FIT_SUBJECTS, "per_mode": {mode: best},
        "base_routes": BASE.name, "base_routes_sha256": sha256(base_path), "checkpoint_sha256": sha256(state),
        "source_coverage": metadata, "pamap2_prepared_sha256": sha256(args.pamap2),
        "source_placement": "Use chest and waist devices only through direction-invariant gait features.",
        "search": [entry for entry, _ in candidates],
    })
    print(best, flush=True)


if __name__ == "__main__":
    main()
