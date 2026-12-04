"""Validate confidence-weighted gait fusion under fixed amplitude and cadence shifts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from aps360_har.storage import write_json
from scripts.adapt_c192_usc import BASE_SEED, FIT_SUBJECTS, REPORTS, load_target_split
from scripts.adapt_usc_domain_gait import BASE, PAMAP2, load_sources, predict, train
from scripts.adapt_usc_gait_expert import fit_target, predict_features
from scripts.adapt_usc_stride import accuracy, adjust_style, stride_features
from scripts.evaluate_frozen_usc import sha256
from scripts.evaluate_usc_mode_ensemble import BY_NAME, development_predictions


OUTPUT = REPORTS / "usc-confidence-gait-v1"
MODELS = ("class-conditional-invariance", "balanced-replay")
STRESS = ((0.8, 1.25, 0.91), (1.3, 0.8, 1.09), (1.0, 1.0, 0.81))


def mixture(base, head, strength, threshold):
    if threshold is None:
        weight = strength
    else:
        confidence = head.max(axis=1, keepdims=True)
        weight = 0.25 + (strength - 0.25) / (1 + np.exp(-18 * (confidence - threshold)))
    output = base.copy()
    gait = base[:, :3]
    output[:, :3] = (1 - weight) * gait + weight * gait.sum(1, keepdims=True) * head
    return output


def predict_candidate(features, fitted):
    return np.mean([predict(features, weights) for weights in fitted.values()], axis=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if output.exists():
        parser.error(f"Output already exists: {output}")
    torch.set_num_threads(3)
    raw, labels, people, _ = load_target_split(FIT_SUBJECTS)
    gait = labels < 3
    base_file = BASE / "selection.json"
    base = json.loads(base_file.read_text(encoding="utf-8"))
    reference = sum(weight * development_predictions(BY_NAME[name], labels, people)[:, 0]
                    for name, weight in base["routes"]["clean"]["weights"].items())
    native = stride_features(raw, "clean")
    views = [stride_features(adjust_style(raw[gait], *case), "clean") for case in STRESS]
    source = [(stride_features(window, "clean"), targets) for window, targets, _ in load_sources(PAMAP2).values()]
    nominal = {recipe: np.empty((len(raw), 3), dtype=np.float32) for recipe in MODELS}
    stress = {recipe: np.empty((len(views), gait.sum(), 3), dtype=np.float32) for recipe in MODELS}
    proxy = np.empty_like(stress[MODELS[0]])
    for held in FIT_SUBJECTS:
        fit, full_eval = gait & (people != held), people == held
        stress_eval = people[gait] == held
        anchor = fit_target(native[fit], labels[fit], [], "matched-usc", BASE_SEED + held)
        for i, view in enumerate(views):
            proxy[i, stress_eval] = predict_features(view[stress_eval], anchor)
        for recipe in MODELS:
            weights = train([(native[fit], labels[fit]), *source], recipe, BASE_SEED + held)
            nominal[recipe][full_eval] = predict(native[full_eval], weights)
            for i, view in enumerate(views):
                stress[recipe][i, stress_eval] = predict(view[stress_eval], weights)

    strategies = [(0.25, None), (0.5, None)]
    strategies.extend((weight, threshold) for weight in (0.55, 0.70, 0.85) for threshold in (0.60, 0.75, 0.90))
    candidates = []
    for recipes in ((MODELS[0],), MODELS):
        usual_head = np.mean([nominal[recipe] for recipe in recipes], axis=0)
        stress_head = np.mean([stress[recipe] for recipe in recipes], axis=0)
        for strength, threshold in strategies:
            full = mixture(reference, usual_head, strength, threshold)
            perturbed = [mixture(anchor, other, strength, threshold)
                         for anchor, other in zip(proxy, stress_head, strict=True)]
            valid_accuracy = accuracy(full, labels, people)
            stress_accuracy = float(np.mean([accuracy(prediction, labels[gait], people[gait])
                                             for prediction in perturbed]))
            candidates.append(({
                "recipes": recipes, "strength": strength, "threshold": threshold,
                "development_mean_subject_accuracy": valid_accuracy,
                "stress_gait_accuracy_against_stride_proxy": stress_accuracy,
                "score": 0.60 * valid_accuracy + 0.40 * stress_accuracy,
            }, full))

    # Keep the entire native task within one percentage point of the stride baseline.
    baseline_accuracy = accuracy(reference, labels, people)
    candidates.sort(key=lambda item: (
        item[0]["development_mean_subject_accuracy"] >= baseline_accuracy - 0.01, item[0]["score"],
    ), reverse=True)
    selected, probability = candidates[0]
    if selected["development_mean_subject_accuracy"] < baseline_accuracy - 0.01:
        raise RuntimeError("No confidence-routing recipe passed the native development tolerance.")
    final_training = [(native[gait], labels[gait]), *source]
    final = {recipe: train(final_training, recipe, BASE_SEED) for recipe in selected["recipes"]}
    output.mkdir(parents=True)
    weight_file = output / "checkpoint.pt"
    torch.save(final, weight_file)
    np.savez_compressed(output / "oof.npz", probabilities=probability[:, None], subjects=people,
                        targets=labels, modes=["clean"])
    write_json(output / "selection.json", {
        "fit_subjects": FIT_SUBJECTS, "source_data_pamap2_sha256": sha256(PAMAP2),
        "base_routes": BASE.name, "base_routes_sha256": sha256(base_file),
        "checkpoint_sha256": sha256(weight_file), "per_mode": {"clean": selected},
        "baseline_native_accuracy": baseline_accuracy, "native_tolerance_pp": 1.0,
        "stress_views": STRESS, "search": [row for row, _ in candidates],
        "stress_proxy": "Use the USC-only stride head as a conditional gait route under simulated shifts.",
    })
    print(selected, flush=True)


if __name__ == "__main__":
    main()
