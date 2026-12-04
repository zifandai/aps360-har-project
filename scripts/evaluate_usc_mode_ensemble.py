"""Lock sensor routes on USC-HAD development predictions, then score held-out windows."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from importlib import import_module
from itertools import combinations
import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch

from aps360_har.calibration import StandingCalibration
from aps360_har.data import CLASS_NAMES, CLEAN_CONDITIONS, _MASKS
from aps360_har.frozen_evaluation import subject_interval
from aps360_har.local_app.inference import PREPROCESSING, CpuPredictor, Standardization
from aps360_har.metrics import classification_metrics
from aps360_har.storage import atomic_path, write_json
from aps360_har.training import configure_device, environment
from scripts.adapt_c192_usc import BASELINE, EXTERNAL, FIT_SUBJECTS, REPORTS, TEST_SUBJECTS, load_target_split
from scripts.adapt_c192_usc_replay import normalized_signal
from scripts.evaluate_frozen_usc import sha256


OUTPUT = REPORTS / "usc-sensor-routes-v1"


@dataclass(frozen=True)
class Candidate:
    name: str
    directory: str
    format: str
    development: str
    artifacts: tuple[str, ...] = ()
    modes: tuple[str, ...] = CLEAN_CONDITIONS

    @property
    def path(self):
        return REPORTS / self.directory


CANDIDATES = (
    Candidate("diverse-replay", "usc-diverse-source-replay-v1", "c192", "development-logits.npz"),
    Candidate("circular-replay", "usc-circular-walk-replay-v1", "c192", "development-logits.npz"),
    Candidate("masked-head", "usc-masked-head-candidate-v1", "masked-head", "robust-heads-oof.npz",
              ("robust-heads-fit1-3.pt", "robust_adapter.py", "head_robust.py", "head_pilot.py")),
    Candidate("engineered", "usc-engineered-candidate-v1", "engineered", "oof.npz",
              ("candidate.npz", "feat_augmented.py", "feat_pilot.py")),
    Candidate("compact-fcn", "usc-compact-fcn-candidate-v1", "compact-fcn", "aps360_usc_fcn_dev123.npz",
              ("aps360_usc_fcn_dev123.pt", "aps360_c192_usc_fcn_oof_bank.py",
               "aps360_c192_usc_dev_subjects_only_fcn.py")),
)
ADDITIONAL_CANDIDATES = (
    Candidate("gait-expert", "usc-gait-expert-v1", "gait-expert", "oof.npz", ("checkpoint.pt", "selection.json")),
    Candidate("stride-specialist", "usc-stride-specialist-v1", "stride-specialist", "oof.npz",
              ("checkpoint.pt", "selection.json")),
    Candidate("domain-gait", "usc-domain-gait-v1", "domain-gait", "oof.npz",
              ("checkpoint.pt", "selection.json"), ("clean",)),
    Candidate("domain-gait-acc", "usc-domain-gait-acc-v1", "domain-gait", "oof.npz",
              ("checkpoint.pt", "selection.json"), ("acc_only",)),
    Candidate("domain-gait-gyro", "usc-domain-gait-gyro-v1", "domain-gait", "oof.npz",
              ("checkpoint.pt", "selection.json"), ("gyro_only",)),
    Candidate("confidence-gait", "usc-confidence-gait-v1", "confidence-gait", "oof.npz",
              ("checkpoint.pt", "selection.json"), ("clean",)),
    Candidate("device-style", "usc-device-style-candidate-v1", "device-style", "style-dev-oof.npz",
              ("style-fit1-3.pt", "device_style.py", "head_pilot.py")),
    Candidate("canonical-fcn", "usc-canonical-fcn-candidate-v1", "canonical-fcn",
              "aps360_usc_canonical_source_dev123.npz",
              ("aps360_usc_canonical_source_dev123_safe.pt", "aps360_usc_canonical_source_fcn.py"), ("clean",)),
    Candidate("compact-fcn-seed43", "usc-compact-fcn-seed43-v1", "compact-fcn", "aps360_usc_fcn_dev123.npz",
              ("aps360_usc_fcn_dev123.pt", "aps360_c192_usc_fcn_oof_bank.py",
               "aps360_c192_usc_dev_subjects_only_fcn.py")),
    Candidate("phase-shifted-head", "usc-masked-head-candidate-v1", "phase-head", "gravity-tta-dev-oof.npz",
              ("robust-heads-fit1-3.pt", "gravity_tta.py", "gravity-tta-dev.json", "head_robust.py", "head_pilot.py")),
)
BY_NAME = {entry.name: entry for entry in (*CANDIDATES, *ADDITIONAL_CANDIDATES)}


def softmax(logits):
    shifted = logits.astype(np.float64) - np.max(logits, axis=-1, keepdims=True)
    exponent = np.exp(shifted)
    return exponent / exponent.sum(axis=-1, keepdims=True)


def selection(candidate):
    return json.loads((candidate.path / "selection.json").read_text(encoding="utf-8"))


def candidate_artifacts(candidate):
    files = [candidate.development, *candidate.artifacts]
    if candidate.format == "c192":
        selected = selection(candidate)
        files.extend(("selection.json", "calibration-profile.json"))
        for item in selected["checkpoints"].values():
            if sha256(candidate.path / item["file"]) != item["sha256"]:
                raise ValueError(f"Unexpected source checkpoint: {candidate.name}")
            files.append(item["file"])
    return {name: sha256(candidate.path / name) for name in files}


def development_predictions(candidate, labels, people):
    with np.load(candidate.path / candidate.development, allow_pickle=False) as data:
        label_key = "targets" if "targets" in data else "labels"
        if not np.array_equal(data[label_key], labels) or not np.array_equal(data["subjects"], people):
            raise ValueError(f"Mismatched development rows: {candidate.name}")
        if "modes" in data and tuple(data["modes"]) != candidate.modes:
            raise ValueError(f"Mismatched sensor order: {candidate.name}")
        class_key = "class_names" if "class_names" in data else "classes"
        if class_key in data and tuple(data[class_key]) != CLASS_NAMES:
            raise ValueError(f"Mismatched class order: {candidate.name}")
        if candidate.format == "c192":
            chosen = selection(candidate)
            if tuple(chosen["development_scores_mode_order"]) != CLEAN_CONDITIONS:
                raise ValueError(f"Mismatched C192 modes: {candidate.name}")
            logits = np.stack([data[chosen["selected_by_mode"][mode]][:, i]
                               for i, mode in enumerate(CLEAN_CONDITIONS)], axis=1)
            values = softmax(logits)
        elif "probabilities" in data:
            values = data["probabilities"].astype(np.float64)
        else:
            values = softmax(data["logits"])
        if values.ndim == 2 and len(candidate.modes) == 1:
            values = values[:, None]
    if (values.shape != (len(labels), len(candidate.modes), len(CLASS_NAMES))
        or not np.isfinite(values).all() or (values < 0).any()
        or not np.allclose(values.sum(axis=2), 1, atol=1e-6)):
        raise ValueError(f"Invalid held-person prediction probabilities: {candidate.name}")
    return values


def select_routes(output, names, clean_names=None):
    if output.exists():
        raise FileExistsError(output)
    _, labels, people, _ = load_target_split(FIT_SUBJECTS)
    candidates = tuple(BY_NAME[name] for name in names)
    development = {c.name: development_predictions(c, labels, people) for c in candidates}
    scores = {}
    for mode in CLEAN_CONDITIONS:
        mode_names = clean_names if mode == "clean" and clean_names else names
        eligible = {name: development[name][:, BY_NAME[name].modes.index(mode)] for name in mode_names
                    if mode in BY_NAME[name].modes}
        if not eligible:
            raise ValueError(f"No development candidate provides predictions for {mode}.")
        choices = [{name: 1.0} for name in eligible]
        choices.extend({a: ratio, b: 1 - ratio} for a, b in combinations(eligible, 2) for ratio in (1 / 3, 0.5, 2 / 3))
        rows = []
        for route in choices:
            probability = sum(weight * eligible[name] for name, weight in route.items())
            predicted = probability.argmax(axis=1)
            correct = predicted == labels
            accuracies = {str(p): float(correct[people == p].mean()) for p in FIT_SUBJECTS}
            stats = classification_metrics(labels, predicted, people)
            rows.append({
                "weights": route, "accuracy_by_subject": accuracies,
                "mean_subject_accuracy": float(np.mean(list(accuracies.values()))),
                "pooled_accuracy": stats["accuracy"], "macro_f1": stats["macro_f1"],
            })
        scores[mode] = sorted(rows, key=lambda row: (
            row["mean_subject_accuracy"], row["macro_f1"], -len(row["weights"]),
        ), reverse=True)
    options = {
        "protocol": "Only USC-HAD subjects 1–3 held-person development predictions determine routes.",
        "fit_subjects": FIT_SUBJECTS, "test_subjects": TEST_SUBJECTS, "development_windows": len(labels),
        "prepared_data_sha256": sha256(EXTERNAL), "preprocessing_sha256": sha256(PREPROCESSING),
        "candidate_inputs": {c.name: candidate_artifacts(c) for c in candidates},
        "selection_rule": "Maximize mean of equally weighted subject accuracies per sensor mode; "
                          "break ties with pooled macro F1 and fewer constituent models.",
        "ensemble_policy": "Single model or pair with development weights 1/3, 1/2 or 2/3.",
        "clean_candidate_subset": list(clean_names) if clean_names else None,
        "routes": {mode: scores[mode][0] for mode in CLEAN_CONDITIONS},
        "mode_candidates": scores,
    }
    output.mkdir(parents=True)
    write_json(output / "selection.json", options)
    print(json.dumps(options["routes"], indent=2), flush=True)


def runner(candidate, device, preprocessing):
    def c192():
        selected = selection(candidate)
        calibrated = StandingCalibration.load(candidate.path / "calibration-profile.json")
        if calibrated.preprocessing_sha256 != preprocessing.sha256:
            raise ValueError("Incompatible C192 source replay calibration.")
        mean, std = [torch.as_tensor(v, device=device, dtype=torch.float32) for v in (preprocessing.mean, preprocessing.std)]
        models = {}

        def predict(raw, mode):
            key = selected["selected_by_mode"][mode]
            if key not in models:
                definition = selected["checkpoints"][key]
                model = CpuPredictor.load(candidate.path / definition["file"], expected_sha256=definition["sha256"])
                if model.preprocessing_sha256 != preprocessing.sha256:
                    raise ValueError("Incompatible C192 source replay checkpoint.")
                models[key] = model.model.to(device)
            x = torch.as_tensor(calibrated.apply(raw), device=device, dtype=torch.float32)
            logits = []
            with torch.inference_mode():
                for batch in x.split(256):
                    mask = torch.tensor(_MASKS[mode], device=device, dtype=torch.bool).expand(len(batch), -1)
                    logits.append(models[key](normalized_signal(batch, mean, std, mask), mask).cpu().numpy())
            return softmax(np.concatenate(logits))

        return predict

    if candidate.format == "c192":
        return c192()
    if candidate.format in ("gait-expert", "stride-specialist", "domain-gait", "confidence-gait"):
        from scripts.adapt_usc_gait_expert import apply_expert, gait_features, predict_features

        selected = selection(candidate)
        base_path = REPORTS / selected["base_routes"] / "selection.json"
        weight_file = candidate.path / "checkpoint.pt"
        if (sha256(base_path) != selected["base_routes_sha256"]
            or sha256(weight_file) != selected["checkpoint_sha256"]):
            raise ValueError("Changed gait specialist artifacts.")
        base_routes = json.loads(base_path.read_text(encoding="utf-8"))
        base_sources = {}
        fit = torch.load(weight_file, weights_only=True, map_location="cpu")
        if candidate.format in ("stride-specialist", "domain-gait", "confidence-gait"):
            from scripts.adapt_usc_stride import combine, stride_features

            extract = stride_features

            def adjust(base, gait, recipe):
                return combine(base, gait, recipe["strength"], recipe["pooling"])
        else:
            extract = gait_features

            def adjust(base, gait, recipe):
                return apply_expert(base, gait, recipe["gait_weight"])

        if candidate.format == "confidence-gait":
            from scripts.adapt_usc_confidence_gait import mixture, predict_candidate as predict_head

            fit = {"clean": fit}

            def adjust(base, gait, recipe):
                return mixture(base, gait, recipe["strength"], recipe["threshold"])
        elif candidate.format == "domain-gait":
            from scripts.adapt_usc_domain_gait import predict as predict_head

            fit = {candidate.modes[0]: fit}
        else:
            predict_head = predict_features

        def predict(raw, mode):
            probabilities = []
            for name, weight in base_routes["routes"][mode]["weights"].items():
                if name not in base_sources:
                    child = BY_NAME[name]
                    if candidate_artifacts(child) != base_routes["candidate_inputs"][name]:
                        raise ValueError(f"Changed underlying gait specialist source: {name}")
                    base_sources[name] = runner(child, device, preprocessing)
                probabilities.append(weight * base_sources[name](raw, mode))
            gait = predict_head(extract(raw, mode), fit[mode])
            return adjust(sum(probabilities), gait, selected["per_mode"][mode])

        return predict
    sys.path.insert(0, str(candidate.path))
    try:
        if candidate.format == "masked-head":
            load = import_module("robust_adapter").load_candidate
            predict = load(candidate.path / "robust-heads-fit1-3.pt", device=device)
            return lambda raw, mode: softmax(predict(raw)[:, CLEAN_CONDITIONS.index(mode)])
        if candidate.format == "phase-head":
            load = import_module("gravity_tta").load_candidate
            predict = load(device=device)
            return lambda raw, mode: softmax(predict(raw)[:, CLEAN_CONDITIONS.index(mode)])
        if candidate.format == "device-style":
            load = import_module("device_style").load_candidate
            predict = load(candidate.path / "style-fit1-3.pt", device=device)

            def predict_mode(raw, mode):
                i = CLEAN_CONDITIONS.index(mode)
                sections = (raw[start:start + 256] for start in range(0, len(raw), 256))
                return softmax(np.concatenate([predict(block)[:, i] for block in sections], axis=0))

            return predict_mode
        if candidate.format == "engineered":
            predict = import_module("feat_augmented").predict_export
            return lambda raw, mode: predict(candidate.path / "candidate.npz", raw, mode)
        if candidate.format == "compact-fcn":
            module = import_module("aps360_c192_usc_fcn_oof_bank")
            fitted = module.load_candidate(candidate.path / "aps360_usc_fcn_dev123.pt", device=device)
            mode_index = {mode: i for i, mode in enumerate(CLEAN_CONDITIONS)}
            return lambda raw, mode: softmax(module.predict_raw(fitted, raw)[:, mode_index[mode]])
        if candidate.format == "canonical-fcn":
            module = import_module("aps360_usc_canonical_source_fcn")
            fitted = module.load_candidate(candidate.path / "aps360_usc_canonical_source_dev123_safe.pt", device=device)
            return lambda raw, mode: softmax(module.predict_raw(fitted, raw))
    finally:
        sys.path.remove(str(candidate.path))
    raise ValueError(f"Unexpected model format: {candidate.format}")


def evaluate(output, device):
    metrics_path = output / "metrics.json"
    if metrics_path.exists():
        raise FileExistsError(metrics_path)
    locked = json.loads((output / "selection.json").read_text(encoding="utf-8"))
    baseline = json.loads((BASELINE / "metrics.json").read_text(encoding="utf-8"))
    preprocessing = Standardization.load(PREPROCESSING)
    if (tuple(locked["test_subjects"]) != TEST_SUBJECTS or tuple(locked["fit_subjects"]) != FIT_SUBJECTS
        or sha256(EXTERNAL) != locked["prepared_data_sha256"]
        or preprocessing.sha256 != locked["preprocessing_sha256"]):
        raise ValueError("Evaluation inputs do not match the development lock.")
    needed = {name for route in locked["routes"].values() for name in route["weights"]}
    sources = {}
    for name in sorted(needed):
        candidate = BY_NAME[name]
        if candidate_artifacts(candidate) != locked["candidate_inputs"][name]:
            raise ValueError(f"Changed model artifact: {name}")
        sources[name] = runner(candidate, device, preprocessing)

    raw, truth, people, provenance = load_target_split(TEST_SUBJECTS, with_provenance=True)
    if len(raw) != baseline["window_count"]:
        raise ValueError("Test population differs from prior fixed benchmark.")
    predictions = output / "predictions.csv"
    all_stats = {}
    with atomic_path(predictions) as pending, pending.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("condition", "subject_id", "source_mat", "trial_id", "start_sample_100hz",
                         "label", "prediction", "score"))
        for mode in CLEAN_CONDITIONS:
            probability = np.zeros((len(raw), len(CLASS_NAMES)), dtype=np.float64)
            active = np.repeat(np.asarray(_MASKS[mode], dtype=bool), 3)
            for name, weight in locked["routes"][mode]["weights"].items():
                if not active.all():
                    masked = raw[:64].copy()
                    masked[:, :, ~active] = 123.5
                    if not np.allclose(sources[name](masked, mode), sources[name](raw[:64], mode), atol=2e-6):
                        raise ValueError(f"Inactive sensor leaks into {name} / {mode}.")
                probability += weight * sources[name](raw, mode)
            if not np.isfinite(probability).all() or not np.allclose(probability.sum(axis=1), 1, atol=1e-6):
                raise ValueError(f"Invalid held-out probabilities in {mode}.")
            predicted = probability.argmax(axis=1)
            stats = classification_metrics(truth, predicted, people)
            all_stats[mode] = {**stats, "subject_bootstrap_macro_f1_ci95": subject_interval(stats),
                               "correct": int((truth == predicted).sum())}
            writer.writerows((mode, *row, CLASS_NAMES[label], CLASS_NAMES[guess], f"{score:.8f}")
                             for row, label, guess, score in zip(provenance, truth, predicted, probability.max(1), strict=True))
    write_json(metrics_path, {
        "selection_sha256": sha256(output / "selection.json"), "predictions_sha256": sha256(predictions),
        "test_subjects": TEST_SUBJECTS, "window_count": len(raw), "class_names": CLASS_NAMES,
        "prepared_data_sha256": locked["prepared_data_sha256"], "conditions": all_stats,
        "dual_sensor_accuracy_target": 0.90,
        "dual_sensor_target_met": all_stats["clean"]["accuracy"] >= 0.90,
        "environment": environment(device),
    })
    for mode, stats in all_stats.items():
        print(f"{mode}: {stats['correct']}/{len(raw)} {stats['accuracy']:.2%}, F1 {stats['macro_f1']:.2%}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("select", "evaluate"), required=True)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--candidates", choices=tuple(BY_NAME), nargs="+", default=tuple(c.name for c in CANDIDATES))
    parser.add_argument("--clean-candidates", choices=tuple(BY_NAME), nargs="+", help="Dedicated dual-sensor comparison subset.")
    args = parser.parse_args()
    if args.stage == "select":
        if args.clean_candidates and not set(args.clean_candidates).issubset(args.candidates):
            parser.error("The dual-sensor subset must be included in --candidates.")
        select_routes(args.output_dir, tuple(dict.fromkeys(args.candidates)),
                      tuple(dict.fromkeys(args.clean_candidates or ())))
    else:
        evaluate(args.output_dir, configure_device(args.device))


if __name__ == "__main__":
    main()
