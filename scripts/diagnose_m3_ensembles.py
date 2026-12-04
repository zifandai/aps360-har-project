"""Evaluate fixed equal-weight M3 ensembles on validation without training.

All checkpoints, the UCI archive, and preprocessing statistics are read-only.
Only a new diagnostics JSON is created; existing output files are never replaced.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import io
import json
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, stdev
import zipfile

import numpy as np
import torch

from aps360_har import data, training
from aps360_har.metrics import classification_metrics
from aps360_har.models import build_model


CONDITIONS = ("clean", "acc_only", "gyro_only")
SEEDS = (42, 43, 44)
MODELS = ("B0", "D192", "F192", "C192")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validation_partition(project: Path) -> tuple[data.HARPartition, dict]:
    archive_path = project / "data" / "uci_har.zip"
    metadata_path = project / "data" / "uci_har" / "preprocessing.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    archive_hash = sha256(archive_path)
    if archive_hash != data.UCI_HAR_SHA256:
        raise ValueError("The UCI archive does not match the fixed experiment data.")
    with zipfile.ZipFile(archive_path) as outer:
        raw_inner = outer.read("UCI HAR Dataset.zip")
    inner_hash = hashlib.sha256(raw_inner).hexdigest()
    if inner_hash != data.UCI_HAR_INNER_SHA256:
        raise ValueError("The inner UCI archive does not match the fixed data.")
    # Read the official training partition only; never load the test signals.
    with zipfile.ZipFile(io.BytesIO(raw_inner)) as archive:
        official_train = data._read_official_split(archive, "train", 7352)
    partition = data._filter_subjects(official_train, (5, 15, 21, 29))
    statistics = metadata["standardization"]
    if statistics["fit_split"] != "train":
        raise ValueError("Preprocessing statistics must be fitted on training subjects.")
    channel_mean = np.asarray(statistics["mean"], dtype=np.float64)
    channel_std = np.asarray(statistics["std"], dtype=np.float64)
    if channel_mean.shape != (6,) or channel_std.shape != (6,) or np.any(channel_std <= 0):
        raise ValueError("Invalid standardization statistics.")
    if not np.isfinite(channel_mean).all() or not np.isfinite(channel_std).all():
        raise ValueError("Non-finite standardization statistics.")
    normalized = (partition.signals - channel_mean[None, :, None]) / channel_std[None, :, None]
    partition = data.HARPartition(
        normalized.astype(np.float32), partition.labels, partition.subjects,
        partition.source_split, partition.source_rows,
    )
    if len(partition.labels) != 1382 or tuple(np.unique(partition.subjects)) != (5, 15, 21, 29):
        raise ValueError("Unexpected validation partition.")
    provenance = {
        "archive": {"path": str(archive_path), "sha256": archive_hash},
        "inner_archive_sha256": inner_hash,
        "preprocessing": {"path": str(metadata_path), "sha256": sha256(metadata_path)},
        "standardization_fit_split": "train",
        "validation_subjects": [5, 15, 21, 29],
        "validation_windows": len(partition.labels),
    }
    return partition, provenance


def checkpoint_directory(project: Path, name: str, seed: int) -> Path:
    if name == "B0":
        return project / "runs" / "m3" / "aug" / str(seed) / "uci-v1"
    return project / "experiments" / "m3" / name / "runs" / "aug" / str(seed) / "m3-structure-v2"


def scores_from_probabilities(labels: np.ndarray, probabilities: dict[str, np.ndarray]) -> dict[str, float]:
    scores = {
        condition: 100 * classification_metrics(labels, probabilities[condition].argmax(axis=1))["macro_f1"]
        for condition in CONDITIONS
    }
    scores["single_sensor_mean"] = (scores["acc_only"] + scores["gyro_only"]) / 2
    return scores


def statistics(values) -> dict[str, float]:
    values = list(values)
    return {"mean": mean(values), "sample_sd": stdev(values)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    project_default = Path(__file__).resolve().parents[1]
    parser.add_argument("--project-dir", type=Path, default=project_default)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    project = args.project_dir.resolve()
    output = args.output or project / "experiments" / "m3" / "comparisons" / "structure-v2" / "diagnostics" / "ensemble_validation.json"
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite an existing diagnostic; choose --output: {output}")

    device = training.configure_device(args.device)
    partition, provenance = validation_partition(project)
    loaders = {
        condition: training.make_loader(data.HARWindows(partition, (condition,)), device)
        for condition in CONDITIONS
    }
    probabilities = {}
    individual_scores = {}
    checkpoints = {}
    parameter_counts = {}
    for name in MODELS:
        for seed in SEEDS:
            path = checkpoint_directory(project, name, seed) / "checkpoint.pt"
            checkpoint_hash = sha256(path)
            state = torch.load(path, map_location="cpu", weights_only=True)
            config = state["config"]
            experiment = config["experiment"]
            expected_variant = None if name == "B0" else name
            if (
                not state["complete"] or experiment["model"] != "m3"
                or experiment["condition"] != "aug" or experiment["seed"] != seed
                or experiment.get("variant") != expected_variant
                or experiment["epochs"] != 60 or experiment["smoke"]
                or config["selection"] != "final_epoch" or state["best_epoch"] != 60
                or len(state["history"]) != 60
                or sum(row["updates"] for row in state["history"]) != 16800
            ):
                raise ValueError(f"Unexpected checkpoint protocol: {path}")
            if config["data"]["uci_sha256"] != provenance["archive"]["sha256"] or config["data"]["preprocessing_sha256"] != provenance["preprocessing"]["sha256"]:
                raise ValueError(f"Checkpoint data identity mismatch: {path}")
            model = build_model("m3", config.get("architecture")).to(device)
            model.load_state_dict(state["selected_model"], strict=True)
            model.eval()
            condition_probs = {}
            with torch.inference_mode():
                for condition, loader in loaders.items():
                    chunks = []
                    for batch in loader:
                        signal, mask, _ = training.move_batch(batch, device)
                        chunks.append(model(signal, mask).softmax(dim=-1).cpu().numpy())
                    condition_probs[condition] = np.concatenate(chunks)
            scores = scores_from_probabilities(partition.labels, condition_probs)
            for condition in CONDITIONS:
                reference = 100 * state["history"][-1]["validation"][condition]["macro_f1"]
                if scores[condition] != reference:
                    raise ValueError(f"Recomputed validation differs from saved history: {path}, {condition}")
                probabilities[name, seed, condition] = condition_probs[condition]
            individual_scores[name, seed] = scores
            parameter_counts[name] = config["parameters"]
            checkpoints[f"{name}/seed{seed}"] = {
                "path": str(path), "sha256": checkpoint_hash,
                "parameters": config["parameters"], "selected_epoch": 60,
                "optimizer_updates": 16800, "architecture": config.get("architecture"),
                "training_environment": config["environment"],
                "saved_code_source": config.get("source"),
                "validation_scores_percent": scores,
                "exact_macro_f1_reproduction": True,
            }
            del model, state, condition_probs
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

    def ensemble(members: list[tuple[str, int]]) -> dict:
        averages = {
            condition: np.mean([probabilities[name, seed, condition] for name, seed in members], axis=0)
            for condition in CONDITIONS
        }
        return {
            "members": [f"{name}/seed{seed}" for name, seed in members],
            "weights": [1 / len(members)] * len(members),
            "scores_percent": scores_from_probabilities(partition.labels, averages),
            "forward_passes_per_input": len(members),
            "total_parameters": sum(parameter_counts[name] for name, _ in members),
        }

    single_model_reference = {
        name: {
            "parameters_per_model": parameter_counts[name],
            "forward_passes_per_input": 1,
            "scores_percent": {
                key: statistics(individual_scores[name, seed][key] for seed in SEEDS)
                for key in (*CONDITIONS, "single_sensor_mean")
            },
        }
        for name in MODELS
    }
    b0_ensemble = ensemble([("B0", seed) for seed in SEEDS])
    c192_ensemble = ensemble([("C192", seed) for seed in SEEDS])
    dfc_ensembles = {
        str(seed): ensemble([(name, seed) for name in ("D192", "F192", "C192")])
        for seed in SEEDS
    }
    result = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "split": "validation", "training_performed": False,
        "test_signals_read": False, "test_evaluation_performed": False,
        "method": {
            "name": "equal_weight_mean_softmax",
            "formula": "argmax_c mean_k softmax(logits_k)[c]",
            "weights_selected_using_labels": False,
            "checkpoint_rule": "final_epoch_60",
            "single_sensor_objective": "(acc_only macro-F1 + gyro_only macro-F1) / 2",
            "score_units": "percent; differences are percentage points",
        },
        "environment": training.environment(device),
        "diagnostic_script": {"path": str(Path(__file__).resolve()), "sha256": sha256(Path(__file__).resolve())},
        "input_data": provenance,
        "checkpoints": checkpoints,
        "single_model_reference": single_model_reference,
        "ensembles": {
            "B0_three_seeds": b0_ensemble,
            "C192_three_seeds": c192_ensemble,
            "DFC_same_seed": dfc_ensembles,
            "DFC_same_seed_summary_percent": {
                key: statistics(row["scores_percent"][key] for row in dfc_ensembles.values())
                for key in (*CONDITIONS, "single_sensor_mean")
            },
        },
        "comparison": {
            "C192_ensemble_minus_C192_single_model_seed_mean_pp": c192_ensemble["scores_percent"]["single_sensor_mean"] - single_model_reference["C192"]["scores_percent"]["single_sensor_mean"]["mean"],
            "B0_ensemble_minus_B0_single_model_seed_mean_pp": b0_ensemble["scores_percent"]["single_sensor_mean"] - single_model_reference["B0"]["scores_percent"]["single_sensor_mean"]["mean"],
            "C192_ensemble_minus_B0_ensemble_pp": c192_ensemble["scores_percent"]["single_sensor_mean"] - b0_ensemble["scores_percent"]["single_sensor_mean"],
            "C192_single_model_seed_mean_minus_B0_single_model_seed_mean_pp": single_model_reference["C192"]["scores_percent"]["single_sensor_mean"]["mean"] - single_model_reference["B0"]["scores_percent"]["single_sensor_mean"]["mean"],
        },
        "interpretation_limits": [
            "All scores describe this validation split; no new test result is available.",
            "Each fixed three-seed ensemble is one committee evaluation; it has no independent-committee SD estimate.",
            "Single-model reference SD is across training seeds; DFC committee SD is across three same-seed committees.",
            "Ensembles require three model weights and three forward passes per input; latency and peak inference memory were not benchmarked.",
            "An ensemble versus a single-model seed mean is not an equal-compute comparison.",
            "The same ensemble method must also be applied to B0 when attributing benefit to expanded architecture.",
            "Validation-only exploratory diagnostics do not establish statistical significance or stable generalization.",
        ],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation prevents any existing metrics or diagnostics being replaced.
    with output.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2, allow_nan=False)
        file.write("\n")
    print(f"Read-only validation ensemble diagnostics: {output}")
    print(json.dumps({
        "B0_three_seeds": b0_ensemble["scores_percent"],
        "C192_three_seeds": c192_ensemble["scores_percent"],
        "DFC_same_seed_summary_percent": result["ensembles"]["DFC_same_seed_summary_percent"],
        "comparison": result["comparison"],
    }, indent=2))


if __name__ == "__main__":
    main()
