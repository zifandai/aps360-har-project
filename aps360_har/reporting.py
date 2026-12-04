"""Combine completed run metrics and verify the paired controls."""

import csv
import json
from pathlib import Path

from .data import CLEAN_CONDITIONS, EVAL_CONDITIONS
from .metrics import paired_metrics
from .storage import atomic_path, write_json

_CONFIG_FIELDS = (
    "data", "environment", "batch_size", "optimizer", "weight_decay",
    "parameters", "train_positions", "selection",
)
_EXPERIMENT_FIELDS = ("model", "epochs", "lr", "smoke")


def comparison_settings(result: dict) -> tuple:
    config = result["config"]
    return (
        {field: config[field] for field in _CONFIG_FIELDS},
        {field: config["experiment"][field] for field in _EXPERIMENT_FIELDS},
        result["evaluation_environment"],
    )


def validate_pair(clean: dict, augmented: dict, seed: int) -> None:
    if (
        comparison_settings(clean) != comparison_settings(augmented)
        or clean["config"]["initial_weights_sha256"] != augmented["config"]["initial_weights_sha256"]
        or clean["selected_updates"] != augmented["selected_updates"]
        or clean["selected_epoch"] != augmented["selected_epoch"]
        or clean["order_sha256"] != augmented["order_sha256"]
    ):
        raise ValueError(f"M3 clean and augmented runs do not match the paired controls for seed {seed}.")


def write_conditions_table(results: dict, conditions: tuple[str, ...], path: Path) -> None:
    with atomic_path(path) as pending:
        with pending.open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow((
                "model", "training_condition", "seed", "test_condition", "macro_f1", "accuracy",
                "loss", "windows", "trainable_parameters", "selected_epoch", "train_and_validation_seconds",
            ))
            for (model, training_condition, seed), result in results.items():
                for condition in conditions:
                    metric = result["conditions"][condition]
                    writer.writerow((
                        model, training_condition, seed, condition, metric["macro_f1"], metric["accuracy"],
                        metric["loss"], metric["sample_count"], result["config"]["parameters"],
                        result["selected_epoch"], result["total_seconds"],
                    ))


def report_runs(
    runs: Path, run_id: str, split: str, combinations: tuple[tuple[str, str], ...], seeds: tuple[int, ...]
) -> Path:
    results = {}
    missing = []
    for model, condition in combinations:
        for seed in seeds:
            path = runs / model / condition / str(seed) / run_id / f"metrics_{split}.json"
            if not path.is_file():
                missing.append(str(path))
                continue
            result = json.loads(path.read_text(encoding="utf-8"))
            experiment = result["config"]["experiment"]
            if result["split"] != split or (experiment["model"], experiment["condition"], experiment["seed"]) != (
                model, condition, seed
            ):
                raise ValueError(f"Result metadata does not match its run path: {path}")
            results[model, condition, seed] = result
    if missing:
        raise FileNotFoundError("Evaluate these runs first:\n" + "\n".join(missing))

    data = next(iter(results.values()))["config"]["data"]
    if any(result["config"]["data"] != data for result in results.values()):
        raise ValueError("The results use different UCI data or preprocessing.")
    first_m3_settings = comparison_settings(results["m3", "clean", seeds[0]])
    for seed in seeds:
        if comparison_settings(results["m3", "clean", seed]) != first_m3_settings:
            raise ValueError(f"M3 experiment settings changed across seeds at seed {seed}.")
        validate_pair(results["m3", "clean", seed], results["m3", "aug", seed], seed)
    paired = paired_metrics(
        {seed: results["m3", "clean", seed]["conditions"] for seed in seeds},
        {seed: results["m3", "aug", seed]["conditions"] for seed in seeds},
    )

    destination = runs / "reports" / run_id / split
    destination.mkdir(parents=True, exist_ok=True)
    write_json(destination / "paired_m3.json", {"split": split, "data": data, **paired})
    m3_results = {key: result for key, result in results.items() if key[0] == "m3"}
    comparators = {key: result for key, result in results.items() if key[0] != "m3"}
    write_conditions_table(m3_results, CLEAN_CONDITIONS, destination / "m3_sensor_conditions.csv")
    write_conditions_table(comparators, CLEAN_CONDITIONS, destination / "architecture_comparators.csv")
    noise_conditions = tuple(condition for condition in EVAL_CONDITIONS if condition not in CLEAN_CONDITIONS)
    write_conditions_table(results, noise_conditions, destination / "noise_conditions.csv")
    return destination
