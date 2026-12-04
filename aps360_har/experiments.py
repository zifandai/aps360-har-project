"""Archive M3 variants separately and compare completed validation experiments."""

from __future__ import annotations

import csv
import json
import math
import re
from pathlib import Path
from statistics import mean, stdev

from .models import C192_DERIVED_VARIANTS, M3_VARIANTS
from .storage import atomic_path, write_json

_PARAMETERS = {
    "D192": 929_670, "F192": 1_373_190, "C192": 1_417_958,
    "C192-ThreeHead": 1_456_178, "C192-SensorBranch": 1_491_174,
}
_CONDITIONS = ("clean", "acc_only", "gyro_only")
_SAFE_ID = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}\Z")


def _identifier(value: str) -> str:
    if not isinstance(value, str) or not _SAFE_ID.fullmatch(value):
        raise ValueError("Identifiers must use 1–64 ASCII letters, digits, hyphens or underscores.")
    return value


def variant_root(experiments_dir: Path, variant: str) -> Path:
    """Return the canonical directory for an approved, separately archived variant."""
    registry = {**M3_VARIANTS, **C192_DERIVED_VARIANTS}
    if variant not in registry:
        raise ValueError(f"Unknown M3 variant {variant!r}; choose {', '.join(registry)}.")
    return Path(experiments_dir) / variant


def run_directory(
    experiments_dir: Path, variant: str, condition: str, seed: int, run_id: str
) -> Path:
    if condition not in ("clean", "aug"):
        raise ValueError("The training condition must be clean or aug.")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("The seed must be a nonnegative integer.")
    return variant_root(experiments_dir, variant) / "runs" / condition / str(seed) / _identifier(run_id)


def prepare_variant_directory(experiments_dir: Path, variant: str) -> Path:
    """Create an archive without changing an existing architecture definition."""
    root = variant_root(experiments_dir, variant)
    architecture = {
        "model": "m3", "variant": variant,
        "architecture": dict({**M3_VARIANTS, **C192_DERIVED_VARIANTS}[variant]), "parameters": _PARAMETERS[variant],
    }
    root.mkdir(parents=True, exist_ok=True)
    path = root / "architecture.json"
    if path.exists():
        if _read_json(path) != architecture:
            raise ValueError(f"The archived architecture changed in {path}; use a new model version.")
    else:
        write_json(path, architecture)
    for name in ("runs", "reports", "tuning"):
        (root / name).mkdir(exist_ok=True)
    readme = root / "README.md"
    if not readme.exists():
        settings = {**M3_VARIANTS, **C192_DERIVED_VARIANTS}[variant]
        detail = {
            "C192-ThreeHead": "Three independent classification heads are selected by the known availability mask; the CNN and Transformer are shared.",
            "C192-SensorBranch": "Each sensor uses its own 4-to-32-to-192 CNN. Missing branch features are zeroed; 384 features plus two mask bits are projected to 192. The classifier remains a single shared head.",
        }.get(variant, "")
        readme.write_text(
            f"# M3 {variant}\n\n"
            f"Trainable parameters: **{_PARAMETERS[variant]:,}**. "
            f"Architecture: stem {settings['stem_width']}, width {settings['width']}, "
            f"{settings['layers']} encoder layers, {settings['heads']} attention heads, "
            f"FFN {settings['feedforward']}, classifier hidden {settings['classifier_hidden']}.\n\n"
            + (detail + "\n\n" if detail else "") +
            "The immutable default definition is in `architecture.json`. Shared implementation "
            "is in `aps360_har/models.py`; each run saves its complete architecture, training "
            "configuration, code fingerprint, data identity and environment.\n\n"
            "- `runs/<clean|aug>/<seed>/<run-id>/`: checkpoints, logs, curves and evaluations.\n"
            "- `reports/<report-id>/`: this model's multi-seed validation statistics.\n"
            "- `tuning/<study-id>/`: search spaces, trial records and frozen configurations.\n"
            "- `../comparisons/<comparison-id>/`: cross-model summaries and source-run indexes.\n\n"
            "Keep each run ID immutable when changing configuration. Structure selection uses "
            "validation data; test evaluation follows configuration freezing.\n",
            encoding="utf-8",
        )
    return root


def _read_json(path: Path):
    if not path.is_file():
        raise FileNotFoundError(f"Required experiment artifact is missing: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _scores(conditions: dict) -> dict[str, float]:
    scores = {name: float(conditions[name]["macro_f1"]) for name in _CONDITIONS}
    if any(not math.isfinite(score) or not 0 <= score <= 1 for score in scores.values()):
        raise ValueError("Validation macro-F1 must be finite and in [0, 1].")
    scores["single_sensor_mean"] = (scores["acc_only"] + scores["gyro_only"]) / 2
    scores["three_condition_mean"] = mean(scores[name] for name in _CONDITIONS)
    scores["worst_single_sensor"] = min(scores["acc_only"], scores["gyro_only"])
    return scores


def _statistics(values) -> dict:
    values = list(values)
    return {"mean": mean(values), "sample_std": stdev(values) if len(values) > 1 else None}


def _protocol(config: dict) -> dict:
    experiment = config["experiment"]
    return {
        "epochs": experiment["epochs"], "lr": experiment["lr"],
        "smoke": experiment["smoke"], "batch_size": config["batch_size"],
        "optimizer": config["optimizer"], "weight_decay": config["weight_decay"],
        "selection": config["selection"], "train_positions": config["train_positions"],
    }


def _completed_budget(config: dict, history: list, summary: dict, path: Path, smoke: bool) -> None:
    experiment = config["experiment"]
    expected_epochs = 1 if smoke else 60
    expected_updates = 2 if smoke else 16_800
    if (
        bool(experiment["smoke"]) != smoke
        or experiment["epochs"] != expected_epochs
        or config["selection"] != "final_epoch"
        or config["train_positions"] != 17_910
        or config["batch_size"] != 64
        or len(history) != expected_epochs
        or [row["epoch"] for row in history] != list(range(1, expected_epochs + 1))
        or summary["epochs_completed"] != expected_epochs
        or summary["selected_epoch"] != expected_epochs
        or summary["optimizer_updates"] != expected_updates
        or sum(row["updates"] for row in history) != expected_updates
    ):
        raise ValueError(f"The run is incomplete or does not match the fixed structure budget: {path}")


def _load_candidate(path: Path, variant: str, seed: int, smoke: bool) -> dict:
    config = _read_json(path / "config.json")
    history = _read_json(path / "history.json")
    summary = _read_json(path / "summary.json")
    metrics = _read_json(path / "metrics_validation.json")
    experiment = config["experiment"]
    archived_variant = experiment.get("variant", config.get("variant"))
    if (
        experiment["model"] != "m3" or experiment["condition"] != "aug"
        or experiment["seed"] != seed or archived_variant != variant
        or config.get("architecture") != {**M3_VARIANTS, **C192_DERIVED_VARIANTS}[variant]
        or config["parameters"] != _PARAMETERS[variant]
        or metrics["split"] != "validation" or metrics["config"] != config
    ):
        raise ValueError(f"Candidate metadata does not match its archive: {path}")
    _completed_budget(config, history, summary, path, smoke)
    if metrics["selected_epoch"] != summary["selected_epoch"] or metrics["selected_updates"] != summary["optimizer_updates"]:
        raise ValueError(f"The evaluation does not use this run's final checkpoint: {path}")
    scores = _scores(metrics["conditions"])
    final_scores = _scores(history[-1]["validation"])
    if any(not math.isclose(scores[key], final_scores[key], abs_tol=1e-12) for key in _CONDITIONS):
        raise ValueError(f"Final validation history and evaluation disagree: {path}")
    resources = {
        key: value for key, value in summary.items()
        if any(marker in key for marker in ("seconds", "memory", "bytes", "wall"))
    }
    return {
        "variant": variant, "seed": seed, "run_directory": str(path.resolve()),
        "config": config, "scores": scores, "resources": resources,
        "train_and_validation_seconds": summary["total_seconds"],
        "per_subject": {
            condition: metrics["conditions"][condition].get("per_subject", {})
            for condition in _CONDITIONS
        },
        "source_files": {
            name: str((path / name).resolve())
            for name in ("config.json", "history.json", "summary.json", "metrics_validation.json")
        },
    }


def _load_baseline(runs_dir: Path, seed: int, run_id: str) -> dict:
    path = Path(runs_dir) / "m3" / "aug" / str(seed) / _identifier(run_id)
    config = _read_json(path / "config.json")
    history = _read_json(path / "history.json")
    summary = _read_json(path / "summary.json")
    experiment = config["experiment"]
    if (
        experiment["model"] != "m3" or experiment["condition"] != "aug"
        or experiment["seed"] != seed or config["parameters"] != 169_638
        or experiment.get("variant") is not None
    ):
        raise ValueError(f"B0 metadata does not match the historical reference: {path}")
    _completed_budget(config, history, summary, path, False)
    return {
        "seed": seed, "run_directory": str(path.resolve()), "config": config,
        "scores": _scores(history[-1]["validation"]),
        "train_and_validation_seconds": summary["total_seconds"],
    }


def _write_csv(path: Path, rows: list[dict]) -> None:
    fields = (
        "variant", "seed", "parameters", "clean", "acc_only", "gyro_only",
        "single_sensor_mean", "three_condition_mean", "worst_single_sensor",
        "train_and_validation_seconds", "run_directory",
    )
    with atomic_path(path) as pending:
        with pending.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            for row in rows:
                writer.writerow({
                    "variant": row["variant"], "seed": row["seed"],
                    "parameters": row["config"]["parameters"], **row["scores"],
                    "train_and_validation_seconds": row["train_and_validation_seconds"],
                    "run_directory": row["run_directory"],
                })


def summarize_variants(
    experiments_dir: Path, runs_dir: Path, run_id: str, seeds: tuple[int, ...],
    report_id: str, split: str = "validation", *, baseline_run_id: str = "uci-v1", smoke: bool = False,
) -> Path:
    """Compare the three fixed structures using validation only, never test metrics.

    Smoke and partial-seed reports are diagnostic and do not freeze a structure.
    The B0 reference uses its final validation history, so no old test files are read.
    """
    if split != "validation":
        raise ValueError("Structure comparison only accepts validation; test does not select a structure.")
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Provide a nonempty set of distinct seeds.")
    _identifier(run_id)
    _identifier(report_id)
    experiments_dir, runs_dir = Path(experiments_dir), Path(runs_dir)
    candidates = {
        variant: [_load_candidate(run_directory(experiments_dir, variant, "aug", seed, run_id), variant, seed, smoke) for seed in seeds]
        for variant in M3_VARIANTS
    }
    rows = [row for group in candidates.values() for row in group]
    reference_config = rows[0]["config"]
    for row in rows:
        if row["config"]["data"] != reference_config["data"] or _protocol(row["config"]) != _protocol(reference_config):
            raise ValueError("Candidates do not share the same data and fixed training protocol.")
        if row["config"]["environment"] != reference_config["environment"]:
            raise ValueError("Candidates were trained in different environments; compare a consistent set.")

    baseline = [_load_baseline(runs_dir, seed, baseline_run_id) for seed in seeds]
    if any(row["config"]["data"] != reference_config["data"] for row in baseline):
        raise ValueError("B0 and the candidates use different UCI data or preprocessing.")
    baseline_environment_matches = all(row["config"]["environment"] == reference_config["environment"] for row in baseline)
    baseline_protocol_matches = all(_protocol(row["config"]) == _protocol(reference_config) for row in baseline)
    baseline_scores = {key: _statistics(row["scores"][key] for row in baseline) for key in rows[0]["scores"]}
    models = {}
    for variant, group in candidates.items():
        statistics = {key: _statistics(row["scores"][key] for row in group) for key in group[0]["scores"]}
        clean_difference = 100 * (statistics["clean"]["mean"] - baseline_scores["clean"]["mean"])
        models[variant] = {
            "variant": variant, "parameters": _PARAMETERS[variant],
            "statistics": statistics,
            "clean_difference_from_b0_pp": clean_difference,
            "clean_constraint_passed": clean_difference >= -1.0 - 1e-12,
            "single_sensor_difference_from_b0_pp": 100 * (statistics["single_sensor_mean"]["mean"] - baseline_scores["single_sensor_mean"]["mean"]),
            "train_and_validation_seconds": _statistics(row["train_and_validation_seconds"] for row in group),
            "per_seed": group,
        }
    eligible = [variant for variant in models if models[variant]["clean_constraint_passed"]]
    ranked = sorted(models, key=lambda variant: models[variant]["statistics"]["single_sensor_mean"]["mean"], reverse=True)
    best = max(eligible, key=lambda variant: models[variant]["statistics"]["single_sensor_mean"]["mean"]) if eligible else None
    near_best = [] if best is None else [
        variant for variant in eligible
        if models[best]["statistics"]["single_sensor_mean"]["mean"] - models[variant]["statistics"]["single_sensor_mean"]["mean"] <= 0.005 + 1e-12
    ]
    preferred = min(near_best, key=lambda variant: (
        models[variant]["parameters"],
        models[variant]["statistics"]["single_sensor_mean"]["sample_std"] or 0.0,
        models[variant]["train_and_validation_seconds"]["mean"],
    )) if near_best else None
    formal = not smoke and set(seeds) == {42, 43, 44} and baseline_environment_matches and baseline_protocol_matches
    improves_reference = preferred is not None and models[preferred]["single_sensor_difference_from_b0_pp"] > 0
    recommendation = preferred if formal and improves_reference else None
    warnings = []
    if not baseline_environment_matches:
        warnings.append("B0 is a historical reference from a different environment; rerun B0 before freezing the structure.")
    if not baseline_protocol_matches:
        warnings.append("The candidate training protocol differs from B0; the baseline constraint is only descriptive.")
    if smoke or set(seeds) != {42, 43, 44}:
        warnings.append("This is a diagnostic report; complete seeds 42, 43 and 44 before structure selection.")
    if preferred is None:
        warnings.append("No expanded structure passed the complete-input constraint.")
    elif not improves_reference:
        warnings.append("The preferred expanded structure did not improve on B0; compare a matched learning-rate search before freezing.")

    result = {
        "split": split, "run_id": run_id, "seeds": list(seeds), "smoke": smoke,
        "data": reference_config["data"], "protocol": _protocol(reference_config),
        "selection": {
            "objective": "validation_single_sensor_mean_macro_f1", "clean_tolerance_pp": 1.0,
            "near_tie_pp": 0.5, "near_tie_priority": ["fewer_parameters", "lower_seed_std", "lower_measured_seconds"],
            "ranked_by_objective": ranked, "eligible_variants": eligible,
            "preferred_expanded_variant": preferred, "recommended_variant": recommendation,
            "formal_three_seed_comparison": formal,
            "note": "Engineering decision rules, not a statistical significance test.",
        },
        "baseline": {
            "run_id": baseline_run_id, "statistics": baseline_scores, "per_seed": baseline,
            "environment_matches": baseline_environment_matches, "protocol_matches": baseline_protocol_matches,
        },
        "models": models, "warnings": warnings,
    }
    destination = experiments_dir / "comparisons" / report_id
    comparison_path = destination / "summary.json"
    if comparison_path.exists() and _read_json(comparison_path) != result:
        raise ValueError(f"Comparison ID already contains different results: {destination}; choose a new report ID.")
    model_summaries = {
        variant: {
            "split": split, "run_id": run_id, "seeds": list(seeds), **models[variant],
            "comparison": str(comparison_path.resolve()),
        }
        for variant in candidates
    }
    for variant, model_summary in model_summaries.items():
        previous = variant_root(experiments_dir, variant) / "reports" / report_id / "summary.json"
        if previous.exists() and _read_json(previous) != model_summary:
            raise ValueError(f"Model report ID already contains different results: {previous}; choose a new report ID.")
    destination.mkdir(parents=True, exist_ok=True)
    write_json(comparison_path, result)
    _write_csv(destination / "summary.csv", rows)
    for variant, group in candidates.items():
        model_report = variant_root(experiments_dir, variant) / "reports" / report_id
        model_report.mkdir(parents=True, exist_ok=True)
        write_json(model_report / "summary.json", model_summaries[variant])
        _write_csv(model_report / "summary.csv", group)
    markdown = [
        "# M3 structure comparison", "", "Validation only; all scores below are macro-F1 percentages.", "",
        "| Model | Parameters | Clean | Acc only | Gyro only | Single-sensor mean ± sample SD | Δ B0 clean (pp) | Clean constraint |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for variant in ranked:
        item = models[variant]
        scores = item["statistics"]
        deviation = scores["single_sensor_mean"]["sample_std"]
        spread = f" ± {100 * deviation:.2f}" if deviation is not None else " (one seed)"
        markdown.append(
            f"| {variant} | {item['parameters']:,} | {100 * scores['clean']['mean']:.2f} | "
            f"{100 * scores['acc_only']['mean']:.2f} | {100 * scores['gyro_only']['mean']:.2f} | "
            f"{100 * scores['single_sensor_mean']['mean']:.2f}{spread} | "
            f"{item['clean_difference_from_b0_pp']:+.2f} | {'pass' if item['clean_constraint_passed'] else 'fail'} |"
        )
    markdown.extend([
        "", f"Preferred expanded candidate: **{preferred or 'none'}**.",
        f"Structure recommendation after all checks: **{recommendation or 'not frozen'}**.", "",
        "Differences within 0.5 percentage points use the predeclared smaller-model preference. "
        "These engineering thresholds do not establish statistical significance.", "",
        "The historical B0 reference is read from final validation history; test scores are not used.", "",
    ])
    markdown.extend(f"- {warning}" for warning in warnings)
    markdown.extend(["", "Source runs:", ""])
    markdown.extend(f"- {row['variant']} seed {row['seed']}: `{row['run_directory']}`" for row in rows)
    (destination / "README.md").write_text("\n".join(markdown) + "\n", encoding="utf-8")
    return destination


def summarize_c192_derivatives(
    experiments_dir: Path, runs_dir: Path, run_id: str, seeds: tuple[int, ...],
    report_id: str, split: str = "validation", *, baseline_run_id: str = "m3-structure-v2", smoke: bool = False,
) -> Path:
    """Compare the two C192 derivatives with the archived C192 validation baseline."""
    from .derived_reporting import summarize_c192_derivatives as summarize

    return summarize(
        experiments_dir, runs_dir, run_id, seeds, report_id, split,
        baseline_run_id=baseline_run_id, smoke=smoke,
    )
