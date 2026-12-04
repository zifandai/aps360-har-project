"""Validation-only, controlled comparison of the two C192-derived models."""

from __future__ import annotations

from pathlib import Path

from .experiments import (
    _CONDITIONS, _PARAMETERS, _completed_budget, _identifier, _load_candidate,
    _protocol, _read_json, _statistics, _write_csv, run_directory, variant_root,
)
from .models import C192_DERIVED_VARIANTS
from .storage import write_json


_INPUTS = {
    "clean": "Accelerometer XYZ + gyroscope XYZ; all six signal channels retained",
    "acc_only": "Accelerometer XYZ retained; the complete gyroscope XYZ window is zeroed",
    "gyro_only": "Gyroscope XYZ retained; the complete accelerometer XYZ window is zeroed",
}


def _load_run(path: Path, variant: str, seed: int, smoke: bool) -> dict:
    row = _load_candidate(path, variant, seed, smoke)
    metrics = _read_json(path / "metrics_validation.json")
    history = _read_json(path / "history.json")
    config = row["config"]
    expected = {
        "epochs": 1 if smoke else 60, "lr": 1e-3, "smoke": smoke,
        "batch_size": 64, "optimizer": "Adam", "weight_decay": 1e-4,
        "selection": "final_epoch", "train_positions": 17_910,
    }
    if _protocol(config) != expected or config.get("precision", "float32") != "float32":
        raise ValueError(f"The derivative comparison requires the fixed C192 training recipe: {path}")
    if config["environment"].get("device") != "cuda":
        raise ValueError(f"The derivative comparison requires CUDA training: {path}")
    expected_updates = 2 if smoke else 280
    order = [item["order_sha256"] for item in history]
    if any(item["updates"] != expected_updates for item in history) or metrics.get("order_sha256") != order:
        raise ValueError(f"Update counts or evaluated training order do not match: {path}")
    if not (path / "checkpoint.pt").is_file():
        raise FileNotFoundError(f"The evaluated checkpoint is missing: {path / 'checkpoint.pt'}")
    row["training_order_sha256"] = order
    row["per_class"] = {
        condition: {
            "per_class_recall": metrics["conditions"][condition]["per_class_recall"],
            "confusion_matrix": metrics["conditions"][condition]["confusion_matrix"],
            "sample_count": metrics["conditions"][condition]["sample_count"],
        }
        for condition in _CONDITIONS
    }
    return row


def _summarize_group(variant: str, rows: list[dict], baseline_stats: dict) -> dict:
    statistics = {
        score: _statistics(row["scores"][score] for row in rows)
        for score in rows[0]["scores"]
    }
    difference = {
        score: 100 * (statistics[score]["mean"] - baseline_stats[score]["mean"])
        for score in statistics
    }
    return {
        "variant": variant, "parameters": _PARAMETERS[variant], "statistics": statistics,
        "difference_from_c192_pp": difference,
        "clean_constraint_passed": difference["clean"] >= -1.0 - 1e-12,
        "train_and_validation_seconds": _statistics(row["train_and_validation_seconds"] for row in rows),
        "per_class_recall": {
            condition: [
                _statistics(row["per_class"][condition]["per_class_recall"][index] for row in rows)
                for index in range(6)
            ]
            for condition in _CONDITIONS
        },
        "per_seed": rows,
    }


def _formatted(stats: dict) -> str:
    average = 100 * stats["mean"]
    deviation = stats["sample_std"]
    return f"{average:.2f}%" + (f" ± {100 * deviation:.2f}%" if deviation is not None else " (one seed)")


def _condition_table(model: dict) -> list[str]:
    result = [
        f"## {model['variant']}", "",
        "| Evaluation condition | Sensor signals seen by the model | Validation macro-F1 (mean ± sample SD) |",
        "|---|---|---:|",
    ]
    result.extend(
        f"| `{condition}` | {_INPUTS[condition]} | **{_formatted(model['statistics'][condition])}** |"
        for condition in _CONDITIONS
    )
    result.extend([
        "", f"Additional single-sensor mean: **{_formatted(model['statistics']['single_sensor_mean'])}**.",
        "The mean is computed within each seed before computing the across-seed sample SD. "
        "These are single-model final-checkpoint results, not an ensemble.", "",
    ])
    return result


def _assert_available_report(path: Path, value: dict) -> None:
    if path.exists() and _read_json(path) != value:
        raise ValueError(f"Report ID already contains different results: {path}; choose a new report ID.")


def summarize_c192_derivatives(
    experiments_dir: Path, runs_dir: Path, run_id: str, seeds: tuple[int, ...],
    report_id: str, split: str = "validation", *, baseline_run_id: str = "m3-structure-v2", smoke: bool = False,
) -> Path:
    """Compare the two derived architectures while retaining C192 as a candidate.

    The legacy ``runs_dir`` argument is retained for command/API symmetry. The
    baseline is the archived C192 run under ``experiments_dir``, never a B0 run.
    No test metrics are read. Smoke/partial comparisons cannot recommend a model.
    """
    del runs_dir
    if split != "validation":
        raise ValueError("C192 derivative selection only accepts validation, never test results.")
    if not seeds or len(set(seeds)) != len(seeds) or any(seed not in (42, 43, 44) for seed in seeds):
        raise ValueError("Choose distinct seeds from 42, 43 and 44.")
    _identifier(run_id)
    _identifier(report_id)
    _identifier(baseline_run_id)
    experiments_dir = Path(experiments_dir)
    candidates = {
        name: [_load_run(run_directory(experiments_dir, name, "aug", seed, run_id), name, seed, smoke) for seed in seeds]
        for name in C192_DERIVED_VARIANTS
    }
    rows = [row for group in candidates.values() for row in group]
    reference = rows[0]["config"]
    for row in rows:
        config = row["config"]
        if config["data"] != reference["data"] or _protocol(config) != _protocol(reference):
            raise ValueError("The derivatives do not share data and a fixed training protocol.")
        if config["environment"] != reference["environment"] or config.get("source") != reference.get("source"):
            raise ValueError("The derivatives used different environments or unfrozen source code.")

    baseline_rows = [
        _load_run(run_directory(experiments_dir, "C192", "aug", seed, baseline_run_id), "C192", seed, False)
        for seed in seeds
    ]
    if any(row["config"]["data"] != reference["data"] for row in baseline_rows):
        raise ValueError("C192 and the derivatives use different data or preprocessing.")
    environment_matches = all(row["config"]["environment"] == reference["environment"] for row in baseline_rows)
    protocol_matches = all(_protocol(row["config"]) == _protocol(reference) for row in baseline_rows)
    baseline_by_seed = {row["seed"]: row for row in baseline_rows}
    if not smoke:
        for row in rows:
            if row["training_order_sha256"] != baseline_by_seed[row["seed"]]["training_order_sha256"]:
                raise ValueError("The derivative and C192 training-slot orders differ for the same seed.")
    baseline_statistics = {
        score: _statistics(row["scores"][score] for row in baseline_rows)
        for score in baseline_rows[0]["scores"]
    }
    baseline = _summarize_group("C192", baseline_rows, baseline_statistics)
    baseline.update({"run_id": baseline_run_id, "environment_matches": environment_matches, "protocol_matches": protocol_matches})
    models = {
        name: _summarize_group(name, group, baseline_statistics)
        for name, group in candidates.items()
    }
    all_models = {"C192": baseline, **models}
    eligible = [name for name, item in all_models.items() if item["clean_constraint_passed"]]
    ranked = sorted(all_models, key=lambda name: all_models[name]["statistics"]["single_sensor_mean"]["mean"], reverse=True)
    best = max(eligible, key=lambda name: all_models[name]["statistics"]["single_sensor_mean"]["mean"])
    near_best = [
        name for name in eligible
        if all_models[best]["statistics"]["single_sensor_mean"]["mean"] - all_models[name]["statistics"]["single_sensor_mean"]["mean"] <= 0.005 + 1e-12
    ]
    preferred = min(near_best, key=lambda name: (
        all_models[name]["parameters"],
        all_models[name]["statistics"]["single_sensor_mean"]["sample_std"] or 0.0,
        all_models[name]["train_and_validation_seconds"]["mean"],
    ))
    eligible_derivatives = [name for name in models if models[name]["clean_constraint_passed"]]
    promising = max(eligible_derivatives, key=lambda name: models[name]["statistics"]["single_sensor_mean"]["mean"]) if eligible_derivatives else None
    if promising is not None and models[promising]["difference_from_c192_pp"]["single_sensor_mean"] <= 0:
        promising = None
    formal = not smoke and set(seeds) == {42, 43, 44} and environment_matches and protocol_matches
    preferred_is_upgrade = (
        preferred in models
        and models[preferred]["difference_from_c192_pp"]["single_sensor_mean"] > 0.5 + 1e-12
    )
    # A cheaper derivative may be near the best derivative while itself remaining
    # within the baseline tolerance. Never call that choice an upgrade: retain C192.
    recommendation = (preferred if preferred_is_upgrade else "C192") if formal else None
    upgrade = formal and preferred_is_upgrade
    warnings = []
    if not environment_matches:
        warnings.append("C192 was trained in a different environment; rerun a matched baseline before recommending an upgrade.")
    if not protocol_matches:
        warnings.append("C192 and the derivative protocol differ; the comparison is diagnostic only.")
    if not formal:
        warnings.append("This is a smoke, partial-seed or unmatched comparison; no model is recommended.")
    elif not upgrade:
        warnings.append("No derivative established an engineering upgrade over C192 beyond the predeclared 0.5 pp tolerance; retain C192.")
    result = {
        "split": split, "run_id": run_id, "seeds": list(seeds), "smoke": smoke,
        "data": reference["data"], "protocol": _protocol(reference),
        "inputs_by_condition": dict(_INPUTS),
        "selection": {
            "objective": "validation_single_sensor_mean_macro_f1",
            "clean_tolerance_pp": 1.0, "near_tie_pp": 0.5,
            "near_tie_priority": ["fewer_parameters", "lower_seed_std", "lower_measured_seconds"],
            "ranked_by_objective": ranked, "eligible_variants": eligible,
            "preferred_variant_including_c192": preferred,
            "promising_derivative": promising, "recommended_variant": recommendation,
            "derivative_upgrade_recommended": bool(upgrade), "formal_three_seed_comparison": formal,
            "note": "Engineering thresholds are not a significance test. Source fingerprints may differ from the historical C192 baseline.",
        },
        "baseline": baseline, "models": models, "warnings": warnings,
    }
    destination = experiments_dir / "comparisons" / report_id
    comparison_path = destination / "summary.json"
    _assert_available_report(comparison_path, result)
    model_summaries = {
        name: {"split": split, "run_id": run_id, "seeds": list(seeds), **item,
               "comparison": str(comparison_path.resolve())}
        for name, item in models.items()
    }
    for name, item in model_summaries.items():
        _assert_available_report(variant_root(experiments_dir, name) / "reports" / report_id / "summary.json", item)
    destination.mkdir(parents=True, exist_ok=True)
    write_json(comparison_path, result)
    _write_csv(destination / "summary.csv", baseline_rows + rows)
    markdown = [
        "# C192 derivative architecture comparison", "",
        "Validation only. Each architecture uses independent single-model runs at the stated seeds. "
        "All formal runs use augmented training, 60 epochs, 16,800 updates and the final checkpoint.", "",
        "The C192 baseline remains eligible: differences within 0.5 percentage points prefer fewer parameters, "
        "then lower seed variation and measured training time. These are engineering rules, not statistical significance.", "",
    ]
    for name in ("C192", *C192_DERIVED_VARIANTS):
        markdown.extend(_condition_table(all_models[name]))
    markdown.extend([
        "## Decision", "",
        f"Ranked by the single-sensor objective: {', '.join(ranked)}.", "",
        f"Recommended model after controls: **{recommendation or 'not frozen'}**. "
        f"Derivative upgrade recommended: **{'yes' if upgrade else 'no'}**. "
        f"Promising derivative for further study: **{promising or 'none'}**.", "",
    ])
    markdown.extend(f"- {message}" for message in warnings)
    markdown.extend(["", "## Source runs", ""])
    markdown.extend(f"- {row['variant']} seed {row['seed']}: `{row['run_directory']}`" for row in baseline_rows + rows)
    (destination / "README.md").write_text("\n".join(markdown) + "\n", encoding="utf-8")
    for name, item in model_summaries.items():
        model_report = variant_root(experiments_dir, name) / "reports" / report_id
        model_report.mkdir(parents=True, exist_ok=True)
        write_json(model_report / "summary.json", item)
        _write_csv(model_report / "summary.csv", candidates[name])
        content = [f"# {name} validation results", ""] + _condition_table(item)
        content.extend([
            f"Parameters: **{item['parameters']:,}**. Single-sensor mean change from C192: "
            f"**{item['difference_from_c192_pp']['single_sensor_mean']:+.2f} pp**.", "",
            f"Cross-model report: `{comparison_path.resolve()}`.", "",
            "Per-seed class recall, confusion matrices, subject metrics and resource observations "
            "are preserved in `summary.json` with their source-run paths.",
        ])
        (model_report / "README.md").write_text("\n".join(content) + "\n", encoding="utf-8")
    return destination
