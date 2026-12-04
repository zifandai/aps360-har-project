"""Search a fixed set of C192 SWA schedules using archived, matched trajectories."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

import torch

from aps360_har.data import CLEAN_CONDITIONS, prepare_uci_har
from aps360_har.experiments import run_directory
from aps360_har.metrics import classification_metrics
from aps360_har.models import build_model
from aps360_har.storage import atomic_path, write_json
from aps360_har.training import configure_device, environment, evaluate_run, make_loader, predict, run_lock
from scripts.blend_c192_swa import load_swa_source


TUNING = Path("experiments/m3/tuning")
STUDY = TUNING / "c192-window-continued-v1"
SOURCE36 = TUNING / "c192-gyro-priority-v1"
SOURCE41 = TUNING / "c192-loss-dropout-v1"
SCREEN = (42, 44)
REPLICATION = 43
BASELINE = "swa36"
PRIMARY = "single_sensor_mean"
EXPLORATORY = "early-double-36-59"
# Values are coefficients of the archived means of 36–60 and 41–60, then raw epoch 60.
CANDIDATES = {
    "uniform-36-59": (25 / 24, 0, -1 / 24),
    "early-half-36-60": (12.5 / 22.5, 10 / 22.5, 0),
    "early-double-36-60": (50 / 30, -20 / 30, 0),
    "swa95-last5": (0.95, 0, 0.05),
    "early-double-36-59": (50 / 29, -20 / 29, -1 / 29),
}


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_fixed_json(path: Path, payload: dict) -> None:
    if path.exists():
        if read_json(path) != payload:
            raise ValueError(f"Existing {path} differs from the computed record.")
    else:
        write_json(path, payload)


def matched_sources(seed: int, data):
    directories = (
        run_directory(SOURCE36, "C192", "aug", seed, "swa-start-36"),
        run_directory(SOURCE41, "C192", "aug", seed, "label-smoothing-0p05"),
    )
    incumbent, sha36, count36 = load_swa_source(directories[0], seed, data)
    shorter, sha41, count41 = load_swa_source(directories[1], seed, data)
    if (count36, count41) != (25, 20):
        raise ValueError(f"Unexpected average lengths for seed {seed}.")

    configs = []
    for state in (incumbent, shorter):
        config = state["config"]
        if config["experiment"]["label_smoothing"] != 0.05 or config["experiment"]["epochs"] != 60:
            raise ValueError(f"Unexpected experiment for seed {seed}.")
        recipe = {key: value for key, value in config["experiment"].items() if key != "swa_start_epoch"}
        configs.append({**config, "experiment": recipe})
    if configs[0] != configs[1]:
        raise ValueError(f"Training configs differ beyond the SWA start for seed {seed}.")
    for left, right in zip(incumbent["history"], shorter["history"], strict=True):
        fields = ("epoch", "updates", "order_sha256", "train_loss", "validation")
        if any(left[key] != right[key] for key in fields):
            raise ValueError(f"Training trajectories differ at seed {seed}, epoch {left['epoch']}.")
    raw_left = incumbent["last_model"]
    raw_right = shorter["last_model"]
    if raw_left.keys() != raw_right.keys() or any(
        not torch.equal(raw_left[key], raw_right[key]) for key in raw_left
    ):
        raise ValueError(f"Last-epoch weights differ for seed {seed}.")
    provenance = [
        {"path": directory.as_posix(), "sha256": digest}
        for directory, digest in zip(directories, (sha36, sha41), strict=True)
    ]
    return incumbent, shorter, provenance, directories[0]


def window_weights(incumbent: dict, shorter: dict, coefficients: tuple[float, ...]) -> dict:
    arrays = incumbent["selected_model"], shorter["selected_model"], incumbent["last_model"]
    weights = {}
    for key, value in arrays[0].items():
        other = arrays[1][key]
        raw = arrays[2][key]
        if value.is_floating_point():
            # Accumulate in FP64. The archived epoch averages retain their original FP32 rounding.
            combined = value.double().mul_(coefficients[0])
            combined.add_(other.double(), alpha=coefficients[1])
            combined.add_(raw.double(), alpha=coefficients[2])
            weights[key] = combined.to(dtype=value.dtype)
        elif torch.equal(value, other) and torch.equal(value, raw):
            weights[key] = raw
        else:
            raise ValueError(f"Non-floating checkpoint value differs for {key}.")
    return weights


def scores_with_primary(scores: dict) -> dict:
    return {**scores, PRIMARY: mean((scores["acc_only"], scores["gyro_only"]))}


def archived_scores(directory: Path) -> dict:
    document = read_json(directory / "metrics_validation.json")
    if document["split"] != "validation":
        raise ValueError(f"Unexpected evaluation split at {directory}.")
    return scores_with_primary({key: document["conditions"][key]["macro_f1"] for key in CLEAN_CONDITIONS})


def evaluate(model, loaders, device, historical_directory: Path | None = None) -> tuple[dict, dict]:
    archived = {key: [] for key in CLEAN_CONDITIONS}
    if historical_directory:
        with (historical_directory / "predictions_validation.csv").open(encoding="utf-8", newline="") as file:
            for row in csv.DictReader(file):
                if row["condition"] in archived:
                    archived[row["condition"]].append(int(row["prediction_id"]))

    scores, mismatches = {}, {}
    for condition, loader in loaders.items():
        labels, predictions, _, _ = predict(model, loader, device)
        scores[condition] = classification_metrics(labels, predictions)["macro_f1"]
        if historical_directory:
            historical = archived[condition]
            if len(historical) != len(predictions):
                raise ValueError(f"Archived validation row count differs for {condition}.")
            mismatches[condition] = sum(int(new) + 1 != old for new, old in zip(predictions, historical, strict=True))
    return scores_with_primary(scores), mismatches


def score_seed(seed: int, candidates, data, device) -> dict:
    incumbent, shorter, provenance, historical_dir = matched_sources(seed, data)
    config = incumbent["config"]
    model = build_model("m3", config["architecture"]).to(device)
    loaders = {
        condition: make_loader(data.dataset("validation", condition), device, batch_size=config["batch_size"])
        for condition in CLEAN_CONDITIONS
    }
    model.load_state_dict(incumbent["selected_model"])
    baseline, mismatches = evaluate(model, loaders, device, historical_dir)
    scores = {BASELINE: baseline}
    for name in candidates:
        model.load_state_dict(window_weights(incumbent, shorter, CANDIDATES[name]))
        scores[name], _ = evaluate(model, loaders, device)
        print(f"seed {seed} {name} {scores[name][PRIMARY]:.6f}", flush=True)
    return {
        "sources": provenance,
        "trajectory_verified": True,
        "archived_cuda_incumbent": archived_scores(historical_dir),
        "cpu_cuda_incumbent_prediction_mismatches": mismatches,
        "scores": scores,
    }


def compare(records: dict, candidate: str) -> dict:
    paired = {}
    for seed, record in records.items():
        base = record["scores"][BASELINE]
        scores = record["scores"][candidate]
        paired[seed] = {key: 100 * (scores[key] - base[key]) for key in base}
    averages = {key: mean(row[key] for row in paired.values()) for key in next(iter(paired.values()))}
    return {"paired_delta_pp": paired, "mean_delta_pp": averages}


def exploratory_passed(comparison: dict) -> bool:
    return (
        sum(row[PRIMARY] > 0 for row in comparison["paired_delta_pp"].values()) >= 2
        and all(comparison["mean_delta_pp"][key] > 0 for key in CLEAN_CONDITIONS)
    )


def confirmation_record(records: dict, winner: str, comparison: dict, passed: bool) -> dict:
    return {
        "winner": winner,
        "passed_replication": passed,
        "replication_seed": REPLICATION,
        "seeds": records,
        "three_seed_comparison": comparison,
        "three_seed_means": {
            candidate: {
                key: mean(row["scores"][candidate][key] for row in records.values())
                for key in comparison["mean_delta_pp"]
            }
            for candidate in (BASELINE, winner)
        },
    }


def archive_finalist(seed: int, winner: str, expected_scores: dict, data, device) -> None:
    incumbent, shorter, sources, _ = matched_sources(seed, data)
    weights = window_weights(incumbent, shorter, CANDIDATES[winner])
    config = {
        **incumbent["config"],
        "selection": "reconstructed_swa_window",
        "checkpoint_window": {
            "sources": sources,
            "coefficients_swa36_swa41_last": list(CANDIDATES[winner]),
            "arithmetic": "FP64 accumulation then original tensor dtype",
        },
    }
    directory = run_directory(STUDY, "C192", "aug", seed, winner)
    state = {
        "config": config,
        "history": incumbent["history"],
        "best_epoch": incumbent["best_epoch"],
        "selected_model": weights,
        "complete": True,
    }
    with run_lock(directory):
        checkpoint = directory / "checkpoint.pt"
        if checkpoint.exists():
            old = torch.load(checkpoint, map_location="cpu", weights_only=True)
            if old["config"] != config or old["history"] != state["history"] or any(
                not torch.equal(old["selected_model"][key], tensor) for key, tensor in weights.items()
            ):
                raise ValueError(f"Existing {checkpoint} does not match the reconstructed candidate.")
        else:
            with atomic_path(checkpoint) as pending:
                torch.save(state, pending)
        write_fixed_json(directory / "config.json", config)
        write_fixed_json(directory / "history.json", state["history"])

    reevaluated = evaluate_run(data, directory, device, "validation")
    if any(reevaluated["conditions"][key]["macro_f1"] != expected_scores[key] for key in CLEAN_CONDITIONS):
        raise ValueError(f"Independent evaluation disagrees for {winner} seed {seed}.")


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--stage", choices=("screen", "confirm", "explore", "verify-cuda"), required=True)
    args = cli.parse_args()
    device = configure_device("cuda" if args.stage == "verify-cuda" else "cpu")
    torch.set_num_interop_threads(1)
    data = prepare_uci_har(Path("data"))
    STUDY.mkdir(parents=True, exist_ok=True)
    plan = {
        "split": "validation",
        "screen_seeds": list(SCREEN),
        "replication_seed": REPLICATION,
        "primary": PRIMARY,
        "ranking": "Among candidates with positive paired primary in both screen seeds, "
        "nonnegative mean gyro delta, and mean clean delta at least -1 pp, maximize mean primary delta.",
        "replication_rule": "Require positive primary delta on seed 43, nonnegative gyro mean, "
        "and clean mean delta at least -1 pp across all three seeds.",
        "candidate_coefficients_swa36_swa41_last": {name: list(values) for name, values in CANDIDATES.items()},
        "arithmetic": "Approximate recovery from stored FP32 averages of identical trajectories.",
    }
    write_fixed_json(STUDY / "plan.json", plan)
    screening_path = STUDY / "screening.json"
    if args.stage == "screen":
        screening = {str(seed): score_seed(seed, CANDIDATES, data, device) for seed in SCREEN}
        comparisons = {candidate: compare(screening, candidate) for candidate in CANDIDATES}
        qualified = {
            candidate: row["mean_delta_pp"][PRIMARY]
            for candidate, row in comparisons.items()
            if all(delta[PRIMARY] > 0 for delta in row["paired_delta_pp"].values())
            and row["mean_delta_pp"]["clean"] >= -1
            and row["mean_delta_pp"]["gyro_only"] >= 0
        }
        winner = max(qualified, key=qualified.get) if qualified else None
        result = {"environment": environment(device), "seeds": screening, "comparisons": comparisons, "winner": winner}
        write_fixed_json(screening_path, result)
        print(f"Locked winner: {winner}", flush=True)
        return

    screening = read_json(screening_path)
    exploratory_path = STUDY / "exploratory_confirmation.json"
    if args.stage == "verify-cuda":
        exploratory = read_json(exploratory_path)
        if not exploratory["passed_replication"] or exploratory["winner"] != EXPLORATORY:
            raise ValueError("A passing exploratory CPU evaluation is required before the CUDA evaluation.")
        records = {}
        for seed in sorted((*SCREEN, REPLICATION)):
            record = score_seed(seed, (EXPLORATORY,), data, device)
            mismatches = record.pop("cpu_cuda_incumbent_prediction_mismatches")
            if any(mismatches.values()) or record["scores"][BASELINE] != record["archived_cuda_incumbent"]:
                raise ValueError(f"Reevaluated CUDA incumbent differs from its archive for seed {seed}.")
            record["cuda_reevaluation_incumbent_prediction_mismatches"] = mismatches
            records[str(seed)] = record
        comparison = compare(records, EXPLORATORY)
        passed = exploratory_passed(comparison)
        if passed:
            for seed, record in records.items():
                archive_finalist(int(seed), EXPLORATORY, record["scores"][EXPLORATORY], data, device)
        result = confirmation_record(records, EXPLORATORY, comparison, passed)
        write_fixed_json(STUDY / "exploratory_cuda_verification.json", result)
        print(json.dumps(result["three_seed_means"], indent=2), flush=True)
        return

    if args.stage == "explore":
        means = screening["comparisons"][EXPLORATORY]["mean_delta_pp"]
        if screening["winner"] is not None or not all(means[key] > 0 for key in CLEAN_CONDITIONS):
            raise ValueError("Screening results do not meet the basis for this exploratory follow-up.")
        write_fixed_json(STUDY / "exploratory_plan.json", {
            "candidate": EXPLORATORY,
            "screen_seeds": list(SCREEN),
            "replication_seed": REPLICATION,
            "selection": "Highest two-seed single-sensor mean gain with positive mean changes in all "
            "three input conditions. The candidate originally missed the both-seed primary guard "
            "with a -0.06285 pp single-sensor change on seed 44.",
            "acceptance": "Positive mean delta in each input condition and a positive primary delta "
            "in at least two of the three seeds. Verify successful CPU results on CUDA.",
            "first_screen_outcome": screening["winner"],
        })
        records = dict(screening["seeds"])
        records[str(REPLICATION)] = score_seed(REPLICATION, (EXPLORATORY,), data, device)
        comparison = compare(records, EXPLORATORY)
        passed = exploratory_passed(comparison)
        result = confirmation_record(records, EXPLORATORY, comparison, passed)
        write_fixed_json(exploratory_path, result)
        print(json.dumps(result["three_seed_means"], indent=2), flush=True)
        return

    winner = screening["winner"]
    if winner is None:
        print("No candidate met the predeclared screening thresholds.", flush=True)
        return

    records = dict(screening["seeds"])
    verification = score_seed(REPLICATION, (winner,), data, device)
    records[str(REPLICATION)] = verification
    comparison = compare(records, winner)
    combined = comparison["mean_delta_pp"]
    passed = (
        comparison["paired_delta_pp"][str(REPLICATION)][PRIMARY] > 0
        and combined["gyro_only"] >= 0
        and combined["clean"] >= -1
    )
    if passed:
        for seed, record in records.items():
            archive_finalist(int(seed), winner, record["scores"][winner], data, device)
    result = confirmation_record(records, winner, comparison, passed)
    write_fixed_json(STUDY / "confirmation.json", result)
    print(json.dumps(result["three_seed_means"], indent=2), flush=True)


if __name__ == "__main__":
    main()
