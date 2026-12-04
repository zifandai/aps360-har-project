"""Interpolate the final raw and SWA C192 weights and evaluate on validation."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch

from aps360_har.__main__ import SEEDS, run_id
from aps360_har.data import CLEAN_CONDITIONS, prepare_uci_har
from aps360_har.experiments import run_directory
from aps360_har.storage import atomic_path, write_json
from aps360_har.training import Experiment, architecture_for, configure_device, dataset_identity, evaluate_run, run_lock


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_swa_source(directory: Path, seed: int, data):
    checkpoint = directory / "checkpoint.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"No SWA checkpoint at {checkpoint}.")
    with run_lock(directory), checkpoint.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        stream.seek(0)
        state = torch.load(stream, map_location="cpu", weights_only=True)
        config = state["config"]
        if read_json(directory / "config.json") != config:
            raise ValueError(f"Archived config does not match {checkpoint}.")

    experiment = config["experiment"]
    expected = {"model": "m3", "variant": "C192", "condition": "aug", "seed": seed, "smoke": False}
    if any(experiment.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Expected a completed C192 aug SWA run for seed {seed} at {checkpoint}.")
    if config["architecture"] != architecture_for(Experiment(**experiment)) or config["data"] != dataset_identity(data):
        raise ValueError(f"C192 architecture or dataset differs in {checkpoint}.")
    if config["selection"] != "final_swa" or not state["complete"]:
        raise ValueError(f"Expected a completed final_swa checkpoint at {checkpoint}.")
    epochs = experiment["epochs"]
    start_epoch = experiment["swa_start_epoch"]
    snapshot_count = int(state["swa_model"]["n_averaged"].item())
    if (not 1 <= start_epoch <= epochs or state["best_epoch"] != epochs
            or len(state["history"]) != epochs or snapshot_count != epochs - start_epoch + 1):
        raise ValueError(f"Inconsistent SWA snapshot count or history in {checkpoint}.")
    return state, digest, snapshot_count


def blend_weights(source: dict, alpha: float) -> dict:
    raw, average = source["last_model"], source["selected_model"]
    if raw.keys() != average.keys():
        raise ValueError("Raw and averaged checkpoint keys differ.")
    result = {}
    for name, raw_tensor in raw.items():
        average_tensor = average[name]
        if (raw_tensor.shape != average_tensor.shape or raw_tensor.dtype != average_tensor.dtype
                or not torch.equal(average_tensor, source["swa_model"][f"module.{name}"])):
            raise ValueError(f"Inconsistent raw or SWA tensor for {name}.")
        if raw_tensor.is_floating_point():
            result[name] = torch.lerp(raw_tensor, average_tensor, alpha)
            if not torch.isfinite(result[name]).all():
                raise ValueError(f"Non-finite blended weights for {name}.")
        elif torch.equal(raw_tensor, average_tensor):
            result[name] = raw_tensor
        else:
            raise ValueError(f"Non-floating model state differs for {name}.")
    return result


def archive_blend(directory: Path, source_directory: Path, source: dict, digest: str, snapshots: int, alpha: float) -> dict:
    config = {
        **source["config"],
        "selection": "final_swa_blend",
        "checkpoint_blend": {
            "swa_fraction": alpha,
            "swa_snapshots_averaged": snapshots,
            "source_run_id": source_directory.name,
            "source_checkpoint_sha256": digest,
        },
    }
    history = source["history"]
    selected_model = blend_weights(source, alpha)
    with run_lock(directory):
        documents = {directory / "config.json": config, directory / "history.json": history}
        for path, expected in documents.items():
            if path.exists() and read_json(path) != expected:
                raise ValueError(f"Existing {path} differs. Choose another --run-id.")

        checkpoint = directory / "checkpoint.pt"
        if checkpoint.exists():
            existing = torch.load(checkpoint, map_location="cpu", weights_only=True)
            if (existing.get("config") != config or existing.get("history") != history
                    or existing.get("best_epoch") != source["best_epoch"] or existing.get("complete") is not True
                    or existing["selected_model"].keys() != selected_model.keys()
                    or any(not torch.equal(existing["selected_model"][name], weight)
                           for name, weight in selected_model.items())):
                raise ValueError(f"Existing {checkpoint} differs. Choose another --run-id.")
        else:
            state = {
                "config": config, "history": history, "best_epoch": source["best_epoch"],
                "selected_model": selected_model, "complete": True,
            }
            with atomic_path(checkpoint) as pending:
                torch.save(state, pending)

        for path, expected in documents.items():
            if not path.exists():
                write_json(path, expected)
    return config


def validation_metrics(directory: Path, config: dict, data, device: torch.device) -> dict:
    path = directory / "metrics_validation.json"
    if path.exists():
        metrics = read_json(path)
        if metrics.get("split") != "validation" or metrics.get("config") != config:
            raise ValueError(f"Existing {path} differs. Choose another --run-id.")
        if (directory / "predictions_validation.csv").is_file():
            return metrics
    return evaluate_run(data, directory, device, "validation")


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--experiments-dir", type=Path, default=Path("experiments/m3/tuning/c192-refine-v1"))
    cli.add_argument("--data-dir", type=Path, default=Path("data"))
    cli.add_argument("--source-run-id", type=run_id, default="swa-41-to-60")
    cli.add_argument("--run-id", type=run_id, help="destination ID; defaults to swa-blend-0p25 for alpha 0.25")
    cli.add_argument("--seed", type=int, choices=SEEDS, nargs="+", default=SEEDS)
    cli.add_argument("--alpha", type=float, default=0.25, help="fraction of averaged weights in the final interpolation")
    cli.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = cli.parse_args()
    if not 0 < args.alpha < 1:
        cli.error("--alpha must be strictly between 0 and 1")
    destination_id = args.run_id or f"swa-blend-{str(args.alpha).replace('.', 'p')}"

    try:
        device = configure_device(args.device)
        data = prepare_uci_har(args.data_dir)
        for seed in dict.fromkeys(args.seed):
            source_directory = run_directory(args.experiments_dir, "C192", "aug", seed, args.source_run_id)
            destination = run_directory(args.experiments_dir, "C192", "aug", seed, destination_id)
            if source_directory.resolve() == destination.resolve():
                raise ValueError("Source and destination must be different runs.")
            source, digest, snapshots = load_swa_source(source_directory, seed, data)
            config = archive_blend(destination, source_directory, source, digest, snapshots, args.alpha)
            metrics = validation_metrics(destination, config, data, device)
            scores = ", ".join(f"{name}={100 * metrics['conditions'][name]['macro_f1']:.2f}%" for name in CLEAN_CONDITIONS)
            print(f"C192 seed {seed} ({destination.name}): {scores}\n  {destination / 'metrics_validation.json'}", flush=True)
    except (OSError, RuntimeError, ValueError, KeyError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
