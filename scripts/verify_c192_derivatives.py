"""CUDA preflight for two C192 derivatives; does not train official runs."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import torch

from aps360_har import training
from aps360_har.data import CLEAN_CONDITIONS, prepare_uci_har
from aps360_har.experiments import prepare_variant_directory
from aps360_har.models import C192_DERIVED_VARIANTS, M3_VARIANTS, build_model
from aps360_har.storage import write_json


PARAMETERS = {"C192-ThreeHead": 1_456_178, "C192-SensorBranch": 1_491_174}
MASKS = {"clean": (1.0, 1.0), "acc_only": (1.0, 0.0), "gyro_only": (0.0, 1.0)}


def make_inputs(device: torch.device, count: int = 64):
    mask = torch.tensor(list(MASKS.values()), device=device).repeat((count + 2) // 3, 1)[:count]
    signal = torch.randn(count, 6, 128, device=device)
    signal[:, :3] *= mask[:, :1, None]
    signal[:, 3:] *= mask[:, 1:, None]
    return signal, mask


def check_three_head_routing(model, device: torch.device) -> dict:
    assert set(model.classifiers) == set(MASKS)
    model.eval()
    for condition, bits in MASKS.items():
        model.zero_grad(set_to_none=True)
        mask = torch.tensor([bits], device=device).repeat(8, 1)
        signal = torch.randn(8, 6, 128, device=device)
        signal[:, :3] *= mask[:, :1, None]
        signal[:, 3:] *= mask[:, 1:, None]
        calls = {name: [] for name in MASKS}
        handles = [
            head.register_forward_hook(lambda _module, _args, output, name=name: calls[name].append(output))
            for name, head in model.classifiers.items()
        ]
        try:
            logits = model(signal, mask)
        finally:
            for handle in handles:
                handle.remove()
        assert len(calls[condition]) == 1
        assert all(not values for name, values in calls.items() if name != condition)
        assert torch.equal(logits, calls[condition][0])
        torch.nn.functional.cross_entropy(logits, torch.arange(8, device=device) % 6).backward()
        for name, head in model.classifiers.items():
            if name == condition:
                assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in head.parameters())
            else:
                assert all(p.grad is None for p in head.parameters()), f"Inactive head {name} acquired a gradient."

    # Mixed batches must route each row, rather than selecting one head for the batch.
    signal, mask = make_inputs(device, 15)
    calls = {name: [] for name in MASKS}
    handles = [
        head.register_forward_hook(lambda _module, _args, output, name=name: calls[name].append(output))
        for name, head in model.classifiers.items()
    ]
    try:
        with torch.inference_mode():
            logits = model(signal, mask)
    finally:
        for handle in handles:
            handle.remove()
    for name, bits in MASKS.items():
        selected = (mask == torch.tensor(bits, device=device)).all(dim=1)
        assert len(calls[name]) == 1 and calls[name][0].shape[0] == int(selected.sum())
        assert torch.equal(logits[selected], calls[name][0])
    return {"only_selected_head_executes": True, "inactive_head_grad_is_none": True, "mixed_batch_row_routing": True}


def check_sensor_branch_masking(model, device: torch.device) -> dict:
    model.eval()
    assert model.tokenizer.fusion.in_features == 386
    assert model.tokenizer.fusion.out_features == 192
    for condition, bits in MASKS.items():
        mask = torch.tensor([bits], device=device).repeat(4, 1)
        # Deliberately nonzero absent channels ensure output masking is real, not
        # merely a consequence of receiving zero-valued source windows.
        signal = torch.randn(4, 6, 128, device=device)
        with torch.inference_mode():
            acc, gyro = model.tokenizer.sensor_features(signal, mask)
        assert acc.shape == gyro.shape == (4, 32, 192)
        if not bits[0]:
            assert torch.count_nonzero(acc) == 0
        if not bits[1]:
            assert torch.count_nonzero(gyro) == 0
        captured = []
        handle = model.tokenizer.fusion.register_forward_pre_hook(lambda _module, args: captured.append(args[0].detach().clone()))
        try:
            with torch.inference_mode():
                tokens = model.tokenizer(signal, mask)
        finally:
            handle.remove()
        assert tokens.shape == (4, 32, 192)
        assert len(captured) == 1 and captured[0].shape == (4, 32, 386)
        assert torch.equal(captured[0][..., -2:], mask[:, None, :].expand(-1, 32, -1))
        assert torch.equal(captured[0][..., :192], acc)
        assert torch.equal(captured[0][..., 192:384], gyro)
    return {"missing_branch_features_are_zero": True, "fusion_input_includes_two_mask_bits": True, "fusion_dimensions": [386, 192]}


def check_exact_resume(variant: str, data, device: torch.device, destination: Path, suffix: str) -> dict:
    root = destination / "resume" / variant / "runs" / "aug" / "42"
    uninterrupted_dir = root / f"uninterrupted-{suffix}"
    resumed_dir = root / f"resumed-{suffix}"
    experiment = training.Experiment("m3", "aug", 42, 2, 1e-3, True, variant=variant)
    assert not uninterrupted_dir.exists() and not resumed_dir.exists()
    training.train_run(experiment, data, uninterrupted_dir, device)
    original_write = training.write_json

    def interrupt_after_checkpoint(path, value):
        original_write(path, value)
        if path == resumed_dir / "history.json" and len(value) == 1:
            raise RuntimeError("intentional derivative preflight interruption")

    with patch.object(training, "write_json", interrupt_after_checkpoint):
        try:
            training.train_run(experiment, data, resumed_dir, device)
        except RuntimeError as exc:
            assert str(exc) == "intentional derivative preflight interruption"
        else:
            raise AssertionError("Resume preflight did not interrupt after epoch 1.")
    training.train_run(experiment, data, resumed_dir, device)
    uninterrupted = torch.load(uninterrupted_dir / "checkpoint.pt", map_location="cpu", weights_only=True)
    resumed = torch.load(resumed_dir / "checkpoint.pt", map_location="cpu", weights_only=True)
    assert uninterrupted["complete"] and resumed["complete"]
    assert uninterrupted["config"] == resumed["config"]
    assert uninterrupted["selected_model"].keys() == resumed["selected_model"].keys()
    assert all(torch.equal(value, resumed["selected_model"][name]) for name, value in uninterrupted["selected_model"].items())
    assert [row["order_sha256"] for row in uninterrupted["history"]] == [row["order_sha256"] for row in resumed["history"]]
    assert [row["train_loss"] for row in uninterrupted["history"]] == [row["train_loss"] for row in resumed["history"]]
    before = json.loads((resumed_dir / "summary.json").read_text(encoding="utf-8"))
    training.train_run(experiment, data, resumed_dir, device)
    after = json.loads((resumed_dir / "summary.json").read_text(encoding="utf-8"))
    assert before == after, "Completed-run replay changed its summary."
    evaluated = training.evaluate_run(data, resumed_dir, device, "validation")
    for condition in CLEAN_CONDITIONS:
        assert evaluated["conditions"][condition]["macro_f1"] == resumed["history"][-1]["validation"][condition]["macro_f1"]
    return {
        "exact_cuda_resume": True, "completed_run_is_idempotent": True,
        "validation_checkpoint_reconstruction": True,
        "uninterrupted_directory": str(uninterrupted_dir.resolve()), "resumed_directory": str(resumed_dir.resolve()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("_checks/c192-derived-v1"))
    args = parser.parse_args()
    project = Path(__file__).resolve().parents[1]
    destination = args.output_dir if args.output_dir.is_absolute() else project / args.output_dir
    destination.mkdir(parents=True, exist_ok=True)
    suffix = uuid4().hex[:10]
    device = training.configure_device("cuda")
    assert device.type == "cuda"
    data = prepare_uci_har(project / "data")
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(), "scope": "CUDA preflight and short resume fixtures; not official training",
        "environment": training.environment(device), "source": training.source_identity(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "parent_c192": {}, "variants": {},
    }

    for seed in (42, 43, 44):
        run = project / "experiments" / "m3" / "C192" / "runs" / "aug" / str(seed) / "m3-structure-v2"
        checkpoint = torch.load(run / "checkpoint.pt", map_location="cpu", weights_only=True)
        assert checkpoint["config"]["architecture"] == M3_VARIANTS["C192"]
        assert training.dataset_identity(data) == checkpoint["config"]["data"]
        assert report["environment"] == checkpoint["config"]["environment"]
        torch.manual_seed(seed)
        model = build_model("m3", checkpoint["config"]["architecture"])
        assert training.weights_digest(model) == checkpoint["config"]["initial_weights_sha256"]
        model.load_state_dict(checkpoint["selected_model"], strict=True)
        model.to(device)
        loaders = {condition: training.make_loader(data.dataset("validation", condition), device) for condition in CLEAN_CONDITIONS}
        scores = training.validation_scores(model, loaders, device)
        for condition in CLEAN_CONDITIONS:
            expected = checkpoint["history"][-1]["validation"][condition]
            assert scores[condition]["macro_f1"] == expected["macro_f1"]
            assert abs(scores[condition]["loss"] - expected["loss"]) < 1e-5
        report["parent_c192"][str(seed)] = {"initialization_matches": True, "final_validation_matches": True, "scores": scores}
        del model, checkpoint

    for variant, architecture in C192_DERIVED_VARIANTS.items():
        prepare_variant_directory(project / "experiments" / "m3", variant)
        gc.collect()
        torch.cuda.empty_cache()
        torch.manual_seed(42)
        model = build_model("m3", architecture).to(device)
        parameters = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
        assert parameters == PARAMETERS[variant], (variant, parameters)
        signal, mask = make_inputs(device)
        model.train()
        torch.cuda.reset_peak_memory_stats(device)
        logits = model(signal, mask)
        assert logits.shape == (64, 6) and torch.isfinite(logits).all()
        torch.nn.functional.cross_entropy(logits, torch.arange(64, device=device) % 6).backward()
        assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all() for parameter in model.parameters())
        try:
            model(signal[:1], torch.zeros(1, 2, device=device))
        except ValueError:
            pass
        else:
            raise AssertionError("A fully missing sensor input was accepted.")
        tests = check_three_head_routing(model, device) if variant == "C192-ThreeHead" else check_sensor_branch_masking(model, device)
        model.eval()
        with torch.inference_mode():
            expected = model(signal, mask).clone()
        path = destination / f"{variant}-roundtrip-{suffix}.pt"
        torch.save({"architecture": architecture, "state_dict": model.state_dict()}, path)
        loaded = torch.load(path, map_location="cpu", weights_only=True)
        reconstructed = build_model("m3", loaded["architecture"]).to(device)
        reconstructed.load_state_dict(loaded["state_dict"], strict=True)
        reconstructed.eval()
        with torch.inference_mode():
            assert torch.equal(expected, reconstructed(signal, mask))
        report["variants"][variant] = {
            "architecture": architecture, "parameters": parameters, "mixed_batch_64_forward_backward": True,
            "fully_missing_input_rejected": True, "serialization_predictions_exact": True,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(device), **tests,
        }
        del model, reconstructed, loaded, signal, mask, logits, expected

    for variant in C192_DERIVED_VARIANTS:
        report["variants"][variant]["resume"] = check_exact_resume(variant, data, device, destination, suffix)
    report_path = destination / "cuda_preflight.json"
    if report_path.exists():
        previous = destination / f"cuda_preflight-{suffix}.json"
        write_json(previous, report)
        print(f"CUDA derivative preflight passed: {previous}", flush=True)
    else:
        write_json(report_path, report)
        print(f"CUDA derivative preflight passed: {report_path}", flush=True)


if __name__ == "__main__":
    main()
