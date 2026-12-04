"""CUDA preflight: legacy compatibility, variant gradients and exact resume."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import torch

from aps360_har import training
from aps360_har.data import CLEAN_CONDITIONS, prepare_uci_har
from aps360_har.experiments import prepare_variant_directory
from aps360_har.models import M3_VARIANTS, build_model
from aps360_har.storage import write_json


def main() -> None:
    project = Path(__file__).resolve().parents[1]
    destination = project / "_checks" / "m3-v2"
    destination.mkdir(parents=True, exist_ok=True)
    device = training.configure_device("cuda")
    data = prepare_uci_har(project / "data")
    report = {"environment": training.environment(device), "legacy": {}, "variants": {}}

    # Read the original checkpoints without rewriting any first-round artifacts.
    for seed in (42, 43, 44):
        path = project / "runs" / "m3" / "aug" / str(seed) / "uci-v1" / "checkpoint.pt"
        old = torch.load(path, map_location="cpu", weights_only=True)
        torch.manual_seed(seed)
        model = build_model("m3")
        assert training.weights_digest(model) == old["config"]["initial_weights_sha256"]
        assert training.dataset_identity(data) == old["config"]["data"]
        assert report["environment"] == old["config"]["environment"]
        model.load_state_dict(old["selected_model"], strict=True)
        model.to(device)
        loaders = {name: training.make_loader(data.dataset("validation", name), device) for name in CLEAN_CONDITIONS}
        scores = training.validation_scores(model, loaders, device)
        expected = old["history"][-1]["validation"]
        for name in CLEAN_CONDITIONS:
            assert scores[name]["macro_f1"] == expected[name]["macro_f1"]
            assert abs(scores[name]["loss"] - expected[name]["loss"]) < 1e-5
        report["legacy"][str(seed)] = {"initialization_matches": True, "final_validation_matches": True, "scores": scores}
        del model, old

    expected_counts = {"D192": 929670, "F192": 1373190, "C192": 1417958}
    for variant, architecture in M3_VARIANTS.items():
        prepare_variant_directory(project / "experiments" / "m3", variant)
        torch.manual_seed(42)
        model = build_model("m3", architecture).to(device)
        assert sum(p.numel() for p in model.parameters()) == expected_counts[variant]
        mask = torch.tensor([[1., 1.], [1., 0.], [0., 1.]], device=device).repeat(22, 1)[:64]
        signal = torch.randn(64, 6, 128, device=device)
        signal[:, :3] *= mask[:, :1, None]
        signal[:, 3:] *= mask[:, 1:, None]
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        logits = model(signal, mask)
        assert logits.shape == (64, 6) and torch.isfinite(logits).all()
        torch.nn.functional.cross_entropy(logits, torch.arange(64, device=device) % 6).backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
        try:
            model(signal[:1], torch.zeros(1, 2, device=device))
        except ValueError:
            pass
        else:
            raise AssertionError("Unavailable input was accepted")
        report["variants"][variant] = {
            "parameters": expected_counts[variant], "batch_64_forward_backward": True,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
        }
        del model, signal, mask, logits

    # Interrupt immediately after a valid epoch checkpoint and compare the resumed
    # weights against an uninterrupted run with exactly the same configuration.
    root = destination / "resume" / "D192" / "runs" / "aug" / "42"
    experiment = training.Experiment("m3", "aug", 42, 2, 1e-3, True, variant="D192")
    full_dir, resumed_dir = root / "uninterrupted", root / "resumed"
    assert not full_dir.exists() and not resumed_dir.exists(), "Preflight resume fixtures already exist; inspect them before rerunning."
    training.train_run(experiment, data, full_dir, device)
    original_write = training.write_json

    def interrupt_after_checkpoint(path, value):
        original_write(path, value)
        if path == resumed_dir / "history.json" and len(value) == 1:
            raise RuntimeError("intentional preflight interruption")

    with patch.object(training, "write_json", interrupt_after_checkpoint):
        try:
            training.train_run(experiment, data, resumed_dir, device)
        except RuntimeError as exc:
            assert str(exc) == "intentional preflight interruption"
        else:
            raise AssertionError("Resume check did not interrupt")
    training.train_run(experiment, data, resumed_dir, device)
    full = torch.load(full_dir / "checkpoint.pt", map_location="cpu", weights_only=True)
    resumed = torch.load(resumed_dir / "checkpoint.pt", map_location="cpu", weights_only=True)
    assert full["complete"] and resumed["complete"]
    assert all(torch.equal(full["selected_model"][name], value) for name, value in resumed["selected_model"].items())
    assert [r["order_sha256"] for r in full["history"]] == [r["order_sha256"] for r in resumed["history"]]
    before = json.loads((resumed_dir / "summary.json").read_text())
    training.train_run(experiment, data, resumed_dir, device)
    after = json.loads((resumed_dir / "summary.json").read_text())
    assert before == after, "Skipping a completed run changed its summary."
    training.evaluate_run(data, resumed_dir, device, "validation")
    report["exact_cuda_resume"] = True
    report["completed_run_is_idempotent"] = True
    report["validation_checkpoint_reconstruction"] = True
    write_json(destination / "cuda_preflight.json", report)
    print(f"CUDA preflight passed: {destination / 'cuda_preflight.json'}", flush=True)


if __name__ == "__main__":
    main()
