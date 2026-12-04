"""Train, resume, and evaluate the UCI HAR experiments."""

from __future__ import annotations

import csv
import gc
import hashlib
import json
import math
import os
import platform
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.optim.swa_utils import AveragedModel
from torch.utils.data import DataLoader

from .data import CLASS_NAMES, CLEAN_CONDITIONS, EVAL_CONDITIONS, HARData
from .metrics import classification_metrics
from .models import C192_DERIVED_VARIANTS, M3_VARIANTS, build_model
from .storage import atomic_path, write_json

BATCH_SIZE = 64
PATIENCE = 8
WEIGHT_DECAY = 1e-4


@dataclass(frozen=True)
class Experiment:
    model: str
    condition: str
    seed: int
    epochs: int
    lr: float
    smoke: bool
    variant: str | None = None
    batch_size: int = BATCH_SIZE
    weight_decay: float = WEIGHT_DECAY
    optimizer: str = "Adam"
    encoder_dropout: float | None = None
    classifier_dropout: float | None = None
    cosine_start_epoch: int | None = None
    cosine_min_lr: float | None = None
    swa_start_epoch: int | None = None
    label_smoothing: float = 0.0
    gyro_only_loss_weight: float = 1.0
    gyro_only_label_smoothing: float | None = None

    def __post_init__(self) -> None:
        if not 0.0 <= self.label_smoothing <= 1.0:
            raise ValueError("--label-smoothing must be finite and between 0 and 1.")
        if not math.isfinite(self.gyro_only_loss_weight) or self.gyro_only_loss_weight <= 0.0:
            raise ValueError("--gyro-only-loss-weight must be finite and positive.")
        if self.gyro_only_loss_weight != 1.0 and (
            self.model != "m3" or self.variant is None or self.condition != "aug"
        ):
            raise ValueError("A nondefault --gyro-only-loss-weight requires a named M3 variant with --condition aug.")
        if self.gyro_only_label_smoothing is not None:
            if not 0.0 <= self.gyro_only_label_smoothing <= 1.0:
                raise ValueError("--gyro-only-label-smoothing must be finite and between 0 and 1.")
            if self.model != "m3" or self.variant is None or self.condition != "aug":
                raise ValueError("--gyro-only-label-smoothing requires a named M3 variant with --condition aug.")
        if self.swa_start_epoch is not None:
            if self.model != "m3" or self.variant is None:
                raise ValueError("--swa-start-epoch requires a named M3 variant.")
            if not 1 <= self.swa_start_epoch <= self.epochs:
                raise ValueError("--swa-start-epoch must be at least 1 and at most --epochs.")
        if self.cosine_start_epoch is None and self.cosine_min_lr is None:
            return
        if self.cosine_start_epoch is None or self.cosine_min_lr is None:
            raise ValueError("Use --cosine-start-epoch and --cosine-min-lr together.")
        if self.smoke:
            raise ValueError("Cosine decay requires a full training run. Remove --smoke.")
        if not 1 <= self.cosine_start_epoch < self.epochs:
            raise ValueError("--cosine-start-epoch must be at least 1 and less than --epochs.")
        if not (math.isfinite(self.cosine_min_lr) and 0 <= self.cosine_min_lr < self.lr):
            raise ValueError("--cosine-min-lr must be finite, nonnegative, and less than --lr.")


def architecture_for(experiment: Experiment) -> dict | None:
    if experiment.variant is None:
        if experiment.encoder_dropout is not None or experiment.classifier_dropout is not None:
            raise ValueError("Dropout overrides require a named M3 variant.")
        return None
    registry = {**M3_VARIANTS, **C192_DERIVED_VARIANTS}
    if experiment.model != "m3" or experiment.variant not in registry:
        raise ValueError("Choose an approved M3 architecture with --model m3.")
    architecture = dict(registry[experiment.variant])
    for field in ("encoder_dropout", "classifier_dropout"):
        value = getattr(experiment, field)
        if value is not None:
            architecture[field] = value
    return architecture


def experiment_metadata(experiment: Experiment) -> dict:
    metadata = asdict(experiment)
    if experiment.cosine_start_epoch is None:
        del metadata["cosine_start_epoch"]
        del metadata["cosine_min_lr"]
    if experiment.swa_start_epoch is None:
        del metadata["swa_start_epoch"]
    if experiment.label_smoothing == 0.0:
        del metadata["label_smoothing"]
    if experiment.gyro_only_loss_weight == 1.0:
        del metadata["gyro_only_loss_weight"]
    if experiment.gyro_only_label_smoothing is None:
        del metadata["gyro_only_label_smoothing"]
    # Preserve the exact legacy configuration schema for old checkpoints.
    defaults = {
        "variant": None, "batch_size": BATCH_SIZE, "weight_decay": WEIGHT_DECAY,
        "optimizer": "Adam", "encoder_dropout": None, "classifier_dropout": None,
    }
    if experiment.variant is None:
        for field, default in defaults.items():
            if metadata[field] == default:
                del metadata[field]
    return metadata


def source_identity() -> dict:
    files = {}
    digest = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        value = hashlib.sha256(path.read_bytes()).hexdigest()
        files[path.name] = value
        digest.update(path.name.encode("utf-8"))
        digest.update(value.encode("ascii"))
    return {"sha256": digest.hexdigest(), "files": files}


def validate_run_identity(directory: Path, variant: str | None) -> None:
    if variant is not None and (
        len(directory.parents) < 4
        or directory.parents[2].name != "runs"
        or directory.parents[3].name != variant
    ):
        raise ValueError(f"Run path does not match M3 variant {variant}: {directory}")


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def configure_device(request: str) -> torch.device:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if request == "auto":
        request = "cuda" if torch.cuda.is_available() else "cpu"
    if request == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Check your PyTorch install or select --device cpu.")

    torch.set_num_threads(min(4, os.cpu_count() or 1))
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    return torch.device(request)


def environment(device: torch.device) -> dict:
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pytorch": str(torch.__version__),
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor(),
        "cuda_runtime": torch.version.cuda,
        "deterministic": torch.are_deterministic_algorithms_enabled(),
    }


@contextmanager
def run_lock(directory: Path):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".lock").open("a+b") as lock:
        lock.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(f"Another process is using {directory}") from exc
        yield


def dataset_identity(data: HARData) -> dict:
    return {
        "uci_sha256": data.archive_sha256,
        "uci_inner_sha256": data.inner_archive_sha256,
        "manifest_sha256": data.manifest_sha256,
        "preprocessing_sha256": data.preprocessing_sha256,
    }


def weights_digest(model: nn.Module) -> str:
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        digest.update(name.encode("utf-8"))
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def make_loader(dataset, device: torch.device, order: list[int] | None = None, batch_size: int = BATCH_SIZE) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=order,
        pin_memory=device.type == "cuda",
        generator=torch.Generator().manual_seed(0),
    )


def move_batch(batch, device: torch.device):
    features, targets, _ = batch
    features = features.to(device, non_blocking=True)
    targets = targets.to(device, non_blocking=True)
    return features[:, :6], features[:, 6:, 0], targets


class LateCosineLR(torch.optim.lr_scheduler.LRScheduler):
    """Hold the initial learning rate, then reach the floor at the final update."""

    def __init__(self, optimizer, hold_updates: int, total_updates: int, min_lr: float):
        self.hold_updates = hold_updates
        self.total_updates = total_updates
        self.min_lr = min_lr
        super().__init__(optimizer)

    def get_lr(self) -> list[float]:
        # The scheduler prepares the next update, including update 1 at construction.
        next_update = self.last_epoch + 1
        if next_update <= self.hold_updates:
            return list(self.base_lrs)
        if next_update >= self.total_updates:
            return [self.min_lr] * len(self.base_lrs)
        progress = (next_update - self.hold_updates) / (self.total_updates - self.hold_updates)
        factor = (1.0 + math.cos(math.pi * progress)) / 2.0
        return [self.min_lr + (base_lr - self.min_lr) * factor for base_lr in self.base_lrs]


def training_cross_entropy(
    logits, targets, mask, label_smoothing: float, gyro_only_loss_weight: float,
    gyro_only_label_smoothing: float | None = None,
):
    if gyro_only_label_smoothing == label_smoothing:
        gyro_only_label_smoothing = None
    if gyro_only_loss_weight == 1.0 and gyro_only_label_smoothing is None:
        return nn.functional.cross_entropy(logits, targets, label_smoothing=label_smoothing)

    losses = nn.functional.cross_entropy(logits, targets, reduction="none", label_smoothing=label_smoothing)
    gyro_only = (mask[:, 0] == 0) & (mask[:, 1] == 1)
    if gyro_only_label_smoothing is not None:
        gyro_losses = nn.functional.cross_entropy(
            logits, targets, reduction="none", label_smoothing=gyro_only_label_smoothing,
        )
        losses = torch.where(gyro_only, gyro_losses, losses)
    if gyro_only_loss_weight == 1.0:
        return losses.mean()

    weights = torch.ones_like(losses, dtype=torch.float64)
    weights.masked_fill_(gyro_only, gyro_only_loss_weight)
    # Scale both weights equally so all positive finite values can be normalized in a batch.
    weights /= weights.max()
    return ((losses * weights).sum() / weights.sum()).to(losses.dtype)


def train_epoch(
    model, loader, optimizer, device, scheduler: LateCosineLR | None = None, *,
    label_smoothing: float = 0.0, gyro_only_loss_weight: float = 1.0,
    gyro_only_label_smoothing: float | None = None,
) -> float:
    model.train()
    loss_sum = torch.zeros((), device=device)
    count = 0
    for batch in loader:
        signal, mask, targets = move_batch(batch, device)
        optimizer.zero_grad(set_to_none=True)
        loss = training_cross_entropy(
            model(signal, mask), targets, mask, label_smoothing, gyro_only_loss_weight, gyro_only_label_smoothing,
        )
        loss.backward()
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        loss_sum += loss.detach() * targets.numel()
        count += targets.numel()
    result = loss_sum.item() / count
    if not np.isfinite(result):
        raise RuntimeError("Training loss is non-finite. The previous epoch checkpoint was preserved.")
    return result


@torch.inference_mode()
def predict(model, loader, device):
    model.eval()
    labels, predictions, subjects, batch_losses = [], [], [], []
    for batch in loader:
        signal, mask, targets = move_batch(batch, device)
        logits = model(signal, mask)
        batch_losses.append(nn.functional.cross_entropy(logits, targets, reduction="sum"))
        labels.append(batch[1].numpy())
        subjects.append(batch[2].numpy())
        predictions.append(logits.argmax(dim=1).cpu().numpy())
    labels = np.concatenate(labels)
    return (
        labels,
        np.concatenate(predictions),
        np.concatenate(subjects),
        torch.stack(batch_losses).sum().item() / len(labels),
    )


def validation_scores(model, loaders, device) -> dict:
    scores = {}
    for condition, loader in loaders.items():
        labels, predictions, _, loss = predict(model, loader, device)
        stats = classification_metrics(labels, predictions)
        scores[condition] = {"loss": loss, "macro_f1": stats["macro_f1"], "accuracy": stats["accuracy"]}
    return scores


def plot_history(history: list[dict], destination: Path) -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(10, 4), layout="constrained")
    FigureCanvasAgg(figure)
    loss_ax, f1_ax = figure.subplots(1, 2)
    epochs = [row["epoch"] for row in history]
    loss_ax.plot(epochs, [row["train_loss"] for row in history], label="Train")
    for condition in CLEAN_CONDITIONS:
        loss_ax.plot(epochs, [row["validation"][condition]["loss"] for row in history], label=condition)
        f1_ax.plot(epochs, [row["validation"][condition]["macro_f1"] for row in history], label=condition)
    loss_ax.set(xlabel="Epoch", ylabel="Cross-entropy", title="Train and validation loss")
    f1_ax.set(xlabel="Epoch", ylabel="Macro-F1", title="Validation by input condition", ylim=(0, 1))
    loss_ax.legend()
    f1_ax.legend()
    with atomic_path(destination) as pending:
        figure.savefig(pending, dpi=140)


def train_run(experiment: Experiment, data: HARData, directory: Path, device: torch.device) -> dict:
    wall_start = perf_counter()
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    architecture = architecture_for(experiment)
    validate_run_identity(directory, experiment.variant)
    if experiment.batch_size < 1 or not np.isfinite(experiment.lr) or experiment.lr <= 0:
        raise ValueError("Batch size and learning rate must be positive.")
    if not np.isfinite(experiment.weight_decay) or experiment.weight_decay < 0:
        raise ValueError("Weight decay must be finite and nonnegative.")
    if experiment.optimizer not in ("Adam", "AdamW"):
        raise ValueError("Optimizer must be Adam or AdamW.")
    swa_start_epoch = experiment.swa_start_epoch
    with run_lock(directory):
        config_path = directory / "config.json"
        checkpoint_path = directory / "checkpoint.pt"
        summary_path = directory / "summary.json"
        config = {
            "experiment": experiment_metadata(experiment),
            "data": dataset_identity(data),
            "environment": environment(device),
            "batch_size": experiment.batch_size,
            "optimizer": experiment.optimizer,
            "weight_decay": experiment.weight_decay,
            "selection": "final_epoch" if experiment.model == "m3" else "validation_mean_macro_f1",
            "early_stopping_patience": None if experiment.model == "m3" else PATIENCE,
        }
        if swa_start_epoch is not None:
            config["selection"] = "final_swa"
        if architecture is not None:
            config["architecture"] = architecture
            config["source"] = source_identity()
            config["precision"] = "float32"
        torch.manual_seed(experiment.seed)
        model = build_model(experiment.model, architecture).to(device)
        optimizer_type = getattr(torch.optim, experiment.optimizer)
        optimizer = optimizer_type(model.parameters(), lr=experiment.lr, weight_decay=experiment.weight_decay)
        config["parameters"] = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
        config["initial_weights_sha256"] = weights_digest(model)
        swa_model = None
        if swa_start_epoch is not None:
            batch_norm_layers = (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.SyncBatchNorm)
            if any(isinstance(module, batch_norm_layers) for module in model.modules()):
                raise ValueError("--swa-start-epoch requires a model without batch normalization.")
            swa_model = AveragedModel(model)

        train_data = data.dataset("train", experiment.condition)
        scheduler = None
        if experiment.cosine_start_epoch is not None and experiment.cosine_min_lr is not None:
            updates_per_epoch = math.ceil(len(train_data) / experiment.batch_size)
            scheduler = LateCosineLR(
                optimizer, experiment.cosine_start_epoch * updates_per_epoch,
                experiment.epochs * updates_per_epoch, experiment.cosine_min_lr,
            )
        val_loaders = {
            name: make_loader(data.dataset("validation", name), device, batch_size=experiment.batch_size)
            for name in CLEAN_CONDITIONS
        }
        config["train_positions"] = len(train_data)
        state = {
            "config": config, "history": [], "best_f1": -1.0, "best_epoch": 0,
            "selected_model": None, "complete": False,
        }
        if checkpoint_path.exists():
            state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            if state["config"] != config:
                previous_settings = {key: value for key, value in state["config"].items() if key != "source"}
                requested_settings = {key: value for key, value in config.items() if key != "source"}
                if not state["complete"] or previous_settings != requested_settings:
                    raise ValueError(f"Run configuration changed in {directory}. Choose another --run-id.")
            if state["complete"] and summary_path.is_file():
                # Completed compatible runs remain immutable after additive source updates.
                return json.loads(summary_path.read_text(encoding="utf-8"))
            if state["complete"]:
                config = state["config"]
            if not state["complete"]:
                model.load_state_dict(state["last_model"])
                optimizer.load_state_dict(state["optimizer"])
                if scheduler is not None:
                    scheduler.load_state_dict(state["scheduler"])
                if swa_model is not None:
                    swa_model.load_state_dict(state["swa_model"])
                torch.set_rng_state(state["cpu_rng"])
                if device.type == "cuda":
                    torch.cuda.set_rng_state(state["cuda_rng"], device)
        write_json(config_path, config)

        synchronize(device)
        prior_wall_seconds = state.get("wall_seconds", 0.0)
        was_complete = state["complete"]
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        if not state["complete"]:
            for epoch in range(len(state["history"]) + 1, experiment.epochs + 1):
                order_generator = torch.Generator().manual_seed(experiment.seed + epoch)
                order = torch.randperm(len(train_data), generator=order_generator)
                if experiment.smoke:
                    order = order[: 2 * experiment.batch_size]
                loader = make_loader(train_data, device, order.tolist(), experiment.batch_size)

                synchronize(device)
                start = perf_counter()
                train_loss = train_epoch(
                    model, loader, optimizer, device, scheduler, label_smoothing=experiment.label_smoothing,
                    gyro_only_loss_weight=experiment.gyro_only_loss_weight,
                    gyro_only_label_smoothing=experiment.gyro_only_label_smoothing,
                )
                synchronize(device)
                train_seconds = perf_counter() - start
                start = perf_counter()
                validation = validation_scores(model, val_loaders, device)
                averaged_validation = None
                if swa_model is not None and swa_start_epoch is not None and epoch >= swa_start_epoch:
                    swa_model.update_parameters(model)
                    if epoch == experiment.epochs:
                        averaged_validation = validation_scores(swa_model.module, val_loaders, device)
                synchronize(device)
                val_seconds = perf_counter() - start
                mean_f1 = sum(row["macro_f1"] for row in validation.values()) / len(validation)
                order_sha = hashlib.sha256(order.numpy().astype("<i8", copy=False).tobytes()).hexdigest()
                state["history"].append({
                    "epoch": epoch, "updates": len(loader), "order_sha256": order_sha,
                    "train_loss": train_loss, "validation": validation, "validation_mean_macro_f1": mean_f1,
                    "train_seconds": train_seconds, "validation_seconds": val_seconds,
                    "validation_single_sensor_mean_macro_f1": (
                        validation["acc_only"]["macro_f1"] + validation["gyro_only"]["macro_f1"]
                    ) / 2,
                })

                if experiment.model == "m3" or mean_f1 > state["best_f1"]:
                    selected_model = model
                    selected_f1 = mean_f1
                    if averaged_validation is not None:
                        selected_model = swa_model.module
                        selected_f1 = sum(row["macro_f1"] for row in averaged_validation.values()) / len(averaged_validation)
                        state["selected_averaged_validation"] = averaged_validation
                    state["best_f1"] = selected_f1
                    state["best_epoch"] = epoch
                    state["selected_model"] = {
                        key: value.detach().cpu().clone() for key, value in selected_model.state_dict().items()
                    }
                stopped_early = experiment.model != "m3" and epoch - state["best_epoch"] >= PATIENCE
                state["complete"] = stopped_early or epoch == experiment.epochs
                state["wall_seconds"] = prior_wall_seconds + perf_counter() - wall_start
                if device.type == "cuda":
                    previous_memory = state.get("cuda_memory", {})
                    state["cuda_memory"] = {
                        "peak_allocated_bytes": max(previous_memory.get("peak_allocated_bytes", 0), torch.cuda.max_memory_allocated(device)),
                        "peak_reserved_bytes": max(previous_memory.get("peak_reserved_bytes", 0), torch.cuda.max_memory_reserved(device)),
                        "total_device_bytes": torch.cuda.get_device_properties(device).total_memory,
                    }
                state.update({
                    "last_model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "cpu_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
                })
                if scheduler is not None:
                    state["scheduler"] = scheduler.state_dict()
                if swa_model is not None:
                    state["swa_model"] = swa_model.state_dict()
                with atomic_path(checkpoint_path) as pending:
                    torch.save(state, pending)
                write_json(directory / "history.json", state["history"])
                message = (
                    f"{experiment.variant or experiment.model}-{experiment.condition} seed={experiment.seed} "
                    f"epoch={epoch}/{experiment.epochs} loss={train_loss:.4f} "
                    f"val_mean_macro_f1={mean_f1:.4f} train={train_seconds:.1f}s"
                )
                print(message, flush=True)
                if experiment.variant is not None:
                    with (directory / "training.log").open("a", encoding="utf-8") as log:
                        log.write(message + "\n")
                if state["complete"]:
                    break

        selected_validation = state.get("selected_averaged_validation", state["history"][state["best_epoch"] - 1]["validation"])
        summary = {
            "selected_epoch": state["best_epoch"],
            "selected_validation_mean_macro_f1": state["best_f1"],
            "epochs_completed": len(state["history"]),
            "optimizer_updates": sum(row["updates"] for row in state["history"]),
            "total_seconds": sum(row["train_seconds"] + row["validation_seconds"] for row in state["history"]),
            "wall_seconds": state.get("wall_seconds"),
            "cuda_memory": state.get("cuda_memory"),
            "selected_validation_single_sensor_mean_macro_f1": (
                selected_validation["acc_only"]["macro_f1"] + selected_validation["gyro_only"]["macro_f1"]
            ) / 2,
        }
        if "selected_averaged_validation" in state:
            summary["selected_averaged_validation"] = selected_validation
            summary["swa_snapshots_averaged"] = int(state["swa_model"]["n_averaged"].item())
        write_json(directory / "history.json", state["history"])
        plot_history(state["history"], directory / "learning_curves.png")
        if not was_complete:
            summary["wall_seconds"] = prior_wall_seconds + perf_counter() - wall_start
        elif summary_path.is_file():
            prior_summary = json.loads(summary_path.read_text(encoding="utf-8"))
            summary["wall_seconds"] = prior_summary.get("wall_seconds", summary["wall_seconds"])
        write_json(summary_path, summary)
        return summary


def evaluate_run(data: HARData, directory: Path, device: torch.device, split: str) -> dict:
    checkpoint_path = directory / "checkpoint.pt"
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"No checkpoint. Train the run first: {directory}")
    with run_lock(directory):
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        config = state["config"]
        validate_run_identity(directory, config["experiment"].get("variant"))
        if not state["complete"]:
            raise ValueError(f"Resume training before evaluating the run: {directory}")
        if config["data"] != dataset_identity(data):
            raise ValueError("This checkpoint used a different UCI archive or manifest.")
        if config["experiment"]["smoke"] and split == "test":
            raise ValueError("Smoke runs use the validation split. Use evaluate --split validation.")

        model = build_model(config["experiment"]["model"], config.get("architecture")).to(device)
        model.load_state_dict(state["selected_model"])
        conditions = {}
        with atomic_path(directory / f"predictions_{split}.csv") as pending:
            with pending.open("w", encoding="utf-8", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(("condition", "official_row_zero_based", "subject_id", "label_id", "prediction_id"))
                for condition in EVAL_CONDITIONS:
                    dataset = data.dataset(split, condition)
                    labels, predictions, subjects, loss = predict(
                        model, make_loader(dataset, device, batch_size=config["batch_size"]), device
                    )
                    stats = classification_metrics(labels, predictions, subjects)
                    conditions[condition] = {**stats, "loss": loss}
                    writer.writerows(
                        (condition, int(row), int(subject), int(label) + 1, int(prediction) + 1)
                        for row, subject, label, prediction in zip(
                            data.partitions[split].source_rows, subjects, labels, predictions, strict=True
                        )
                    )

        result = {
            "split": split, "class_names": list(CLASS_NAMES), "config": config,
            "evaluation_environment": environment(device),
            "selected_epoch": state["best_epoch"],
            "selected_updates": sum(row["updates"] for row in state["history"][: state["best_epoch"]]),
            "order_sha256": [row["order_sha256"] for row in state["history"][: state["best_epoch"]]],
            "total_seconds": sum(row["train_seconds"] + row["validation_seconds"] for row in state["history"]),
            "conditions": conditions,
        }
        write_json(directory / f"metrics_{split}.json", result)
        return result
