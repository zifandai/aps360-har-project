"""Shared CPU inference for the sensor CSV CLI and browser application."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from io import BytesIO
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ..data import CHANNELS, CLASS_NAMES, CLEAN_CONDITIONS, WINDOW_LENGTH, _MASKS
from ..models import build_model


PROJECT = Path(__file__).resolve().parents[2]
MODEL_VERSION = "C192 · aug · seed 42 · m3-structure-v2"
CHECKPOINT = PROJECT / "experiments/m3/C192/runs/aug/42/m3-structure-v2/checkpoint.pt"
CHECKPOINT_SHA256 = "62867a4f8063573eddf6e9fe8651c64a84f219971812d06379503c4a05e5d4ef"
STANDING_CALIBRATION_MODEL_VERSION = "C192 · aug · seed 42 · early-double-36-59"
STANDING_CALIBRATION_CHECKPOINT = (
    PROJECT / "experiments/m3/tuning/c192-window-continued-v1/C192/runs/aug/42/early-double-36-59/checkpoint.pt"
)
STANDING_CALIBRATION_CHECKPOINT_SHA256 = "c2a321f497c28fcfdb6c7c70023a7e26b97f8ea816d335ba3abde2ef96b2109d"
PREPROCESSING = PROJECT / "data/uci_har/preprocessing.json"
PREDICTION_MODES = ("all", *CLEAN_CONDITIONS)


@dataclass(frozen=True)
class Standardization:
    mean: np.ndarray
    std: np.ndarray
    sha256: str

    @classmethod
    def load(cls, path: Path) -> Standardization:
        raw = path.read_bytes()
        metadata = json.loads(raw.decode("utf-8"))
        statistics = metadata["standardization"]
        mean = np.asarray(statistics["mean"], dtype=np.float64)
        std = np.asarray(statistics["std"], dtype=np.float64)
        expected_shape = (len(CHANNELS),)
        if (
            tuple(metadata["channels"]) != CHANNELS
            or tuple(metadata["class_names"]) != CLASS_NAMES
            or metadata["window_length"] != WINDOW_LENGTH
            or statistics["fit_split"] != "train"
            or mean.shape != expected_shape
            or std.shape != expected_shape
            or not np.isfinite(mean).all()
            or not np.isfinite(std).all()
            or (std <= 0).any()
        ):
            raise ValueError("Invalid standardization statistics for the C192 sensor window.")
        return cls(mean, std, hashlib.sha256(raw).hexdigest())

    def apply(self, samples: np.ndarray) -> np.ndarray:
        """Return the standardized channels-first window expected by the model."""
        with np.errstate(over="ignore", invalid="ignore"):
            return ((samples - self.mean) / self.std).T


@dataclass(frozen=True)
class Prediction:
    condition: str
    activity: str
    score: float


@dataclass(frozen=True)
class CpuPredictor:
    model: nn.Module
    preprocessing_sha256: str

    @classmethod
    def load(cls, checkpoint: Path, *, expected_sha256: str | None = None) -> CpuPredictor:
        source: Path | BytesIO = checkpoint
        if expected_sha256 is not None:
            raw = checkpoint.read_bytes()
            if hashlib.sha256(raw).hexdigest() != expected_sha256:
                raise ValueError("The checkpoint does not match the published model version.")
            source = BytesIO(raw)
        torch.set_num_threads(1)
        state = torch.load(source, map_location="cpu", weights_only=True)
        config = state["config"]
        experiment = config["experiment"]
        model = build_model(experiment["model"], config["architecture"])
        model.load_state_dict(state["selected_model"])
        model.eval()
        return cls(model, config["data"]["preprocessing_sha256"])

    def predict(self, window: np.ndarray, condition: str) -> list[Prediction]:
        if condition not in PREDICTION_MODES:
            raise ValueError(f"Unknown prediction mode {condition!r}.")

        signal = torch.as_tensor(window, dtype=torch.float32).unsqueeze(0)
        conditions = CLEAN_CONDITIONS if condition == "all" else (condition,)
        results = []
        with torch.inference_mode():
            for mode in conditions:
                mask = torch.tensor([_MASKS[mode]], dtype=torch.bool)
                available = mask.repeat_interleave(3, dim=1).unsqueeze(-1)
                masked_signal = signal.masked_fill(~available, 0)
                if not masked_signal.isfinite().all():
                    raise ValueError("Sensor values exceed the model's numerical range.")
                logits = self.model(masked_signal, mask)
                if not logits.isfinite().all():
                    raise ValueError("The model did not produce a finite prediction.")
                score, label = logits.softmax(dim=1).max(dim=1)
                results.append(Prediction(mode, CLASS_NAMES[label.item()], score.item()))
        return results
