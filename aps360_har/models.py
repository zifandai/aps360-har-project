"""Models for six-class activity recognition from UCI HAR windows."""

import math
from numbers import Real

import torch
from torch import Tensor, nn


M3_BASELINE = {
    "stem_width": 32,
    "width": 96,
    "layers": 2,
    "heads": 4,
    "feedforward": 192,
    "classifier_hidden": 32,
    "encoder_dropout": 0.1,
    "classifier_dropout": 0.3,
}

M3_VARIANTS = {
    "D192": {**M3_BASELINE, "width": 192, "layers": 3, "feedforward": 384},
    "F192": {**M3_BASELINE, "width": 192, "layers": 3, "feedforward": 768},
    "C192": {
        **M3_BASELINE, "stem_width": 64, "width": 192, "layers": 3,
        "feedforward": 768, "classifier_hidden": 96,
    },
}

# Keep the original three-variant study unchanged. Derived experiments use their
# own registry and retain an explicit architecture discriminator in checkpoints.
C192_DERIVED_VARIANTS = {
    "C192-ThreeHead": {**M3_VARIANTS["C192"], "architecture_type": "three_head"},
    "C192-SensorBranch": {
        **M3_VARIANTS["C192"], "stem_width": 32,
        "architecture_type": "sensor_branch",
    },
}


def _positive_dimension(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer.")


def _validated_dropout(name: str, value: float) -> None:
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or not 0 <= value < 1:
        raise ValueError(f"{name} must be a finite number in [0, 1).")


def _validated_mask(x: Tensor, mask: Tensor) -> Tensor:
    if x.ndim != 3 or x.shape[1:] != (6, 128) or not x.is_floating_point():
        raise ValueError("Expected floating-point sensor windows of shape [B, 6, 128].")
    if mask.shape != (x.shape[0], 2) or mask.device != x.device:
        raise ValueError("Expected an availability mask of shape [B, 2] on the input device.")
    if mask.dtype != torch.bool and not mask.is_floating_point():
        raise ValueError("Availability masks must be boolean or floating point.")

    binary = ((mask == 0) | (mask == 1)).all(dim=1)
    available = (mask == 1).any(dim=1)
    if not (binary & available).all():
        raise ValueError("Input unavailable: each mask must be [1, 1], [1, 0], or [0, 1].")
    return mask.to(dtype=x.dtype)


class MLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(770, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 6),
        )

    def forward(self, x: Tensor, mask: Tensor) -> Tensor:
        mask = _validated_mask(x, mask)
        return self.classifier(torch.cat((x.flatten(1), mask), dim=1))


class SensorTokenizer(nn.Module):
    def __init__(self, width: int, stem_width: int = 32) -> None:
        super().__init__()
        _positive_dimension("width", width)
        _positive_dimension("stem_width", stem_width)
        self.convolutions = nn.Sequential(
            nn.Conv1d(8, stem_width, kernel_size=5, stride=2, padding=2),
            nn.ReLU(),
            nn.Conv1d(stem_width, width, kernel_size=5, stride=2, padding=2),
            nn.ReLU(),
        )

    def forward(self, x: Tensor, mask: Tensor) -> Tensor:
        mask = _validated_mask(x, mask)
        mask_channels = mask.unsqueeze(-1).expand(-1, -1, x.shape[-1])
        channels = torch.cat((x, mask_channels), dim=1)
        return self.convolutions(channels).transpose(1, 2)


def _classifier(width: int, hidden: int = 32, dropout: float = 0.3) -> nn.Sequential:
    _positive_dimension("classifier_hidden", hidden)
    _validated_dropout("classifier_dropout", dropout)
    return nn.Sequential(nn.Linear(width, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, 6))


class CNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.tokenizer = SensorTokenizer(64)
        self.classifier = _classifier(64)

    def forward(self, x: Tensor, mask: Tensor) -> Tensor:
        return self.classifier(self.tokenizer(x, mask).mean(dim=1))


class CNNGRU(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.tokenizer = SensorTokenizer(64)
        self.gru = nn.GRU(64, 64, batch_first=True)
        self.classifier = _classifier(64)

    def forward(self, x: Tensor, mask: Tensor) -> Tensor:
        _, hidden = self.gru(self.tokenizer(x, mask))
        return self.classifier(hidden[-1])


def _sinusoidal_positions(length: int, width: int) -> Tensor:
    positions = torch.arange(length, dtype=torch.float32).unsqueeze(1)
    indices = torch.arange(0, width, 2, dtype=torch.float32)
    angular_frequencies = torch.exp(indices * (-math.log(10_000) / width))
    angles = positions * angular_frequencies
    encoding = torch.empty(length, width, dtype=torch.float32)
    encoding[:, 0::2] = angles.sin()
    encoding[:, 1::2] = angles.cos()
    return encoding.unsqueeze(0)


class CNNTransformer(nn.Module):
    def __init__(
        self,
        *,
        stem_width: int = 32,
        width: int = 96,
        layers: int = 2,
        heads: int = 4,
        feedforward: int = 192,
        classifier_hidden: int = 32,
        encoder_dropout: float = 0.1,
        classifier_dropout: float = 0.3,
    ) -> None:
        super().__init__()
        for name, value in (
            ("stem_width", stem_width), ("width", width), ("layers", layers),
            ("heads", heads), ("feedforward", feedforward), ("classifier_hidden", classifier_hidden),
        ):
            _positive_dimension(name, value)
        if width % 2:
            raise ValueError("width must be even for sinusoidal positions.")
        if width % heads:
            raise ValueError("width must be divisible by heads.")
        _validated_dropout("encoder_dropout", encoder_dropout)
        _validated_dropout("classifier_dropout", classifier_dropout)
        self.tokenizer = SensorTokenizer(width, stem_width)
        self.register_buffer("positions", _sinusoidal_positions(32, width), persistent=False)
        self.encoder = nn.Sequential(
            *(
                nn.TransformerEncoderLayer(
                    d_model=width,
                    nhead=heads,
                    dim_feedforward=feedforward,
                    dropout=encoder_dropout,
                    activation="relu",
                    batch_first=True,
                    norm_first=True,
                )
                for _ in range(layers)
            )
        )
        self.classifier = _classifier(width, classifier_hidden, classifier_dropout)

    def forward(self, x: Tensor, mask: Tensor) -> Tensor:
        tokens = self.tokenizer(x, mask)
        encoded = self.encoder(tokens + self.positions.to(dtype=tokens.dtype))
        return self.classifier(encoded.mean(dim=1))


def build_model(model_name: str, architecture: dict | None = None) -> nn.Module:
    """Create a model for standardized windows with missing sensor channels zeroed."""
    model_types = {"m0": MLP, "m1": CNN, "m2": CNNGRU, "m3": CNNTransformer}
    try:
        model_type = model_types[model_name]
    except KeyError:
        raise ValueError(f"Unknown model {model_name!r}. Use m0, m1, m2, or m3.") from None
    if architecture is None:
        return model_type()
    if model_name != "m3":
        raise ValueError("Custom architecture applies only to m3.")
    if not isinstance(architecture, dict):
        raise ValueError("Architecture must be a dictionary.")
    unknown = set(architecture) - (set(M3_BASELINE) | {"architecture_type"})
    if unknown:
        raise ValueError(f"Unknown M3 architecture fields: {sorted(unknown)!r}")
    if "architecture_type" in architecture:
        settings = dict(architecture)
        kind = settings.pop("architecture_type")
        if kind not in ("three_head", "sensor_branch"):
            raise ValueError(f"Unknown M3 architecture_type {kind!r}.")
        from .derived_models import SensorBranchCNNTransformer, ThreeHeadCNNTransformer

        derived_types = {
            "three_head": ThreeHeadCNNTransformer,
            "sensor_branch": SensorBranchCNNTransformer,
        }
        return derived_types[kind](**settings)
    return model_type(**architecture)
