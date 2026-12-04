"""Two independent C192 structural ablations with mask-aware input handling."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from .models import (
    CNNTransformer,
    M3_VARIANTS,
    _classifier,
    _positive_dimension,
    _sinusoidal_positions,
    _validated_dropout,
    _validated_mask,
)


class ThreeHeadCNNTransformer(CNNTransformer):
    """Keep C192's joint tokenizer/encoder; route samples to one of three heads."""

    def __init__(self, **architecture) -> None:
        settings = {**M3_VARIANTS["C192"], **architecture}
        super().__init__(**settings)
        # The first head and the entire backbone have the exact same seeded
        # initialization as the original C192. Do not register this head twice.
        clean_head = self.classifier
        del self.classifier
        self.classifiers = nn.ModuleDict({
            "clean": clean_head,
            "acc_only": _classifier(
                settings["width"], settings["classifier_hidden"], settings["classifier_dropout"]
            ),
            "gyro_only": _classifier(
                settings["width"], settings["classifier_hidden"], settings["classifier_dropout"]
            ),
        })

    def forward(self, x: Tensor, mask: Tensor) -> Tensor:
        # The tokenizer validates shape, device and the three legal masks.
        tokens = self.tokenizer(x, mask)
        encoded = self.encoder(tokens + self.positions.to(dtype=tokens.dtype))
        pooled = encoded.mean(dim=1)
        logits = pooled.new_empty((pooled.shape[0], 6))
        routes = {
            "clean": (mask[:, 0] == 1) & (mask[:, 1] == 1),
            "acc_only": (mask[:, 0] == 1) & (mask[:, 1] == 0),
            "gyro_only": (mask[:, 0] == 0) & (mask[:, 1] == 1),
        }
        for name, selected in routes.items():
            if selected.any():
                indices = selected.nonzero(as_tuple=True)[0]
                # Do not evaluate inactive heads: their parameters must keep
                # grad=None, rather than receiving an artificial zero gradient.
                logits = logits.index_copy(
                    0, indices, self.classifiers[name](pooled.index_select(0, indices))
                )
        return logits


class SensorBranchTokenizer(nn.Module):
    """Extract each sensor independently, zero absent features, then fuse."""

    def __init__(self, width: int = 192, stem_width: int = 32) -> None:
        super().__init__()
        _positive_dimension("width", width)
        _positive_dimension("stem_width", stem_width)

        def sensor_branch() -> nn.Sequential:
            return nn.Sequential(
                nn.Conv1d(4, stem_width, kernel_size=5, stride=2, padding=2),
                nn.ReLU(),
                nn.Conv1d(stem_width, width, kernel_size=5, stride=2, padding=2),
                nn.ReLU(),
            )

        self.accelerometer = sensor_branch()
        self.gyroscope = sensor_branch()
        self.fusion = nn.Linear(2 * width + 2, width)

    def _sensor_features(self, x: Tensor, mask: Tensor) -> tuple[Tensor, Tensor]:
        acc_availability = mask[:, 0:1].unsqueeze(-1)
        gyro_availability = mask[:, 1:2].unsqueeze(-1)
        acc_input = torch.cat((x[:, :3], acc_availability.expand(-1, -1, x.shape[-1])), dim=1)
        gyro_input = torch.cat((x[:, 3:], gyro_availability.expand(-1, -1, x.shape[-1])), dim=1)
        acc_tokens = self.accelerometer(acc_input).transpose(1, 2)
        gyro_tokens = self.gyroscope(gyro_input).transpose(1, 2)
        # Clear branch biases as well as missing signal values before fusion.
        acc_tokens = acc_tokens * mask[:, 0:1].unsqueeze(1)
        gyro_tokens = gyro_tokens * mask[:, 1:2].unsqueeze(1)
        return acc_tokens, gyro_tokens

    def sensor_features(self, x: Tensor, mask: Tensor) -> tuple[Tensor, Tensor]:
        """Expose the post-mask sensor features for validation and inspection."""
        return self._sensor_features(x, _validated_mask(x, mask))

    def forward(self, x: Tensor, mask: Tensor) -> Tensor:
        mask = _validated_mask(x, mask)
        acc_tokens, gyro_tokens = self._sensor_features(x, mask)
        availability = mask.unsqueeze(1).expand(-1, acc_tokens.shape[1], -1)
        return self.fusion(torch.cat((acc_tokens, gyro_tokens, availability), dim=-1))


class SensorBranchCNNTransformer(CNNTransformer):
    """Replace only C192's tokenizer; retain its single head and encoder layout."""

    def __init__(self, **architecture) -> None:
        settings = {**M3_VARIANTS["C192"], "stem_width": 32, **architecture}
        nn.Module.__init__(self)
        for name in ("stem_width", "width", "layers", "heads", "feedforward", "classifier_hidden"):
            _positive_dimension(name, settings[name])
        width = settings["width"]
        if width % 2:
            raise ValueError("width must be even for sinusoidal positions.")
        if width % settings["heads"]:
            raise ValueError("width must be divisible by heads.")
        _validated_dropout("encoder_dropout", settings["encoder_dropout"])
        _validated_dropout("classifier_dropout", settings["classifier_dropout"])
        unknown = set(settings) - set(M3_VARIANTS["C192"])
        if unknown:
            raise ValueError(f"Unknown sensor-branch architecture fields: {sorted(unknown)!r}")
        self.tokenizer = SensorBranchTokenizer(width, settings["stem_width"])
        self.register_buffer("positions", _sinusoidal_positions(32, width), persistent=False)
        self.encoder = nn.Sequential(*(
            nn.TransformerEncoderLayer(
                d_model=width,
                nhead=settings["heads"],
                dim_feedforward=settings["feedforward"],
                dropout=settings["encoder_dropout"],
                activation="relu",
                batch_first=True,
                norm_first=True,
            )
            for _ in range(settings["layers"])
        ))
        self.classifier = _classifier(
            width, settings["classifier_hidden"], settings["classifier_dropout"]
        )
