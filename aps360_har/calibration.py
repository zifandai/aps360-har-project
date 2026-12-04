"""Optional rigid alignment of two IMU triads using a standing reference."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re

import numpy as np


@dataclass(frozen=True)
class StandingCalibration:
    """Rotate raw accelerometer and gyroscope coordinates before standardization."""

    label: str
    preprocessing_sha256: str
    rotation: np.ndarray
    checkpoint_sha256: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.label, str) or not self.label.strip():
            raise ValueError("A calibration profile needs a label.")
        if not isinstance(self.preprocessing_sha256, str) or not re.fullmatch(
            r"[0-9a-f]{64}", self.preprocessing_sha256
        ):
            raise ValueError("Invalid preprocessing SHA-256 in calibration profile.")
        if self.checkpoint_sha256 is not None and (
            not isinstance(self.checkpoint_sha256, str)
            or not re.fullmatch(r"[0-9a-f]{64}", self.checkpoint_sha256)
        ):
            raise ValueError("Invalid checkpoint SHA-256 in calibration profile.")
        try:
            rotation = np.array(self.rotation, dtype=np.float64, copy=True)
        except (TypeError, ValueError) as error:
            raise ValueError("Calibration must provide a numeric 3 by 3 rotation.") from error
        if (
            rotation.shape != (3, 3)
            or not np.isfinite(rotation).all()
            or not np.allclose(rotation @ rotation.T, np.eye(3), rtol=0, atol=1e-8)
            or not np.isclose(np.linalg.det(rotation), 1, rtol=0, atol=1e-8)
        ):
            raise ValueError("Calibration must provide a proper 3 by 3 rotation.")
        rotation.setflags(write=False)
        object.__setattr__(self, "rotation", rotation)

    @classmethod
    def fit(
        cls,
        *,
        label: str,
        preprocessing_sha256: str,
        observed_acceleration_g: np.ndarray,
        reference_acceleration_g: np.ndarray,
        checkpoint_sha256: str | None = None,
    ) -> StandingCalibration:
        """Fit the minimum-angle rotation that maps standing acceleration to the reference."""
        directions = []
        for vector in (observed_acceleration_g, reference_acceleration_g):
            vector = np.asarray(vector, dtype=np.float64)
            if vector.shape != (3,) or not np.isfinite(vector).all():
                raise ValueError("A standing reference needs three finite acceleration values.")
            magnitude = np.linalg.norm(vector)
            if not np.isfinite(magnitude) or magnitude <= 1e-6:
                raise ValueError("A standing reference needs nonzero total acceleration.")
            directions.append(vector / magnitude)
        observed, reference = directions
        dot = np.clip(observed @ reference, -1.0, 1.0)
        if dot < -1.0 + 1e-8:
            raise ValueError("A single standing vector cannot resolve a nearly opposite orientation.")
        x, y, z = np.cross(observed, reference)
        skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
        rotation = np.eye(3) + skew + (skew @ skew) / (1.0 + dot)
        return cls(label, preprocessing_sha256, rotation, checkpoint_sha256=checkpoint_sha256)

    @classmethod
    def load(cls, path: Path) -> StandingCalibration:
        payload = json.loads(path.read_text(encoding="utf-8"))
        schema = payload.get("schema_version") if isinstance(payload, dict) else None
        if type(schema) is not int or schema != 1:
            raise ValueError("Expected a standing calibration profile with schema_version 1.")
        return cls(
            payload.get("label"), payload.get("preprocessing_sha256"), payload.get("rotation"),
            checkpoint_sha256=payload.get("checkpoint_sha256"),
        )

    def as_dict(self) -> dict:
        payload = {
            "schema_version": 1,
            "label": self.label,
            "preprocessing_sha256": self.preprocessing_sha256,
            "rotation": self.rotation.tolist(),
        }
        if self.checkpoint_sha256 is not None:
            payload["checkpoint_sha256"] = self.checkpoint_sha256
        return payload

    def apply(self, windows: np.ndarray) -> np.ndarray:
        raw = np.asarray(windows, dtype=np.float64)
        if raw.ndim < 2 or raw.shape[-1] != 6 or not np.isfinite(raw).all():
            raise ValueError("Calibration expects finite accelerometer XYZ and gyroscope XYZ samples.")
        triads = raw.reshape(*raw.shape[:-1], 2, 3)
        return (triads @ self.rotation.T).reshape(raw.shape)

