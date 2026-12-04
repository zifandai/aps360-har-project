"""Check CSV signal values before applying the training standardization."""

from typing import TypedDict

import numpy as np


class SignalQuality(TypedDict):
    error: str | None
    warnings: list[str]


def assess_signal(samples: np.ndarray, modes: tuple[str, ...]) -> dict[str, SignalQuality]:
    if not samples.any():
        return {
            mode: {
                "error": "All six axes contain only zeros. Choose a CSV with recorded sensor data.",
                "warnings": [],
            }
            for mode in modes
        }

    acc, gyro = np.split(samples, 2, axis=1)
    # Conservative checks for waist-mounted activity windows. The training and
    # validation windows have median total acceleration magnitudes of 0.73–1.15 g.
    # A stationary gyroscope can legitimately have very small readings.
    with np.errstate(over="ignore"):
        acc_median_g = np.median(np.hypot(np.hypot(acc[:, 0], acc[:, 1]), acc[:, 2]))
        gyro_speed = np.hypot(np.hypot(gyro[:, 0], gyro[:, 1]), gyro[:, 2])

    acc_error = None
    acc_warning = None
    if acc_median_g < 0.25:
        acc_error = (
            "The acceleration is too small for a window that includes gravity. Use total acceleration in g, "
            "or choose Gyroscope only if the file contains gyroscope data."
        )
    elif not 0.5 <= acc_median_g <= 2:
        acc_warning = (
            "The acceleration magnitude is unusual. Use total acceleration including gravity in g. "
            "To convert from m/s², divide the acceleration values by 9.80665."
        )

    gyro_warning = None
    if not gyro.any():
        gyro_warning = (
            "All gyroscope readings are zero. If they are placeholders, choose Accelerometer only "
            "or use a file with recorded gyroscope data."
        )
    elif np.count_nonzero(gyro_speed > 10) > 0.05 * len(gyro):
        gyro_warning = (
            "The gyroscope readings are unusually large. Use rad/s. To convert from °/s, "
            "multiply the gyroscope values by π/180."
        )

    quality: dict[str, SignalQuality] = {}
    for mode in modes:
        uses_acc = mode != "gyro_only"
        uses_gyro = mode != "acc_only"
        warnings = []
        if uses_acc and acc_warning:
            warnings.append(acc_warning)
        if uses_gyro and gyro_warning:
            warnings.append(gyro_warning)
        quality[mode] = {"error": acc_error if uses_acc else None, "warnings": warnings}
    return quality
