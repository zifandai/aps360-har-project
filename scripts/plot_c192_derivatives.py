"""Plot the completed three-seed C192 derivative validation comparison.

Reads only the comparison summary and validation histories. Run after
report-c192-derived has produced the formal comparison summary.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_COMPARISON = PROJECT / "experiments" / "m3" / "comparisons" / "c192-derived-v1"
MODEL_NAMES = ("C192", "C192-ThreeHead", "C192-SensorBranch")
DISPLAY_NAMES = ("C192\nParent", "C192\nThreeHead", "C192\nSensorBranch")
COLORS = {"C192": "#64748b", "C192-ThreeHead": "#7c3aed", "C192-SensorBranch": "#0d9488"}
METRICS = ("clean", "acc_only", "gyro_only", "single_sensor_mean")
TITLES = (
    "A. Complete input (clean)",
    "B. Accelerometer only (acc_only)",
    "C. Gyroscope only (gyro_only)",
    "D. Mean of the two single-sensor scores",
)
SEEDS = {42, 43, 44}


def read_json(path: Path):
    if not path.is_file():
        raise FileNotFoundError(f"Required completed validation artifact is missing: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def load_groups(summary: dict) -> dict:
    if summary.get("split") != "validation" or summary.get("smoke"):
        raise ValueError("A non-smoke validation comparison is required.")
    if set(summary.get("seeds", [])) != SEEDS:
        raise ValueError("Complete seeds 42, 43 and 44 before plotting.")
    protocol = summary["protocol"]
    if protocol["epochs"] != 60 or protocol["selection"] != "final_epoch":
        raise ValueError("The figure requires 60 epochs and the final checkpoint.")

    groups = {}
    for name in MODEL_NAMES:
        item = summary["baseline"] if name == "C192" else summary["models"][name]
        rows = sorted(item["per_seed"], key=lambda row: row["seed"])
        if len(rows) != 3 or {row["seed"] for row in rows} != SEEDS:
            raise ValueError(f"{name} must contain exactly seeds 42, 43 and 44.")
        values = []
        for row in rows:
            history_path = Path(row["run_directory"]) / "history.json"
            history = read_json(history_path)
            if len(history) != 60 or [entry["epoch"] for entry in history] != list(range(1, 61)):
                raise ValueError(f"The fixed epoch history is incomplete: {history_path}")
            scores = {key: history[-1]["validation"][key]["macro_f1"] for key in METRICS[:3]}
            scores["single_sensor_mean"] = (scores["acc_only"] + scores["gyro_only"]) / 2
            for metric in METRICS:
                if not np.isclose(scores[metric], row["scores"][metric], atol=1e-12, rtol=0):
                    raise ValueError(f"Final history and saved score disagree for {name}/{metric}.")
            values.append([100 * scores[key] for key in METRICS])
        values = np.asarray(values)
        if not np.isfinite(values).all() or (values < 0).any() or (values > 100).any():
            raise ValueError(f"Invalid validation score in {name}.")
        for index, metric in enumerate(METRICS):
            stats = item["statistics"][metric]
            if not np.isclose(values[:, index].mean(), 100 * stats["mean"], atol=1e-8, rtol=0):
                raise ValueError(f"Summary mean disagrees for {name}/{metric}.")
            if stats["sample_std"] is None or not np.isclose(
                values[:, index].std(ddof=1), 100 * stats["sample_std"], atol=1e-8, rtol=0
            ):
                raise ValueError(f"Summary sample SD disagrees for {name}/{metric}.")
        groups[name] = values
    return groups


def score_panel(ax, groups: dict, metric_index: int, title: str) -> None:
    lower, upper = [], []
    for index, name in enumerate(MODEL_NAMES):
        values = groups[name][:, metric_index]
        average, deviation = values.mean(), values.std(ddof=1)
        color = COLORS[name]
        ax.scatter(index + np.asarray([-0.075, 0, 0.075]), values,
                   color=color, alpha=0.48, s=27, zorder=3)
        ax.errorbar(index, average, yerr=deviation, fmt="o", color=color,
                    markersize=8, capsize=6, elinewidth=2, zorder=4)
        ax.annotate(f"{average:.2f} ± {deviation:.2f}",
                    xy=(index, average + deviation), xytext=(0, 10),
                    textcoords="offset points", ha="center", va="bottom",
                    fontsize=10, color=color)
        lower.append(min(values.min(), average - deviation))
        upper.append(max(values.max(), average + deviation))
    span = max(3, max(upper) - min(lower))
    ax.set_ylim(max(0, min(lower) - max(1.2, span * 0.12)), max(upper) + max(2.2, span * 0.25))
    ax.set_xlim(-0.5, 2.5)
    ax.set_xticks(range(3), DISPLAY_NAMES)
    ax.set_title(title, fontsize=12, fontweight="bold", pad=12)
    ax.set_ylabel("Validation macro-F1 (%)")
    ax.tick_params(axis="x", labelsize=10, pad=7)
    ax.grid(axis="y", alpha=0.2)


def plot_comparison(comparison_dir: Path, output: Path | None = None) -> Path:
    summary = read_json(comparison_dir / "summary.json")
    groups = load_groups(summary)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    figure, axes = plt.subplots(2, 2, figsize=(12.8, 9.4))
    figure.subplots_adjust(left=0.075, right=0.975, bottom=0.16, top=0.84, hspace=0.56, wspace=0.25)
    figure.suptitle("C192 derivative architectures — validation only", fontsize=18, fontweight="bold", y=0.97)
    figure.text(0.5, 0.925, "Augmented training · 60 epochs · final checkpoint · seeds 42, 43, 44",
                ha="center", color="#475569", fontsize=11)
    figure.text(0.5, 0.887, "Large points: mean ± sample SD; small points: the three individual seeds",
                ha="center", color="#475569", fontsize=10)
    for index, (ax, title) in enumerate(zip(axes.flat, TITLES)):
        score_panel(ax, groups, index, title)
    footer = (
        "Each model has its own three independent runs. C192 is the archived parent architecture.\n"
        "Single-sensor mean = (acc_only macro-F1 + gyro_only macro-F1) / 2. "
        "Sample SD is not a confidence interval.\n"
        "The four panels use zoomed vertical axes. All scores are validation results, not test results."
    )
    if not summary["baseline"]["environment_matches"] or not summary["baseline"]["protocol_matches"]:
        footer += "\nHistorical parent environment/protocol differs: this comparison is descriptive."
    figure.text(0.075, 0.035, footer, ha="left", va="bottom", fontsize=9,
                color="#475569", linespacing=1.55)
    destination = output if output is not None else comparison_dir / "validation_comparison.png"
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=180, facecolor="white",
                   metadata={"Title": "C192 derivative architectures — validation only"})
    plt.close(figure)
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison-dir", type=Path, default=DEFAULT_COMPARISON)
    parser.add_argument("--output", type=Path, help="PNG destination; defaults to validation_comparison.png in the comparison directory.")
    args = parser.parse_args()
    print(plot_comparison(args.comparison_dir, args.output))


if __name__ == "__main__":
    main()
