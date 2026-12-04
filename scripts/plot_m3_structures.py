"""Plot completed M3 structure experiments using validation artifacts only.

Run after the three-seed structure comparison has created summary.json.
This script imports no training code and never reads test predictions or metrics.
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
DEFAULT_COMPARISON = PROJECT / "experiments" / "m3" / "comparisons" / "structure-v2"
MODEL_NAMES = ("B0", "D192", "F192", "C192")
COLORS = {"B0": "#64748b", "D192": "#2563eb", "F192": "#0d9488", "C192": "#ea580c"}
SEEDS = {42, 43, 44}


def read_json(path: Path):
    if not path.is_file():
        raise FileNotFoundError(f"Required completed experiment artifact is missing: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def load_groups(summary: dict) -> dict:
    if summary.get("split") != "validation" or summary.get("smoke"):
        raise ValueError("Plotting requires a non-smoke validation comparison.")
    if set(summary.get("seeds", [])) != SEEDS:
        raise ValueError("Complete seeds 42, 43 and 44 before plotting the structure comparison.")
    protocol = summary["protocol"]
    if protocol["epochs"] != 60 or protocol["selection"] != "final_epoch":
        raise ValueError("This figure requires the fixed 60-epoch, final-checkpoint protocol.")

    groups = {}
    for name in MODEL_NAMES:
        item = summary["baseline"] if name == "B0" else summary["models"][name]
        rows = item["per_seed"]
        if len(rows) != 3 or {row["seed"] for row in rows} != SEEDS:
            raise ValueError(f"{name} does not contain exactly the three required seeds.")
        histories = []
        for row in sorted(rows, key=lambda row: row["seed"]):
            # These histories contain validation scores recorded during training.
            # Do not substitute metrics_test.json for missing validation artifacts.
            history_path = Path(row["run_directory"]) / "history.json"
            history = read_json(history_path)
            if len(history) != 60 or [entry["epoch"] for entry in history] != list(range(1, 61)):
                raise ValueError(f"Incomplete or inconsistent epoch history: {history_path}")
            histories.append(history)

        single = np.asarray([
            [100 * (entry["validation"]["acc_only"]["macro_f1"]
                    + entry["validation"]["gyro_only"]["macro_f1"]) / 2 for entry in history]
            for history in histories
        ])
        clean = np.asarray([
            [100 * entry["validation"]["clean"]["macro_f1"] for entry in history]
            for history in histories
        ])
        if not np.isfinite(single).all() or not np.isfinite(clean).all():
            raise ValueError(f"{name} contains non-finite validation scores.")
        for key, values in (("single_sensor_mean", single), ("clean", clean)):
            stats = item["statistics"][key]
            if not np.isclose(values[:, -1].mean(), 100 * stats["mean"], atol=1e-8, rtol=0):
                raise ValueError(f"{name} final {key} scores disagree with the comparison summary.")
            if not np.isclose(values[:, -1].std(ddof=1), 100 * stats["sample_std"], atol=1e-8, rtol=0):
                raise ValueError(f"{name} final {key} sample SD disagrees with the comparison summary.")
        times = np.asarray([row["train_and_validation_seconds"] for row in rows], dtype=float)
        if not np.isfinite(times).all() or (times < 0).any():
            raise ValueError(f"{name} contains invalid training/validation timing.")
        groups[name] = {
            "single": single, "clean": clean, "times": times,
            "parameters": rows[0]["config"]["parameters"],
        }
    return groups


def final_score_panel(ax, groups: dict, metric: str, title: str) -> None:
    lower, upper = [], []
    for index, name in enumerate(MODEL_NAMES):
        scores = groups[name][metric][:, -1]
        average, deviation = scores.mean(), scores.std(ddof=1)
        color = COLORS[name]
        ax.scatter(index + np.asarray([-0.08, 0, 0.08]), scores, s=19, color=color, alpha=0.45, zorder=3)
        ax.errorbar(index, average, yerr=deviation, fmt="o", color=color,
                    markersize=7, capsize=5, elinewidth=1.8, zorder=4)
        ax.annotate(f"{average:.2f} ± {deviation:.2f}", (index, average + deviation),
                    xytext=(0, 11), textcoords="offset points", ha="center", fontsize=9, color=color)
        lower.append(min(scores.min(), average - deviation))
        upper.append(max(scores.max(), average + deviation))
    ax.set(title=title, ylabel="Validation macro-F1 (%)", xlim=(-0.5, 3.5))
    ax.set_xticks(range(4), MODEL_NAMES)
    # Point/error-bar plots use a zoomed scale so small score differences remain legible.
    ax.set_ylim(max(0, min(lower) - 1.5), min(100, max(upper) + 3))
    ax.grid(axis="y", alpha=0.2)


def plot_comparison(comparison_dir: Path, output: Path | None = None) -> Path:
    summary = read_json(comparison_dir / "summary.json")
    groups = load_groups(summary)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.titleweight": "bold"})
    figure, axes = plt.subplots(2, 2, figsize=(13.5, 9))
    figure.subplots_adjust(left=0.075, right=0.975, bottom=0.13, top=0.86, hspace=0.44, wspace=0.25)
    figure.suptitle("M3 structure comparison — validation only", fontsize=18, fontweight="bold", y=0.97)
    figure.text(0.5, 0.925,
                "Augmented training · 60 epochs · final checkpoint · seeds 42, 43, 44",
                ha="center", fontsize=11, color="#475569")
    figure.text(0.5, 0.895,
                "Error bars and shaded bands: sample SD across seeds; small points: individual seeds",
                ha="center", fontsize=10, color="#475569")

    final_score_panel(axes[0, 0], groups, "single", "A. Final single-sensor mean")
    final_score_panel(axes[0, 1], groups, "clean", "B. Final complete-input score")

    epochs = np.arange(1, 61)
    curve_ax = axes[1, 0]
    for name in MODEL_NAMES:
        values = groups[name]["single"]
        average, deviation = values.mean(axis=0), values.std(axis=0, ddof=1)
        curve_ax.plot(epochs, average, label=name, color=COLORS[name], linewidth=1.8)
        curve_ax.fill_between(epochs, np.clip(average - deviation, 0, 100),
                              np.clip(average + deviation, 0, 100), color=COLORS[name], alpha=0.11)
    curve_ax.set(title="C. Single-sensor validation learning curves", xlabel="Epoch",
                 ylabel="Mean validation macro-F1 (%)", xlim=(1, 60), ylim=(0, 100))
    curve_ax.grid(alpha=0.2)
    curve_ax.legend(frameon=False, loc="lower right", ncol=2)

    resource_ax = axes[1, 1]
    for name in MODEL_NAMES:
        group = groups[name]
        parameters_million = group["parameters"] / 1_000_000
        average, deviation = group["times"].mean(), group["times"].std(ddof=1)
        resource_ax.errorbar(parameters_million, average, yerr=deviation, fmt="o", color=COLORS[name],
                            markersize=8, capsize=5, elinewidth=1.8)
        # F192 and C192 have similar parameter counts; place labels on opposing sides.
        offset = (-8, -20) if name == "F192" else (8, 8)
        resource_ax.annotate(name, (parameters_million, average), xytext=offset,
                             textcoords="offset points", ha="right" if name == "F192" else "left",
                             fontsize=10, color=COLORS[name])
    time_upper = max(group["times"].mean() + group["times"].std(ddof=1) for group in groups.values())
    resource_ax.set(title="D. Model size and measured training cost", xlabel="Trainable parameters (millions)",
                    ylabel="Training + validation time (seconds)", xlim=(0, 1.65),
                    ylim=(0, max(1, time_upper * 1.18)))
    resource_ax.grid(alpha=0.2)

    footer = (
        "Single-sensor mean = (accelerometer-only macro-F1 + gyroscope-only macro-F1) / 2. "
        "SD is not a confidence interval.\n"
        "B0 is the historical 96-dimensional reference; timing excludes preparation, checkpoint writes and plotting."
    )
    if not summary["baseline"]["environment_matches"] or not summary["baseline"]["protocol_matches"]:
        footer += "\nHistorical B0 environment/protocol differs: comparison is descriptive until a matched reference is run."
    figure.text(0.075, 0.04, footer, ha="left", va="bottom", fontsize=9, color="#475569", linespacing=1.5)
    destination = output if output is not None else comparison_dir / "validation_comparison.png"
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=180, facecolor="white", metadata={"Title": "M3 structure comparison — validation only"})
    plt.close(figure)
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison-dir", type=Path, default=DEFAULT_COMPARISON)
    parser.add_argument("--output", type=Path, help="Optional PNG path; defaults to validation_comparison.png in the comparison directory.")
    args = parser.parse_args()
    print(plot_comparison(args.comparison_dir, args.output))


if __name__ == "__main__":
    main()
