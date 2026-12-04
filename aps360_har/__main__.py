"""Command line for data preparation, training, evaluation, and reporting."""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

CORE_RUNS = (("m0", "aug"), ("m1", "aug"), ("m2", "aug"), ("m3", "clean"), ("m3", "aug"))
SEEDS = (42, 43, 44)
VARIANTS = ("D192", "F192", "C192")
DERIVED_VARIANTS = ("C192-ThreeHead", "C192-SensorBranch")


def positive_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("enter a finite positive number")
    return number


def nonnegative_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError("enter a finite nonnegative number")
    return number


def positive_integer(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("enter a positive integer")
    return number


def dropout(value: str) -> float:
    number = nonnegative_float(value)
    if number >= 1:
        raise argparse.ArgumentTypeError("dropout must be less than 1")
    return number


def epoch_count(value: str) -> int:
    number = int(value)
    if not 1 <= number <= 60:
        raise argparse.ArgumentTypeError("enter an epoch count from 1 to 60")
    return number


def run_id(value: str) -> str:
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", value):
        raise argparse.ArgumentTypeError("run ID must use 1–64 ASCII letters, digits, hyphens or underscores")
    return value


def parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="download, verify, and prepare official UCI HAR")
    prepare.add_argument("--data-dir", type=Path, default=Path("data"))
    prepare.add_argument("--motionsense", action="store_true", help="also verify the second-stage MotionSense data")

    train = commands.add_parser("train", help="train on UCI HAR and select checkpoints using validation")
    train.add_argument("--epochs", type=epoch_count, default=60)
    train.add_argument("--lr", type=positive_float, default=1e-3)
    train.add_argument(
        "--cosine-start-epoch", type=epoch_count,
        help="number of epochs at the initial learning rate before cosine decay; requires --cosine-min-lr",
    )
    train.add_argument(
        "--cosine-min-lr", type=nonnegative_float,
        help="learning rate at the last planned update; requires --cosine-start-epoch",
    )
    train.add_argument(
        "--swa-start-epoch", type=epoch_count,
        help="average weights from the end of this epoch through the final epoch for a named M3 variant",
    )
    train.add_argument("--batch-size", type=positive_integer, default=64)
    train.add_argument("--weight-decay", type=nonnegative_float, default=1e-4)
    train.add_argument("--optimizer", choices=("Adam", "AdamW"), default="Adam")
    train.add_argument("--encoder-dropout", type=dropout)
    train.add_argument("--classifier-dropout", type=dropout)
    train.add_argument(
        "--label-smoothing", type=nonnegative_float, default=0.0,
        help="label smoothing from 0 to 1 for training cross-entropy (default: 0)",
    )
    train.add_argument(
        "--gyro-only-loss-weight", type=positive_float, default=1.0,
        help="relative training weight for gyro-only examples in a named M3 aug run (default: 1)",
    )
    train.add_argument(
        "--gyro-only-label-smoothing", type=nonnegative_float,
        help="override label smoothing for gyro-only examples in a named M3 aug run (0 to 1)",
    )
    evaluate = commands.add_parser("evaluate", help="evaluate completed checkpoints on a specified split")
    evaluate.add_argument("--split", choices=("test", "validation"), help="defaults to validation for variants, test for legacy models")
    report = commands.add_parser("report", help="compile the official 15-run results and paired comparisons")
    report.add_argument("--split", choices=("test", "validation"), default="test")
    variants_report = commands.add_parser("report-variants", help="compare D192/F192/C192 on validation without reading test results")
    variants_report.add_argument("--experiments-dir", type=Path, default=Path("experiments/m3"))
    variants_report.add_argument("--runs-dir", type=Path, default=Path("runs"))
    variants_report.add_argument("--run-id", type=run_id, default="m3-structure-v2")
    variants_report.add_argument("--report-id", type=run_id, default="structure-v2")
    variants_report.add_argument("--baseline-run-id", type=run_id, default="uci-v1")
    variants_report.add_argument("--smoke", action="store_true")
    derivatives_report = commands.add_parser("report-c192-derived", help="compare the two C192 derivatives and original C192 on validation")
    derivatives_report.add_argument("--experiments-dir", type=Path, default=Path("experiments/m3"))
    derivatives_report.add_argument("--runs-dir", type=Path, default=Path("runs"))
    derivatives_report.add_argument("--run-id", type=run_id, default="c192-derived-v1")
    derivatives_report.add_argument("--report-id", type=run_id, default="c192-derived-v1")
    derivatives_report.add_argument("--baseline-run-id", type=run_id, default="m3-structure-v2")
    derivatives_report.add_argument("--smoke", action="store_true")

    for command in (train, evaluate, report):
        command.add_argument("--runs-dir", type=Path, default=Path("runs"))
        command.add_argument("--run-id", type=run_id)
        command.add_argument("--smoke", action="store_true", help="use separate short verification runs")
    for command in (train, evaluate):
        command.add_argument("--data-dir", type=Path, default=Path("data"))
        command.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
        command.add_argument("--model", choices=("m0", "m1", "m2", "m3", "pair", "core"), default="m0")
        command.add_argument("--condition", choices=("clean", "aug"), help="training condition for an individual model")
        command.add_argument("--seed", type=int, choices=SEEDS)
        command.add_argument("--variant", choices=(*VARIANTS, *DERIVED_VARIANTS, "all", "c192-derived"), help="all selects D192/F192/C192; c192-derived selects the two derivatives; named variants default to all three seeds")
        command.add_argument("--experiments-dir", type=Path, default=Path("experiments/m3"))
    return cli


def select_runs(args):
    if args.model in ("core", "pair"):
        if args.condition is not None:
            raise ValueError("--condition applies to an individual model")
        models = CORE_RUNS if args.model == "core" else CORE_RUNS[-2:]
        seeds = (args.seed,) if args.seed is not None else (SEEDS[:1] if args.smoke else SEEDS)
    else:
        condition = args.condition or "aug"
        if args.model != "m3" and condition == "clean":
            raise ValueError("The project defines clean-only training for M3")
        models = ((args.model, condition),)
        seeds = (args.seed if args.seed is not None else SEEDS[0],)
    return [(model, condition, seed) for model, condition in models for seed in seeds]


def execute(args) -> None:
    if args.command == "report-c192-derived":
        from .experiments import summarize_c192_derivatives

        output = summarize_c192_derivatives(
            args.experiments_dir, args.runs_dir, args.run_id,
            SEEDS[:1] if args.smoke else SEEDS, args.report_id,
            baseline_run_id=args.baseline_run_id, smoke=args.smoke,
        )
        print(f"C192 derivative report: {output}")
        return
    if args.command == "report-variants":
        from .experiments import summarize_variants

        output = summarize_variants(
            args.experiments_dir, args.runs_dir, args.run_id,
            SEEDS[:1] if args.smoke else SEEDS, args.report_id,
            baseline_run_id=args.baseline_run_id, smoke=args.smoke,
        )
        print(f"Variant report: {output}")
        return
    variant = getattr(args, "variant", None)
    is_derived = variant in (*DERIVED_VARIANTS, "c192-derived")
    if args.command == "evaluate" and args.split is None:
        args.split = "validation" if variant is not None else "test"
    if args.command in ("evaluate", "report") and args.smoke and args.split != "validation":
        raise ValueError("For smoke runs, use --split validation")
    if args.command in ("train", "evaluate", "report"):
        if is_derived:
            default_tag = "c192-derived-smoke-v1" if args.smoke else "c192-derived-v1"
        else:
            default_tag = (
                "m3-structure-smoke-v2" if args.smoke else "m3-structure-v2"
            ) if variant is not None else ("uci-smoke-v1" if args.smoke else "uci-v1")
        tag = args.run_id or default_tag
    if args.command == "report":
        from .reporting import report_runs

        output = report_runs(args.runs_dir, tag, args.split, CORE_RUNS, SEEDS[:1] if args.smoke else SEEDS)
        print(f"Report: {output}")
        return

    from .data import prepare_uci_har

    if args.command == "prepare":
        data = prepare_uci_har(args.data_dir)
        summary = {
            "official_archive_sha256": data.archive_sha256,
            "inner_archive_sha256": data.inner_archive_sha256,
            "partition_counts": {name: len(partition.labels) for name, partition in data.partitions.items()},
            "manifest": str(data.manifest_path),
            "preprocessing": str(data.metadata_path),
        }
        if args.motionsense:
            from .motionsense import prepare_motionsense

            summary["motionsense"] = prepare_motionsense(args.data_dir)
        print(json.dumps(summary, indent=2))
        return

    try:
        from .training import Experiment, configure_device, evaluate_run, train_run
    except (ImportError, OSError) as exc:
        raise RuntimeError(f"The training runtime could not load: {exc}") from exc

    runs = select_runs(args)
    if variant is not None:
        if args.model != "m3":
            raise ValueError("--variant applies only to --model m3.")
        seeds = (args.seed,) if args.seed is not None else (SEEDS[:1] if args.smoke else SEEDS)
        variants = VARIANTS if variant == "all" else (DERIVED_VARIANTS if variant == "c192-derived" else (variant,))
        runs = [("m3", args.condition or "aug", seed, name) for seed in seeds for name in variants]
    else:
        runs = [(*run, None) for run in runs]
    device = configure_device(args.device)
    data = prepare_uci_har(args.data_dir)
    for model, condition, seed, name in runs:
        if name is None:
            directory = args.runs_dir / model / condition / str(seed) / tag
        else:
            from .experiments import prepare_variant_directory, run_directory

            prepare_variant_directory(args.experiments_dir, name)
            directory = run_directory(args.experiments_dir, name, condition, seed, tag)
        if args.command == "train":
            experiment = Experiment(
                model, condition, seed, 1 if args.smoke else args.epochs, args.lr, args.smoke,
                variant=name, batch_size=args.batch_size, weight_decay=args.weight_decay,
                optimizer=args.optimizer, encoder_dropout=args.encoder_dropout,
                classifier_dropout=args.classifier_dropout,
                cosine_start_epoch=args.cosine_start_epoch, cosine_min_lr=args.cosine_min_lr,
                swa_start_epoch=args.swa_start_epoch,
                label_smoothing=args.label_smoothing, gyro_only_loss_weight=args.gyro_only_loss_weight,
                gyro_only_label_smoothing=args.gyro_only_label_smoothing,
            )
            summary = train_run(experiment, data, directory, device)
            print(f"Checkpoint: {directory} ({summary['optimizer_updates']} updates)", flush=True)
        else:
            evaluate_run(data, directory, device, args.split)
            print(f"Results: {directory / f'metrics_{args.split}.json'}", flush=True)


def main() -> None:
    args = parser().parse_args()
    try:
        execute(args)
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
    except KeyboardInterrupt:
        print("Interrupted. Run the same training command to resume from the last saved epoch.", file=sys.stderr)
        raise SystemExit(130) from None


if __name__ == "__main__":
    main()
