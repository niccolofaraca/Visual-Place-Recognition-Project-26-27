"""Run contrastive loss reduction ablation experiments."""

import argparse
import json
import subprocess
import sys

from itertools import product
from pathlib import Path


LOSS_REDUCTIONS = ["separate", "all_pairs"]
SIMILARITY_MARGINS = [0.0, 0.5]


def parse_args():

    parser = argparse.ArgumentParser(
        description="Run contrastive loss reduction ablation experiments"
    )

    parser.add_argument(
        "--loss-reduction",
        choices=LOSS_REDUCTIONS,
        default=None
    )

    parser.add_argument(
        "--similarity-margin",
        type=float,
        choices=SIMILARITY_MARGINS,
        default=None
    )

    parser.add_argument(
        "--train-dir",
        type=Path,
        required=True
    )

    parser.add_argument(
        "--split-file",
        type=Path,
        required=True
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True
    )

    parser.add_argument("--wandb-project", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--steps-per-epoch", type=int, default=1000)

    return parser.parse_args()


def run_experiment(args, reduction, margin):

    experiment_name = f"{reduction}_margin_{margin:g}"
    experiment_dir = args.output_dir / experiment_name
    history_path = experiment_dir / "training_history.json"

    if history_path.exists():

        history = json.loads(history_path.read_text())

        completed = (
            len(history["history"]) == args.epochs
            and history.get("loss_reduction") == reduction
            and history.get("similarity_margin") == margin
            and all(
                epoch["processed_batches"] == args.steps_per_epoch
                and epoch["processed_images"] == args.steps_per_epoch * 128
                for epoch in history["history"]
            )
            and (experiment_dir / "best.pt").is_file()
            and (experiment_dir / "last.pt").is_file()
        )

        if completed:
            print("Already completed:", experiment_name)
            return

        raise RuntimeError(f"Incomplete or inconsistent experiment: {experiment_name}")

    if (experiment_dir / "last.pt").exists():
        raise RuntimeError(f"Existing checkpoint: {experiment_name}")

    print("Selected experiment:", experiment_name, flush=True)

    command = [
        sys.executable, "-u", "main.py",
        "--mode", "train",
        "--backbone", "resnet18",
        "--backbone-training", "full",
        "--aggregation", "avg",
        "--learning-rate", "0.003",
        "--weight-decay", "0.0",
        "--batch-size", "64",
        "--images-per-place", "2",
        "--min-images-per-place", "2",
        "--similarity-margin", str(margin),
        "--loss-reduction", reduction,
        "--epochs", str(args.epochs),
        "--steps-per-epoch", str(args.steps_per_epoch),
        "--seed", "42",
        "--eval-batch-size", "64",
        "--num-workers", "2",
        "--train-dir", str(args.train_dir.resolve()),
        "--split-file", str(args.split_file.resolve()),
        "--output-dir", str(experiment_dir.resolve())
    ]

    if args.wandb_project:
        command.extend(["--wandb-project", args.wandb_project])

    subprocess.run(
        command,
        cwd=Path(__file__).resolve().parent,
        check=True
    )


def main():

    args = parse_args()

    reductions = (
        [args.loss_reduction]
        if args.loss_reduction is not None
        else LOSS_REDUCTIONS
    )

    margins = (
        [args.similarity_margin]
        if args.similarity_margin is not None
        else SIMILARITY_MARGINS
    )

    for reduction, margin in product(reductions, margins):
        run_experiment(args, reduction, margin)


if __name__ == "__main__":
    main()