"""Run hyperparameter optimization experiments for the VPR project"""

from run_experiments import TRAIN_CONFIG, train_backbone
import argparse
from pathlib import Path


# Selected backbone configuration
SEARCH_CONFIG = TRAIN_CONFIG.copy()

SEARCH_CONFIG.update({
    "truncate": False,
    "backbone_training": "full",
    "epochs": 10,
})

# Learning rate candidates for coarse search
LEARNING_RATES = [
    1e-6,
    1e-5,
    1e-4,
    1e-3,
    1e-2,
    1e-1,
]

# Fine search: learning rate and weight decay
GRID_LEARNING_RATES = [0.001, 0.003, 0.01]
GRID_WEIGHT_DECAYS = [0.0, 0.0001, 0.001]

def parse_search_args():
    parser = argparse.ArgumentParser(
        description="Run VPR hyperparameter optimization experiments"
    )

    parser.add_argument(
        "--learning-rate",
        type=float,
        choices=sorted(set(LEARNING_RATES + GRID_LEARNING_RATES)),
        required=True
    )

    parser.add_argument(
        "--weight-decay",
        type=float,
        choices=GRID_WEIGHT_DECAYS,
        default=SEARCH_CONFIG["weight_decay"]
    )

    parser.add_argument(
        "--train-dir",
        type=Path,
        default=Path("data/gsv_xs/train")
    )

    parser.add_argument(
        "--split-file",
        type=Path,
        required=True
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/hyperparameter_search")
    )

    parser.add_argument(
        "--wandb-project",
        type=str,
        default=None
    )

    parser.add_argument(
        "--resume",
        type=Path,
        default=None
    )

    parser.add_argument(
    "--epochs",
    type=int,
    default=SEARCH_CONFIG["epochs"]
    )

    parser.add_argument(
        "--steps-per-epoch",
        type=int,
        default=SEARCH_CONFIG["steps_per_epoch"]
    )

    return parser.parse_args()

def main():
    arguments = parse_search_args()

    experiment_configuration = SEARCH_CONFIG.copy()

    experiment_configuration["learning_rate"] = arguments.learning_rate
    experiment_configuration["epochs"] = arguments.epochs
    experiment_configuration["steps_per_epoch"] = arguments.steps_per_epoch
    experiment_configuration["weight_decay"] = arguments.weight_decay

    arguments.experiment = (
        f"resnet18_full_full_gap_lr_{arguments.learning_rate:g}"
    )
    if arguments.weight_decay != TRAIN_CONFIG["weight_decat"]:
        arguments.experiment += f"_wd_{arguments.weight_decay:g}"

    print("Selected experiment:", arguments.experiment)

    for parameter, value in experiment_configuration.items():
        print(f"  {parameter}: {value}")

    train_backbone(arguments, experiment_configuration)


if __name__ == "__main__":
    main()

