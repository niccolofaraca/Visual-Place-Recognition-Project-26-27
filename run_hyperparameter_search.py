"""Run hyperparameter optimization experiments for the VPR project"""

from run_experiments import TRAIN_CONFIG, train_backbone
import argparse
from pathlib import Path
import json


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
        default=None
    )

    parser.add_argument(
        "--weight-decay",
        type=float,
        choices=GRID_WEIGHT_DECAYS,
        default=SEARCH_CONFIG["weight_decay"]
    )

    parser.add_argument(
        "--grid",
        action="store_true",
        help="Run the learning rate and weight decay grid search"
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

    arguments = parser.parse_args()

    if not arguments.grid and arguments.learning_rate is None:
        parser.error("--learning-rate is required for a single experiment")

    if arguments.grid and arguments.learning_rate is not None:
        parser.error("Do not specify --learning-rate with --grid")

    if arguments.grid and arguments.resume is not None:
        parser.error("Resume interrupted experiments individually")

    return arguments


def grid_experiment_name(learning_rate, weight_decay):

    experiment_name = f"resnet18_full_full_gap_lr_{learning_rate:g}"

    if weight_decay != TRAIN_CONFIG["weight_decay"]:
        experiment_name += f"_wd_{weight_decay:g}"

    return experiment_name


def run_single_experiment(arguments, learning_rate, weight_decay):

    experiment_configuration = SEARCH_CONFIG.copy()

    experiment_configuration["learning_rate"] = learning_rate
    experiment_configuration["weight_decay"] = weight_decay
    experiment_configuration["epochs"] = arguments.epochs
    experiment_configuration["steps_per_epoch"] = arguments.steps_per_epoch

    arguments.experiment = grid_experiment_name(
        learning_rate,
        weight_decay
    )

    print("Selected experiment:", arguments.experiment)

    for parameter, value in experiment_configuration.items():
        print(f"  {parameter}: {value}")

    train_backbone(arguments, experiment_configuration)


def run_grid_search(arguments):

    for learning_rate in GRID_LEARNING_RATES:
        for weight_decay in GRID_WEIGHT_DECAYS:

            experiment_name = grid_experiment_name(
                learning_rate,
                weight_decay
            )

            experiment_directory = arguments.output_dir / experiment_name
            history_path = experiment_directory / "training_history.json"

            if history_path.exists():

                history = json.loads(history_path.read_text())
                completed_epochs = len(history["history"])

                if completed_epochs == arguments.epochs:
                    for epoch_result in history["history"]:
                        assert epoch_result["processed_batches"] == arguments.steps_per_epoch
                    assert (experiment_directory / "best.pt").is_file()
                    assert (experiment_directory / "last.pt").is_file()


                    print("Already completed:", experiment_name)
                    continue

                raise RuntimeError(f"Incomplete experiment: {experiment_name}")

            if (experiment_directory / "last.pt").exists():
                raise RuntimeError(f"Existing checkpoint: {experiment_name}")

            run_single_experiment(
                arguments,
                learning_rate,
                weight_decay
            )

def main():

    arguments = parse_search_args()

    if arguments.grid:
        run_grid_search(arguments)
    else:
        run_single_experiment(
            arguments,
            arguments.learning_rate,
            arguments.weight_decay
        )


if __name__ == "__main__":
    main()
