"""Run hyperparameter optimization experiments for the VPR project"""

from run_experiments import TRAIN_CONFIG, train_backbone
import argparse
from pathlib import Path
import json
from itertools import product


# Selected backbone configuration
SEARCH_CONFIG = TRAIN_CONFIG.copy()

SEARCH_CONFIG.update({
    "aggregation": "gem",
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

# Batch composition search
GRID_BATCH_SIZES = [16, 32, 64]
GRID_IMAGES_PER_PLACE = [2, 4, 8]

# Similarity margin search
SIMILARITY_MARGINS = [0.0, 0.25, 0.5, 0.75, 0.9]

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
        "--aggregation",
        choices=("avg", "gem"),
        default=SEARCH_CONFIG["aggregation"]
    )

    search_group = parser.add_mutually_exclusive_group()

    search_group.add_argument(
        "--grid",
        action="store_true",
        help="Run the learning rate and weight decay grid search"
    )

    search_group.add_argument(
        "--batch-grid",
        action="store_true",
        help="Run the batch composition grid search"
    )

    search_group.add_argument(
        "--margin-grid",
        action="store_true",
        help="Run the similarity margin grid search"
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        choices=GRID_BATCH_SIZES,
        default=SEARCH_CONFIG["batch_size"]
    )

    parser.add_argument(
        "--images-per-place",
        type=int,
        choices=GRID_IMAGES_PER_PLACE,
        default=SEARCH_CONFIG["images_per_place"]
    )

    parser.add_argument(
        "--similarity-margin",
        type=float,
        choices=SIMILARITY_MARGINS,
        default=SEARCH_CONFIG["similarity_margin"]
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
        parser.error("--learning-rate is required")

    if arguments.grid and arguments.learning_rate is not None:
        parser.error("Do not specify --learning-rate with --grid")

    if arguments.grid or arguments.batch_grid or arguments.margin_grid:
        if arguments.resume is not None:
            parser.error("Resume interrupted experiments individually")

    if arguments.grid or arguments.batch_grid:
        if (arguments.batch_size != SEARCH_CONFIG["batch_size"] or arguments.images_per_place != SEARCH_CONFIG["images_per_place"]):
            parser.error("Do not specify batch composition with this grid search")

    if arguments.grid or arguments.batch_grid or arguments.margin_grid:
        if arguments.similarity_margin != SEARCH_CONFIG["similarity_margin"]:
            parser.error("Do not specify --similarity-margin with grid search")

    return arguments


def grid_experiment_name(learning_rate, weight_decay, batch_size=TRAIN_CONFIG["batch_size"], images_per_place=TRAIN_CONFIG["images_per_place"], similarity_margin=TRAIN_CONFIG["similarity_margin"], aggregation=SEARCH_CONFIG["aggregation"]):
    experiment_name = f"resnet18_full_full_{aggregation}_lr_{learning_rate:g}"

    if weight_decay != TRAIN_CONFIG["weight_decay"]:
        experiment_name += f"_wd_{weight_decay:g}"

    if (batch_size != TRAIN_CONFIG["batch_size"] or images_per_place != TRAIN_CONFIG["images_per_place"]):
        experiment_name += f"_p_{batch_size}_k_{images_per_place}"

    if similarity_margin != TRAIN_CONFIG["similarity_margin"]:
        experiment_name += f"_margin_{similarity_margin:g}"

    return experiment_name


def run_single_experiment(arguments, learning_rate, weight_decay, batch_size, images_per_place, similarity_margin):
    experiment_configuration = SEARCH_CONFIG.copy()

    experiment_configuration.update({
        "aggregation": arguments.aggregation,
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "batch_size": batch_size,
        "images_per_place": images_per_place,
        "min_images_per_place": images_per_place,
        "similarity_margin": similarity_margin,
        "epochs": arguments.epochs,
        "steps_per_epoch": arguments.steps_per_epoch,
    })

    arguments.experiment = grid_experiment_name(
        learning_rate,
        weight_decay,
        batch_size,
        images_per_place,
        similarity_margin
    )

    print("Selected experiment:", arguments.experiment)

    for parameter, value in experiment_configuration.items():
        print(f"  {parameter}: {value}")

    train_backbone(arguments, experiment_configuration)


def run_grid_search(arguments):

    if arguments.margin_grid:
        configurations = product(
            [arguments.learning_rate],
            [arguments.weight_decay],
            [arguments.batch_size],
            [arguments.images_per_place],
            SIMILARITY_MARGINS
        )

    elif arguments.batch_grid:
        configurations = product(
            [arguments.learning_rate],
            [arguments.weight_decay],
            GRID_BATCH_SIZES,
            GRID_IMAGES_PER_PLACE,
            [SEARCH_CONFIG["similarity_margin"]]
        )

    else:
        configurations = product(
            GRID_LEARNING_RATES,
            GRID_WEIGHT_DECAYS,
            [SEARCH_CONFIG["batch_size"]],
            [SEARCH_CONFIG["images_per_place"]],
            [SEARCH_CONFIG["similarity_margin"]]
        )

    for (learning_rate, weight_decay, batch_size, images_per_place, similarity_margin) in configurations:

        experiment_name = grid_experiment_name(
            learning_rate,
            weight_decay,
            batch_size,
            images_per_place,
            similarity_margin
        )

        experiment_directory = arguments.output_dir / experiment_name
        history_path = experiment_directory / "training_history.json"

        if history_path.exists():

            history = json.loads(history_path.read_text())

            if len(history["history"]) == arguments.epochs:

                for epoch_result in history["history"]:
                    assert epoch_result["processed_batches"] == arguments.steps_per_epoch

                    assert epoch_result["processed_images"] == (
                        arguments.steps_per_epoch
                        * batch_size
                        * images_per_place
                    )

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
            weight_decay,
            batch_size,
            images_per_place,
            similarity_margin
        )

def main():

    arguments = parse_search_args()

    if arguments.grid or arguments.batch_grid or arguments.margin_grid:
        run_grid_search(arguments)
    else:
        run_single_experiment(
            arguments,
            arguments.learning_rate,
            arguments.weight_decay,
            arguments.batch_size,
            arguments.images_per_place,
            arguments.similarity_margin
        )


if __name__ == "__main__":
    main()
