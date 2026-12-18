"""Run the backbone selection experiments for the VPR project"""

import argparse
from pathlib import Path
import json
import torch

import time

import wandb

from types import SimpleNamespace
from evaluation import validation_recall, RECALL_VALUES
from datasets.train_dataset import group_gsv_images
from models import ResNetDescriptor
from utils import seed_everything
from main import main as run_project


# Configurations
EXPERIMENTS = {
    "resnet18_full_frozen_gap": {
        "truncate": False,
        "backbone_training": "frozen",
    },
    "resnet18_truncated_frozen_gap": {
        "truncate": True,
        "backbone_training": "frozen",
    },
    "resnet18_full_partial_gap": {
        "truncate": False,
        "backbone_training": "partial",
    },
    "resnet18_truncated_partial_gap": {
        "truncate": True,
        "backbone_training": "partial",
    },
    "resnet18_full_full_gap": {
        "truncate": False,
        "backbone_training": "full",
    },
    "resnet18_truncated_full_gap": {
        "truncate": True,
        "backbone_training": "full",
    }
}

# Common hyperparameters for backbone selection
TRAIN_CONFIG = {
    "backbone": "resnet18",
    "aggregation": "avg",
    "epochs": 30,
    "steps_per_epoch": 1000,
    "batch_size": 32,
    "images_per_place": 2,
    "min_images_per_place": 2,
    "learning_rate": 1e-4,
    "weight_decay": 1e-4,
    "similarity_margin": 0.5,
    "eval_batch_size": 64,
    "num_workers": 2,
    "positive_dist_threshold": 25.0,
    "seed": 42,
}

def parse_experiment_args():
    parser = argparse.ArgumentParser(
        description="Run VPR backbone selection experiments"
    )
    parser.add_argument(
        "--experiment",
        choices=list(EXPERIMENTS.keys()),
        required=True,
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
        default=Path("artifacts/experiments")
    )

    parser.add_argument(
        "--wandb-project",
        type=str,
        default=None
    )
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Checkpoint to resume training from"
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run a short training experiment to verify the pipeline"
    )

    return parser.parse_args()



def evaluate_frozen_backbone(arguments, experiment_configuration):
    split = json.loads(arguments.split_file.read_text())
    result_path = (arguments.output_dir / f"{arguments.experiment}.json")
    if result_path.exists():
        saved_results = json.loads(result_path.read_text())
        if saved_results["split_hash"] != split["split_hash"]:
            raise ValueError("Existing results use a different split")

        print("Experiment already completed")
        print(json.dumps(saved_results, indent = 4))
        return

    seed_everything(experiment_configuration["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    #Load GSV-XS
    places = group_gsv_images(
        arguments.train_dir,
        min_images_per_place=1
    )

    #Load the fixed validation split
    validation_ids = sorted(split["validation"])

    #Initialize the pretrained backbone
    model = ResNetDescriptor(
        backbone_name = experiment_configuration["backbone"],
        aggregation = experiment_configuration["aggregation"],
        pretrained = True,
        backbone_training = experiment_configuration["backbone_training"],
        truncate = experiment_configuration["truncate"]
    ).to(device)

    print("Device: ", device)
    print("Validation places: ", len(validation_ids))
    print("Descriptor dimension: ", model.output_dim)

    evaluation_arguments = SimpleNamespace(
        seed=experiment_configuration["seed"],
        eval_batch_size=experiment_configuration["eval_batch_size"],
        num_workers=experiment_configuration["num_workers"]
    )

    start_time = time.perf_counter()

    recall_values = validation_recall(
        model,
        places,
        validation_ids,
        device,
        evaluation_arguments
    )

    elapsed_time = time.perf_counter() - start_time
    if experiment_configuration["truncate"]:
        truncation_status = "truncated"
    else:
        truncation_status = "full"

    results = {
        "experiment": arguments.experiment,
        "architecture": truncation_status,
        "descriptor_dim": model.output_dim,
        "validation_time_seconds": elapsed_time,
        "split_hash": split["split_hash"]
    }

    for recall_number, recall_value in zip(RECALL_VALUES, recall_values):
        results[f"validation_R@{recall_number}"] = recall_value

    arguments.output_dir.mkdir(parents=True, exist_ok=True)
    result_path.write_text(json.dumps(results, indent=4))
    print(json.dumps(results, indent=4))
    print("Results saved to:", result_path)

    # Log results to Weights & Biases
    if arguments.wandb_project is not None:

        wandb_configuration = experiment_configuration.copy()
        wandb_configuration["split_hash"] = split["split_hash"]

        with wandb.init(
            project=arguments.wandb_project,
            name=arguments.experiment,
            config=wandb_configuration
        ) as run:

            run.log({
                "epoch": 0,
                **results
            })


def train_backbone(arguments, experiment_configuration):
    experiment_directory = (arguments.output_dir / arguments.experiment)
    command_arguments = ["--mode", "train", "--train-dir", str(arguments.train_dir), "--split-file", str(arguments.split_file), "--output-dir", str(experiment_directory)]

    # Add experimental parameters
    for parameter, value in experiment_configuration.items():
        if parameter == "truncate":
            if value:
                command_arguments.append("--truncate")
        else:
            argument_name = "--" + parameter.replace("_", "-")
            command_arguments.extend([argument_name, str(value)])

    # Enable Weights & Biases
    if arguments.wandb_project is not None:
        command_arguments.extend(["--wandb-project", arguments.wandb_project])

    # Resume training from an existing checkpoint
    if arguments.resume is not None:
        if not arguments.resume.is_file():
            raise FileNotFoundError(arguments.resume)
        command_arguments.extend(["--resume", str(arguments.resume)])

    # Start training
    run_project(command_arguments)


def main():
    arguments = parse_experiment_args()
    experiment_configuration = TRAIN_CONFIG.copy()
    experiment_configuration.update(EXPERIMENTS[arguments.experiment])

    # Short training experiment for pipeline verification
    if arguments.smoke_test:

        if experiment_configuration["backbone_training"] == "frozen":
            raise ValueError("Smoke test requires a trainable backbone")

        if arguments.resume is not None:
            raise ValueError("Smoke test must start without a checkpoint")

        experiment_configuration["epochs"] = 1
        experiment_configuration["steps_per_epoch"] = 2

        arguments.output_dir = arguments.output_dir / "smoke_tests"
        arguments.wandb_project = None

        print("Smoke test enabled")

    print("Selected experiment:", arguments.experiment)

    for parameter, value in experiment_configuration.items():
        print(f"  {parameter}: {value}")

    if experiment_configuration["backbone_training"] == "frozen":
        evaluate_frozen_backbone(arguments, experiment_configuration)
    else:
        train_backbone(arguments, experiment_configuration)

if __name__ == "__main__":
    main()



