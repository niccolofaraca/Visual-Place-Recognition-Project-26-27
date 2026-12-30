"""Analyse positive and negative similarities before training."""

import argparse
import json
import random

from pathlib import Path

import numpy as np
import torch

from models import ResNetDescriptor
from datasets.train_dataset import group_gsv_images
from evaluation import extract_descriptors
from utils import seed_everything


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--aggregation", required=True)
    parser.add_argument("--train-dir", type=Path, required=True)
    parser.add_argument("--split-file", type=Path, required=True)

    args = parser.parse_args()

    seed_everything(42)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    # 1. Select the same training images for all aggregators
    places = group_gsv_images(
        args.train_dir, min_images_per_place=2
    )

    split = json.loads(args.split_file.read_text())

    rng = random.Random(42)
    selected_places = rng.sample(sorted(split["train"]), 256)

    paths = []

    for place_id in selected_places:
        paths.extend(rng.sample(sorted(places[place_id]), 2))

    # 2. Initialize the model before fine-tuning
    model = ResNetDescriptor(
        backbone_name="resnet18",
        aggregation=args.aggregation,
        pretrained=True,
        truncate=False,
        backbone_training="full"
    ).to(device)

    # 3. Extract descriptors
    descriptors = extract_descriptors(
        model, paths, device, 64, 2
    )

    # 4. Identify positive and negative pairs
    labels = np.repeat(np.arange(64), 2)

    same_place = labels[:, None] == labels[None, :]
    self_pairs = np.eye(128, dtype=bool)

    positive_mask = same_place & ~self_pairs
    negative_mask = ~same_place

    # 5. Compute similarities within each batch
    positive, negative = [], []

    for batch in descriptors.reshape(4, 128, -1):

        similarities = batch @ batch.T

        positive.extend(similarities[positive_mask])
        negative.extend(similarities[negative_mask])

    positive = np.array(positive)
    negative = np.array(negative)

    # 6. Display similarity statistics
    print("Aggregation:", args.aggregation)
    print("Descriptor dimension:", descriptors.shape[1])
    print("Mean positive similarity:", positive.mean())
    print("Mean negative similarity:", negative.mean())
    print("Maximum negative similarity:", negative.max())

    # 7. Analyse different margins
    print("\nActive negative pairs:")

    for margin in [0.0, 0.1, 0.25, 0.5, 0.75, 0.9]:

        active = 100 * (negative > margin).mean()

        print(f"Margin {margin:g}: {active:.2f}%")


if __name__ == "__main__":
    main()