"""Pytest tests for checkpoint saving and model reconstruction."""

from pathlib import Path

import pytest
import torch

from models import ResNetDescriptor
from parser import parse_args
from utils import save_checkpoint


@pytest.fixture
def checkpoint_setup():
    args = parse_args([
        "--mode", "train",
        "--backbone", "resnet18",
        "--aggregation", "avg",
        "--backbone-training", "full",
        "--truncate",
    ])
    model = ResNetDescriptor(
        aggregation=args.aggregation,
        pretrained=False,
        backbone_training=args.backbone_training,
        backbone_name=args.backbone,
        truncate=args.truncate,
    )
    optimizer = torch.optim.SGD(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=args.learning_rate,
        momentum=0.9,
        weight_decay=args.weight_decay,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    images = torch.rand(2, 3, 224, 224)
    return args, model, optimizer, scaler, images


def test_checkpoint_saves_metadata(tmp_path: Path, checkpoint_setup):
    args, model, optimizer, scaler, _ = checkpoint_setup
    checkpoint_path = tmp_path / "checkpoint.pt"

    save_checkpoint(
        checkpoint_path,
        model,
        optimizer,
        scaler,
        epoch=1,
        best_recall=0.5,
        args=args,
    )

    assert checkpoint_path.is_file()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    assert checkpoint["backbone"] == args.backbone
    assert checkpoint["aggregation"] == args.aggregation
    assert checkpoint["backbone_training"] == args.backbone_training
    assert checkpoint["truncate"] == args.truncate
    assert checkpoint["epoch"] == 1
    assert checkpoint["best_validation_recall_at_1"] == 0.5
    assert checkpoint["model_state_dict"].keys() == model.state_dict().keys()
    assert checkpoint["optimizer_state_dict"] == optimizer.state_dict()
    assert checkpoint["scaler_state_dict"] == scaler.state_dict()


def test_checkpoint_reconstructs_model_outputs(tmp_path: Path, checkpoint_setup):
    args, model, optimizer, scaler, images = checkpoint_setup
    checkpoint_path = tmp_path / "checkpoint.pt"
    model.eval()

    with torch.no_grad():
        original_descriptors = model(images)

    save_checkpoint(
        checkpoint_path,
        model,
        optimizer,
        scaler,
        epoch=1,
        best_recall=0.5,
        args=args,
    )
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    restored_model = ResNetDescriptor(
        aggregation=checkpoint["aggregation"],
        pretrained=False,
        backbone_training=checkpoint["backbone_training"],
        backbone_name=checkpoint["backbone"],
        truncate=checkpoint["truncate"],
    )
    restored_model.load_state_dict(checkpoint["model_state_dict"])
    restored_model.eval()

    with torch.no_grad():
        restored_descriptors = restored_model(images)

    assert original_descriptors.shape == restored_descriptors.shape
    assert torch.allclose(original_descriptors, restored_descriptors, atol=1e-6)
