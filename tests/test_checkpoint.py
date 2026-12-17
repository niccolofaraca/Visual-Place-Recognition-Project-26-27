"""Test checkpoint saving and model reconstruction."""

import torch
from pathlib import Path
from tempfile import TemporaryDirectory

from models import ResNetDescriptor
from parser import parse_args
from utils import save_checkpoint


# 1. Define the experimental configuration
args = parse_args([
    "--mode", "train",
    "--backbone", "resnet18",
    "--aggregation", "avg",
    "--backbone-training", "full",
    "--truncate",
    "--split-file", "test_split.json",
])

args.val_fraction = 0.1


# 2. Initialize the original model
model = ResNetDescriptor(
    aggregation=args.aggregation,
    pretrained=True,
    backbone_training=args.backbone_training,
    backbone_name=args.backbone,
    truncate=args.truncate,
)

model.eval()


# 3. Initialize the optimizer and gradient scaler
optimizer = torch.optim.SGD(
    (p for p in model.parameters() if p.requires_grad),
    lr=args.learning_rate,
    momentum=0.9,
    weight_decay=args.weight_decay,
)

scaler = torch.amp.GradScaler("cuda", enabled=False)


# 4. Generate dummy input and original descriptors
images = torch.rand(2, 3, 224, 224)

with torch.no_grad():
    original_descriptors = model(images)

print("Original descriptor shape:", original_descriptors.shape)


# 5. Create a temporary directory
with TemporaryDirectory() as temp_dir:

    checkpoint_path = Path(temp_dir) / "test_checkpoint.pt"

    # Save the checkpoint
    save_checkpoint(
        checkpoint_path,
        model,
        optimizer,
        scaler,
        epoch=1,
        best_recall=0.5,
        args=args,
    )

    assert checkpoint_path.exists(), "Checkpoint was not saved"

    print("\nCheckpoint saved successfully")


    # 6. Load the checkpoint
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    print("Checkpoint loaded successfully")


    # 7. Verify checkpoint metadata
    assert checkpoint["backbone"] == args.backbone
    assert checkpoint["aggregation"] == args.aggregation
    assert checkpoint["backbone_training"] == args.backbone_training
    assert checkpoint["truncate"] == args.truncate
    assert checkpoint["epoch"] == 1
    assert checkpoint["best_validation_recall_at_1"] == 0.5

    print("\nCheckpoint metadata:")
    print("Backbone:", checkpoint["backbone"])
    print("Aggregation:", checkpoint["aggregation"])
    print("Backbone training:", checkpoint["backbone_training"])
    print("Truncate:", checkpoint["truncate"])
    print("Epoch:", checkpoint["epoch"])

    print("Checkpoint metadata is correct")


    # 8. Reconstruct the model
    restored_model = ResNetDescriptor(
        aggregation=checkpoint["aggregation"],
        pretrained=False,
        backbone_training=checkpoint["backbone_training"],
        backbone_name=checkpoint["backbone"],
        truncate=checkpoint["truncate"],
    )

    restored_model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    restored_model.eval()


    # 9. Generate descriptors using the restored model
    with torch.no_grad():
        restored_descriptors = restored_model(images)

    print(
        "\nRestored descriptor shape:",
        restored_descriptors.shape
    )


    # 10. Compare original and restored descriptors
    assert original_descriptors.shape == restored_descriptors.shape, \
        "Descriptor shapes do not match"

    assert torch.allclose(
        original_descriptors,
        restored_descriptors,
        atol=1e-6,
    ), "Original and restored descriptors do not match"

    print("Original and restored descriptors match")


# 11. Final result
print("\nAll checkpoint tests passed successfully!")