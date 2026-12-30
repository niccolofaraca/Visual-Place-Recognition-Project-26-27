"""Tests for ResNet feature extraction and descriptor generation."""

import torch
from models import ResNetDescriptor

model = ResNetDescriptor(
    aggregation="avg",
    pretrained=True,
    backbone_training="frozen",
    backbone_name="resnet18",
    truncate=False
)

model.eval()

images = torch.rand(2, 3, 224, 224)

print("Input shape:", images.shape)

"""Since we are testing the network without training it, we do not need to compute gradients."""

with torch.no_grad():
    features = model.extract_features(images)

print("Feature map shape:", features.shape)
assert features.shape == (2, 512, 7, 7), "Incorrect feature map shape"

with torch.no_grad():
    pooled = model.pool_features(features)

print("Pooled features shape:", pooled.shape)

assert pooled.shape == (2, 512, 1, 1), "Incorrect pooled shape"

with torch.no_grad():
    descriptors = model(images)

print("Descriptor shape:", descriptors.shape)

assert descriptors.shape == (2, 512), "Incorrect descriptor shape"

norms = torch.norm(descriptors, p=2, dim=1)

print("Descriptor L2 norms:", norms)

assert torch.allclose(norms, torch.ones_like(norms), atol=1e-6), \
    "Descriptors are not L2-normalized"



print("\nTesting truncated ResNet18")

model_truncated = ResNetDescriptor(
    aggregation="avg",
    pretrained=True,
    backbone_training="frozen",
    backbone_name="resnet18",
    truncate=True
)

model_truncated.eval()

with torch.no_grad():
    features_truncated = model_truncated.extract_features(images)
    pooled_truncated = model_truncated.pool_features(features_truncated)
    descriptors_truncated = model_truncated(images)

print("Truncated feature shape:", features_truncated.shape)
print("Truncated pooled shape:", pooled_truncated.shape)
print("Truncated descriptor shape:", descriptors_truncated.shape)

assert features_truncated.shape == (2, 256, 14, 14), \
    "Incorrect truncated feature shape"

assert pooled_truncated.shape == (2, 256, 1, 1), \
    "Incorrect truncated pooled shape"

assert descriptors_truncated.shape == (2, 256), \
    "Incorrect truncated descriptor shape"

norms_truncated = torch.norm(descriptors_truncated, p=2, dim=1)

print("Truncated descriptor L2 norms:", norms_truncated)

assert torch.allclose(
    norms_truncated,
    torch.ones_like(norms_truncated),
    atol=1e-6
), "Truncated descriptors are not L2-normalized"


print("\nTesting backbone freezing")

total_params = sum(
    p.numel() for p in model.backbone.parameters()
)

trainable_params = sum(
    p.numel() for p in model.backbone.parameters()
    if p.requires_grad
)

print("Total backbone parameters:", total_params)
print("Trainable backbone parameters:", trainable_params)

assert trainable_params == 0, "Backbone is not frozen"

print("\nTesting trainable backbone")

model_trainable = ResNetDescriptor(
    aggregation="avg",
    pretrained=True,
    backbone_training="full",
    backbone_name="resnet18",
    truncate=True
)

total_params = sum(
    p.numel() for p in model_trainable.backbone.parameters()
)

trainable_params = sum(
    p.numel() for p in model_trainable.backbone.parameters()
    if p.requires_grad
)

print("Total backbone parameters:", total_params)
print("Trainable backbone parameters:", trainable_params)

assert trainable_params == total_params, \
    "Backbone parameters are not fully trainable"


print("\nTesting Batch Normalization behaviour")

model_trainable.train()

bn_modules = [
    module for module in model_trainable.modules()
    if isinstance(module, torch.nn.modules.batchnorm._BatchNorm)
]

print("Model training mode:", model_trainable.training)
print("Number of BatchNorm layers:", len(bn_modules))

assert model_trainable.training, "Model is not in training mode"

assert all(not module.training for module in bn_modules), \
    "BatchNorm layers are not in evaluation mode"

print("All BatchNorm layers are in evaluation mode")

print("\nTesting output dimensionality consistency")

print("Full backbone output_dim:", model.output_dim)
print("Truncated backbone output_dim:", model_truncated.output_dim)

assert model.output_dim == descriptors.shape[1], \
    "Incorrect full backbone output_dim"

assert model_truncated.output_dim == descriptors_truncated.shape[1], \
    "Incorrect truncated backbone output_dim"

print("Output dimensionality is consistent")

print("\nTesting partial fine-tuning")

for truncate in (False, True):
    partial_model = ResNetDescriptor(
        backbone_name="resnet18",
        aggregation="avg",
        pretrained=False,
        backbone_training="partial",
        truncate=truncate,
    )

    expected_layer = "layer3" if truncate else "layer4"
    expected_dim = 256 if truncate else 512

    for name, parameter in partial_model.named_parameters():
        expected_trainable = name.startswith(f"backbone.{expected_layer}.")
        assert parameter.requires_grad == expected_trainable, name

    with torch.no_grad():
        descriptors = partial_model(torch.randn(2, 3, 224, 224))

    assert descriptors.shape == (2, expected_dim)

    trainable_parameters = sum(
        p.numel() for p in partial_model.parameters()
        if p.requires_grad
    )

    print(f"Truncated: {truncate}")
    print(f"Trainable stage: {expected_layer}")
    print(f"Trainable parameters: {trainable_parameters}")
    print(f"Descriptor shape: {descriptors.shape}")
    print("Partial fine-tuning configuration: OK")