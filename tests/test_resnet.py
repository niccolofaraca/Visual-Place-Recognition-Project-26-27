"""Pytest unit tests for ResNet feature extraction, descriptor generation, and GeM pooling."""

import pytest
import torch
import torch.nn.functional as F

from models import ResNetDescriptor


@pytest.fixture(scope="module")
def images():
    torch.manual_seed(42)
    return torch.rand(2, 3, 224, 224)


def test_full_avg_shapes_and_normalization(images):
    model = ResNetDescriptor(
        aggregation="avg",
        pretrained=True,
        backbone_training="frozen",
        backbone_name="resnet18",
        truncate=False,
    )
    model.eval()

    with torch.no_grad():
        features = model.extract_features(images)
        pooled = model.pool_features(features)
        descriptors = model(images)

    assert features.shape == (2, 512, 7, 7)
    assert pooled.shape == (2, 512, 1, 1)
    assert descriptors.shape == (2, 512)
    assert model.output_dim == descriptors.shape[1]

    norms = torch.norm(descriptors, p=2, dim=1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-6), (
        "Descriptors are not L2-normalized"
    )


def test_truncated_avg_shapes_and_normalization(images):
    model = ResNetDescriptor(
        aggregation="avg",
        pretrained=True,
        backbone_training="frozen",
        backbone_name="resnet18",
        truncate=True,
    )
    model.eval()

    with torch.no_grad():
        features = model.extract_features(images)
        pooled = model.pool_features(features)
        descriptors = model(images)

    assert features.shape == (2, 256, 14, 14)
    assert pooled.shape == (2, 256, 1, 1)
    assert descriptors.shape == (2, 256)
    assert model.output_dim == descriptors.shape[1]

    norms = torch.norm(descriptors, p=2, dim=1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-6), (
        "Truncated descriptors are not L2-normalized"
    )


def test_backbone_freezing():
    model = ResNetDescriptor(
        aggregation="avg",
        pretrained=False,
        backbone_training="frozen",
        backbone_name="resnet18",
        truncate=False,
    )
    trainable_params = sum(
        p.numel() for p in model.backbone.parameters() if p.requires_grad
    )
    assert trainable_params == 0, "Backbone should have no trainable parameters"


def test_trainable_backbone():
    model = ResNetDescriptor(
        aggregation="avg",
        pretrained=False,
        backbone_training="full",
        backbone_name="resnet18",
        truncate=True,
    )
    total_params = sum(p.numel() for p in model.backbone.parameters())
    trainable_params = sum(
        p.numel() for p in model.backbone.parameters() if p.requires_grad
    )
    assert trainable_params == total_params, "Backbone should be fully trainable"


def test_batchnorm_eval_mode_during_train():
    model = ResNetDescriptor(
        aggregation="avg",
        pretrained=False,
        backbone_training="full",
        backbone_name="resnet18",
        truncate=True,
    )
    model.train()

    bn_modules = [
        module for module in model.modules()
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm)
    ]
    assert model.training, "Model should be in training mode"
    assert len(bn_modules) > 0
    assert all(not module.training for module in bn_modules), (
        "All BatchNorm layers should remain in eval mode"
    )


def test_gem_shapes_and_normalization_full(images):
    model = ResNetDescriptor(
        aggregation="gem",
        pretrained=True,
        backbone_training="frozen",
        backbone_name="resnet18",
        truncate=False,
    )
    model.eval()

    with torch.no_grad():
        features = model.extract_features(images)
        pooled = model.pool_features(features)
        descriptors = model(images)

    assert pooled.shape == (2, 512, 1, 1)
    assert descriptors.shape == (2, 512)
    norms = torch.norm(descriptors, p=2, dim=1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-6), (
        "GeM descriptors are not L2-normalized"
    )


def test_gem_shapes_and_normalization_truncated(images):
    model = ResNetDescriptor(
        aggregation="gem",
        pretrained=True,
        backbone_training="frozen",
        backbone_name="resnet18",
        truncate=True,
    )
    model.eval()

    with torch.no_grad():
        descriptors = model(images)

    assert descriptors.shape == (2, 256)
    norms = torch.norm(descriptors, p=2, dim=1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-6), (
        "Truncated GeM descriptors are not L2-normalized"
    )


def test_gem_analytical_value_p3():
    model = ResNetDescriptor(aggregation="gem", pretrained=False, backbone_name="resnet18")
    toy_features = torch.tensor([[[[1.0, 3.0], [1.0, 3.0]]]])

    with torch.no_grad():
        out = model.gem_pool(toy_features)

    expected = torch.tensor([[[[(1.0**3 + 3.0**3 + 1.0**3 + 3.0**3) / 4.0]]]]) ** (1.0 / 3.0)
    assert out.shape == (1, 1, 1, 1)
    assert torch.allclose(out, expected, atol=1e-6), (
        f"Expected {expected.item()}, got {out.item()}"
    )


def test_gem_p1_matches_global_average_pooling():
    model = ResNetDescriptor(aggregation="gem", pretrained=False, backbone_name="resnet18")
    positive_map = torch.rand(2, 8, 7, 7) + 0.1

    with torch.no_grad():
        model.p.fill_(1.0)
        gem_p1 = model.gem_pool(positive_map)
        gap_out = F.adaptive_avg_pool2d(positive_map, 1)

    assert torch.allclose(gem_p1, gap_out, atol=1e-5), (
        "GeM with p=1 must match Global Average Pooling"
    )


def test_gem_large_p_approaches_max_pooling():
    model = ResNetDescriptor(aggregation="gem", pretrained=False, backbone_name="resnet18")
    positive_map = torch.rand(2, 8, 7, 7) + 0.1

    with torch.no_grad():
        model.p.fill_(50.0)
        gem_p50 = model.gem_pool(positive_map)
        max_out = F.adaptive_max_pool2d(positive_map, 1)

    assert torch.allclose(gem_p50, max_out, atol=1e-1), (
        "GeM with large p should approach Max Pooling"
    )


def test_gem_numerical_stability_zeros_and_negatives():
    model = ResNetDescriptor(aggregation="gem", pretrained=False, backbone_name="resnet18")
    edge_features = torch.tensor([[[[-5.0, 0.0], [0.0, 2.0]]]], requires_grad=True)

    edge_out = model.gem_pool(edge_features)
    edge_out.sum().backward()

    assert torch.isfinite(edge_out).all(), "GeM output contains NaN or Inf"
    assert edge_features.grad is not None
    assert torch.isfinite(edge_features.grad).all(), "GeM grad contains NaN or Inf"


def test_gem_non_positive_p_clamping():
    model = ResNetDescriptor(aggregation="gem", pretrained=False, backbone_name="resnet18")
    positive_map = torch.rand(2, 8, 7, 7) + 0.1

    with torch.no_grad():
        model.p.fill_(-2.0)
        out = model.gem_pool(positive_map)

    assert torch.isfinite(out).all(), "GeM output contains NaN or Inf when p <= 0"


def test_gem_parameter_p_learnability_and_gradient_flow(images):
    model = ResNetDescriptor(
        aggregation="gem",
        pretrained=True,
        backbone_training="frozen",
        backbone_name="resnet18",
    )
    assert model.p.requires_grad, (
        "GeM parameter p must remain trainable even when backbone is frozen"
    )

    out_desc = model(images)
    loss = (out_desc[0] - out_desc[1]).pow(2).sum()
    loss.backward()

    assert model.p.grad is not None, "GeM parameter p received no gradient"
    assert torch.isfinite(model.p.grad).all(), "GeM parameter p gradient is not finite"
    assert model.p.grad.abs().item() > 1e-6, (
        "GeM parameter p gradient is unexpectedly near zero"
    )

def test_partial_fine_tuning():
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