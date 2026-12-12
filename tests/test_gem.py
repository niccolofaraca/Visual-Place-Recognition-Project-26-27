"""Pytest unit tests for the standalone GeM pooling module in models/gem.py."""

import pytest
import torch
import torch.nn.functional as F

from models.gem import GeM


@pytest.mark.parametrize("channels,height,width", [(256, 14, 14), (512, 7, 7)])
def test_gem_256_and_512_channels_forward_and_backward(channels, height, width):
    torch.manual_seed(42)
    gem = GeM(p=3.0)
    features = torch.rand(2, channels, height, width, requires_grad=True)

    descriptors = gem(features)
    assert descriptors.shape == (2, channels)
    assert torch.isfinite(descriptors).all(), "GeM output contains NaN or Inf"

    loss = descriptors.pow(2).sum()
    loss.backward()

    assert features.grad is not None, "Input features received no gradient"
    assert torch.isfinite(features.grad).all(), "Input feature gradients contain NaN or Inf"
    assert features.grad.abs().sum().item() > 0.0, "Input feature gradients are zero"

    assert gem.p.grad is not None, "Parameter p received no gradient"
    assert torch.isfinite(gem.p.grad).all(), "Parameter p gradient contains NaN or Inf"
    assert gem.p.grad.abs().item() > 0.0, "Parameter p gradient is zero"


def test_gem_unflattened_shape():
    gem = GeM(p=3.0, flatten=False)
    features = torch.rand(3, 256, 14, 14)
    out = gem(features)
    assert out.shape == (3, 256, 1, 1)


def test_gem_analytical_value_p3():
    gem = GeM(p=3.0)
    toy = torch.tensor([[[[1.0, 3.0], [1.0, 3.0]]]])

    with torch.no_grad():
        out = gem(toy)

    expected = torch.tensor([[(1.0**3 + 3.0**3 + 1.0**3 + 3.0**3) / 4.0]]) ** (1.0 / 3.0)
    assert out.shape == (1, 1)
    assert torch.allclose(out, expected, atol=1e-6)


def test_gem_p1_matches_gap_on_positive_features():
    torch.manual_seed(0)
    gem = GeM(p=1.0)
    positive_features = torch.rand(2, 256, 14, 14) + 0.1

    with torch.no_grad():
        gem_out = gem(positive_features)
        gap_out = F.adaptive_avg_pool2d(positive_features, 1).flatten(1)

    assert torch.allclose(gem_out, gap_out, atol=1e-5)


def test_gem_large_p_approaches_max_pool():
    torch.manual_seed(0)
    gem = GeM(p=50.0)
    positive_features = torch.rand(2, 256, 14, 14) + 0.1

    with torch.no_grad():
        gem_out = gem(positive_features)
        max_out = F.adaptive_max_pool2d(positive_features, 1).flatten(1)

    assert torch.allclose(gem_out, max_out, atol=1e-1)


def test_gem_numerical_stability_zeros_negatives_and_non_positive_p():
    gem = GeM(p=3.0)
    edge_features = torch.tensor([[[[-5.0, 0.0], [0.0, 2.0]]]], requires_grad=True)

    out = gem(edge_features)
    out.sum().backward()

    assert torch.isfinite(out).all()
    assert edge_features.grad is not None and torch.isfinite(edge_features.grad).all()

    with torch.no_grad():
        gem.p.fill_(-2.0)
        clamped_out = gem(torch.rand(2, 256, 7, 7) + 0.1)
    assert torch.isfinite(clamped_out).all()


def test_gem_float16_amp_overflow_protection():
    gem = GeM(p=3.0)
    # 50.0^3 = 125000 > float16 max (65504); must not overflow thanks to float32 cast
    high_fp16 = torch.full((2, 256, 7, 7), 50.0, dtype=torch.float16, requires_grad=True)

    out = gem(high_fp16)
    out.sum().backward()

    assert out.dtype == torch.float32
    assert torch.isfinite(out).all(), "GeM overflowed on float16 high activations"
    assert high_fp16.grad is not None and torch.isfinite(high_fp16.grad).all()
    assert gem.p.grad is not None and torch.isfinite(gem.p.grad).all()


def test_gem_rectangular_map_and_single_batch():
    gem = GeM(p=3.0)
    features = torch.rand(1, 256, 7, 10, requires_grad=True)

    out = gem(features)
    out.sum().backward()

    assert out.shape == (1, 256)
    assert torch.isfinite(out).all()
    assert features.grad is not None and torch.isfinite(features.grad).all()
