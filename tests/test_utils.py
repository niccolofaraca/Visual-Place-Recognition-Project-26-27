"""Pytest unit tests for contrastive_loss in utils.py."""

import torch

from utils import contrastive_loss


def test_scalar_output_and_non_negativity():
    torch.manual_seed(42)
    descriptors = torch.randn(8, 16)
    labels = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3])
    loss = contrastive_loss(descriptors, labels, margin=0.5)

    assert loss.ndim == 0, "Loss must be a scalar tensor"
    assert torch.isfinite(loss), "Loss must be finite"
    assert loss.item() >= 0.0, "Loss must be non-negative"


def test_ideal_separation_zero_loss():
    descriptors = torch.tensor([
        [1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
    ])
    labels = torch.tensor([0, 0, 1, 1])
    loss = contrastive_loss(descriptors, labels, margin=0.5)

    assert torch.isclose(loss, torch.tensor(0.0), atol=1e-6), (
        f"Ideal descriptors should produce zero loss, got {loss.item()}"
    )


def test_positive_pair_penalty():
    descriptors = torch.tensor([
        [1.0, 0.0],
        [0.0, 1.0],
    ])
    labels = torch.tensor([0, 0])
    loss = contrastive_loss(descriptors, labels, margin=0.5)

    assert torch.isclose(loss, torch.tensor(1.0), atol=1e-6), (
        f"Orthogonal positive pairs should give loss 1.0, got {loss.item()}"
    )


def test_negative_pair_margin_violation():
    descriptors = torch.tensor([
        [1.0, 0.0],
        [0.8, 0.6],  # unit norm, cosine similarity with [1, 0] is 0.8
    ])
    labels = torch.tensor([0, 1])

    loss_violated = contrastive_loss(descriptors, labels, margin=0.5)
    assert torch.isclose(loss_violated, torch.tensor(0.3), atol=1e-6), (
        f"Expected loss (0.8 - 0.5) = 0.3, got {loss_violated.item()}"
    )

    loss_satisfied = contrastive_loss(descriptors, labels, margin=0.9)
    assert torch.isclose(loss_satisfied, torch.tensor(0.0), atol=1e-6), (
        f"Negatives below margin should give zero loss, got {loss_satisfied.item()}"
    )


def test_active_pair_normalization():
    descriptors = torch.tensor([
        [1.0, 0.0],   # place 0
        [1.0, 0.0],   # place 0 (pos sim = 1.0 -> loss 0)
        [0.8, 0.6],   # place 1 (sim 0.8 > 0.5 with both place 0 -> 4 active negs of 0.3)
        [-1.0, 0.0],  # place 2 (sim <= -0.8 < 0.5 with all -> inactive)
    ])
    labels = torch.tensor([0, 0, 1, 2])
    loss = contrastive_loss(descriptors, labels, margin=0.5)

    # Numerator = 2 * 0.0 + 4 * 0.3 = 1.2; num_active = 2 positives + 4 active negatives = 6
    expected = torch.tensor(1.2 / 6.0)
    assert torch.isclose(loss, expected, atol=1e-6), (
        f"Expected {expected.item()}, got {loss.item()}"
    )


def test_scale_invariance():
    torch.manual_seed(42)
    descriptors = torch.randn(8, 16)
    labels = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3])

    loss_original = contrastive_loss(descriptors, labels, margin=0.5)
    loss_scaled = contrastive_loss(descriptors * 10.0, labels, margin=0.5)

    assert torch.isclose(loss_original, loss_scaled, atol=1e-6), (
        "Loss must be invariant to descriptor scaling"
    )


def test_gradient_flow_float32():
    torch.manual_seed(0)
    descriptors = torch.randn(6, 8, requires_grad=True)
    labels = torch.tensor([0, 0, 1, 1, 2, 2])
    loss = contrastive_loss(descriptors, labels, margin=0.5)
    loss.backward()

    assert descriptors.grad is not None, "Gradients were not computed"
    assert torch.isfinite(descriptors.grad).all(), "Gradients contain non-finite values"
    assert descriptors.grad.abs().sum().item() > 0.0, "Gradients are unexpectedly zero"


def test_gradient_flow_float16():
    torch.manual_seed(0)
    descriptors = torch.randn(6, 8, dtype=torch.float16, requires_grad=True)
    labels = torch.tensor([0, 0, 1, 1, 2, 2])
    loss = contrastive_loss(descriptors, labels, margin=0.5)
    loss.backward()

    assert loss.dtype == torch.float32, "Loss should be computed in float32"
    assert descriptors.grad is not None, "Float16 gradients were not computed"
    assert torch.isfinite(descriptors.grad).all(), "Float16 input produced invalid gradients"


def test_gradient_flow_zero_active_pairs():
    descriptors = torch.tensor([[1.0, 0.0], [0.0, 1.0]], requires_grad=True)
    labels = torch.tensor([0, 1])
    loss = contrastive_loss(descriptors, labels, margin=0.5)
    loss.backward()

    assert torch.isclose(loss, torch.tensor(0.0), atol=1e-6)
    assert descriptors.grad is not None
    assert torch.isfinite(descriptors.grad).all()


def test_single_sample_edge_case():
    descriptor = torch.tensor([[1.0, 0.0, 0.0]], requires_grad=True)
    label = torch.tensor([0])
    loss = contrastive_loss(descriptor, label, margin=0.5)
    loss.backward()

    assert torch.isclose(loss, torch.tensor(0.0), atol=1e-6)
    assert descriptor.grad is not None
    assert torch.isfinite(descriptor.grad).all()
