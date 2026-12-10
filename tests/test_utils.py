"""Tests for contrastive_loss in utils.py."""

import torch

from utils import contrastive_loss


# 1. Test scalar output and non-negativity on a typical mini-batch
print("Testing scalar output and non-negativity")

torch.manual_seed(42)
descriptors = torch.randn(8, 16)
labels = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3])
loss = contrastive_loss(descriptors, labels, margin=0.5)

print("Random batch loss:", loss.item())
assert loss.ndim == 0, "Loss must be a scalar tensor"
assert torch.isfinite(loss), "Loss must be finite"
assert loss.item() >= 0.0, "Loss must be non-negative"


# 2. Test zero loss when positives align and negatives are below margin
print("\nTesting ideal separation (zero loss)")

ideal_descriptors = torch.tensor([
    [1.0, 0.0, 0.0],
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
    [0.0, 1.0, 0.0],
])
ideal_labels = torch.tensor([0, 0, 1, 1])
ideal_loss = contrastive_loss(ideal_descriptors, ideal_labels, margin=0.5)

print("Ideal separation loss:", ideal_loss.item())
assert torch.isclose(ideal_loss, torch.tensor(0.0), atol=1e-6), \
    "Ideal descriptors should produce zero loss"


# 3. Test positive-pair loss (orthogonal same-place descriptors -> 1 - 0 = 1.0)
print("\nTesting positive-pair penalty")

pos_descriptors = torch.tensor([
    [1.0, 0.0],
    [0.0, 1.0],
])
pos_labels = torch.tensor([0, 0])
pos_loss = contrastive_loss(pos_descriptors, pos_labels, margin=0.5)

print("Orthogonal positive-pair loss:", pos_loss.item())
assert torch.isclose(pos_loss, torch.tensor(1.0), atol=1e-6), \
    "Orthogonal positive pairs should give loss 1.0"


# 4. Test negative-pair margin violation and margin threshold
print("\nTesting negative-pair margin violation")

neg_descriptors = torch.tensor([
    [1.0, 0.0],
    [0.8, 0.6],  # unit norm, cosine similarity with [1, 0] is 0.8
])
neg_labels = torch.tensor([0, 1])

loss_violated = contrastive_loss(neg_descriptors, neg_labels, margin=0.5)
print("Negative violation loss (sim=0.8, margin=0.5):", loss_violated.item())
assert torch.isclose(loss_violated, torch.tensor(0.3), atol=1e-6), \
    "Expected loss (0.8 - 0.5) = 0.3"

loss_satisfied = contrastive_loss(neg_descriptors, neg_labels, margin=0.9)
print("Negative satisfied loss (sim=0.8, margin=0.9):", loss_satisfied.item())
assert torch.isclose(loss_satisfied, torch.tensor(0.0), atol=1e-6), \
    "Negatives below margin should give zero loss"


# 5. Test active-pair normalization (easy negatives must not dilute the average)
print("\nTesting active-pair normalization")

mixed_descriptors = torch.tensor([
    [1.0, 0.0],   # place 0
    [1.0, 0.0],   # place 0 (pos sim = 1.0 -> loss 0)
    [0.8, 0.6],   # place 1 (sim 0.8 > 0.5 with both place 0 -> 4 active negs of 0.3)
    [-1.0, 0.0],  # place 2 (sim <= -0.8 < 0.5 with all -> inactive)
])
mixed_labels = torch.tensor([0, 0, 1, 2])
mixed_loss = contrastive_loss(mixed_descriptors, mixed_labels, margin=0.5)

# Numerator = 2 * 0.0 + 4 * 0.3 = 1.2; num_active = 2 positives + 4 active negatives = 6
expected_mixed = torch.tensor(1.2 / 6.0)
print("Mixed batch loss:", mixed_loss.item(), "expected:", expected_mixed.item())
assert torch.isclose(mixed_loss, expected_mixed, atol=1e-6), \
    "Loss should average only over positive and active negative pairs"


# 6. Test scale invariance (L2 normalization inside contrastive_loss)
print("\nTesting scale invariance")

unnormalized = descriptors * 10.0
loss_scaled = contrastive_loss(unnormalized, labels, margin=0.5)
print("Original loss:", loss.item(), "| Scaled x10 loss:", loss_scaled.item())
assert torch.isclose(loss, loss_scaled, atol=1e-6), \
    "Loss must be invariant to descriptor scaling"


# 7. Test gradient flow (float32, float16, and num_active == 0)
print("\nTesting gradient flow and backward pass")

grad_descriptors = torch.randn(6, 8, requires_grad=True)
grad_labels = torch.tensor([0, 0, 1, 1, 2, 2])
grad_loss = contrastive_loss(grad_descriptors, grad_labels, margin=0.5)
grad_loss.backward()

assert grad_descriptors.grad is not None, "Gradients were not computed"
assert torch.isfinite(grad_descriptors.grad).all(), "Gradients contain non-finite values"
assert grad_descriptors.grad.abs().sum().item() > 0.0, "Gradients are unexpectedly all zero"

fp16_descriptors = torch.randn(6, 8, dtype=torch.float16, requires_grad=True)
fp16_loss = contrastive_loss(fp16_descriptors, grad_labels, margin=0.5)
fp16_loss.backward()

assert fp16_loss.dtype == torch.float32, "Loss should be computed in float32"
assert fp16_descriptors.grad is not None and torch.isfinite(fp16_descriptors.grad).all(), \
    "Float16 input produced invalid gradients"

zero_active_descriptors = torch.tensor(
    [[1.0, 0.0], [0.0, 1.0]],
    requires_grad=True,
)
zero_active_labels = torch.tensor([0, 1])
zero_active_loss = contrastive_loss(zero_active_descriptors, zero_active_labels, margin=0.5)
zero_active_loss.backward()

assert torch.isclose(zero_active_loss, torch.tensor(0.0), atol=1e-6), \
    "No active pairs should produce zero loss"
assert zero_active_descriptors.grad is not None and torch.isfinite(zero_active_descriptors.grad).all(), \
    "Zero active pairs should still produce finite gradients on backward"


# 8. Test single-sample edge case
print("\nTesting single-sample edge case")

single_descriptor = torch.tensor([[1.0, 0.0, 0.0]], requires_grad=True)
single_label = torch.tensor([0])
single_loss = contrastive_loss(single_descriptor, single_label, margin=0.5)
single_loss.backward()

print("Single-sample loss:", single_loss.item())
assert torch.isclose(single_loss, torch.tensor(0.0), atol=1e-6), \
    "Single sample has no pairs and should produce zero loss"
assert torch.isfinite(single_descriptor.grad).all(), \
    "Single sample backward produced non-finite gradients"


print("\nAll utils tests passed successfully!")
