"""Black-box and white-box tests for SALAD aggregation (models/salad.py)."""

import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.resnet import ResNetDescriptor
from models.salad import SALAD, get_matching_probs
from utils import contrastive_loss


def _check_l2_normalized(tensor, atol=1e-5):
    norms = torch.norm(tensor, p=2, dim=1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=atol), (
        f"Expected unit L2 norms, got {norms}"
    )


def _synthetic_directional_loss(out):
    """Non-radial scalar loss (avoids constant norm^2 gradient collapse on unit vectors)."""
    target = torch.linspace(-1.0, 1.0, out.shape[1], device=out.device, dtype=out.dtype)
    return (out * target.unsqueeze(0)).sum()


# ==============================================================================
# PART 1: BLACK-BOX TESTS (based on project specs & module contract)
# ==============================================================================


def test_forward_256_channels():
    print("1. [Black-Box] Forward pass with 256 channels (conv4_x layout 14x14)")
    torch.manual_seed(0)
    model = SALAD(in_channels=256).eval()
    x = torch.randn(2, 256, 14, 14)

    with torch.no_grad():
        out = model(x)

    assert model.output_dim == 64 * 64 + 128, f"Unexpected output_dim: {model.output_dim}"
    assert out.shape == (2, model.output_dim), f"Expected (2, {model.output_dim}), got {out.shape}"
    assert out.dtype == torch.float32, f"Expected float32 output, got {out.dtype}"
    assert torch.isfinite(out).all(), "Output contains NaN or Inf"
    _check_l2_normalized(out)


def test_forward_512_channels():
    print("2. [Black-Box] Forward pass with 512 channels (untruncated conv5_x 7x7)")
    torch.manual_seed(1)
    # With 7x7 = 49 spatial features, num_clusters must be < 49 (e.g. 32)
    model = SALAD(in_channels=512, num_clusters=32, cluster_dim=64, token_dim=64).eval()
    x = torch.randn(2, 512, 7, 7)

    with torch.no_grad():
        out = model(x)

    assert model.output_dim == 32 * 64 + 64
    assert out.shape == (2, model.output_dim)
    assert torch.isfinite(out).all()
    _check_l2_normalized(out)


def test_forward_without_global_token():
    print("3. [Black-Box] Forward pass without global token (token_dim=0)")
    torch.manual_seed(2)
    model = SALAD(in_channels=256, num_clusters=64, cluster_dim=64, token_dim=0).eval()
    x = torch.randn(2, 256, 14, 14)

    with torch.no_grad():
        out = model(x)

    assert model.output_dim == 64 * 64
    assert out.shape == (2, 4096)
    assert torch.isfinite(out).all()
    _check_l2_normalized(out)


def test_backward_and_optimizer_step():
    print("4. [Black-Box] Backward gradients & SGD optimizer weight updates")
    torch.manual_seed(3)
    for in_ch, h, w, clusters in [(256, 14, 14, 64), (512, 7, 7, 32)]:
        model = SALAD(in_channels=in_ch, num_clusters=clusters, dropout=0.0).train()
        x = torch.randn(4, in_ch, h, w, requires_grad=True)

        initial_params = {
            name: param.detach().clone() for name, param in model.named_parameters()
        }
        optimizer = torch.optim.SGD(model.parameters(), lr=1e-2, momentum=0.9)
        optimizer.zero_grad()

        out = model(x)
        loss = _synthetic_directional_loss(out)
        loss.backward()

        assert x.grad is not None and torch.isfinite(x.grad).all()
        assert x.grad.abs().sum().item() > 0.0, f"Input grad is zero for C={in_ch}"

        for name, param in model.named_parameters():
            assert param.grad is not None, f"Missing gradient for {name}"
            assert torch.isfinite(param.grad).all(), f"Non-finite gradient for {name}"

        # Each main projection branch must receive non-zero gradient signal
        for branch_name in ("score_projection", "feature_projection", "global_projection"):
            branch = getattr(model, branch_name)
            branch_grad_norm = sum(p.grad.abs().sum().item() for p in branch.parameters())
            assert branch_grad_norm > 0.0, f"Zero gradient on {branch_name} for C={in_ch}"

        optimizer.step()

        updated_params = [
            name
            for name, param in model.named_parameters()
            if not torch.equal(initial_params[name], param.detach())
        ]
        assert len(updated_params) > 0, f"No parameters were updated for C={in_ch}"
        for branch_name in ("score_projection", "feature_projection", "global_projection"):
            assert any(name.startswith(branch_name) for name in updated_params), (
                f"No parameter updated in {branch_name} for C={in_ch}"
            )


def test_numerical_stability_extreme_inputs():
    print("5. [Black-Box] Numerical stability on extreme & zero inputs")
    torch.manual_seed(4)
    model = SALAD(in_channels=256, dropout=0.0).eval()

    cases = [
        ("large positive", torch.rand(2, 256, 14, 14) * 1e3),
        ("large negative", -torch.rand(2, 256, 14, 14) * 1e3),
        ("very small", torch.randn(2, 256, 14, 14) * 1e-6),
        ("all zeros", torch.zeros(2, 256, 14, 14)),
    ]
    for label, tensor in cases:
        x = tensor.clone().detach().requires_grad_(True)
        out = model(x)
        assert torch.isfinite(out).all(), f"Non-finite output on {label} input"
        _check_l2_normalized(out)

        loss = _synthetic_directional_loss(out)
        loss.backward()
        assert x.grad is not None and torch.isfinite(x.grad).all(), (
            f"Non-finite input grad on {label} input"
        )
        for name, param in model.named_parameters():
            assert param.grad is not None and torch.isfinite(param.grad).all(), (
                f"Non-finite param grad for {name} on {label} input"
            )
        model.zero_grad()


def test_invalid_inputs_and_configurations():
    print("6. [Black-Box] Error handling for invalid configs and inputs")
    invalid_init_kwargs = [
        {"in_channels": 0},
        {"num_clusters": 0},
        {"cluster_dim": -1},
        {"hidden_dim": 0},
        {"token_dim": -1},
        {"sinkhorn_iters": 0},
    ]
    for kwargs in invalid_init_kwargs:
        raised = False
        try:
            SALAD(**kwargs)
        except ValueError:
            raised = True
        assert raised, f"Expected ValueError for __init__ kwargs={kwargs}"

    model = SALAD(in_channels=256, num_clusters=64).eval()
    invalid_tensors = [
        ("3D tensor", torch.randn(2, 256, 14)),
        ("wrong channels", torch.randn(2, 512, 14, 14)),
        ("too few features n <= m (equal)", torch.randn(2, 256, 8, 8)),  # 64 <= 64
        ("too few features n < m (7x7)", torch.randn(2, 256, 7, 7)),    # 49 <= 64
    ]
    for label, bad_x in invalid_tensors:
        raised = False
        try:
            model(bad_x)
        except ValueError:
            raised = True
        assert raised, f"Expected ValueError for {label}"


def test_eval_determinism_and_train_dropout():
    print("7. [Black-Box] Determinism in eval() and stochasticity in train()")
    torch.manual_seed(5)
    model = SALAD(in_channels=256, dropout=0.3)
    x = torch.randn(2, 256, 14, 14)

    model.eval()
    with torch.no_grad():
        out_eval_1 = model(x)
        out_eval_2 = model(x)
    assert torch.allclose(out_eval_1, out_eval_2, atol=1e-6), "eval() output is not deterministic"

    model.train()
    with torch.no_grad():
        out_train_1 = model(x)
        out_train_2 = model(x)
    assert not torch.allclose(out_train_1, out_train_2, atol=1e-6), (
        "train() outputs unexpectedly identical despite dropout=0.3"
    )


def test_spatial_permutation_invariance():
    print("8. [Black-Box] Spatial permutation invariance in eval()")
    torch.manual_seed(6)
    model = SALAD(in_channels=256).eval()
    x = torch.randn(2, 256, 14, 14)

    perm = torch.randperm(14 * 14)
    x_perm = x.flatten(2)[:, :, perm].view_as(x)

    with torch.no_grad():
        out_orig = model(x)
        out_perm = model(x_perm)

    assert torch.allclose(out_orig, out_perm, atol=1e-5), (
        "SALAD output should be invariant to spatial permutations of feature positions"
    )


def test_batch_independence():
    print("9. [Black-Box] Batch independence (including batch_size == 1)")
    torch.manual_seed(7)
    model = SALAD(in_channels=256).eval()
    x0 = torch.randn(1, 256, 14, 14)
    x1 = torch.randn(1, 256, 14, 14)
    x2 = torch.randn(1, 256, 14, 14) * 5.0

    with torch.no_grad():
        out_single = model(x0)
        out_a = model(torch.cat([x0, x1], dim=0))
        out_b = model(torch.cat([x0, x2], dim=0))

    assert out_single.shape == (1, model.output_dim)
    _check_l2_normalized(out_single)
    assert torch.allclose(out_single[0], out_a[0], atol=1e-6), (
        "Single-sample output differs from batched output"
    )
    assert torch.allclose(out_a[0], out_b[0], atol=1e-6), (
        "Sample 0 descriptor changed when paired with a different sample in the batch"
    )


def test_mixed_precision():
    print("10. [Black-Box] Mixed precision autocast compatibility (forward, norm, grads, step)")
    torch.manual_seed(8)
    model_cpu = SALAD(in_channels=256, dropout=0.0).train()
    x_cpu = torch.randn(2, 256, 14, 14, requires_grad=True)
    opt_cpu = torch.optim.SGD(model_cpu.parameters(), lr=1e-2)
    opt_cpu.zero_grad()

    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        out_cpu = model_cpu(x_cpu)
    assert torch.isfinite(out_cpu).all(), "CPU bfloat16 autocast produced non-finite output"
    _check_l2_normalized(out_cpu.float())

    loss_cpu = _synthetic_directional_loss(out_cpu.float())
    loss_cpu.backward()
    assert x_cpu.grad is not None and torch.isfinite(x_cpu.grad).all(), (
        "CPU bfloat16 autocast produced non-finite input gradients"
    )
    for name, param in model_cpu.named_parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all(), (
            f"CPU bfloat16 invalid gradient for {name}"
        )
    opt_cpu.step()

    if torch.cuda.is_available():
        device = torch.device("cuda")
        model_gpu = SALAD(in_channels=256, dropout=0.0).to(device).train()
        x_gpu = torch.randn(2, 256, 14, 14, device=device, requires_grad=True)
        opt_gpu = torch.optim.SGD(model_gpu.parameters(), lr=1e-2)
        scaler = torch.amp.GradScaler("cuda")
        opt_gpu.zero_grad()

        with torch.autocast(device_type="cuda", dtype=torch.float16):
            out_gpu = model_gpu(x_gpu)
        assert torch.isfinite(out_gpu).all(), "CUDA float16 autocast produced non-finite output"
        _check_l2_normalized(out_gpu.float())

        loss_gpu = _synthetic_directional_loss(out_gpu.float())
        scaler.scale(loss_gpu).backward()
        assert x_gpu.grad is not None and torch.isfinite(x_gpu.grad).all(), (
            "CUDA float16 autocast produced non-finite input gradients"
        )
        for name, param in model_gpu.named_parameters():
            assert param.grad is not None and torch.isfinite(param.grad).all(), (
                f"CUDA float16 invalid gradient for {name}"
            )
        scaler.step(opt_gpu)
        scaler.update()
        print("    CUDA FP16 autocast check: PASSED")
    else:
        print("    CUDA FP16 autocast check: skipped (no CUDA device available; CPU bfloat16 PASSED)")


def test_checkpoint_save_and_load():
    print("11. [Black-Box] State dict save and reload equivalence")
    torch.manual_seed(9)
    model = SALAD(in_channels=256, num_clusters=32, cluster_dim=64, token_dim=128).eval()
    x = torch.randn(2, 256, 14, 14)

    with torch.no_grad():
        expected = model(x)

    with TemporaryDirectory() as tmp_dir:
        ckpt_path = Path(tmp_dir) / "salad_weights.pt"
        torch.save(model.state_dict(), ckpt_path)

        restored = SALAD(in_channels=256, num_clusters=32, cluster_dim=64, token_dim=128).eval()
        restored.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))

        with torch.no_grad():
            actual = restored(x)

    assert torch.allclose(expected, actual, atol=1e-6), "Restored SALAD model output mismatch"


def test_integration_resnet18_and_contrastive_loss():
    print("12. [Black-Box] Integration with ResNet18 extract_features and contrastive_loss")
    torch.manual_seed(10)
    images = torch.randn(4, 3, 224, 224)
    labels = torch.tensor([0, 0, 1, 1])

    # Case A: truncated ResNet18 (256 channels, 14x14)
    backbone_trunc = ResNetDescriptor(
        aggregation="avg",
        pretrained=False,
        backbone_training="full",
        backbone_name="resnet18",
        truncate=True,
    ).train()
    salad_256 = SALAD(in_channels=256, num_clusters=64).train()

    feats_256 = backbone_trunc.extract_features(images)
    assert feats_256.shape == (4, 256, 14, 14)
    desc_256 = salad_256(feats_256)
    assert desc_256.shape == (4, salad_256.output_dim)
    _check_l2_normalized(desc_256)

    loss_256 = contrastive_loss(desc_256, labels, margin=0.5)
    assert torch.isfinite(loss_256) and loss_256.ndim == 0
    loss_256.backward()

    backbone_grads = [
        p.grad for p in backbone_trunc.backbone.parameters() if p.requires_grad and p.grad is not None
    ]
    assert len(backbone_grads) > 0, "Gradients did not reach ResNet18 parameters"
    assert all(torch.isfinite(g).all() for g in backbone_grads)

    # Case B: untruncated ResNet18 (512 channels, 7x7 -> requires num_clusters < 49)
    backbone_full = ResNetDescriptor(
        aggregation="avg",
        pretrained=False,
        backbone_training="full",
        backbone_name="resnet18",
        truncate=False,
    ).train()
    salad_512 = SALAD(in_channels=512, num_clusters=32).train()

    feats_512 = backbone_full.extract_features(images)
    assert feats_512.shape == (4, 512, 7, 7)
    desc_512 = salad_512(feats_512)
    assert desc_512.shape == (4, salad_512.output_dim)
    _check_l2_normalized(desc_512)

    loss_512 = contrastive_loss(desc_512, labels, margin=0.5)
    assert torch.isfinite(loss_512) and loss_512.ndim == 0
    loss_512.backward()


# ==============================================================================
# PART 2: WHITE-BOX TESTS (based on internal structure of models/salad.py)
# ==============================================================================


def test_sinkhorn_marginals():
    print("13. [White-Box] Sinkhorn marginals (3 iters column exactness, 50 iters full convergence)")
    torch.manual_seed(11)
    B, m, n = 2, 8, 20
    S = torch.randn(B, m, n)

    # After 3 iterations, column update v is last -> column sums equal 1.0
    P_3 = get_matching_probs(S, dustbin_score=1.0, num_iters=3).exp()
    assert P_3.shape == (B, m + 1, n)
    assert (P_3 >= 0).all()
    col_sums_3 = P_3.sum(dim=1)
    assert torch.allclose(col_sums_3, torch.ones_like(col_sums_3), atol=1e-5)

    # With sufficient iterations, both row and column marginals converge
    P_50 = get_matching_probs(S, dustbin_score=1.0, num_iters=50).exp()
    assert torch.allclose(P_50.sum(dim=1), torch.ones(B, n), atol=1e-4)
    assert torch.allclose(P_50[:, :m, :].sum(dim=2), torch.ones(B, m), atol=1e-4)
    assert torch.allclose(P_50[:, m, :].sum(dim=1), torch.full((B,), float(n - m)), atol=1e-3)


def test_sinkhorn_uniform_scores_analytical():
    print("14. [White-Box] Sinkhorn on uniform scores matches exact analytical solution")
    B, m, n = 2, 4, 16
    S = torch.full((B, m, n), 2.5)
    P = get_matching_probs(S, dustbin_score=1.0, num_iters=3).exp()

    assert torch.allclose(P[:, :m, :], torch.full((B, m, n), 1.0 / n), atol=1e-5)
    assert torch.allclose(P[:, m, :], torch.full((B, n), (n - m) / n), atol=1e-5)


def test_sinkhorn_non_uniform_and_dustbin_behavior():
    print("15. [White-Box] Sinkhorn non-uniform scores & dustbin filtering")
    B, m, n = 1, 4, 16
    S = torch.zeros(B, m, n)
    S[0, 0, 0] = 6.0
    S[0, 1:, 0] = -6.0
    S[0, :, 1] = -8.0
    S[0, 1, 2] = 6.0

    P = get_matching_probs(S, dustbin_score=1.5, num_iters=10).exp()

    assert P[0, 0, 0] > P[0, 1, 0] * 10.0
    assert P[0, m, 1] > P[0, m, 0]
    assert P[0, m, 1] > 0.9


def test_whitebox_aggregation_and_normalization_layout():
    print("16. [White-Box] Exact aggregation equation, block norms, and [g, V] layout")
    torch.manual_seed(12)
    B, C, H, W = 2, 8, 4, 4
    m, l, d_g = 4, 6, 5
    model = SALAD(
        in_channels=C,
        num_clusters=m,
        cluster_dim=l,
        hidden_dim=16,
        token_dim=d_g,
        sinkhorn_iters=5,
        dropout=0.0,
    ).eval()
    x = torch.randn(B, C, H, W)

    with torch.no_grad():
        actual = model(x)

        t = x.flatten(2).transpose(1, 2)
        f = model.feature_projection(t)
        scores = model.score_projection(t).transpose(1, 2)
        P_clusters = get_matching_probs(
            scores, model.dustbin_score, num_iters=model.sinkhorn_iters
        ).exp()[:, :-1, :]
        v = F.normalize(torch.bmm(P_clusters, f.float()), p=2, dim=-1).flatten(1)
        g = F.normalize(model.global_projection(t.mean(dim=1)).float(), p=2, dim=-1)
        expected = F.normalize(torch.cat((g, v), dim=-1), p=2, dim=-1)

    assert torch.allclose(actual, expected, atol=1e-6), "SALAD forward mismatches manual reference"

    # g and each of the m cluster blocks of v are unit-norm before concatenation,
    # so after global L2-normalization every block must have norm 1 / sqrt(m + 1).
    expected_norm = 1.0 / ((m + 1) ** 0.5)
    g_norms = torch.norm(actual[:, :d_g], p=2, dim=1)
    v_block_norms = torch.norm(actual[:, d_g:].view(B, m, l), p=2, dim=2)
    assert torch.allclose(g_norms, torch.full_like(g_norms, expected_norm), atol=1e-5)
    assert torch.allclose(v_block_norms, torch.full_like(v_block_norms, expected_norm), atol=1e-5)


def run_all_tests():
    test_forward_256_channels()
    test_forward_512_channels()
    test_forward_without_global_token()
    test_backward_and_optimizer_step()
    test_numerical_stability_extreme_inputs()
    test_invalid_inputs_and_configurations()
    test_eval_determinism_and_train_dropout()
    test_spatial_permutation_invariance()
    test_batch_independence()
    test_mixed_precision()
    test_checkpoint_save_and_load()
    test_integration_resnet18_and_contrastive_loss()
    test_sinkhorn_marginals()
    test_sinkhorn_uniform_scores_analytical()
    test_sinkhorn_non_uniform_and_dustbin_behavior()
    test_whitebox_aggregation_and_normalization_layout()
    print("\nAll SALAD black-box and white-box tests passed successfully!")


if __name__ == "__main__":
    run_all_tests()
