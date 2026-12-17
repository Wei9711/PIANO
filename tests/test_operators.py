"""Compare PIANO's sparse operators with small dense references."""

import torch

from models.graph_builder import build_grid_adjacency
from models.operators import (
    CentralityGate,
    PathIntegralOperator,
    StateAdaptiveAttention,
    precompute_diag_powers,
)


def _build_test_graph(H: int = 8, W: int = 8, K: int = 4, device=None):
    if device is None:
        device = torch.device("cpu")
    _, a_sparse = build_grid_adjacency(H, W, K, device)
    return a_sparse, H * W


def test_normalized_adjacency_spectral_norm():
    """Theorem 1 prerequisite: ||Atilde||_2 <= 1."""
    a_sparse, N = _build_test_graph()
    a_dense = a_sparse.to_dense()
    eigvals = torch.linalg.eigvalsh(a_dense)
    spec = float(eigvals.abs().max())
    assert spec <= 1.0 + 1e-5, f"spectral norm {spec} > 1"


def test_path_integral_matches_explicit_summation():
    """M_theta H computed via Horner == explicit sum_k alpha_k A^k H."""
    torch.manual_seed(0)
    a_sparse, N = _build_test_graph()
    L, B, D = 3, 2, 5
    H = torch.randn(B, N, D)
    alpha = torch.softmax(torch.randn(B, L + 1), dim=-1)

    op = PathIntegralOperator(max_order=L)
    out = op(H, a_sparse, alpha)

    a_dense = a_sparse.to_dense()
    powers = [torch.eye(N)]
    for _ in range(L):
        powers.append(powers[-1] @ a_dense)

    ref = torch.zeros_like(H)
    for k in range(L + 1):
        ref = ref + alpha[:, k : k + 1, None] * torch.einsum("ij,bjd->bid", powers[k], H)

    assert torch.allclose(out, ref, atol=1e-5), (out - ref).abs().max()


def test_alpha_row_stochastic():
    """alpha(t) must sum to 1 along the order axis."""
    torch.manual_seed(0)
    L, B, D, N = 4, 3, 8, 16
    H = torch.randn(B, N, D)
    att = StateAdaptiveAttention(latent_dim=D, max_order=L)
    alpha = att(H, torch.tensor(0.5))
    assert alpha.shape == (B, L + 1)
    assert torch.allclose(alpha.sum(dim=-1), torch.ones(B), atol=1e-5)
    assert (alpha >= 0).all()


def test_diag_powers_against_dense_reference():
    """precompute_diag_powers must match diag(A^k) computed densely."""
    torch.manual_seed(0)
    a_sparse, N = _build_test_graph(H=6, W=6, K=4)
    L = 3
    diag = precompute_diag_powers(a_sparse, max_order=L)

    a_dense = a_sparse.to_dense()
    ref = [torch.ones(N)]
    cur = torch.eye(N)
    for _ in range(L):
        cur = cur @ a_dense
        ref.append(cur.diagonal())
    ref = torch.stack(ref, dim=0)
    assert torch.allclose(diag, ref, atol=1e-5)


def test_centrality_gate_is_in_unit_interval():
    """gamma in (0, 1) so the gate is differentiable and non-collapsing."""
    torch.manual_seed(0)
    a_sparse, N = _build_test_graph()
    L, B, D = 3, 2, 8
    diag = precompute_diag_powers(a_sparse, max_order=L)
    H = torch.randn(B, N, D)
    alpha = torch.softmax(torch.randn(B, L + 1), dim=-1)
    gate = CentralityGate(latent_dim=D, max_order=L)
    gate.set_graph_diag(diag)
    gamma = gate(H, alpha)
    assert gamma.shape == (B, N, 1)
    assert (gamma > 0).all() and (gamma < 1).all()


def test_reduction_to_local_when_L_equals_one():
    """L=1 + alpha=[0,1] + no gate reduces to vanilla GCN-step."""
    torch.manual_seed(0)
    a_sparse, N = _build_test_graph()
    B, D = 2, 4
    H = torch.randn(B, N, D)
    op = PathIntegralOperator(max_order=1)
    alpha = torch.tensor([[0.0, 1.0]] * B)
    out = op(H, a_sparse, alpha)

    a_dense = a_sparse.to_dense()
    ref = torch.einsum("ij,bjd->bid", a_dense, H)
    assert torch.allclose(out, ref, atol=1e-5)


def test_smoke_full_model_forward():
    """End-to-end smoke check on a tiny synthetic input."""
    from models import create_piano_model

    cfg = dict(
        input_frames=3,
        output_frames=2,
        latent_dim=8,
        max_order=2,
        knn_k=4,
        ode_method="rk4",
        integration_time=1.0,
        rtol=1e-3,
        atol=1e-4,
        use_centrality_gate=True,
        learn_alpha=True,
        attention_hidden=16,
        decay=0.0,
    )
    model = create_piano_model(cfg).eval()
    x = torch.randn(2, 3, 1, 32, 32)
    with torch.no_grad():
        y = model(x)
    assert y.shape == (2, 2, 1, 32, 32), y.shape
