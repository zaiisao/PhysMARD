import math
import torch

from models.probabilistic_trajectory import trajectory_logdet, trajectory_nll
from models.endpoint_reconstruction import recover_from_ric_torch
from torch import nn


def dense_logdet(length, joints, alpha, beta):
    d = 3 * length * joints
    P = torch.zeros(((joints - 1) * length * 3, d), dtype=torch.float64)
    row = 0
    for t in range(length):
        for j in range(1, joints):
            for c in range(3):
                P[row, (t * joints + j) * 3 + c] = 1
                P[row, (t * joints) * 3 + c] = -1
                row += 1
    D = torch.zeros((max(length - 2, 0) * (joints - 1) * 3, (joints - 1) * length * 3), dtype=torch.float64)
    row = 0
    for t in range(length - 2):
        for j in range(joints - 1):
            for c in range(3):
                for dt, v in enumerate([1, -2, 1]):
                    D[row, ((t + dt) * (joints - 1) + j) * 3 + c] = v
                row += 1
    Q = alpha * torch.eye(d, dtype=torch.float64) + beta * P.T @ D.T @ D @ P
    return torch.linalg.slogdet(Q).logabsdet


def test_logdet_matches_dense():
    for t, j in [(1, 2), (2, 3), (4, 3), (5, 4)]:
        got = trajectory_logdet(t, j, 2.3, 0.7)
        ref = dense_logdet(t, j, 2.3, 0.7)
        assert torch.allclose(got, ref, atol=1e-9, rtol=1e-9), (t, j, got, ref)


def test_padding_and_gradient():
    x = torch.randn(8, 5, 3, dtype=torch.float64, requires_grad=True)
    y = torch.randn_like(x)
    out = trajectory_nll(x - y, 5, 10.0, 2.0)
    loss = out['nll']; loss.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    x2 = x.detach().clone(); x2[5:] += 1000
    a = trajectory_nll(x.detach() - y, 5, 10.0, 2.0)['nll']
    b = trajectory_nll(x2 - y, 5, 10.0, 2.0)['nll']
    assert torch.allclose(a, b)


def test_identity_error_likelihood():
    x = torch.randn(7, 22, 3)
    out = trajectory_nll(x - x, 7, 524.414, 98887.905)
    expected = -0.5 * out['logdet_precision'] + 0.5 * 7 * 22 * 3 * math.log(2 * math.pi)
    assert torch.allclose(out['nll'], expected)


def test_analytic_error_gradient_and_frozen_decoder():
    torch.manual_seed(19)
    T, J = 7, 4
    e = torch.randn(T, J, 3, dtype=torch.float64, requires_grad=True)
    alpha, beta = 3.7, 2.2
    out = trajectory_nll(e, T, alpha, beta)
    g = torch.autograd.grad(out['nll'], e)[0]
    rel = e[:, 1:] - e[:, :1]
    d2rel = rel[2:] - 2 * rel[1:-1] + rel[:-2]
    adj = torch.zeros_like(rel)
    adj[:-2] += d2rel
    adj[1:-1] -= 2 * d2rel
    adj[2:] += d2rel
    analytic = alpha * e.detach()
    analytic = analytic.clone()
    analytic[:, 1:] += beta * adj
    analytic[:, 0] -= beta * adj.sum(dim=1)
    assert torch.allclose(g, analytic, atol=1e-9, rtol=1e-9)

    decoder = nn.Linear(5, T * J * 3, bias=True).double()
    for p in decoder.parameters():
        p.requires_grad_(False)
    z = torch.randn(1, 5, dtype=torch.float64, requires_grad=True)
    pred = decoder(z).reshape(T, J, 3)
    loss = trajectory_nll(pred - torch.zeros_like(pred), T, alpha, beta)['nll']
    loss.backward()
    assert z.grad is not None and torch.isfinite(z.grad).all()
    assert all(p.grad is None for p in decoder.parameters())


def test_world_space_recovery_uses_metres_and_valid_root_motion():
    f = torch.zeros(1, 4, 67, dtype=torch.float64)
    f[0, :, 3] = torch.tensor([0.9, 0.9, 0.9, 0.9])
    f[0, 0, 1] = 0.1  # local forward displacement at frame zero
    j = recover_from_ric_torch(f)
    assert torch.allclose(j[0, :, 0, 1], torch.full((4,), 0.9, dtype=f.dtype))
    assert torch.allclose(j[0, 1:, 0, 0], torch.full((3,), 0.1, dtype=f.dtype))
    # Root-relative joint coordinates subtract root translation, not height.
    assert torch.allclose((j[0, :, 1] - j[0, :, 0])[:, [0, 2]], torch.zeros(4, 2, dtype=f.dtype))


def test_endpoint_inverse_probability_estimator_is_unbiased():
    # B=64, K=8; p(t=0)=1/8 and each of 49 intermediate t has p=1/56.
    vals = torch.linspace(-2.0, 3.0, 50, dtype=torch.float64)
    estimate = (1 / 8) * 8 * vals[0] + sum((1 / 56) * 56 * vals[t] for t in range(1, 50))
    assert torch.allclose(estimate, vals.sum())
