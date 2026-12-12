"""Normalized Gaussian likelihood for world-space position and root-relative acceleration.

The precision is Q = alpha I + beta P^T (D2^T D2) P on valid frames,
where P subtracts the root joint from every non-root joint.  The log determinant
is evaluated from the exact spatial and temporal eigenspectrum, avoiding a dense
(3*T*J)^2 matrix.
"""
from __future__ import annotations

from functools import lru_cache
import math
from typing import Dict, Iterable, List, Sequence, Tuple

import torch


@lru_cache(maxsize=256)
def _temporal_eigenvalues(length: int, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    if length < 3:
        return torch.zeros(length, device=device, dtype=dtype)
    d2 = torch.zeros((length - 2, length), dtype=torch.float64, device=device)
    idx = torch.arange(length - 2, device=device)
    d2[idx, idx] = 1.0
    d2[idx, idx + 1] = -2.0
    d2[idx, idx + 2] = 1.0
    eig = torch.linalg.eigvalsh(d2.T @ d2).clamp_min_(0.0)
    return eig.to(dtype=dtype)


def trajectory_quadratic(error: torch.Tensor, length: int | None = None) -> Dict[str, torch.Tensor]:
    """Return position and root-relative second-difference energies.

    `error` is [T,J,3] in world-space metres. Only the prefix `length` is used.
    The root joint is index zero. Acceleration stencils are all valid triples in
    the prefix and are in metres/frame^2 (no FPS scaling).
    """
    if error.ndim != 3 or error.shape[-1] != 3 or error.shape[-2] < 2:
        raise ValueError("error must have shape [T,J>=2,3]")
    n = error.shape[0] if length is None else int(length)
    if not 1 <= n <= error.shape[0]:
        raise ValueError("length must be within the supplied trajectory")
    e = error[:n]
    pos = e.square().sum()
    rel = e[:, 1:] - e[:, :1]
    if n >= 3:
        acc = rel[2:] - 2.0 * rel[1:-1] + rel[:-2]
        acc_energy = acc.square().sum()
        n_stencils = n - 2
    else:
        acc_energy = e.new_zeros(())
        n_stencils = 0
    return {"position_energy": pos, "acceleration_energy": acc_energy,
            "valid_frames": torch.tensor(n, device=e.device),
            "valid_acceleration_stencils": torch.tensor(n_stencils, device=e.device)}


def trajectory_logdet(length: int, joints: int, alpha, beta) -> torch.Tensor:
    """Exact log|Q| for XYZ-isotropic precision and a valid prefix of `length`."""
    if length < 1 or joints < 2:
        raise ValueError("length >= 1 and joints >= 2 are required")
    if not torch.is_tensor(alpha):
        alpha = torch.as_tensor(float(alpha), dtype=torch.float64)
    if not torch.is_tensor(beta):
        beta = torch.as_tensor(float(beta), dtype=alpha.dtype, device=alpha.device)
    alpha = alpha.to(dtype=torch.float64)
    beta = beta.to(dtype=torch.float64, device=alpha.device)
    eig = _temporal_eigenvalues(length, device=alpha.device, dtype=torch.float64)
    # Spatial eigenvalues of P^T P: 0 (translation), 1 (J-2), J (one).
    terms = length * torch.log(alpha)
    if eig.numel():
        terms = terms + (joints - 2) * torch.log(alpha + beta * eig).sum()
        terms = terms + torch.log(alpha + beta * joints * eig).sum()
    return 3.0 * terms


def trajectory_nll(error: torch.Tensor, length: int, alpha, beta,
                   *, normalized: bool = True) -> Dict[str, torch.Tensor]:
    """Gaussian NLL for one [T,J,3] world-space motion error."""
    q = trajectory_quadratic(error, length)
    if not torch.is_tensor(alpha): alpha = error.new_tensor(float(alpha))
    if not torch.is_tensor(beta): beta = error.new_tensor(float(beta))
    alpha = alpha.to(device=error.device, dtype=error.dtype)
    beta = beta.to(device=error.device, dtype=error.dtype)
    energy = 0.5 * (alpha * q["position_energy"] + beta * q["acceleration_energy"])
    d = 3 * error.shape[1] * int(length)
    logdet = trajectory_logdet(length, error.shape[1], alpha, beta).to(device=error.device, dtype=error.dtype)
    normalizer = -0.5 * logdet + 0.5 * d * math.log(2.0 * math.pi) if normalized else error.new_zeros(())
    return {**q, "quadratic_nll": energy, "logdet_precision": logdet,
            "normalizer": normalizer, "nll": energy + normalizer,
            "dimension": torch.tensor(d, device=error.device)}


def fit_precision(errors: Sequence[torch.Tensor], lengths: Sequence[int], *,
                  init_alpha: float, init_beta: float, max_iter: int = 100) -> Dict[str, float]:
    """MLE of positive alpha,beta with the normalized likelihood and exact logdet."""
    if len(errors) != len(lengths) or not errors:
        raise ValueError("errors and lengths must be nonempty and have equal length")
    device = errors[0].device
    dtype = errors[0].dtype
    log_a = torch.tensor(math.log(init_alpha), dtype=dtype, device=device, requires_grad=True)
    log_b = torch.tensor(math.log(init_beta), dtype=dtype, device=device, requires_grad=True)
    opt = torch.optim.LBFGS([log_a, log_b], lr=0.5, max_iter=max_iter,
                            line_search_fn="strong_wolfe", tolerance_grad=1e-10)
    def closure():
        opt.zero_grad()
        a, b = log_a.exp(), log_b.exp()
        loss = torch.stack([trajectory_nll(e, n, a, b)["nll"] for e, n in zip(errors, lengths)]).mean()
        if not torch.isfinite(loss): raise FloatingPointError("nonfinite calibration NLL")
        loss.backward()
        return loss
    final = opt.step(closure)
    with torch.no_grad():
        a, b = log_a.exp(), log_b.exp()
        nll = torch.stack([trajectory_nll(e, n, a, b)["nll"] for e, n in zip(errors, lengths)]).mean()
    return {"alpha": float(a), "beta": float(b), "mean_nll": float(nll),
            "optimizer_final_loss": float(final), "n_sequences": len(errors)}
