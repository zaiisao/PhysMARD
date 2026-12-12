#!/usr/bin/env python3
"""Synthetic checks for CFG constraint sensitivity and damped tangent projection."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np


def solve(A, d, lam=1e-6):
    """Damped linearized normal component J.T (J J.T + lam I)^-1 J d."""
    jd = A @ d
    u = np.linalg.solve(A @ A.T + lam * np.eye(A.shape[0]), jd)
    normal = A.T @ u
    tangent = d - normal
    return jd, normal, tangent


def main():
    out = {}
    # 1. A linear affine constraint: two feasible endpoints imply a feasible line.
    A = np.array([[1.0, 2.0, -1.0], [0.0, 1.0, 1.0]])
    x_c = np.array([0.2, 0.1, 0.3])
    d = np.array([0.3, -0.1, 0.1])  # in null(A)
    b = A @ x_c
    feasible = [float(np.linalg.norm(A @ (x_c + a*d) - b)) for a in (-1, -.5, 0, .5, 1, 3.5)]
    out['linear_feasible_endpoints'] = {'max_residual': max(feasible), 'expected': 'zero at all alpha'}

    # 2. Nonlinear endpoints are feasible but extrapolation leaves the set.
    # r(x,q)=x+L sin(q); choose two exact roots, then extrapolate their chord.
    L = 0.7
    q0, q1 = 0.2, 1.1
    x0, x1 = -L*np.sin(q0), -L*np.sin(q1)
    r = lambda a: (x0 + a*(x1-x0)) + L*np.sin(q0 + a*(q1-q0))
    alphas = np.array([-1, -.5, -.1, -.01, 0, .01, .05, .1, .25, .5, 1, 2, 3.5])
    vals = np.asarray([r(float(a)) for a in alphas])
    out['nonlinear_feasible_endpoints'] = {'endpoint_residuals': [float(r(0)), float(r(1))], 'alpha': alphas.tolist(), 'residual': vals.tolist(), 'max_abs_extrapolated': float(np.max(np.abs(vals[[0,1,-1]])))}

    # 3. First-order tangent direction with second-order constraint error.
    # Unit circle at (1,0): derivative of x^2+y^2-1 along (0,1) is zero.
    circle = lambda a: (1.0**2 + a**2) - 1.0
    out['locally_tangent_finite_distance'] = {'directional_derivative': 0.0, 'residual_alpha_0.1': circle(.1), 'residual_alpha_0.5': circle(.5)}

    # 4. Guidance can improve consistency: r(x)=x, conditional is off-constraint,
    # and d moves toward zero. This should be retained by one-sided damping.
    rc, du = 0.5, -0.4
    out['improving_guidance'] = {'r_conditional': rc, 'r_guided_alpha_1': rc+du, 'loss_delta': (rc+du)**2-rc**2}

    # 5. Full rank, rank deficient, and nearly singular Jacobians.
    systems = {
        'full_rank': np.array([[1.0, 0.0], [0.0, 1.0]]),
        'rank_deficient': np.array([[1.0, 0.0], [2.0, 0.0]]),
        'nearly_singular': np.array([[1.0, 0.0], [0.0, 1e-7]]),
    }
    d0 = np.array([0.3, -0.8])
    out['damped_projection'] = {}
    for name, J in systems.items():
        jd, normal, tangent = solve(J, d0, lam=1e-5)
        out['damped_projection'][name] = {
            'normal_fraction': float(normal @ normal / (d0 @ d0)),
            'tangent_fraction': float(tangent @ tangent / (d0 @ d0)),
            'projected_residual_norm': float(np.linalg.norm(J @ tangent)),
            'damping': 1e-5,
        }
    # Degenerate guidance: Jd=0, normal projection must be zero and finite.
    J = np.array([[1.0, 0.0]])
    jd, normal, tangent = solve(J, np.array([0.0, 1.0]), lam=1e-5)
    out['zero_Jd'] = {'jd_norm': float(np.linalg.norm(jd)), 'normal_norm': float(np.linalg.norm(normal)), 'finite': bool(np.isfinite(normal).all())}

    path = Path(__file__).resolve().parents[1] / 'diagnostics' / 'cfg_projected_guidance'
    path.mkdir(parents=True, exist_ok=True)
    (path / 'synthetic_math_checks.json').write_text(json.dumps(out, indent=2, allow_nan=False) + '\n')
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
