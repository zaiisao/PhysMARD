"""Eq. (9) contact residual evaluated with the existing HumanML3D foot proxy.

This module intentionally does not implement the paper's 69-D axis-angle FK.
It accepts world-space HumanML3D joints and reuses the trained foot model's
existing differentiable ankle/toe support geometry. See theoretical_compatibility.md.
"""
from __future__ import annotations

import torch

from models.foot_contact_vae.source.geometry import FOOT_JOINTS
from models.foot_contact_vae.source.model import foot_frame, support_point_positions

# HumanML3D world coordinates are Y-up. The paper's Z-up vertical component is
# mapped to Y; horizontal XZ is preserved. These are the paper's provisional
# seven-state pitch targets after that axis mapping.
PAPER_PITCH_TARGETS = (0.0, 0.0, 0.0, 0.35, 0.35, 0.65, 0.65)

# Point order is heel, pad, tip. Flat contact activates heel+pad, forefoot
# activates pad, and toe-tip activates tip; both sticking and sliding constrain
# support height.
_SUPPORT_BY_STATE = (
    (0, 0, 0),  # airborne
    (1, 1, 0),  # flat sticking
    (1, 1, 0),  # flat sliding
    (0, 1, 0),  # forefoot sticking
    (0, 1, 0),  # forefoot sliding
    (0, 0, 1),  # toe-tip sticking
    (0, 0, 1),  # toe-tip sliding
)
_STICKING_STATES = (1, 3, 5)


def contact_residual_components(
    joints: torch.Tensor,
    geometry: torch.Tensor,
    states: torch.Tensor,
    lengths: torch.Tensor,
    *,
    pitch_targets: torch.Tensor | tuple[float, ...] = PAPER_PITCH_TARGETS,
    ground_height: float = 0.0,
    dt: float = 0.05,
    sigma_height: float = 0.02,
    sigma_pitch: float = 0.20,
    sigma_velocity: float = 0.15,
    pitch_active_states: tuple[int, ...] | None = None,
) -> dict[str, torch.Tensor]:
    """Return per-example Eq. (9) sums on decoded Y-up HumanML3D joints.

    Args:
        joints: [B,T,22,3] world-space HumanML3D joints in meters.
        geometry: [B,2,6] existing VAE plantar geometry, left then right.
        states: [B,2,T] coherent seven-state paths (0..6), left then right.
        lengths: [B] valid frame counts; padding is excluded from all sums.
        pitch_targets: [7] or [B,2,7] radians. Pass geometry-conditioned/calibrated
            targets explicitly when needed; the document values are provisional.

    The returned height, pitch, and velocity entries are dimensionless squared
    residual sums (not averaged by active constraints), matching Eq. (9).
    """
    if joints.ndim != 4 or joints.shape[2:] != (22, 3):
        raise ValueError("joints must have shape [B,T,22,3]")
    batch, frames = joints.shape[:2]
    if geometry.shape != (batch, 2, 6):
        raise ValueError("geometry must have shape [B,2,6]")
    if states.shape != (batch, 2, frames) or states.dtype != torch.long:
        raise ValueError("states must be int64 [B,2,T]")
    if lengths.shape != (batch,):
        raise ValueError("lengths must have shape [B]")
    if not (torch.isfinite(joints).all() and torch.isfinite(geometry).all()):
        raise ValueError("joints and geometry must be finite")
    if torch.any((states < 0) | (states > 6)):
        raise ValueError("states must be in [0,6]")
    if torch.any((lengths <= 0) | (lengths > frames)):
        raise ValueError("lengths must be in [1,T]")
    if min(dt, sigma_height, sigma_pitch, sigma_velocity) <= 0:
        raise ValueError("dt and all calibration scales must be positive")

    device, dtype = joints.device, joints.dtype
    valid = torch.arange(frames, device=device)[None, None, :] < lengths[:, None, None]

    ankles = torch.stack(
        (joints[:, :, FOOT_JOINTS["left"][0]], joints[:, :, FOOT_JOINTS["right"][0]]),
        dim=1,
    )
    toes = torch.stack(
        (joints[:, :, FOOT_JOINTS["left"][1]], joints[:, :, FOOT_JOINTS["right"][1]]),
        dim=1,
    )
    valid_feet = valid.expand(batch, 2, frames)
    valid_foot_length = torch.linalg.vector_norm(toes - ankles, dim=-1)
    if torch.any(valid_feet & (valid_foot_length < 1e-6)):
        raise ValueError("valid-frame ankle-to-toe length must be nonzero")
    # The existing helper normalizes ankle-to-toe vectors. Give invalid padding
    # a harmless unit-X vector before calling it; masking after an undefined
    # zero-length vector would otherwise leave NaNs (NaN * 0 is still NaN).
    safe_ankles = torch.where(valid_feet[..., None], ankles, torch.zeros_like(ankles))
    unit_x = torch.zeros_like(safe_ankles)
    unit_x[..., 0] = 1.0
    safe_toes = torch.where(valid_feet[..., None], toes, safe_ankles + unit_x)
    # Reuse the VAE's differentiable, SMPL-template-derived support points.
    points = support_point_positions(
        safe_ankles.reshape(batch * 2, frames, 3),
        safe_toes.reshape(batch * 2, frames, 3),
        geometry.reshape(batch * 2, 6),
    ).reshape(batch, 2, frames, 3, 3)

    support_table = torch.as_tensor(_SUPPORT_BY_STATE, device=device, dtype=dtype)
    height_active = support_table[states] * valid[..., None].to(dtype)
    height_error = points[..., 1] - float(ground_height)
    height_sum = ((height_active * height_error / sigma_height) ** 2).sum((1, 2, 3))

    _, _, _, pitch = foot_frame(
        safe_ankles.reshape(batch * 2, frames, 3), safe_toes.reshape(batch * 2, frames, 3)
    )
    pitch = pitch.reshape(batch, 2, frames)
    target_values = torch.as_tensor(pitch_targets, device=device, dtype=dtype)
    if target_values.shape == (7,):
        target = target_values[states]
    elif target_values.shape == (batch, 2, 7):
        target = torch.gather(
            target_values[:, :, None, :].expand(batch, 2, frames, 7),
            -1,
            states[..., None],
        ).squeeze(-1)
    else:
        raise ValueError("pitch_targets must have shape [7] or [B,2,7]")
    pitch_error = torch.atan2(torch.sin(pitch - target), torch.cos(pitch - target))
    if pitch_active_states is None:
        pitch_active = (states != 0) & valid
    else:
        active_pitch_states = torch.as_tensor(
            pitch_active_states, device=device, dtype=states.dtype
        )
        if torch.any((active_pitch_states < 1) | (active_pitch_states > 6)):
            raise ValueError("pitch_active_states must contain contact states in [1,6]")
        pitch_active = torch.isin(states, active_pitch_states) & valid
    pitch_sum = ((pitch_error * pitch_active.to(dtype) / sigma_pitch) ** 2).sum((1, 2))

    # Eq. (6): horizontal XZ finite difference; the first-frame velocity is 0.
    horizontal = points[..., (0, 2)]
    velocity = torch.zeros_like(horizontal)
    if frames > 1:
        velocity[:, :, 1:] = (horizontal[:, :, 1:] - horizontal[:, :, :-1]) / dt
    same_sticking_mode = (
        (states[:, :, 1:] == states[:, :, :-1])
        & torch.isin(states[:, :, 1:], torch.as_tensor(_STICKING_STATES, device=device))
        & valid[:, :, 1:]
        & valid[:, :, :-1]
    )
    velocity_active = torch.zeros_like(height_active)
    if frames > 1:
        velocity_active[:, :, 1:] = (
            support_table[states[:, :, 1:]] * same_sticking_mode[..., None].to(dtype)
        )
    velocity_sum = (
        velocity_active[..., None] * velocity / sigma_velocity
    ).square().sum((1, 2, 3, 4))

    total = height_sum + pitch_sum + velocity_sum
    return {
        "total": total,
        "height": height_sum,
        "pitch": pitch_sum,
        "velocity": velocity_sum,
        "active_height_points": height_active.sum((1, 2, 3)),
        "active_pitch_frames": pitch_active.sum((1, 2)),
        "active_velocity_points": velocity_active.sum((1, 2, 3)),
    }
