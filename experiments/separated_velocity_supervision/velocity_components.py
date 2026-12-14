"""Canonical world/root/relative horizontal velocity components for HumanML3D."""
from __future__ import annotations
import torch

FPS = 20.0
ROOT = 0
FEET = (7, 8, 10, 11)


def components(joints: torch.Tensor, lengths: torch.Tensor):
    """Return valid-masked horizontal root, relative-joint, and world velocities.

    Args:
        joints: [B,T,22,3] world-space positions in metres, canonical RIC recovery.
        lengths: [B] valid frame lengths.

    Returns root [B,T-1,2], relative/world [B,T-1,21,2], and transition mask
    [B,T-1]. Horizontal axes are x,z; relative coordinates subtract world root
    translation after heading rotation has already been applied by RIC recovery.
    Velocities are in metres/second.
    """
    if joints.ndim != 4 or joints.shape[-2:] != (22, 3):
        raise ValueError(f"expected [B,T,22,3], got {tuple(joints.shape)}")
    if lengths.shape != (joints.shape[0],):
        raise ValueError("length vector does not match batch")
    horizontal = joints[..., (0, 2)]
    root = horizontal[:, :, ROOT]
    relative = horizontal[:, :, 1:] - root[:, :, None]
    root_v = torch.diff(root, dim=1) * FPS
    relative_v = torch.diff(relative, dim=1) * FPS
    world_v = torch.diff(horizontal[:, :, 1:], dim=1) * FPS
    transitions = torch.arange(joints.shape[1] - 1, device=joints.device)[None] < (lengths[:, None] - 1)
    return root_v, relative_v, world_v, transitions


def component_mses(pred, ref, lengths):
    """Per-motion component MSEs, averaged over valid transitions/channels."""
    pr, pq, pw, mask = components(pred, lengths)
    rr, rq, rw, _ = components(ref, lengths)
    denom = mask.sum(1).clamp_min(1).to(pred.dtype)
    def mse(a, b, joints=1):
        e2 = (a - b).square()
        if e2.ndim == 3:
            return (e2 * mask[..., None]).sum((1, 2)) / (denom * e2.shape[-1] * joints)
        return (e2 * mask[..., None, None]).sum((1, 2, 3)) / (denom * e2.shape[-1] * joints)
    return {
        'root': mse(pr, rr),
        'relative_foot': mse(pq[:, :, [i - 1 for i in FEET]], rq[:, :, [i - 1 for i in FEET]], len(FEET)),
        'world_foot': mse(pw[:, :, [i - 1 for i in FEET]], rw[:, :, [i - 1 for i in FEET]], len(FEET)),
        'relative_all': mse(pq, rq, 21),
        'world_all': mse(pw, rw, 21),
        'nonfoot_world': mse(pw[:, :, [i - 1 for i in range(1, 22) if i not in FEET]],
                             rw[:, :, [i - 1 for i in range(1, 22) if i not in FEET]], 17),
        'root_velocity': pr,
        'relative_velocity': pq,
        'world_velocity': pw,
        'root_reference_velocity': rr,
        'relative_reference_velocity': rq,
        'world_reference_velocity': rw,
        'transition_mask': mask,
    }
