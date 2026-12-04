"""World-frame recovery equivalence checks on a turning, translating RIC clip."""
import numpy as np
import torch

from utils.motion_process import recover_from_ric


def _released_recovery_reference(data):
    """Independent NumPy transcription of the released HumanML3D recover_from_ric path."""
    batch, frames, _ = data.shape
    rot_half = np.zeros((batch, frames), dtype=data.dtype)
    rot_half[:, 1:] = np.cumsum(data[:, :-1, 0], axis=1)
    theta = 2.0 * rot_half
    root = np.zeros((batch, frames, 3), dtype=data.dtype)
    local_step = np.zeros_like(root)
    local_step[:, 1:, 0] = data[:, :-1, 1]
    local_step[:, 1:, 2] = data[:, :-1, 2]
    # Matches the released quaternion qrot(qinv(root_quaternion), step), with
    # quaternion=(cos(a), 0, sin(a), 0) and physical yaw=2a.
    c, s = np.cos(theta), np.sin(theta)
    world_step = local_step.copy()
    world_step[..., 0] = c * local_step[..., 0] - s * local_step[..., 2]
    world_step[..., 2] = s * local_step[..., 0] + c * local_step[..., 2]
    root[..., 0] = np.cumsum(world_step[..., 0], axis=1)
    root[..., 2] = np.cumsum(world_step[..., 2], axis=1)
    root[..., 1] = data[..., 3]

    local = data[..., 4:67].reshape(batch, frames, 21, 3).copy()
    world = local.copy()
    world[..., 0] = c[..., None] * local[..., 0] - s[..., None] * local[..., 2]
    world[..., 2] = s[..., None] * local[..., 0] + c[..., None] * local[..., 2]
    world[..., 0] += root[..., 0, None]
    world[..., 2] += root[..., 2, None]
    return np.concatenate((root[:, :, None], world), axis=2)


def test_recover_from_ric_matches_released_world_reconstruction_on_turning_translation():
    rng = np.random.default_rng(4107)
    data = np.zeros((2, 17, 67), dtype=np.float32)
    data[..., 0] = rng.normal(0.0, 0.055, size=(2, 17))
    data[..., 1:3] = rng.normal(0.0, 0.04, size=(2, 17, 2))
    data[..., 3] = np.linspace(0.8, 1.0, 17)[None]
    data[..., 4:67] = rng.normal(0.0, 0.3, size=(2, 17, 63))
    actual = recover_from_ric(torch.from_numpy(data), 22).numpy()
    expected = _released_recovery_reference(data)
    assert actual.shape == (2, 17, 22, 3)
    np.testing.assert_allclose(actual, expected, atol=2e-6, rtol=2e-6)
    # The root height is an absolute world coordinate, not an accumulated increment.
    np.testing.assert_allclose(actual[..., 0, 1], data[..., 3], atol=1e-7)


def test_recover_from_ric_is_differentiable_and_keeps_rig_layout():
    motion = torch.randn(1, 5, 67, requires_grad=True)
    joints = recover_from_ric(motion, 22)
    assert joints.shape == (1, 5, 22, 3)
    joints.square().mean().backward()
    assert motion.grad is not None and torch.isfinite(motion.grad).all()
