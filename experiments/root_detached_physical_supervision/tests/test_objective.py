import numpy as np
import torch

from experiments.root_detached_physical_supervision.objective import (
    coherent_sticking_episodes,
    recover_from_ric_root_detached,
    recover_from_ric_torch,
    sticking_velocity_nll,
)


def test_episode_boundaries_follow_state_landmark_level_and_length():
    states = [1, 1, 2, 3, 3, 5, 5, 0, 5]
    levels = [0.0, 0.0, 0.0, 0.0, 0.04, 0.04, 0.04, 0.04, 0.04]
    assert coherent_sticking_episodes(states, levels, 8) == [
        (1, 0, 2), (1, 3, 4), (1, 4, 5), (2, 5, 7)
    ]


def test_root_detach_preserves_forward_and_zeros_root_feature_gradient():
    torch.manual_seed(31)
    features = torch.randn(1, 8, 67, dtype=torch.float64, requires_grad=True)
    unrestricted = recover_from_ric_torch(features)
    restricted = recover_from_ric_root_detached(features)
    assert torch.equal(unrestricted, restricted)

    states = torch.tensor([[1, 1, 1, 1, 0, 0, 0, 0], [0] * 8])
    levels = torch.zeros(2, 8, dtype=torch.float64)
    geom = torch.tensor([[0.1, 0.0, 0.7, 0.1, 1.0, 0.0],
                         [0.1, 0.0, 0.7, 0.1, 1.0, 0.0]], dtype=torch.float64)
    sup = {"geometry": geom, "contact_states": states, "support_heights": levels}
    loss, coverage = sticking_velocity_nll(restricted[0], sup, 8)
    grad = torch.autograd.grad(loss, features)[0]
    assert coverage["transitions"] == 3
    assert torch.isfinite(loss)
    assert grad[..., :4].abs().max().item() == 0.0
    local_foot_indices = [4 + 3 * (joint - 1) + channel
                          for joint in (7, 10) for channel in range(3)]
    local_grad_norm = grad[..., local_foot_indices].norm().item()
    assert np.isfinite(local_grad_norm) and local_grad_norm > 0.0


def test_contact_free_and_single_frame_episodes_have_zero_nll():
    joints = torch.randn(6, 22, 3)
    sup = {
        "geometry": torch.zeros(2, 6),
        "contact_states": torch.zeros(2, 6, dtype=torch.long),
        "support_heights": torch.zeros(2, 6),
    }
    nll, coverage = sticking_velocity_nll(joints, sup, 6)
    assert nll.item() == 0.0
    assert coverage == {"episodes": 0, "transitions": 0, "active_frames": 0}


if __name__ == "__main__":
    test_episode_boundaries_follow_state_landmark_level_and_length()
    test_root_detach_preserves_forward_and_zeros_root_feature_gradient()
    test_contact_free_and_single_frame_episodes_have_zero_nll()
    print("3 root-detached objective checks passed")

