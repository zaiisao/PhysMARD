"""Native-epsilon MARDM objective with root-detached B6 likelihood gradients.

The diffusion term is delegated unchanged to ``MARDM.forward_loss``.  The
additional branch evaluates one fresh t=0 epsilon prediction for each masked
latent token, decodes its clean estimate, and detaches only the four root
features at the RIC-to-world recovery boundary.
"""
from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch

from models.foot_contact.source.model import support_point_positions


SIGMA_VELOCITY_SQ = 7.743428307878377e-7  # m^2 / frame^2, pooled B6 fit estimate
STICKING_STATES = {1: 1, 3: 1, 5: 2}  # B6 state -> support-point index (pad, toe tip)
LEFT_ANKLE, RIGHT_ANKLE = 7, 8
LEFT_TOE, RIGHT_TOE = 10, 11


def recover_from_ric_torch(features: torch.Tensor) -> torch.Tensor:
    """Canonical differentiable HumanML3D 67D recovery to [B,T,22,3]."""
    rot = features[..., 0]
    angle = torch.zeros_like(rot)
    angle[..., 1:] = rot[..., :-1]
    angle = torch.cumsum(angle, dim=-1)

    quat = torch.zeros(features.shape[:-1] + (4,), dtype=features.dtype, device=features.device)
    quat[..., 0] = torch.cos(angle)
    quat[..., 2] = torch.sin(angle)

    root_delta = torch.zeros(features.shape[:-1] + (3,), dtype=features.dtype, device=features.device)
    root_delta[..., 1:, 0] = features[..., :-1, 1]
    root_delta[..., 1:, 2] = features[..., :-1, 2]

    def qrot(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        shape = v.shape
        qf, vf = q.contiguous().view(-1, 4), v.contiguous().view(-1, 3)
        qv = qf[:, 1:]
        uv = torch.cross(qv, vf, dim=1)
        uuv = torch.cross(qv, uv, dim=1)
        return (vf + 2.0 * (qf[:, :1] * uv + uuv)).view(shape)

    quat_inv = quat.clone()
    quat_inv[..., 1:] *= -1.0
    root = qrot(quat_inv, root_delta).cumsum(dim=-2)
    root[..., 1] = features[..., 3]

    relative = features[..., 4:67].reshape(features.shape[:-1] + (21, 3))
    relative = qrot(quat_inv[..., None, :].expand(relative.shape[:-1] + (4,)), relative)
    relative[..., 0] += root[..., 0:1]
    relative[..., 2] += root[..., 2:3]
    return torch.cat((root.unsqueeze(-2), relative), dim=-2)


def recover_from_ric_root_detached(features: torch.Tensor) -> torch.Tensor:
    """Same forward map as RIC recovery, with yaw/translation/height stopped."""
    detached = torch.cat((features[..., :4].detach(), features[..., 4:67]), dim=-1)
    return recover_from_ric_torch(detached)


def coherent_sticking_episodes(
    states: Sequence[int], support_levels: Sequence[float], valid_length: int
) -> List[Tuple[int, int, int]]:
    """Return (support point, start, end-exclusive) episodes from a B6 path.

    A path breaks on any non-sticking state, a change between pad and toe-tip,
    or a change in the sampled support level.  State 1/3 map to the pad and
    state 5 maps to the toe tip, matching the existing endpoint likelihood.
    """
    if torch.is_tensor(states):
        states = states.detach().cpu().numpy()
    if torch.is_tensor(support_levels):
        support_levels = support_levels.detach().cpu().numpy()
    states = np.asarray(states).reshape(-1)[:valid_length]
    levels = np.asarray(support_levels).reshape(-1)[:valid_length]
    episodes: List[Tuple[int, int, int]] = []
    current_point = None
    current_level = None
    start = 0
    for frame, (state, level) in enumerate(zip(states.tolist(), levels.tolist())):
        point = STICKING_STATES.get(int(state))
        if point is None:
            if current_point is not None:
                episodes.append((current_point, start, frame))
            current_point, current_level = None, None
        elif current_point is None:
            current_point, current_level, start = point, float(level), frame
        elif point != current_point or float(level) != current_level:
            episodes.append((current_point, start, frame))
            current_point, current_level, start = point, float(level), frame
    if current_point is not None:
        episodes.append((current_point, start, valid_length))
    return episodes


def sticking_velocity_nll(
    joints: torch.Tensor,
    supervision: Dict[str, object],
    valid_length: int,
    sigma2: float = SIGMA_VELOCITY_SQ,
) -> Tuple[torch.Tensor, Dict[str, int]]:
    """Normalized pooled Gaussian B6 displacement NLL over coherent episodes.

    Displacements are measured in metres per frame (no FPS conversion).  The
    covariance and normalizer are the established pooled episode likelihood:
    RSS/(2*sigma2) + n_transitions*log(2*pi*sigma2).
    """
    geometry = torch.as_tensor(supervision["geometry"], device=joints.device, dtype=joints.dtype).reshape(2, 6)
    total = joints.new_zeros(())
    episode_count = transition_count = active_frame_count = 0
    for side, ankle_index, toe_index, state_key, level_key in (
        (0, LEFT_ANKLE, LEFT_TOE, "contact_states", "support_heights"),
        (1, RIGHT_ANKLE, RIGHT_TOE, "contact_states", "support_heights"),
    ):
        state_path = supervision[state_key][side]
        level_path = supervision[level_key][side]
        episodes = coherent_sticking_episodes(state_path, level_path, valid_length)
        ankle = joints[:valid_length, ankle_index][None]
        toe = joints[:valid_length, toe_index][None]
        points = support_point_positions(ankle, toe, geometry[side:side + 1]).squeeze(0)
        for support_index, start, end in episodes:
            n_transitions = end - start - 1
            if n_transitions <= 0:
                continue
            horizontal = points[start:end, support_index][:, (0, 2)]
            delta = horizontal[1:] - horizontal[:-1]
            rss = delta.square().sum()
            total = total + rss / (2.0 * sigma2) + n_transitions * math.log(2.0 * math.pi * sigma2)
            episode_count += 1
            transition_count += n_transitions
            active_frame_count += end - start
    return total, {
        "episodes": episode_count,
        "transitions": transition_count,
        "active_frames": active_frame_count,
    }


def root_detached_objective(
    mardm,
    ae,
    latents: torch.Tensor,
    captions,
    token_lengths: torch.Tensor,
    motion_mean: torch.Tensor,
    motion_std: torch.Tensor,
    frame_lengths: torch.Tensor,
    b6_supervision: Sequence[Dict[str, object]],
    lambda_phys: float,
    endpoint_noise: torch.Tensor | None = None,
    return_decoded: bool = False,
):
    """Return ``native epsilon loss + lambda * fixed-path t=0 B6 NLL``.

    Endpoint physical supervision is evaluated once per sequence every update
    (sampling probability 1, hence Monte Carlo factor 1). The original native
    loss keeps its own timestep/noise/mask sampling and normalization.
    """
    details = mardm.forward_loss(latents, captions, token_lengths, return_details=True)
    diffusion_loss = details["loss"]
    if lambda_phys == 0.0:
        zero = diffusion_loss.detach().new_zeros(())
        return diffusion_loss, {"diffusion_loss": diffusion_loss.detach(), "physical_nll": zero,
                                "endpoint_sample_probability": 1.0, "endpoint_mc_weight": 1.0}

    target_sequence = details["clean_sequence"]
    mask = details["sequence_mask"]
    batch, length, channels = target_sequence.shape
    flat_indices = mask.reshape(-1).nonzero(as_tuple=True)[0]
    n_selected = int(flat_indices.numel())
    token_condition = details["token_cond"][:n_selected]
    selected_target = target_sequence.reshape(batch * length, channels).index_select(0, flat_indices)
    diffusion = mardm.DiffMLPs.train_diffusion
    endpoint_t = torch.zeros(n_selected, dtype=torch.long, device=selected_target.device)
    if endpoint_noise is None:
        endpoint_noise = torch.randn_like(selected_target)
    x_t = diffusion.q_sample(selected_target, endpoint_t, noise=endpoint_noise)
    epsilon = mardm.DiffMLPs.net(x_t, endpoint_t, c=token_condition)
    alpha_bar_0 = torch.as_tensor(diffusion.alphas_cumprod[0], device=x_t.device, dtype=x_t.dtype)
    predicted_clean = (x_t - torch.sqrt(1.0 - alpha_bar_0) * epsilon) / torch.sqrt(alpha_bar_0)

    full_clean = target_sequence.reshape(batch * length, channels).index_copy(0, flat_indices, predicted_clean)
    predicted_latents = full_clean.reshape(batch, length, channels).permute(0, 2, 1)
    decoded_normalized = ae.decode(predicted_latents)
    decoded_physical = decoded_normalized * motion_std + motion_mean
    predicted_joints = recover_from_ric_root_detached(decoded_physical)

    per_sequence = []
    episodes = transitions = 0
    for i in range(batch):
        frames = int(frame_lengths[i].item())
        nll_i, coverage = sticking_velocity_nll(predicted_joints[i], b6_supervision[i], frames)
        per_sequence.append(nll_i)
        episodes += coverage["episodes"]
        transitions += coverage["transitions"]
    physical_nll = torch.stack(per_sequence).mean()
    total = diffusion_loss + float(lambda_phys) * physical_nll
    metrics = {
        "diffusion_loss": diffusion_loss,
        "physical_nll": physical_nll,
        "weighted_physical_nll": float(lambda_phys) * physical_nll,
        "lambda_phys": float(lambda_phys),
        "endpoint_sample_probability": 1.0,
        "endpoint_mc_weight": 1.0,
        "contact_episodes": episodes,
        "contact_transitions": transitions,
    }
    if return_decoded:
        metrics["decoded_physical"] = decoded_physical
        metrics["predicted_joints"] = predicted_joints
    return total, metrics
