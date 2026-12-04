"""Load the trained HumanML3D VAE and infer foot-contact probabilities from joints."""

from pathlib import Path
from itertools import combinations, groupby
import math

import numpy as np
import torch
import yaml

from .source.geometry import FOOT_JOINTS, SIDE_NAMES
from .source.model import (
    FPS, GEOMETRY_DIM, NUM_STATES, STATE_ORDER, FootContactModel,
    chain_log_partition_forward, chain_marginals, support_point_positions,
)

PACKAGE_ROOT = Path(__file__).resolve().parent
DEFAULT_CHECKPOINT = PACKAGE_ROOT / "checkpoints" / "humanml3d_best.pt"
DEFAULT_CONFIG = PACKAGE_ROOT / "training" / "config.yaml"
STATE_NAMES = tuple(state.name.lower() for state in STATE_ORDER)

# B6 support-height candidates: a foot is stationary when its lower support point (pad or tip)
# moves slower than the speed threshold horizontally and vertically for at least the minimum
# run; run heights within the bin width are treated as one surface.
SUPPORT_SPEED_THRESHOLD_METERS_PER_SECOND = 0.15
SUPPORT_MINIMUM_RUN_FRAMES = 4  # 0.2 s at 20 fps
SUPPORT_BIN_WIDTH_METERS = 0.03


def ankle_toe_from_joints(joints, device):
    """Convert [T,22,3] world-space HumanML3D joints to the two-foot VAE batch."""
    joints_tensor = torch.as_tensor(joints, dtype=torch.float32, device=device)
    frames = joints_tensor.shape[0]

    left_ankle_index, left_toe_index = FOOT_JOINTS["left"]
    right_ankle_index, right_toe_index = FOOT_JOINTS["right"]

    left_ankle = joints_tensor[:, left_ankle_index]
    right_ankle = joints_tensor[:, right_ankle_index]
    left_toe = joints_tensor[:, left_toe_index]
    right_toe = joints_tensor[:, right_toe_index]

    ankles = torch.stack((left_ankle, right_ankle))
    toes = torch.stack((left_toe, right_toe))
    lengths = torch.full((len(SIDE_NAMES),), frames, dtype=torch.long, device=device)
    sides = torch.arange(len(SIDE_NAMES), dtype=torch.long, device=device)

    return {
        "ankle": ankles,
        "toe": toes,
        "lengths": lengths,
        "sides": sides,
    }


def _repeat_for_samples(value, sample_count):
    """Stack each batch item once per sample, keeping sample-major order."""
    expanded = value.unsqueeze(0).expand(sample_count, *value.shape)
    batch_size = value.shape[0]
    return expanded.reshape(sample_count * batch_size, *value.shape[1:])


def load_model(device, checkpoint=DEFAULT_CHECKPOINT):
    """Load the packaged checkpoint onto an explicitly selected device."""
    device = torch.device(device)

    # Load weights on CPU, then move the reconstructed model to the requested device.
    checkpoint_state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config_values = yaml.safe_load(DEFAULT_CONFIG.read_text())

    input_mean = checkpoint_state["encoder_input_mean"]
    input_sd = checkpoint_state["encoder_input_sd"]
    hidden_size = config_values["model"]["hidden"]
    model = FootContactModel(
        input_mean,
        input_sd,
        hidden=hidden_size,
    )
    model.load_state_dict(checkpoint_state, strict=True)
    model.to(device)
    model.requires_grad_(False)

    return model


@torch.no_grad()
def predict_contacts(joints, model, geometry_samples=32, seed=95095):
    """Infer seven-state contact probabilities for a [T,22,3] sequence.

    The input motion is never modified. Output side order is [left, right].
    """
    device = next(model.parameters()).device
    foot_batch = ankle_toe_from_joints(joints, device)

    geometry_parameters = model.encode(
        foot_batch["ankle"], foot_batch["toe"], foot_batch["lengths"]
    )
    foot_count = foot_batch["ankle"].shape[0]

    # Fixed noise makes geometry sampling repeatable for a given seed.
    sample_generator = torch.Generator(device=device)
    sample_generator.manual_seed(int(seed))
    geometry_noise = torch.randn(
        (geometry_samples, foot_count, GEOMETRY_DIM),
        generator=sample_generator,
        device=device,
        dtype=foot_batch["ankle"].dtype,
    )

    sides = foot_batch["sides"]
    geometry_prior_mean = model.geometry_mean[sides]
    geometry_prior_covariance = model.geometry_cov[sides]

    # Reuse the model's posterior sampler so inference matches its training math.
    sampled_geometry, _ = model.geometry_posterior.sample_and_kl(
        geometry_parameters,
        geometry_prior_mean,
        geometry_prior_covariance,
        geometry_noise,
    )

    ankles_by_sample = _repeat_for_samples(foot_batch["ankle"], geometry_samples)
    toes_by_sample = _repeat_for_samples(foot_batch["toe"], geometry_samples)
    lengths_by_sample = _repeat_for_samples(foot_batch["lengths"], geometry_samples)
    frames = foot_batch["ankle"].shape[1]

    initial_state_scores, transition_state_scores = model.state_prior_log_potentials(
        lengths_by_sample, frames
    )
    frame_emission_scores, transition_emission_scores = model.foot_contact_emission(
        ankles_by_sample,
        toes_by_sample,
        sampled_geometry.reshape(-1, GEOMETRY_DIM),
        lengths_by_sample,
    )
    transition_scores = transition_state_scores + transition_emission_scores
    sampled_state_probabilities, _ = chain_marginals(
        initial_state_scores,
        frame_emission_scores,
        transition_scores,
        lengths_by_sample,
    )
    sampled_state_probabilities = sampled_state_probabilities.reshape(
        geometry_samples, foot_count, frames, len(STATE_NAMES)
    )
    # Marginalize foot geometry by averaging state probabilities across samples.
    state_probabilities = sampled_state_probabilities.mean(0)

    return {
        "state_probability": state_probabilities.cpu().numpy(),
        "state_names": np.asarray(STATE_NAMES),
        "side_names": np.asarray(SIDE_NAMES),
    }


def _support_candidates(mean_points):
    """Return B6 stationary-height candidates, keeping candidate heights differentiable."""
    pad_points, tip_points = mean_points[:, :, 1], mean_points[:, :, 2]
    tip_is_lower = tip_points[..., 1] < pad_points[..., 1]
    lower_points = torch.where(tip_is_lower[..., None], tip_points, pad_points)
    
    velocity = torch.zeros_like(lower_points)
    velocity[:, 1:] = (lower_points[:, 1:] - lower_points[:, :-1]) * FPS
    velocity[:, 0] = velocity[:, 1]
    
    horizontal_speed = torch.linalg.vector_norm(velocity[..., (0, 2)], dim=-1)
    vertical_speed = velocity[..., 1].abs()
    
    stationary = (
        (horizontal_speed < SUPPORT_SPEED_THRESHOLD_METERS_PER_SECOND)
        & (vertical_speed < SUPPORT_SPEED_THRESHOLD_METERS_PER_SECOND)
    ).detach().cpu().tolist()

    runs = []
    for foot, row in enumerate(stationary):
        start = 0
        for is_stationary, group in groupby(row):
            length = len(list(group))
            if is_stationary and length >= SUPPORT_MINIMUM_RUN_FRAMES:
                height = lower_points[foot, start:start + length, 1].quantile(0.5)
                runs.append((height, length))
            start += length

    clusters = []
    for height, weight in sorted(runs, key=lambda run: float(run[0].detach())):
        numeric_height = float(height.detach())
        previous_height = float(clusters[-1][0].detach()) if clusters else None
        if clusters and abs(numeric_height - previous_height) <= SUPPORT_BIN_WIDTH_METERS:
            old_value, old_weight = clusters[-1]
            clusters[-1] = (
                (old_value * old_weight + height * weight) / (old_weight + weight),
                old_weight + weight,
            )
        else:
            clusters.append((height, weight))

    floor_margin = SUPPORT_BIN_WIDTH_METERS / 2
    candidates = [value for value, _ in clusters if abs(float(value.detach())) > floor_margin]
    return [mean_points.new_zeros(())] + candidates


def _support_hypotheses(levels):
    numeric = [float(level.detach()) for level in levels]
    return [
        subset for count in range(1, len(levels) + 1)
        for subset in combinations(range(len(levels)), count)
        if all(abs(numeric[a] - numeric[b]) >= SUPPORT_BIN_WIDTH_METERS
               for a, b in combinations(subset, 2))
    ]


def _support_log_prior(subset):
    score = sum(
        math.log(0.5) if index == 0 else math.log(0.5 * SUPPORT_BIN_WIDTH_METERS / 2.5)
        for index in subset
    )
    return score - 2.0 * (len(subset) - 1)


def _augmented_support_potentials(model, ankle, toe, lengths, geometry, levels, subset):
    """Build B6 (contact state, support assignment) potentials from existing factors."""
    feet, frames = ankle.shape[:2]
    device = ankle.device
    levels_count = len(subset)
    init, state_edge = model.state_prior_log_potentials(lengths, frames)
    frame, emission_edge = model.foot_contact_emission(ankle, toe, geometry, lengths)
    points = support_point_positions(ankle, toe, geometry)
    height = points[..., 1][..., model.foot_contact_emission.support_point]
    emission = model.foot_contact_emission
    old_height = torch.where(
        emission.is_contact[None, None],
        torch.distributions.Normal(0.0, torch.nn.functional.softplus(emission.raw_contact_sd)).log_prob(height),
        torch.distributions.Normal(emission.air_mean, torch.nn.functional.softplus(emission.raw_air_sd)).log_prob(height),
    )
    angle = frame - old_height
    heights = torch.stack([levels[index] for index in subset]).to(dtype=torch.float64)
    height64 = height.double()
    contact_score = torch.distributions.Normal(0.0, torch.nn.functional.softplus(emission.raw_contact_sd).double()).log_prob(
        height64[..., None] - heights
    )
    airborne_score = torch.distributions.Normal(
        emission.air_mean.double(), torch.nn.functional.softplus(emission.raw_air_sd).double()
    ).log_prob(height64[:, :, 0, None] - heights)
    state_height = torch.cat((airborne_score[:, :, None], contact_score[:, :, 1:]), dim=2)
    augmented_frame = (angle.double()[..., None] + state_height).reshape(
        feet, frames, NUM_STATES * levels_count
    )
    augmented_init = (init.double()[..., None] - math.log(levels_count)).expand(
        -1, -1, levels_count
    ).reshape(feet, NUM_STATES * levels_count)

    if levels_count == 1:
        kernel = torch.zeros(NUM_STATES, NUM_STATES, 1, 1, dtype=torch.float64, device=device)
    else:
        def transition(p):
            matrix = torch.full((levels_count, levels_count), math.log(p / (levels_count - 1)),
                                dtype=torch.float64, device=device)
            return matrix.fill_diagonal_(math.log1p(-p))

        contact = torch.arange(NUM_STATES, device=device) != 0
        contact_to_contact = (contact[:, None] & contact[None, :])[..., None, None]
        kernel = torch.where(contact_to_contact, transition(1e-4), transition(0.05))
    edge = (state_edge + emission_edge).double()
    augmented_edge = (
        edge[..., :, None, :, None] + kernel.permute(0, 2, 1, 3)[None, None]
    ).reshape(feet, frames - 1, NUM_STATES * levels_count, NUM_STATES * levels_count)
    return augmented_init, augmented_frame, augmented_edge


def _sample_augmented_path(forward, edge, generator=None):
    frames = forward.shape[0]
    path = torch.empty(frames, dtype=torch.long, device=forward.device)
    path[-1] = torch.multinomial(forward[-1].softmax(-1), 1, generator=generator)
    for frame in range(frames - 2, -1, -1):
        logits = forward[frame] + edge[frame, :, path[frame + 1]]
        path[frame] = torch.multinomial(logits.softmax(-1), 1, generator=generator)
    return path


def support_set_posterior(joints, model):
    """Sample geometry, then compute the exact posterior over support-level sets.

    Returns the sampled geometry [2, 6], candidate levels, hypotheses, each hypothesis's augmented
    (state x level) chain potentials, q(H | X, g) as log-probabilities, and the chain lengths.
    """
    device = next(model.parameters()).device
    batch = ankle_toe_from_joints(joints, device)
    ankle, toe, lengths, sides = batch['ankle'], batch['toe'], batch['lengths'], batch['sides']
    geometry_parameters = model.encode(ankle, toe, lengths)

    # Row 0 is a posterior sample; row 1 (zero noise) is the posterior mean.
    noise = torch.stack((
        torch.randn(2, GEOMETRY_DIM),
        torch.zeros(2, GEOMETRY_DIM),
    )).to(device=device, dtype=ankle.dtype)

    geometries, _ = model.geometry_posterior.sample_and_kl(
        geometry_parameters, model.geometry_mean[sides], model.geometry_cov[sides], noise
    )

    geometry, mean_geometry = geometries

    mean_points = support_point_positions(ankle, toe, mean_geometry)
    levels = _support_candidates(mean_points)
    hypotheses = _support_hypotheses(levels)
    prior = torch.tensor([_support_log_prior(subset) for subset in hypotheses], device=device)

    potentials = []
    log_weights = []
    for index, subset in enumerate(hypotheses):
        init, frame, edge = _augmented_support_potentials(
            model, ankle, toe, lengths, geometry, levels, subset
        )
        potentials.append((init, frame, edge))
        log_weights.append(prior[index] + chain_log_partition_forward(init, frame, edge, lengths).sum())

    log_q_h = torch.log_softmax(torch.stack(log_weights), dim=0)
    return geometry, levels, hypotheses, potentials, log_q_h, lengths


@torch.no_grad()
def sample_support_height_posterior(joints, model):
    """Draw geometry and a full bilateral (state, support level) path from the frozen B6 teacher.

    Returns geometry [12], contact states [2, T], and the sampled support height per frame [2, T]
    (GT world y). Support heights only mask canonical-floor height penalties; they are never
    passed to the generator.
    """
    geometry, levels, hypotheses, potentials, log_q_h, lengths = support_set_posterior(joints, model)
    chosen = torch.multinomial(log_q_h.exp(), 1).item()
    subset = hypotheses[chosen]
    init, frame, edge = potentials[chosen]
    _, forward = chain_marginals(init, frame, edge, lengths)
    sampled = torch.stack([_sample_augmented_path(forward[foot], edge[foot]) for foot in range(2)])
    return {
        'geometry': geometry.reshape(2 * GEOMETRY_DIM),
        'contact_states': sampled // len(subset),
        'support_heights': torch.stack([levels[i] for i in subset])[sampled % len(subset)],
    }


@torch.no_grad()
def fixed_floor_posterior_factors(joints, model, seed=None):
    """Return sampled geometry and CRF factors q(s | X,g) under fixed-floor semantics.

    This deliberately uses the packaged teacher's original emission and transition factors and
    omits B6's inferred nonzero support levels. Contact-height evidence is therefore anchored at
    world y=0, while the distinct airborne state retains its learned elevated-height likelihood.
    Elevated stationary stair treads are not relabeled as ground contacts.
    """
    device = next(model.parameters()).device
    batch = ankle_toe_from_joints(joints, device)
    ankle, toe, lengths, sides = (
        batch['ankle'], batch['toe'], batch['lengths'], batch['sides']
    )
    geometry_parameters = model.encode(ankle, toe, lengths)
    generator = None
    if seed is not None:
        generator = torch.Generator(device=device)
        generator.manual_seed(int(seed))
    noise = torch.randn(
        (len(sides), GEOMETRY_DIM), generator=generator, device=device,
        dtype=ankle.dtype,
    )
    geometry, _ = model.geometry_posterior.sample_and_kl(
        geometry_parameters, model.geometry_mean[sides], model.geometry_cov[sides], noise
    )

    frames = ankle.shape[1]
    init, state_edge = model.state_prior_log_potentials(lengths, frames)
    frame, emission_edge = model.foot_contact_emission(ankle, toe, geometry, lengths)
    edge = state_edge + emission_edge
    return {
        'geometry': geometry.reshape(2 * GEOMETRY_DIM),
        'init': init,
        'frame': frame,
        'edge': edge,
        'lengths': lengths,
        'generator': generator,
    }


@torch.no_grad()
def fixed_floor_posterior_marginals(joints, model, seed=None):
    """Return exact fixed-floor teacher node/edge marginals for Eq. (48) distillation."""
    factors = fixed_floor_posterior_factors(joints, model, seed=seed)
    from models.contact_cvae import hmm_marginals_and_xi

    gamma, xi = hmm_marginals_and_xi(
        factors['init'], factors['frame'], factors['edge'], factors['lengths']
    )
    return {
        'geometry': factors['geometry'],
        'state_marginal': gamma.reshape(1, 2, gamma.shape[1], NUM_STATES),
        'pair_marginal': xi.reshape(1, 2, xi.shape[1], NUM_STATES, NUM_STATES),
        'lengths': factors['lengths'][:1],
    }


@torch.no_grad()
def sample_fixed_floor_posterior(joints, model, seed=None):
    """Sample geometry and a coherent seven-state path under the teacher's fixed-floor model."""
    factors = fixed_floor_posterior_factors(joints, model, seed=seed)
    edge, lengths = factors['edge'], factors['lengths']
    frame, init = factors['frame'], factors['init']
    generator = factors['generator']
    _, forward = chain_marginals(init, frame, edge, lengths)
    path = torch.stack([
        _sample_augmented_path(forward[foot], edge[foot], generator=generator)
        for foot in range(2)
    ])
    return {
        'geometry': factors['geometry'],
        'contact_states': path,
        'support_heights': torch.zeros_like(path, dtype=frame.dtype),
    }


def sample_contact_posterior(joints, model, support_mode='multilevel', seed=None):
    """Select the manuscript fixed-floor teacher or the preserved B6 extension explicitly."""
    if support_mode == 'fixed_floor':
        return sample_fixed_floor_posterior(joints, model, seed=seed)
    if support_mode == 'multilevel':
        return sample_support_height_posterior(joints, model)
    raise ValueError("support_mode must be 'fixed_floor' or 'multilevel'")
