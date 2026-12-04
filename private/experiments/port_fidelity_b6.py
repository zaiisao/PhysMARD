"""Compare the B6 port against the archived exact enumerator, conditionally on one geometry draw."""
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from torch.distributions import Normal
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
DATA = Path('/disk4/jaehoon/HumanML3D')
DEVICE = torch.device('cuda:0')
IDS = ('005285', '009035', '014495')
SEED = 95095
sys.path.insert(0, str(ROOT))

from models.foot_contact_vae.inference import (
    DEFAULT_CHECKPOINT, _augmented_support_potentials, _support_hypotheses,
    _support_log_prior, chain_log_partition, chain_marginals, load_model,
    make_batch, sample_support_height_posterior,
)
from models.foot_contact_vae.source.model import GEOMETRY_DIM, support_point_positions
from utils.motion_process import recover_from_ric

spec = importlib.util.spec_from_file_location(
    'archived_b6', ROOT / 'private/physmard_source_review/unrestricted_support_height_inference.py'
)
archived = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = archived
spec.loader.exec_module(archived)


def reference_potentials(model, joints, geometry):
    batch = make_batch(joints, DEVICE)
    ankle, toe, lengths, sides = batch['ankle'], batch['toe'], batch['lengths'], batch['sides']
    frames = ankle.shape[1]
    init, prior_edge = model.state_prior_log_potentials(lengths, frames)
    emission = model.foot_contact_emission
    frame, emission_edge = emission(ankle, toe, geometry, lengths)
    points = support_point_positions(ankle, toe, geometry)
    height = points[..., 1][..., emission.support_point]
    sigma_contact = F.softplus(emission.raw_contact_sd)
    sigma_air = F.softplus(emission.raw_air_sd)
    original_height = torch.where(
        emission.is_contact,
        Normal(0.0, sigma_contact).log_prob(height),
        Normal(emission.air_mean, sigma_air).log_prob(height),
    )
    encoder = model.encode(ankle, toe, lengths)
    zero_noise = torch.zeros((1, 2, GEOMETRY_DIM), device=DEVICE, dtype=ankle.dtype)
    mean_geometry, _ = model.geometry_posterior.sample_and_kl(
        encoder, model.geometry_mean[sides], model.geometry_cov[sides], zero_noise
    )
    mean_points = support_point_positions(ankle, toe, mean_geometry[0])
    return {
        'init': init.double(),
        'edge': (prior_edge + emission_edge).double(),
        'angle': (frame - original_height).double(),
        'height': height.double(),
        'frame_orig': frame.double(),
        'sd_c': float(sigma_contact),
        'sd_a': float(sigma_air),
        'mu_a': float(emission.air_mean),
        'samples': 1,
        'frames': frames,
        'mean_points': mean_points.cpu().numpy(),
    }


def current_exact(model, joints, geometry, levels):
    batch = make_batch(joints, DEVICE)
    ankle, toe, lengths = batch['ankle'], batch['toe'], batch['lengths']
    hypotheses = _support_hypotheses(levels)
    prior = torch.stack([_support_log_prior(levels, h) for h in hypotheses])
    prior = prior - torch.logsumexp(prior, dim=0)
    log_weights, gammas, reference_gammas = [], [], []
    potential_error = 0.0
    conditional_state_error = 0.0
    for i, h in enumerate(hypotheses):
        init, frame, edge = _augmented_support_potentials(
            model, ankle, toe, lengths, geometry, levels, h
        )
        log_z = chain_log_partition(init, frame, edge, lengths)
        log_weights.append(prior[i] + log_z.sum())
        gamma = chain_marginals(init, frame, edge, lengths)
        gamma = gamma.reshape(2, frame.shape[1], 7, len(h)).sum(-1)
        gammas.append(gamma)
        ref_init, ref_frame, ref_edge = archived.augmented_potentials(
            reference_potentials(model, joints, geometry),
            [float(levels[index].detach()) for index in h],
            archived.Config(name='B6', arm='B6', max_levels=None, max_candidates=None),
        )
        potential_error = max(
            potential_error,
            float((init - ref_init).abs().max()),
            float((frame - ref_frame).abs().max()),
            float((edge - ref_edge).abs().max()),
        )
        _, ref_gamma, _ = archived.forward_backward(ref_init, ref_frame, ref_edge)
        ref_gamma = ref_gamma.reshape(2, frame.shape[1], 7, len(h)).sum(-1)
        reference_gammas.append(ref_gamma)
        conditional_state_error = max(conditional_state_error, float((gamma - ref_gamma).abs().max()))
    weights = torch.softmax(torch.stack(log_weights), dim=0)
    state = sum(w * gamma for w, gamma in zip(weights, gammas))
    reference_state = sum(w * gamma for w, gamma in zip(weights, reference_gammas))
    return ([tuple(h) for h in hypotheses], weights.cpu().numpy(), state.cpu().numpy(),
            reference_state.cpu().numpy(), potential_error, conditional_state_error)


def main():
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for the MARDM environment parity check')
    model = load_model(DEVICE, DEFAULT_CHECKPOINT).eval()
    mean = np.load(DATA / 'Mean.npy').astype(np.float32)
    std = np.load(DATA / 'Std.npy').astype(np.float32)
    results = {'device': torch.cuda.get_device_name(DEVICE), 'checkpoint': str(DEFAULT_CHECKPOINT), 'seed': SEED, 'cases': {}}
    with torch.no_grad():
        for motion_id in IDS:
            raw = np.load(DATA / 'new_joint_vecs' / f'{motion_id}.npy').astype(np.float32)
            raw = raw[:len(raw) // 4 * 4, :67]
            physical = torch.from_numpy(raw[None]).to(DEVICE)
            joints = recover_from_ric(physical, 22)[0]
            draw = torch.Generator(device=DEVICE).manual_seed(SEED)
            sampled = sample_support_height_posterior(joints, model, generator=draw)
            geometry = sampled['geometry'].reshape(2, 6)
            pot = reference_potentials(model, joints, geometry)
            cfg = archived.Config(name='B6', arm='B6', max_levels=None, max_candidates=None)
            ref = archived.infer(pot, cfg)
            levels = sampled['support_levels']
            h, w, state, reference_state, potential_error, conditional_state_error = current_exact(
                model, joints, geometry, levels)
            level_error = float(np.max(np.abs(ref['levels'] - levels.cpu().numpy())))
            set_error = float(np.max(np.abs(ref['post_H'] - w)))
            state_error = float(np.max(np.abs(ref['state'] - state)))
            results['cases'][motion_id] = {
                'frames': len(raw),
                'candidate_levels_m': ref['levels'].tolist(),
                'hypotheses': len(ref['hyps']),
                'max_candidate_height_abs_error_m': level_error,
                'max_support_set_posterior_abs_error': set_error,
                'max_seven_state_marginal_abs_error': state_error,
                'current_vs_reference_forward_backward_aggregate_error': float(
                    np.max(np.abs(state - reference_state))),
                'reference_aggregate_vs_infer_error': float(
                    np.max(np.abs(ref['state'] - reference_state))),
                'max_augmented_potential_abs_error': potential_error,
                'max_conditional_state_marginal_abs_error': conditional_state_error,
                'state_probability_sum_error': float(np.max(np.abs(state.sum(-1) - 1.0))),
                'archived_state_probability_sum_error': float(
                    np.max(np.abs(ref['state'].sum(-1) - 1.0))),
                'reference_aggregate_sum_error': float(
                    np.max(np.abs(reference_state.sum(-1) - 1.0))),
            }
    path = ROOT / 'private/experiments/port_fidelity_b6_results.json'
    path.write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
