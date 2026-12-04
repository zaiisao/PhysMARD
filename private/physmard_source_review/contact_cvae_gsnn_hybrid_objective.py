"""Experimental CVAE/GSNN sampling and negative-bound composition."""
import torch

from models.contact_cvae import (
    hmm_kl_to_text_prior, hmm_path_log_prob, sample_geometry_prior,
    sample_hmm_paths, score_function_loss,
)


def sample_cvae_conditions(foot_model, text_prior, ankle, toe, lengths,
                           text_embedding, *, generator=None):
    batch, feet, frames, _ = ankle.shape
    flat_ankle, flat_toe = ankle.reshape(-1, frames, 3), toe.reshape(-1, frames, 3)
    flat_lengths = lengths[:, None].expand(-1, feet).reshape(-1)
    sides = torch.arange(feet, device=ankle.device)[None].expand(batch, -1).reshape(-1)
    encoder = foot_model.encode(flat_ankle, flat_toe, flat_lengths)
    eps = torch.randn((1, batch * feet, 6), device=ankle.device, dtype=ankle.dtype, generator=generator)
    geometry, geometry_kl = foot_model.geometry_posterior.sample_and_kl(
        encoder, foot_model.geometry_mean[sides], foot_model.geometry_cov[sides], eps)
    geometry = geometry[0]
    q_init, q_edge_prior = foot_model.state_prior_log_potentials(flat_lengths, frames)
    q_frame, q_edge_emission = foot_model.foot_contact_emission(flat_ankle, flat_toe, geometry, flat_lengths)
    q_edge = q_edge_prior + q_edge_emission
    p_init, p_edge = text_prior.log_probs(text_embedding)
    p_init = p_init.reshape(batch * feet, 7)
    p_edge = p_edge.reshape(batch * feet, 7, 7)
    contact_kl = hmm_kl_to_text_prior(q_init, q_frame, q_edge, p_init, p_edge, flat_lengths)
    states = sample_hmm_paths(q_init, q_frame, q_edge, flat_lengths, generator=generator)
    log_q = hmm_path_log_prob(q_init, q_frame, q_edge, flat_lengths, states)
    return {
        'geometry': geometry.reshape(batch, feet * 6),
        'contact_states': states.reshape(batch, feet, frames),
        'geometry_kl': geometry_kl.reshape(batch, feet).sum(-1),
        'contact_kl': contact_kl.reshape(batch, feet).sum(-1),
        'posterior_path_log_q': log_q.reshape(batch, feet).sum(-1),
    }


def sample_gsnn_conditions(foot_model, text_prior, text_embedding, lengths, *, generator=None):
    batch, feet = len(lengths), 2
    sides = torch.arange(feet, device=text_embedding.device)[None].expand(batch, -1).reshape(-1)
    geometry = sample_geometry_prior(foot_model.geometry_mean[sides], foot_model.geometry_cov[sides], generator)
    states = text_prior.sample(text_embedding, lengths, generator=generator)
    return {'geometry': geometry.reshape(batch, feet * 6), 'contact_states': states,
            'prior_path_log_p': text_prior.log_prob(states, text_embedding, lengths)}


def combine_hybrid_nll(cvae_nll, gsnn_nll, geometry_kl, contact_kl, alpha, *,
                       posterior_path_log_q=None, prior_path_log_p=None,
                       posterior_baseline=None, prior_baseline=None):
    if not 0. <= alpha <= 1.:
        raise ValueError('alpha must be in [0,1]')
    zero = cvae_nll.new_zeros(())
    cvae_score = zero
    if posterior_path_log_q is not None:
        if posterior_baseline is None: posterior_baseline = torch.zeros_like(cvae_nll)
        cvae_score = score_function_loss(-cvae_nll, posterior_path_log_q, posterior_baseline)
    gsnn_score = zero
    if prior_path_log_p is not None:
        if prior_baseline is None: prior_baseline = torch.zeros_like(gsnn_nll)
        gsnn_score = score_function_loss(-gsnn_nll, prior_path_log_p, prior_baseline)
    cvae_base = cvae_nll.mean() + geometry_kl.mean() + contact_kl.mean()
    gsnn_base = gsnn_nll.mean()
    cvae_objective, gsnn_objective = cvae_base + cvae_score, gsnn_base + gsnn_score
    total = alpha * cvae_objective + (1. - alpha) * gsnn_objective
    return {'loss': total, 'cvae_loss': cvae_objective, 'gsnn_loss': gsnn_objective,
            'cvae_base_objective': cvae_base, 'gsnn_base_objective': gsnn_base,
            'cvae_score_function': cvae_score, 'gsnn_score_function': gsnn_score,
            'geometry_kl': geometry_kl.mean(), 'contact_kl': contact_kl.mean()}


def hybrid_batch_loss(mardm, foot_model, text_prior, latents, captions,
                      ankle, toe, motion_lengths, latent_lengths, alpha, *,
                      generator=None, order_generator=None, copies=1):
    with torch.no_grad():
        text = mardm.encode_text(captions)
    posterior = sample_cvae_conditions(foot_model, text_prior, ankle, toe, motion_lengths, text, generator=generator)
    prior = sample_gsnn_conditions(foot_model, text_prior, text, motion_lengths, generator=generator)
    order = mardm._sample_ar_order(latent_lengths, latents.shape[-1], latents.device, order_generator)
    cvae = mardm.forward_autoregressive_nll(latents, captions, latent_lengths,
        geometry=posterior['geometry'], contact_states=posterior['contact_states'], order=order, copies=copies)
    gsnn = mardm.forward_autoregressive_nll(latents, captions, latent_lengths,
        geometry=prior['geometry'], contact_states=prior['contact_states'], order=order, copies=copies)
    objective = combine_hybrid_nll(cvae['per_example_nll_bound'], gsnn['per_example_nll_bound'],
        posterior['geometry_kl'], posterior['contact_kl'], alpha,
        posterior_path_log_q=posterior['posterior_path_log_q'], prior_path_log_p=prior['prior_path_log_p'])
    metrics = {**objective, 'cvae_nll_bound': cvae['nll_bound'].detach(),
               'gsnn_nll_bound': gsnn['nll_bound'].detach(),
               'posterior_path_entropy_proxy': -posterior['posterior_path_log_q'].detach().mean()}
    return objective['loss'], metrics
