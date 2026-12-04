import itertools

import torch

from models.foot_contact.manuscript_posterior import (
    ManuscriptContactPosterior, exact_edge_marginals, ffbs_sample,
    full_covariance_kl,
)
from models.foot_contact.source.model import chain_log_partition_forward
from models.foot_contact.source.geometry import load_support_geometry


def test_full_covariance_kl_matches_torch_distribution():
    torch.manual_seed(11)
    a = torch.randn(3, 6, 6, dtype=torch.double)
    b = torch.randn(3, 6, 6, dtype=torch.double)
    la = torch.tril(a, diagonal=-1) + torch.diag_embed(torch.rand(3, 6, dtype=torch.double) + .5)
    lb = torch.tril(b, diagonal=-1) + torch.diag_embed(torch.rand(3, 6, dtype=torch.double) + .5)
    ma, mb = torch.randn(3, 6, dtype=torch.double), torch.randn(3, 6, dtype=torch.double)
    actual = full_covariance_kl(ma, la, mb, lb)
    expected = torch.distributions.kl_divergence(
        torch.distributions.MultivariateNormal(ma, scale_tril=la),
        torch.distributions.MultivariateNormal(mb, scale_tril=lb),
    )
    torch.testing.assert_close(actual, expected)


def test_forward_backward_marginals_match_enumeration():
    torch.manual_seed(12)
    b, t, k = 1, 4, 3
    init = torch.log_softmax(torch.randn(b, k, dtype=torch.double), -1)
    frame = torch.randn(b, t, k, dtype=torch.double)
    edge = torch.log_softmax(torch.randn(b, t - 1, k, k, dtype=torch.double), -1)
    lengths = torch.tensor([t])
    z = chain_log_partition_forward(init, frame, edge, lengths)
    paths = list(itertools.product(range(k), repeat=t))
    score = torch.stack([
        init[0, p[0]] + frame[0, 0, p[0]] + sum(
            edge[0, i, p[i], p[i + 1]] + frame[0, i + 1, p[i + 1]] for i in range(t - 1)
        ) for p in paths
    ])
    probs = torch.softmax(score, 0)
    gamma, xi = exact_edge_marginals(init, frame, edge, lengths)
    torch.testing.assert_close(z[0], torch.logsumexp(score, 0))
    for i in range(t):
        ref = torch.zeros(k, dtype=torch.double)
        for p, pr in zip(paths, probs): ref[p[i]] += pr
        torch.testing.assert_close(gamma[0, i], ref)
    for i in range(t - 1):
        ref = torch.zeros(k, k, dtype=torch.double)
        for p, pr in zip(paths, probs): ref[p[i], p[i + 1]] += pr
        torch.testing.assert_close(xi[0, i], ref)


def test_manuscript_posterior_finite_shapes_and_positive_ordered_scales():
    geo = load_support_geometry()
    mean = torch.tensor([geo[s]['mean'] for s in ('left', 'right')])
    covariance = torch.tensor([geo[s]['covariance'] for s in ('left', 'right')])
    model = ManuscriptContactPosterior(torch.zeros(15), torch.ones(15), mean, covariance)
    b, t = 2, 8
    ankle = torch.randn(b, t, 3) * .02
    toe = ankle + torch.tensor([.2, -.05, 0.]).view(1, 1, 3)
    lengths = torch.tensor([8, 6])
    sides = torch.tensor([0, 1])
    text = torch.randn(b, 512)
    weak = torch.zeros(b, t, dtype=torch.long)
    loss, details = model.posterior_terms(ankle, toe, lengths, sides, text, weak, geometry_draws=4)
    assert torch.isfinite(loss)
    assert details['q_mu'].shape == (b, 6)
    assert details['q_chol'].shape == (b, 6, 6)
    scales = model.scales()
    assert all(torch.isfinite(v).all() for v in scales.values())
    assert scales['air_height_mean'] > 0
    assert scales['free_speed_sd'] > scales['slide_speed_sd'] > scales['stick_speed_sd'] > 0
    loss.backward()
    assert model.geometry_encoder.mean_head.weight.grad is not None


def test_weak_path_log_prob_pairs_paths_with_their_own_batch_potentials():
    geo = load_support_geometry()
    mean = torch.tensor([geo[s]['mean'] for s in ('left', 'right')])
    covariance = torch.tensor([geo[s]['covariance'] for s in ('left', 'right')])
    model = ManuscriptContactPosterior(torch.zeros(15), torch.ones(15), mean, covariance)
    torch.manual_seed(91)
    batch, frames, states = 3, 5, 7
    init = torch.log_softmax(torch.randn(batch, states), -1)
    frame = torch.randn(batch, frames, states)
    edge = torch.log_softmax(torch.randn(batch, frames - 1, states, states), -1)
    edge_ll = torch.randn(batch, frames - 1, states, states)
    path = torch.randint(states, (batch, frames))
    lengths = torch.tensor([5, 3, 2])

    actual = model.path_log_prob(init, edge, frame, edge_ll, path, lengths)
    assert actual.shape == (batch,)
    expected = []
    for b in range(batch):
        score = init[b, path[b, 0]] + frame[b, 0, path[b, 0]]
        for t in range(1, int(lengths[b])):
            score = score + edge[b, t - 1, path[b, t - 1], path[b, t]]
            score = score + edge_ll[b, t - 1, path[b, t - 1], path[b, t]]
            score = score + frame[b, t, path[b, t]]
        expected.append(score)
    torch.testing.assert_close(actual, torch.stack(expected))


def test_geometry_population_starts_at_anatomical_gaussians_and_is_text_conditioned():
    geo = load_support_geometry()
    mean = torch.tensor([geo[s]['mean'] for s in ('left', 'right')])
    covariance = torch.tensor([geo[s]['covariance'] for s in ('left', 'right')])
    model = ManuscriptContactPosterior(torch.zeros(15), torch.ones(15), mean, covariance)
    text = torch.randn(2, 512)
    sides = torch.tensor([0, 1])
    mu, chol = model.geometry_population(text, sides)
    torch.testing.assert_close(mu, mean[sides])
    torch.testing.assert_close(chol @ chol.transpose(-1, -2), covariance[sides], atol=1e-5, rtol=1e-4)
    with torch.no_grad():
        model.geometry_population.net[-1].bias[0] = 0.1
        # Even a strongly negative unconstrained raw diagonal remains positive after softplus.
        model.geometry_population.net[-1].bias[6] = -100.
    shifted_mu, shifted_chol = model.geometry_population(text, sides)
    assert not torch.equal(shifted_mu, mu)
    assert torch.all(torch.diagonal(shifted_chol, dim1=-2, dim2=-1) > 0)
    assert torch.isfinite(shifted_chol).all()


def test_ffbs_empirical_path_frequencies_match_exact_marginals():
    torch.manual_seed(13)
    init = torch.log_softmax(torch.tensor([[.2, -.1]], dtype=torch.double), -1)
    frame = torch.tensor([[[.1, -.2], [-.4, .3], [.2, -.1]]], dtype=torch.double)
    edge = torch.log_softmax(torch.tensor([[[[.4, -.1], [-.2, .3]],
                                             [[-.1, .5], [.3, -.2]]]], dtype=torch.double), -1)
    lengths = torch.tensor([3])
    gamma, xi = exact_edge_marginals(init, frame, edge, lengths)
    paths = ffbs_sample(init, frame, edge, lengths, 3000,
                        torch.Generator().manual_seed(991))
    empirical = torch.nn.functional.one_hot(paths, 2).double().mean(0)
    torch.testing.assert_close(empirical, gamma, atol=.025, rtol=0)
    for t in range(2):
        counts = torch.zeros(2, 2, dtype=torch.double)
        for a, b in paths[:, :, t:t+2].reshape(-1, 2).tolist(): counts[a, b] += 1
        torch.testing.assert_close(counts / (len(paths) * paths.shape[1]), xi[0, t], atol=.025, rtol=0)

