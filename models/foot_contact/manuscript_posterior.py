"""Authoritative-manuscript fixed-floor contact posterior and text-conditioned prior.

This is intentionally separate from the recovered B6 teacher.  It implements the
seven-state single-floor model used for Scheme 2 posterior fitting and Eq. (129)
deployment-prior distillation.
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.distributions import Normal

from .source.model import (
    FPS, GEOMETRY_DIM, NUM_STATES, FootState, SupportPoint,
    chain_log_partition_forward, chain_marginals, foot_frame,
    support_point_positions, flat_ankle_to_toe_angle,
)


def _sinusoidal_positions(length: int, width: int, device, dtype):
    pos = torch.arange(length, device=device, dtype=dtype)[:, None]
    scale = torch.exp(torch.arange(0, width, 2, device=device, dtype=dtype) * (-math.log(10000.0) / width))
    out = torch.zeros(length, width, device=device, dtype=dtype)
    out[:, 0::2] = torch.sin(pos * scale)
    out[:, 1::2] = torch.cos(pos * scale[:out[:, 1::2].shape[-1]])
    return out


def full_covariance_kl(q_mu, q_chol, p_mu, p_chol):
    """KL[N(q_mu,q_chol q_chol'), N(p_mu,p_chol p_chol')] per batch item."""
    d = q_mu.shape[-1]
    whitened = torch.linalg.solve_triangular(p_chol, q_chol, upper=False)
    delta = torch.linalg.solve_triangular(p_chol, (q_mu - p_mu).unsqueeze(-1), upper=False).squeeze(-1)
    trace = whitened.square().sum(dim=(-2, -1))
    logdet_q = 2.0 * torch.log(torch.diagonal(q_chol, dim1=-2, dim2=-1)).sum(-1)
    logdet_p = 2.0 * torch.log(torch.diagonal(p_chol, dim1=-2, dim2=-1)).sum(-1)
    return 0.5 * (trace + delta.square().sum(-1) - d + logdet_p - logdet_q)


class GeometryEncoder(nn.Module):
    """Shared four-layer full-covariance geometry posterior from Eq. (82), Sec. 8.3."""
    def __init__(self, feature_mean, feature_sd, anatomical_mean, anatomical_covariance,
                 hidden=256, heads=8, layers=4, max_frames=196):
        super().__init__()
        self.register_buffer('feature_mean', torch.as_tensor(feature_mean, dtype=torch.float32))
        self.register_buffer('feature_sd', torch.as_tensor(feature_sd, dtype=torch.float32).clamp_min(1e-5))
        self.register_buffer('anatomical_mean', torch.as_tensor(anatomical_mean, dtype=torch.float32))
        self.register_buffer('anatomical_chol', torch.linalg.cholesky(
            torch.as_tensor(anatomical_covariance, dtype=torch.float32) +
            1e-6 * torch.eye(6)[None]
        ))
        self.side_embedding = nn.Embedding(2, 2)
        self.input_projection = nn.Linear(17, hidden)
        block = nn.TransformerEncoderLayer(hidden, heads, dim_feedforward=1024, batch_first=True,
                                           norm_first=True, activation='gelu', dropout=0.0)
        self.encoder = nn.TransformerEncoder(block, layers, enable_nested_tensor=False)
        self.mean_head = nn.Linear(hidden, GEOMETRY_DIM)
        self.chol_head = nn.Linear(hidden, GEOMETRY_DIM * (GEOMETRY_DIM + 1) // 2)
        self.max_frames = max_frames
        nn.init.zeros_(self.mean_head.weight); nn.init.zeros_(self.mean_head.bias)
        nn.init.zeros_(self.chol_head.weight); nn.init.zeros_(self.chol_head.bias)
        row, col = torch.tril_indices(GEOMETRY_DIM, GEOMETRY_DIM)
        diagonal_rows = row[row == col]
        # inverse-softplus(1) makes the initial posterior Cholesky identity.
        triangular_diagonal = diagonal_rows * (diagonal_rows + 3) // 2
        self.chol_head.bias.data[triangular_diagonal] = math.log(math.expm1(1.0 - 1e-4))

    def forward(self, ankle, toe, lengths, sides):
        d, n, _, pitch = foot_frame(ankle, toe)
        velocity = (ankle[:, 1:, :][..., [0, 2]] - ankle[:, :-1, :][..., [0, 2]]) * FPS
        velocity = torch.cat((velocity[:, :1], velocity), dim=1)
        features = torch.cat((ankle, toe, d, n, pitch, velocity), dim=-1)
        features = (features - self.feature_mean) / self.feature_sd
        side = self.side_embedding(sides)[:, None].expand(-1, features.shape[1], -1)
        h = self.input_projection(torch.cat((features, side), dim=-1))
        h = h + _sinusoidal_positions(h.shape[1], h.shape[2], h.device, h.dtype)[None]
        padding = torch.arange(h.shape[1], device=h.device)[None] >= lengths[:, None]
        h = self.encoder(h, src_key_padding_mask=padding)
        pooled = (h * (~padding)[..., None]).sum(1) / lengths[:, None].clamp_min(1)
        mu = self.mean_head(pooled)
        raw = self.chol_head(pooled)
        row, col = torch.tril_indices(GEOMETRY_DIM, GEOMETRY_DIM, device=h.device)
        diag = row == col
        values = torch.where(diag, F.softplus(raw) + 1e-4, raw)
        chol = h.new_zeros((len(h), GEOMETRY_DIM, GEOMETRY_DIM))
        chol[:, row, col] = values
        mu = self.anatomical_mean[sides] + torch.matmul(self.anatomical_chol[sides], mu.unsqueeze(-1)).squeeze(-1)
        chol = torch.matmul(self.anatomical_chol[sides], chol)
        return mu, chol


class TextGeometryPopulation(nn.Module):
    """Text-conditioned Gaussian geometry population, initialized to anatomical Gaussians."""
    def __init__(self, anatomical_mean, anatomical_covariance, text_dim=512, hidden=256):
        super().__init__()
        mean = torch.as_tensor(anatomical_mean, dtype=torch.float32)
        cov = torch.as_tensor(anatomical_covariance, dtype=torch.float32)
        self.register_buffer('anatomical_mean', mean)
        self.register_buffer('anatomical_chol', torch.linalg.cholesky(cov + 1e-6 * torch.eye(6)))
        self.net = nn.Sequential(nn.Linear(text_dim, hidden), nn.GELU(), nn.Linear(hidden, 2 * (6 + 21)))
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)
        self._rows, self._cols = torch.tril_indices(6, 6)
        diagonal_rows = self._rows[self._rows == self._cols]
        diagonal_positions = diagonal_rows * (diagonal_rows + 3) // 2
        inverse_softplus_one = math.log(math.expm1(1.0 - 1e-4))
        with torch.no_grad():
            for side in range(2):
                offset = side * 27 + 6
                self.net[-1].bias[offset + diagonal_positions] = inverse_softplus_one

    def forward(self, text, sides):
        raw = self.net(text)
        raw = raw.view(-1, 2, 27)[torch.arange(len(text), device=text.device), sides]
        mu_delta, lower = raw[:, :6], raw[:, 6:]
        mu = self.anatomical_mean[sides] + mu_delta
        r, c = self._rows.to(text.device), self._cols.to(text.device)
        diag = r == c
        # Positive diagonal is structural, as required by Eq. (42); at zero output
        # it gives an identity relative Cholesky and reproduces the anatomical prior.
        vals = torch.where(diag, F.softplus(lower) + 1e-4, lower)
        eye = torch.eye(6, device=text.device, dtype=text.dtype).expand(len(text), -1, -1)
        rel = torch.zeros_like(eye); rel[:, r, c] = vals
        chol = self.anatomical_chol[sides] @ rel
        return mu, chol


class ContactMarkovPrior(nn.Module):
    """Text+geometry time-varying Markov prior of Eq. (127), shared across feet."""
    def __init__(self, text_dim=512, hidden=256, heads=8, layers=4, max_frames=196):
        super().__init__()
        self.geometry_projection = nn.Linear(6, hidden)
        self.text_projection = nn.Linear(text_dim, hidden)
        self.side_embedding = nn.Embedding(2, hidden)
        block = nn.TransformerEncoderLayer(hidden, heads, 1024, batch_first=True,
                                           norm_first=True, activation='gelu', dropout=0.0)
        self.encoder = nn.TransformerEncoder(block, layers, enable_nested_tensor=False)
        self.init_head = nn.Linear(hidden, 7)
        self.edge_head = nn.Linear(hidden, 49)
        self.max_frames = max_frames

    def forward(self, text, geometry, sides, frames):
        h = self.text_projection(text) + self.geometry_projection(geometry) + self.side_embedding(sides)
        h = h[:, None].expand(-1, frames, -1)
        h = self.encoder(h + _sinusoidal_positions(frames, h.shape[-1], h.device, h.dtype)[None])
        init_logits = self.init_head(h[:, 0])
        edge_logits = self.edge_head(h[:, 1:]).view(len(h), frames - 1, 7, 7)
        return F.log_softmax(init_logits, -1), F.log_softmax(edge_logits, -1)


class ManuscriptContactPosterior(nn.Module):
    """Fixed-floor normalized compatibility chain with Eq. (44)-(50) tolerances."""
    def __init__(self, feature_mean, feature_sd, anatomical_mean, anatomical_covariance, text_dim=512):
        super().__init__()
        self.geometry_encoder = GeometryEncoder(feature_mean, feature_sd, anatomical_mean, anatomical_covariance)
        self.geometry_population = TextGeometryPopulation(anatomical_mean, anatomical_covariance, text_dim)
        self.contact_prior = ContactMarkovPrior(text_dim)
        # Positive, ordered speed scales: free > slide > stick.
        self.raw_air_mean = nn.Parameter(torch.tensor(-2.25))
        self.raw_air_sd = nn.Parameter(torch.tensor(-2.8))
        self.raw_contact_sd = nn.Parameter(torch.tensor(-3.5))
        self.raw_flat_pitch_sd = nn.Parameter(torch.tensor(-2.0))
        self.other_pitch_mean = nn.Parameter(torch.tensor(-0.3))
        self.raw_other_pitch_sd = nn.Parameter(torch.tensor(-1.2))
        self.raw_stick_sd = nn.Parameter(torch.tensor(-3.0))
        self.raw_slide_increment = nn.Parameter(torch.tensor(-2.0))
        self.raw_free_increment = nn.Parameter(torch.tensor(-1.0))

    def scales(self):
        stick = F.softplus(self.raw_stick_sd) + 1e-4
        slide = stick + F.softplus(self.raw_slide_increment) + 1e-4
        free = slide + F.softplus(self.raw_free_increment) + 1e-4
        return {
            'air_height_mean': F.softplus(self.raw_air_mean) + 1e-4,
            'air_height_sd': F.softplus(self.raw_air_sd) + 1e-4,
            'contact_height_sd': F.softplus(self.raw_contact_sd) + 1e-4,
            'flat_pitch_sd': F.softplus(self.raw_flat_pitch_sd) + 1e-4,
            'other_pitch_mean': self.other_pitch_mean,
            'other_pitch_sd': F.softplus(self.raw_other_pitch_sd) + 1e-4,
            'stick_speed_sd': stick, 'slide_speed_sd': slide, 'free_speed_sd': free,
        }

    def compatibility(self, ankle, toe, geometry, lengths):
        """Return normalized frame and edge observation log densities for a geometry draw."""
        b, t = ankle.shape[:2]
        points = support_point_positions(ankle, toe, geometry)
        _, _, _, pitch = foot_frame(ankle, toe)
        # states 0..4 use ball/pad; states 5..6 use toe tip
        support_ids = torch.tensor([1, 1, 1, 1, 1, 2, 2], device=ankle.device)
        heights = points[..., 1][:, :, support_ids]
        sc = self.scales()
        state = torch.arange(7, device=ankle.device)
        airborne = state == 0
        flat = (state == 1) | (state == 2)
        hdist_air = Normal(sc['air_height_mean'], sc['air_height_sd'])
        hdist_contact = Normal(0., sc['contact_height_sd'])
        hll = torch.where(airborne[None, None], hdist_air.log_prob(heights), hdist_contact.log_prob(heights))
        flat_target = flat_ankle_to_toe_angle(geometry)
        pflat = Normal(flat_target[:, None, None], sc['flat_pitch_sd']).log_prob(pitch)
        pother = Normal(sc['other_pitch_mean'], sc['other_pitch_sd']).log_prob(pitch)
        pll = torch.where(flat[None, None], pflat.expand(-1, -1, 7), pother.expand(-1, -1, 7))
        frame = hll + pll
        v = (points[:, 1:] - points[:, :-1])[..., [0, 2]] * FPS
        chosen_point = support_ids[None, None, :].expand(b, t - 1, -1)
        vi = torch.gather(v[:, :, None].expand(-1, -1, 7, -1, -1), 3,
                          chosen_point[..., None, None].expand(-1, -1, -1, 1, 2)).squeeze(3)
        # transition class determined by state pair: sticking self-transition, sliding
        # within same region pair, otherwise free. region state pairs are 1/2, 3/4, 5/6.
        prev = torch.arange(7, device=ankle.device)[:, None]
        cur = torch.arange(7, device=ankle.device)[None, :]
        groups = torch.tensor([0, 1, 1, 2, 2, 3, 3], device=ankle.device)
        same_group = groups[:, None] == groups[None, :]
        stick = (prev == cur) & (cur != 0)
        slide = same_group & ~stick & (cur != 0) & (prev != 0)
        sd = torch.where(stick, sc['stick_speed_sd'], torch.where(slide, sc['slide_speed_sd'], sc['free_speed_sd']))
        edge_ll = Normal(0., sd[None, None, :, :, None]).log_prob(vi[:, :, None]).sum(-1)
        # Zero first-frame velocity is represented by no edge term at t=1.
        frame = frame * (torch.arange(t, device=ankle.device)[None, :, None] < lengths[:, None, None])
        edge_ll = edge_ll * (torch.arange(t - 1, device=ankle.device)[None, :, None, None] + 1 < lengths[:, None, None, None])
        return frame, edge_ll

    def path_log_prob(self, init, edge, frame, edge_ll, path, lengths):
        batch = len(path)
        batch_index = torch.arange(batch, device=path.device)
        score = init.gather(-1, path[:, 0, None]).squeeze(-1) + frame[:, 0].gather(-1, path[:, 0, None]).squeeze(-1)
        for t in range(1, path.shape[1]):
            idx0, idx1 = path[:, t - 1], path[:, t]
            # Three paired batch indices must stay paired. Mixing a leading
            # slice with two advanced index vectors silently creates [B,B]
            # cross-example scores and corrupts the weak-path likelihood.
            add = (edge[batch_index, t - 1, idx0, idx1]
                   + edge_ll[batch_index, t - 1, idx0, idx1]
                   + frame[:, t].gather(-1, idx1[:, None]).squeeze(-1))
            score = score + add * (t < lengths)
        return score

    def posterior_terms(self, ankle, toe, lengths, sides, text, weak_path, geometry_draws=4,
                        omega_weak=10.0, generator=None):
        q_mu, q_chol = self.geometry_encoder(ankle, toe, lengths, sides)
        p_mu, p_chol = self.geometry_population(text, sides)
        noise = torch.randn(geometry_draws, len(lengths), 6, device=ankle.device, dtype=ankle.dtype,
                            generator=generator)
        geometry = q_mu[None] + torch.einsum('bij,nbj->nbi', q_chol, noise)
        kl = full_covariance_kl(q_mu, q_chol, p_mu, p_chol)
        logz, weak_logq = [], []
        for n in range(geometry_draws):
            frame, edge_ll = self.compatibility(ankle, toe, geometry[n], lengths)
            init, edge = self.contact_prior(text, geometry[n], sides, ankle.shape[1])
            z = chain_log_partition_forward(init, frame, edge + edge_ll, lengths)
            path_score = self.path_log_prob(init, edge, frame, edge_ll, weak_path, lengths)
            logz.append(z); weak_logq.append(path_score - z)
        logz = torch.stack(logz).mean(0)
        weak_logq = torch.stack(weak_logq).mean(0)
        neg_logz = -logz
        weak_nll = -weak_logq
        weighted_weak_nll = float(omega_weak) * weak_nll
        loss_terms = neg_logz + kl + weighted_weak_nll
        return loss_terms.mean(), {'neg_logz': neg_logz, 'geometry_kl': kl,
                             'weak_nll': weak_nll, 'weighted_weak_nll': weighted_weak_nll,
                             'loss_per_foot': loss_terms, 'omega_weak': float(omega_weak),
                             'q_mu': q_mu, 'q_chol': q_chol,
                             'p_mu': p_mu, 'p_chol': p_chol, 'geometry': geometry}


def weak_contact_states(ankle, toe, lengths, geometry_mean, h_threshold=.025, v_threshold=.12):
    """Sec. 8.3 heuristic states, using prior-mean geometry; never ground-truth labels."""
    with torch.no_grad():
        points = support_point_positions(ankle, toe, geometry_mean)
        b, t = ankle.shape[:2]
        heights = points[..., 1]
        vel = torch.zeros_like(points[..., [0, 2]])
        if t > 1:
            vel[:, 1:] = (points[:, 1:] - points[:, :-1])[..., [0, 2]] * FPS
            vel[:, 0] = vel[:, 1]
        speed = torch.linalg.vector_norm(vel, dim=-1)
        # both heel and ball within the floor band => flat; otherwise ball => forefoot;
        # otherwise toe tip => toe-tip; else airborne.
        heel = heights[..., 0].abs() < h_threshold
        ball = heights[..., 1].abs() < h_threshold
        tip = heights[..., 2].abs() < h_threshold
        region = torch.zeros((b, t), dtype=torch.long, device=ankle.device)
        region = torch.where(tip, torch.full_like(region, 5), region)
        region = torch.where(ball, torch.full_like(region, 3), region)
        region = torch.where(heel & ball, torch.full_like(region, 1), region)
        # use mean speed over the landmarks that define each region
        mean_speed = torch.where(region == 1, (speed[..., 0] + speed[..., 1]) / 2,
                      torch.where(region == 3, speed[..., 1], speed[..., 2]))
        stick = mean_speed < v_threshold
        states = torch.where(region == 1, torch.where(stick, 1, 2),
                 torch.where(region == 3, torch.where(stick, 3, 4),
                 torch.where(region == 5, torch.where(stick, 5, 6), 0)))
        valid = torch.arange(t, device=ankle.device)[None] < lengths[:, None]
        states = torch.where(valid, states, torch.zeros_like(states))
        return states


def exact_edge_marginals(init, frame, edge, lengths):
    """Forward/backward node and edge marginals for one chain per batch item."""
    gamma, forward = chain_marginals(init, frame, edge, lengths)
    b, t, k = frame.shape
    beta = frame.new_zeros((b, k))
    betas = [None] * t; betas[-1] = beta
    for i in range(t - 2, -1, -1):
        nxt = torch.logsumexp(edge[:, i] + frame[:, i + 1, None, :] + beta[:, None, :], dim=-1)
        beta = torch.where((lengths > i + 1)[:, None], nxt, torch.zeros_like(nxt))
        betas[i] = beta
    z = torch.logsumexp(forward[:, -1], -1)
    xi = []
    for i in range(t - 1):
        log_xi = forward[:, i, :, None] + edge[:, i] + frame[:, i + 1, None, :] + betas[i + 1][:, None, :] - z[:, None, None]
        p = log_xi.exp()
        p = torch.where((lengths > i + 1)[:, None, None], p, torch.zeros_like(p))
        xi.append(p)
    return gamma, torch.stack(xi, 1) if xi else frame.new_zeros((b, 0, k, k))


def ffbs_sample(init, frame, edge, lengths, sample_count, generator=None):
    """Exact forward-filter/backward-sample complete state paths from a chain posterior."""
    gamma, _ = exact_edge_marginals(init, frame, edge, lengths)
    b, t, k = frame.shape
    alpha = [init + frame[:, 0]]
    for i in range(1, t):
        next_alpha = torch.logsumexp(alpha[-1][:, :, None] + edge[:, i - 1], dim=1) + frame[:, i]
        alpha.append(torch.where((lengths > i)[:, None], next_alpha, alpha[-1]))
    alpha = torch.stack(alpha, dim=1)
    paths = torch.zeros(sample_count, b, t, dtype=torch.long, device=frame.device)
    last = (lengths - 1).clamp_min(0)
    for n in range(sample_count):
        for batch in range(b):
            end = int(last[batch])
            paths[n, batch, end] = torch.multinomial(
                gamma[batch, end], 1, generator=generator
            )
            for i in range(end - 1, -1, -1):
                nxt = paths[n, batch, i + 1]
                logits = alpha[batch, i] + edge[batch, i, :, nxt] + frame[batch, i + 1, nxt]
                paths[n, batch, i] = torch.multinomial(torch.softmax(logits, -1), 1, generator=generator)
            if end + 1 < t:
                paths[n, batch, end + 1:] = paths[n, batch, end]
    return paths
