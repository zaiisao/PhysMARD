"""Multi-level latent support-height CRF on top of the frozen packaged foot-contact VAE.

Model (per motion, see latent_support_model.md for the full derivation):

  H  ⊂ C            a set of 1..K shared support heights, drawn from a finite candidate set C (0 is always in C)
  (s_t,u , k_t,u)   per-foot chain over the 7 original states x a reference-level index k into H
  y_t,u             support-point height of the state's support point (pad or tip), from the frozen geometry draw

  p(H)              = prod_{h in H} m(h) * exp(-lambda_K (|H| - 1))
                      m(0) = pi0 ;  m(h != 0) = (1 - pi0) * Delta / R      (one Delta-wide bin of a uniform over R metres)
  p(s_0, k_0)       = p_orig(s_0) / |H|
  p(s',k' | s,k)    = p_orig(s' | s) * kappa(k' | k, s, s')
  contact (s != 0)  : N(y - h_k ; 0, sigma_c)                       (original contact factor, mean moved to h_k)
  airborne, relative: N(y - h_k ; mu_air, sigma_air)                (airborne height above the unobserved reference level)
  airborne, absolute: N(y ; mu_air, sigma_air)                      (original absolute factor; baseline)
  angle and horizontal-motion factors: unchanged original factors (do not depend on k)

kappa: 'persistent' -> stay 1-eps_c / switch eps_c/(|H|-1) for contact->contact, stay 1-rho / switch rho/(|H|-1) when
       either endpoint is airborne;  'none' -> uniform 1/|H| every frame;  |H| = 1 -> 1.

Given H and one geometry draw, the two feet are independent chains and everything (log Z, marginals, pairwise
marginals) is exact forward-backward. H is marginalized exactly over the enumerated subsets of C. Geometry is handled
exactly as in production inference: per-draw posteriors are averaged over the fixed q(g|X) draws. The approximation
relative to the intended continuous model is the data-dependent finite candidate set C (plug-in level heights).
"""
from __future__ import annotations

import itertools
import math
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch
from torch.distributions import Normal
from torch.nn import functional as F

REPO = Path('/home/sogang/jaehoon/MARDM')
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from models.foot_contact_vae.inference import load_model, make_batch, predict_contacts  # noqa: E402
from models.foot_contact_vae.source.model import FPS, GEOMETRY_DIM, NUM_STATES, support_point_positions  # noqa: E402

AIR = 0
GEOMETRY_SAMPLES = 8          # same as the prior joint-CRF experiment (A0 metrics were computed with 8)
SEED = 95095


@dataclass(frozen=True)
class Config:
    name: str
    arm: str
    max_levels: int | None = 3       # None means every nonempty subset size is admissible
    persistence: str = 'persistent'   # 'persistent' | 'none'
    airborne: str = 'relative'        # 'relative' | 'absolute'
    contact_switch: float = 1e-4      # eps_c: P(level change) for a contact->contact step
    air_switch: float = 0.05          # rho: P(reference change) per step with an airborne endpoint
    canonical_mass: float = 0.5       # pi0
    elevated_range: float = 2.5       # R (m): uniform range for non-canonical levels, [-0.5, 2.0]
    bin_width: float = 0.03           # Delta (m): candidate resolution / cluster radius
    level_penalty: float = 2.0        # lambda_K (nats per extra level)
    max_candidates: int | None = 5   # None disables top-M candidate pruning
    fixed_levels: tuple | None = None  # fixed-floor mode: H is exactly this tuple, no candidates
    forced_candidates: tuple = ()     # diagnostic: extra candidate heights injected by hand (synthetic S6b only)


# ------------------------------------------------------------------------------------------------
# Frozen-model potentials
# ------------------------------------------------------------------------------------------------

@torch.no_grad()
def foot_potentials(model, joints, samples=GEOMETRY_SAMPLES, seed=SEED):
    """Original per-foot potentials for every geometry draw, split so the height factor can be replaced.

    Returns tensors with leading dim N = samples*2 (sample-major, then [left, right]), matching predict_contacts.
    """
    device = next(model.parameters()).device
    b = make_batch(joints, device)
    params = model.encode(b['ankle'], b['toe'], b['lengths'])
    gen = torch.Generator(device=device).manual_seed(int(seed))
    noise = torch.randn((samples, 2, GEOMETRY_DIM), generator=gen, device=device, dtype=b['ankle'].dtype)
    sides = b['sides']
    geom, _ = model.geometry_posterior.sample_and_kl(params, model.geometry_mean[sides], model.geometry_cov[sides], noise)
    mean_geom, _ = model.geometry_posterior.sample_and_kl(params, model.geometry_mean[sides], model.geometry_cov[sides],
                                                          torch.zeros_like(noise[:1]))
    rep = lambda v: v.unsqueeze(0).expand(samples, *v.shape).reshape(samples * 2, *v.shape[1:])
    ankle, toe, lengths = rep(b['ankle']), rep(b['toe']), rep(b['lengths'])
    t = ankle.shape[1]
    init, prior_edge = model.state_prior_log_potentials(lengths, t)
    em = model.foot_contact_emission
    frame, em_edge = em(ankle, toe, geom.reshape(-1, GEOMETRY_DIM), lengths)
    points = support_point_positions(ankle, toe, geom.reshape(-1, GEOMETRY_DIM))
    height = points[..., 1][..., em.support_point]                                     # [N,T,7]
    sd_c, sd_a = F.softplus(em.raw_contact_sd), F.softplus(em.raw_air_sd)
    orig_height = torch.where(em.is_contact, Normal(0.0, sd_c).log_prob(height),
                              Normal(em.air_mean, sd_a).log_prob(height))
    mean_points = support_point_positions(b['ankle'], b['toe'], mean_geom.reshape(-1, GEOMETRY_DIM))  # [2,T,3,3]
    return dict(init=init.double(), edge=(prior_edge + em_edge).double(), angle=(frame - orig_height).double(),
                height=height.double(), frame_orig=frame.double(), sd_c=float(sd_c), sd_a=float(sd_a),
                mu_a=float(em.air_mean), samples=samples, frames=t, mean_points=mean_points.cpu().numpy())


# ------------------------------------------------------------------------------------------------
# Candidate support heights (label-free; from slow, persistent support-point observations)
# ------------------------------------------------------------------------------------------------

STATIONARY_SPEED = 0.15   # m/s, horizontal and vertical, of the lowest pad/tip point
MIN_RUN = 4               # frames (0.2 s) of continuous stationarity


def stationary_runs(mean_points):
    """Per foot, runs of frames where the lower of pad/tip is stationary; returns (foot, start, end, median height)."""
    runs = []
    for u in range(2):
        pts = mean_points[u][:, 1:3]                                   # pad, tip  [T,2,3]
        low = pts[np.arange(len(pts)), pts[..., 1].argmin(-1)]        # lowest of pad/tip per frame [T,3]
        vel = np.zeros_like(low)
        vel[1:] = np.diff(low, axis=0) * FPS
        vel[0] = vel[1] if len(vel) > 1 else 0
        still = (np.linalg.norm(vel[:, [0, 2]], axis=-1) < STATIONARY_SPEED) & (np.abs(vel[:, 1]) < STATIONARY_SPEED)
        t = 0
        while t < len(still):
            if still[t]:
                e = t
                while e + 1 < len(still) and still[e + 1]:
                    e += 1
                if e - t + 1 >= MIN_RUN:
                    runs.append((u, t, e + 1, float(np.median(low[t:e + 1, 1]))))
                t = e + 1
            else:
                t += 1
    return runs


def candidate_levels(mean_points, cfg):
    """C = {0} ∪ up to M cluster centres of stationary-run heights (frame-weighted), merged within Delta."""
    if cfg.fixed_levels is not None:
        return list(cfg.fixed_levels), []
    runs = stationary_runs(mean_points)
    clusters = []                                                       # [weighted sum, weight]
    for _, s, e, h in sorted(runs, key=lambda r: r[3]):
        w = e - s
        if clusters and abs(h - clusters[-1][0] / clusters[-1][1]) <= cfg.bin_width:
            clusters[-1][0] += w * h
            clusters[-1][1] += w
        else:
            clusters.append([w * h, w])
    cands = [(c[0] / c[1], c[1]) for c in clusters if abs(c[0] / c[1]) > cfg.bin_width / 2]
    cands = sorted(cands, key=lambda c: -c[1])
    if cfg.max_candidates is not None:
        cands = cands[:cfg.max_candidates]
    levels = [0.0] + sorted(c[0] for c in cands) + [float(h) for h in cfg.forced_candidates]
    return levels, runs


def hypotheses(levels, cfg):
    if cfg.fixed_levels is not None:
        return [tuple(range(len(levels)))]
    out = []
    kmax = len(levels) if cfg.max_levels is None else min(cfg.max_levels, len(levels))
    for k in range(1, kmax + 1):
        for H in itertools.combinations(range(len(levels)), k):
            # spacing prior: two levels of one hypothesis must be at least Delta apart (hard exclusion)
            if all(abs(levels[a] - levels[b]) >= cfg.bin_width for a, b in itertools.combinations(H, 2)):
                out.append(H)
    return out


def log_prior_H(levels, H, cfg):
    if cfg.fixed_levels is not None:
        return 0.0
    m = [math.log(cfg.canonical_mass) if levels[i] == 0.0
         else math.log((1 - cfg.canonical_mass) * cfg.bin_width / cfg.elevated_range) for i in H]
    return sum(m) - cfg.level_penalty * (len(H) - 1)


# ------------------------------------------------------------------------------------------------
# Augmented chain
# ------------------------------------------------------------------------------------------------

def level_kernel(kh, cfg, device):
    """log kappa[s, s', k, k'] with shape [7,7,kh,kh]."""
    if kh == 1:
        return torch.zeros(NUM_STATES, NUM_STATES, 1, 1, dtype=torch.float64, device=device)
    if cfg.persistence == 'none':
        return torch.full((NUM_STATES, NUM_STATES, kh, kh), -math.log(kh), dtype=torch.float64, device=device)
    eye = torch.eye(kh, dtype=torch.bool, device=device)
    def kern(p):
        stay = torch.tensor(math.log1p(-p), dtype=torch.float64, device=device)
        move = torch.tensor(math.log(p / (kh - 1)), dtype=torch.float64, device=device)
        return torch.where(eye, stay, move)
    contact = torch.arange(NUM_STATES, device=device) != AIR
    both = (contact[:, None] & contact[None, :])[..., None, None]
    return torch.where(both, kern(cfg.contact_switch), kern(cfg.air_switch))


def augmented_potentials(pot, heights, cfg):
    """init [N,7kh], frame [N,T,7kh], edge [N,T-1,7kh,7kh] for one hypothesis H with level heights `heights`."""
    kh = len(heights)
    dev = pot['height'].device
    h = torch.as_tensor(heights, dtype=torch.float64, device=dev)
    y = pot['height'][..., None]                                                    # [N,T,7,1]
    contact = Normal(0.0, pot['sd_c']).log_prob(y - h)                              # [N,T,7,kh]
    if cfg.airborne == 'relative':
        air = Normal(pot['mu_a'], pot['sd_a']).log_prob(y[:, :, AIR] - h)          # [N,T,kh]
    else:
        air = Normal(pot['mu_a'], pot['sd_a']).log_prob(y[:, :, AIR]).expand(-1, -1, kh)
    hs = contact.clone()
    hs[:, :, AIR] = air
    frame = (pot['angle'][..., None] + hs).reshape(*hs.shape[:2], NUM_STATES * kh)
    init = (pot['init'][..., None] - math.log(kh)).expand(-1, -1, kh).reshape(pot['init'].shape[0], -1)
    kern = level_kernel(kh, cfg, dev)
    edge = (pot['edge'][..., :, None, :, None] + kern.permute(0, 2, 1, 3)[None, None])
    edge = edge.reshape(*pot['edge'].shape[:2], NUM_STATES * kh, NUM_STATES * kh)
    return init, frame, edge


def forward_backward(init, frame, edge):
    """Exact log-space forward-backward. Returns log Z [N], marginals [N,T,S], summed pairwise marginals [N,S,S]."""
    n, t, s = frame.shape
    alpha = torch.empty_like(frame)
    alpha[:, 0] = init + frame[:, 0]
    for i in range(1, t):
        alpha[:, i] = torch.logsumexp(alpha[:, i - 1, :, None] + edge[:, i - 1], dim=1) + frame[:, i]
    log_z = torch.logsumexp(alpha[:, -1], -1)
    beta = torch.zeros_like(frame)
    for i in range(t - 2, -1, -1):
        beta[:, i] = torch.logsumexp(edge[:, i] + (frame[:, i + 1] + beta[:, i + 1])[:, None, :], dim=-1)
    gamma = torch.exp(alpha + beta - log_z[:, None, None])
    if t > 1:
        xi = torch.exp(alpha[:, :-1, :, None] + edge + (frame[:, 1:] + beta[:, 1:])[:, :, None, :]
                       - log_z[:, None, None, None]).sum(1)
    else:
        xi = torch.zeros(n, s, s, dtype=frame.dtype, device=frame.device)
    return log_z, gamma, xi


# ------------------------------------------------------------------------------------------------
# Full inference for one motion and one configuration
# ------------------------------------------------------------------------------------------------

ELEVATED = 0.05   # m: a level with |h| >= 5 cm is reported as "non-canonical" in diagnostics


def infer(pot, cfg):
    levels, runs = candidate_levels(pot['mean_points'], cfg)
    hyps = hypotheses(levels, cfg)
    S, T, C = pot['samples'], pot['frames'], len(levels)
    dev = pot['height'].device
    log_w = {}                                     # H -> [S] normalized log p(H) + log Z_L + log Z_R per draw
    # Normalize the existing complexity-weighted set prior over this arm's admissible hypothesis space.
    prior_score = torch.as_tensor([log_prior_H(levels, H, cfg) for H in hyps], dtype=torch.float64, device=dev)
    prior_score = prior_score - torch.logsumexp(prior_score, dim=0)
    prior_by_h = {H: prior_score[i] for i, H in enumerate(hyps)}
    per_h = {}
    for kh in sorted({len(H) for H in hyps}):      # hypotheses of equal size share one batched forward-backward
        group = [H for H in hyps if len(H) == kh]
        pots = [augmented_potentials(pot, [levels[i] for i in H], cfg) for H in group]
        log_z, gamma, xi = forward_backward(*(torch.cat(p, 0) for p in zip(*pots)))
        n = 2 * S
        for g, H in enumerate(group):
            sl = slice(g * n, (g + 1) * n)
            log_w[H] = prior_by_h[H] + log_z[sl].reshape(S, 2).sum(-1)
            per_h[H] = (gamma[sl].reshape(S, 2, T, NUM_STATES, kh), xi[sl].reshape(S, 2, NUM_STATES, kh, NUM_STATES, kh))
    per_h = [(H, *per_h[H]) for H in hyps]
    log_w = torch.stack([log_w[H] for H in hyps])  # [H,S]
    w = torch.softmax(log_w, dim=0)                # posterior over H, per geometry draw
    state_level = torch.zeros(2, T, NUM_STATES, C, dtype=torch.float64, device=dev)
    stats = dict(contact_switches=torch.zeros(2, device=dev, dtype=torch.float64),
                 any_switches=torch.zeros(2, device=dev, dtype=torch.float64),
                 landings=torch.zeros(2, C, device=dev, dtype=torch.float64),
                 diff_level_contact=torch.zeros(T, device=dev, dtype=torch.float64))
    contact = torch.arange(NUM_STATES, device=dev) != AIR
    for hi, (H, gamma, xi) in enumerate(per_h):
        wi = w[hi]                                                       # [S]
        idx = torch.as_tensor(H, device=dev)
        state_level[..., idx] += torch.einsum('s,suthk->uthk', wi, gamma) / S
        kh = len(H)
        if kh > 1:
            neq = ~torch.eye(kh, dtype=torch.bool, device=dev)
            both = contact[:, None] & contact[None, :]
            stats['contact_switches'] += torch.einsum('s,suakbl->u', wi, xi * (both[:, None, :, None] & neq[None, :, None, :])) / S
            stats['any_switches'] += torch.einsum('s,suakbl->u', wi, xi * neq[None, :, None, :]) / S
            cl = gamma[..., 1:, :].sum(3)                                 # [S,2,T,kh] P(contact at level k)
            same = (cl[:, 0] * cl[:, 1]).sum(-1)
            diff = cl[:, 0].sum(-1) * cl[:, 1].sum(-1) - same            # P(both in contact, different levels)
            stats['diff_level_contact'] += torch.einsum('s,st->t', wi, diff) / S
        land = xi[:, :, AIR, :, 1:, :].sum((2, 3))                       # [S,2,kh] expected air->contact onto level k
        stats['landings'][:, idx] += torch.einsum('s,suk->uk', wi, land) / S
    post_H = w.mean(1)
    sl = state_level.cpu().numpy()
    out = dict(levels=np.asarray(levels), hyps=hyps, post_H=post_H.cpu().numpy(), runs=runs,
               state=sl.sum(-1), state_level=sl, log_w=log_w.cpu().numpy(),
               **{k: v.cpu().numpy() for k, v in stats.items()})
    return out


def summarize_levels(res, frames):
    """Sequence-level support-level diagnostics from an infer() result."""
    lv = res['levels']
    contact_mass = res['state_level'][:, :, 1:, :].sum((0, 1, 2))            # expected contact foot-frames per level
    active = contact_mass >= 3.0
    elevated = np.abs(lv) >= ELEVATED
    p_air = res['state'][..., AIR]
    nonc_contact = res['state_level'][:, :, 1:, :][..., elevated].sum((-1, -2))   # [2,T]
    map_h = res['hyps'][int(np.argmax(res['post_H']))]
    exp_size = float(sum(p * len(h) for p, h in zip(res['post_H'], res['hyps'])))
    land = res['landings'].sum(0)
    seconds = max(frames - 1, 1) / FPS
    return dict(
        n_candidates=len(lv), candidate_heights_cm=' '.join(f'{100 * h:.1f}' for h in lv),
        map_levels_cm=' '.join(f'{100 * lv[i]:.1f}' for i in map_h), p_map_H=float(res['post_H'].max()),
        expected_num_levels=exp_size, num_active_levels=int(active.sum()),
        active_levels_cm=' '.join(f'{100 * h:.1f}' for h in lv[active]),
        active_noncanonical_levels=int((active & elevated).sum()),
        contact_frames_per_level=' '.join(f'{m:.1f}' for m in contact_mass),
        expected_landings=float(land.sum()),
        landings_per_active_level=float(land[active].sum() / max(active.sum(), 1)),
        levels_reused=int(((land >= 2) & active).sum()),
        contact_level_switches_per_s=float(res['contact_switches'].sum() / seconds),
        any_level_switches_per_s=float(res['any_switches'].sum() / seconds),
        diff_level_simultaneous_contact_frac=float(res['diff_level_contact'].mean()),
        noncanonical_contact_frac=float(nonc_contact.mean()),
        bilateral_air_frac=float((p_air[0] * p_air[1]).mean()),
        mean_p_air=float(p_air.mean()))


# ------------------------------------------------------------------------------------------------
# Configurations
# ------------------------------------------------------------------------------------------------

BASE = Config(name='A3_persistent_K3', arm='A3')
PRIMARY = [
    Config(name='A0_fixed_floor', arm='A0', fixed_levels=(0.0,), max_levels=1),
    replace(BASE, name='A1_single_latent_height', arm='A1', max_levels=1),
    replace(BASE, name='A2_nonpersistent_K3', arm='A2', persistence='none'),
    BASE,
    replace(BASE, name='A4_strong_complexity_K3', arm='A4', level_penalty=8.0, canonical_mass=0.9),
]
SECONDARY = [
    replace(BASE, name='A3_absolute_airborne_K3', arm='A3-abs', airborne='absolute'),
    replace(BASE, name='A3_persistent_K2', arm='A3-K', max_levels=2),
    replace(BASE, name='A3_persistent_K5', arm='A3-K', max_levels=5),
    replace(BASE, name='A3_lambda0', arm='A3-prior', level_penalty=0.0),
    replace(BASE, name='A3_lambda4', arm='A3-prior', level_penalty=4.0),
    replace(BASE, name='A3_pi0_0.2', arm='A3-prior', canonical_mass=0.2),
    replace(BASE, name='A3_range_10m', arm='A3-prior', elevated_range=10.0),
    replace(BASE, name='A3_candidates3', arm='A3-cand', max_candidates=3),
    replace(BASE, name='A3_candidates8', arm='A3-cand', max_candidates=8),
    replace(BASE, name='A3_binwidth5cm', arm='A3-cand', bin_width=0.05),
    replace(BASE, name='A3_contact_switch1e-2', arm='A3-persist', contact_switch=1e-2),
    replace(BASE, name='A1_absolute_airborne', arm='A1-abs', max_levels=1, airborne='absolute'),
]
CONFIGS = PRIMARY + SECONDARY
