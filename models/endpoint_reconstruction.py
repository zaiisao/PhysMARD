"""Endpoint physical reconstruction objective for direct-z0 MARDM.

Implements:
- Config A: Unchanged native direct-z0 MSE.
- Config B: Corrected conditional DDPM VLB (L_T + sum_{tau=2}^T L_{tau-1} + L_0).
- Config C: Config B + endpoint Gaussian velocity NLL.
- Config D: Config B + endpoint Gaussian anchor NLL.
"""
from __future__ import annotations

import hashlib
import math
import random
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from diffusions.diffusion.gaussian_diffusion import _extract_into_tensor, normal_kl
from models.MARDM import lengths_to_mask


def ffbs_sample_chain(
    init: torch.Tensor,
    frame: torch.Tensor,
    edge: torch.Tensor,
    lengths: torch.Tensor,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Exact forward-filter/backward-sample complete state paths from a chain posterior."""
    b, t, k = frame.shape
    alpha = [init + frame[:, 0]]
    for i in range(1, t):
        next_alpha = torch.logsumexp(alpha[-1][:, :, None] + edge[:, i - 1], dim=1) + frame[:, i]
        alpha.append(torch.where((lengths > i)[:, None], next_alpha, alpha[-1]))
    alpha_t = torch.stack(alpha, dim=1)

    paths = torch.zeros(b, t, dtype=torch.long, device=frame.device)
    last = (lengths - 1).clamp_min(0)
    for batch in range(b):
        end = int(last[batch])
        end_probs = torch.softmax(alpha_t[batch, end], dim=-1)
        paths[batch, end] = torch.multinomial(end_probs, 1, generator=generator)
        for i in range(end - 1, -1, -1):
            nxt = paths[batch, i + 1]
            logits = alpha_t[batch, i] + edge[batch, i, :, nxt] + frame[batch, i + 1, nxt]
            paths[batch, i] = torch.multinomial(torch.softmax(logits, dim=-1), 1, generator=generator)
        if end + 1 < t:
            paths[batch, end + 1 :] = paths[batch, end]
    return paths


# B6 contact states: 0=AIR, 1=FLAT_STICK, 2=FLAT_SLIDE, 3=FORE_STICK, 4=FORE_SLIDE, 5=TIP_STICK, 6=TIP_SLIDE
PAD_STICK_STATES = (1, 3)
TIP_STICK_STATES = (5,)
LEFT_ANKLE, RIGHT_ANKLE = 7, 8
LEFT_TOE, RIGHT_TOE = 10, 11


def recover_from_ric_torch(data: torch.Tensor) -> torch.Tensor:
    """Differentiable HumanML3D 67-dim (root + 21 RIC joints) -> [B, T, 22, 3] world joints."""
    rot = data[..., 0]
    ang = torch.zeros_like(rot)
    ang[..., 1:] = rot[..., :-1]
    ang = torch.cumsum(ang, dim=-1)

    quat = torch.zeros(data.shape[:-1] + (4,), dtype=data.dtype, device=data.device)
    quat[..., 0] = torch.cos(ang)
    quat[..., 2] = torch.sin(ang)

    root = torch.zeros(data.shape[:-1] + (3,), dtype=data.dtype, device=data.device)
    root[..., 1:, [0, 2]] = data[..., :-1, 1:3]

    def qrot(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        shape = v.shape
        qf = q.contiguous().view(-1, 4)
        vf = v.contiguous().view(-1, 3)
        qv = qf[:, 1:]
        uv = torch.cross(qv, vf, dim=1)
        uuv = torch.cross(qv, uv, dim=1)
        return (vf + 2.0 * (qf[:, :1] * uv + uuv)).view(shape)

    mask = torch.ones_like(quat)
    mask[..., 1:] = -1.0
    root = qrot(quat * mask, root)
    root = torch.cumsum(root, dim=-2)
    root[..., 1] = data[..., 3]

    pos = data[..., 4:67].view(data.shape[:-1] + (-1, 3))
    qi = quat.clone()
    qi[..., 1:] *= -1.0
    pos = qrot(qi[..., None, :].expand(pos.shape[:-1] + (4,)), pos)
    pos[..., 0] += root[..., 0:1]
    pos[..., 2] += root[..., 2:3]
    return torch.cat((root.unsqueeze(-2), pos), dim=-2)


def support_point_positions_torch(ankle: torch.Tensor, toe: torch.Tensor, geom: torch.Tensor) -> torch.Tensor:
    """Differentiable B6 support points [B, T, 3, 3] (heel, pad, toe_tip) from ankle/toe [B, T, 3] and geom [B, 6]."""
    diff = toe - ankle
    length = torch.linalg.norm(diff, dim=-1, keepdim=True).clamp_min(1e-6)
    along = diff / length
    up_world = torch.zeros_like(along)
    up_world[..., 1] = 1.0
    side = torch.cross(along, up_world, dim=-1)
    side_norm = torch.linalg.norm(side, dim=-1, keepdim=True)
    fallback = torch.zeros_like(side)
    fallback[..., 0] = 1.0
    side = torch.where(side_norm > 1e-6, side / side_norm.clamp_min(1e-6), fallback)
    up_perp = torch.cross(side, along, dim=-1)

    coeff = geom.view(-1, 1, 3, 2)
    offset = coeff[..., 0:1] * along[:, :, None] + coeff[..., 1:2] * up_perp[:, :, None]
    return ankle[:, :, None] + length[:, :, None] * offset


def compute_ddpm_vlb_terms(
    diffusion,
    x_start: torch.Tensor,
    x_t: torch.Tensor,
    pred_xstart: torch.Tensor,
    t: torch.Tensor,
    sigma0_sq: Optional[float] = None,
) -> Dict[str, torch.Tensor]:
    """Compute exact DDPM VLB components in nats (summed over latent channel dim D) per token.

    Args:
        diffusion: SpacedDiffusion / GaussianDiffusion with FIXED_SMALL and START_X.
        x_start: Clean target latents [N, D].
        x_t: Noisy latents at timestep t [N, D].
        pred_xstart: Model prediction of x_0 [N, D].
        t: Integer timesteps [N] in {0, ..., T-1} (1-based tau = t + 1).
        sigma0_sq: Positive endpoint variance; defaults to posterior_variance[1].
    """
    D = x_start.shape[-1]
    if sigma0_sq is None:
        sigma0_sq = float(diffusion.posterior_variance[1])
    assert sigma0_sq > 0.0, "Endpoint variance sigma0_sq must be strictly positive."

    # 1. Prior term L_T = KL(q(x_{T-1} | x_0) || N(0, I))
    t_last = torch.full_like(t, diffusion.num_timesteps - 1)
    mean_T, _, log_var_T = diffusion.q_mean_variance(x_start, t_last)
    kl_prior = 0.5 * (mean_T.pow(2) + torch.exp(log_var_T) - 1.0 - log_var_T).sum(dim=-1)

    # 2. Intermediate reverse-transition KL for t >= 1 (tau >= 2), using FIXED_SMALL variance
    true_mean, _, true_log_var = diffusion.q_posterior_mean_variance(x_start=x_start, x_t=x_t, t=t)
    model_mean, _, _ = diffusion.q_posterior_mean_variance(x_start=pred_xstart, x_t=x_t, t=t)
    # Clip t=0 index safely for log_var extraction (masked out for t==0 below)
    t_safe = torch.clamp(t, min=1)
    safe_log_var = _extract_into_tensor(diffusion.posterior_log_variance_clipped, t_safe, x_start.shape)
    kl_inter = normal_kl(true_mean, safe_log_var, model_mean, safe_log_var).sum(dim=-1)

    # 3. Continuous Gaussian endpoint reconstruction NLL L_0 at t == 0 (tau == 1)
    sq_err_0 = (x_start - pred_xstart).pow(2).sum(dim=-1)
    nll_0 = sq_err_0 / (2.0 * sigma0_sq) + 0.5 * D * math.log(2.0 * math.pi * sigma0_sq)

    is_endpoint = (t == 0)
    step_nll = torch.where(is_endpoint, nll_0, kl_inter)
    return {
        "L_T": kl_prior,
        "L_inter": kl_inter,
        "L_0": nll_0,
        "step_nll": step_nll,
        "sigma0_sq": torch.tensor(sigma0_sq, dtype=x_start.dtype, device=x_start.device),
    }


def velocity_residual(p_horiz: torch.Tensor) -> torch.Tensor:
    """R_{Delta,k} = sum_{t > t_k} ||p_t - p_{t-1}||^2 for p_horiz [n_k, 2]."""
    if p_horiz.shape[0] <= 1:
        return p_horiz.new_zeros(())
    diffs = p_horiz[1:] - p_horiz[:-1]
    return (diffs * diffs).sum()


def anchor_residual(p_horiz: torch.Tensor) -> torch.Tensor:
    """R_{a,k} = sum_{t in I_k} ||p_t - mean(p)||^2 for p_horiz [n_k, 2]."""
    if p_horiz.shape[0] <= 1:
        return p_horiz.new_zeros(())
    centered = p_horiz - p_horiz.mean(dim=0, keepdim=True)
    return (centered * centered).sum()


def support_height_residual(p_3d: torch.Tensor, target_height: float = 0.0) -> torch.Tensor:
    """Explicit target-environment support-height residual R_{h,k} = sum_t (p_{t,y} - target_height)^2 (m^2)."""
    if p_3d.shape[0] == 0:
        return p_3d.new_zeros(())
    return torch.sum((p_3d[..., 1] - float(target_height)) ** 2)


@torch.no_grad()
def nonpenetration_diagnostics(
    p_3d: torch.Tensor,
    joints: Optional[torch.Tensor] = None,
    floor_height: float = 0.0,
) -> Dict[str, float]:
    """Compute support-point and optional joint-center penetration / floating diagnostics."""
    pen_m = torch.clamp(float(floor_height) - p_3d[..., 1], min=0.0)
    flt_m = torch.clamp(p_3d[..., 1] - float(floor_height), min=0.0)
    out = {
        "support_pen_mean_mm": float(pen_m.mean().item() * 1000.0) if pen_m.numel() else 0.0,
        "support_pen_max_mm": float(pen_m.max().item() * 1000.0) if pen_m.numel() else 0.0,
        "support_pen_gt1mm": float((pen_m > 1e-3).float().mean().item()) if pen_m.numel() else 0.0,
        "support_pen_gt5mm": float((pen_m > 5e-3).float().mean().item()) if pen_m.numel() else 0.0,
        "support_float_mean_mm": float(flt_m.mean().item() * 1000.0) if flt_m.numel() else 0.0,
        "support_height_rss_m2": float(support_height_residual(p_3d, floor_height).item()),
    }
    if joints is not None:
        j_pen_all = torch.clamp(float(floor_height) - joints[..., 1], min=0.0)
        j_pen_foot = torch.clamp(float(floor_height) - joints[..., [LEFT_ANKLE, RIGHT_ANKLE, LEFT_TOE, RIGHT_TOE], 1], min=0.0)
        out["joint_all_pen_gt1mm"] = float((j_pen_all > 1e-3).float().mean().item())
        out["joint_foot_pen_gt1mm"] = float((j_pen_foot > 1e-3).float().mean().item())
        out["joint_foot_pen_mean_mm"] = float(j_pen_foot.mean().item() * 1000.0)
    return out


def gaussian_episode_nll(residual: torch.Tensor, n_k: int, sigma2: float) -> torch.Tensor:
    """Normalized Gaussian NLL: R_k / (2*sigma^2) + (n_k - 1)*log(2*pi*sigma^2). Zero for n_k <= 1."""
    if n_k <= 1:
        return residual.new_zeros(())
    return residual / (2.0 * sigma2) + (n_k - 1) * math.log(2.0 * math.pi * sigma2)


def calibrate_sigma2(residuals: Sequence[float], n_frames_list: Sequence[int]) -> float:
    """Training-data-only MLE: sigma^2 = sum_k R_k / (2 * sum_k (n_k - 1))."""
    num = float(sum(residuals))
    den = 2.0 * float(sum(max(n - 1, 0) for n in n_frames_list))
    if den <= 0.0:
        raise ValueError("No multi-frame episodes available for variance calibration.")
    return num / den


def episodes_from_coherent_path(state_path: np.ndarray, level_path: np.ndarray) -> List[Tuple[int, int, int]]:
    """Extract sticking episodes (landmark_idx, start, end_exclusive) from a coherent joint (state, level) path.

    landmark_idx: 1 for PAD (flat/forefoot stick: states 1, 3), 2 for TOE_TIP (tip stick: state 5).
    Releases whenever sliding (2, 4, 6), airborne (0), landmark changes, or support level changes.
    """
    T = len(state_path)
    episodes: List[Tuple[int, int, int]] = []
    cur_lm = 0
    cur_lv = -1
    start = 0
    for t in range(T):
        s = int(state_path[t])
        lv = int(level_path[t])
        lm = 1 if s in PAD_STICK_STATES else (2 if s in TIP_STICK_STATES else 0)
        if lm == 0:
            if cur_lm != 0:
                episodes.append((cur_lm, start, t))
                cur_lm = 0
        else:
            if cur_lm == 0:
                cur_lm, cur_lv, start = lm, lv, t
            elif lm != cur_lm or lv != cur_lv:
                episodes.append((cur_lm, start, t))
                cur_lm, cur_lv, start = lm, lv, t
    if cur_lm != 0:
        episodes.append((cur_lm, start, T))
    return episodes


@torch.no_grad()
def infer_coherent_b6_supervision(
    b6_model,
    ui_module,
    joints_clean: np.ndarray,
    cfg,
    seed: int = 0,
) -> Dict[str, object]:
    """Sample one coherent B6 geometry draw, hypothesis, and joint (state, level) trajectory via FFBS."""
    pot = ui_module.foot_potentials(b6_model, joints_clean, samples=1, seed=seed)
    levels, _ = ui_module.candidate_levels(pot["mean_points"], cfg)
    hyps = ui_module.hypotheses(levels, cfg)
    S, T, _ = pot["samples"], pot["frames"], len(levels)
    dev = pot["height"].device

    prior_score = torch.as_tensor([ui_module.log_prior_H(levels, H, cfg) for H in hyps], dtype=torch.float64, device=dev)
    prior_score = prior_score - torch.logsumexp(prior_score, dim=0)

    log_w = []
    aug_pots = []
    for i, H in enumerate(hyps):
        init_h, frame_h, edge_h = ui_module.augmented_potentials(pot, [levels[j] for j in H], cfg)
        log_z, _, _ = ui_module.forward_backward(init_h, frame_h, edge_h)
        log_w.append(prior_score[i] + log_z.sum())
        aug_pots.append((H, init_h, frame_h, edge_h))

    w_h = torch.softmax(torch.stack(log_w), dim=0)
    # Sample geometry with exact same generator seed as ui_module.foot_potentials(..., samples=1, seed=seed)
    geom_gen = torch.Generator(device=dev).manual_seed(int(seed))
    b = ui_module.make_batch(joints_clean, dev)
    params = b6_model.encode(b["ankle"], b["toe"], b["lengths"])
    sides = b["sides"]
    noise = torch.randn((1, 2, 6), generator=geom_gen, device=dev, dtype=b["ankle"].dtype)
    geom, _ = b6_model.geometry_posterior.sample_and_kl(
        params, b6_model.geometry_mean[sides], b6_model.geometry_cov[sides], noise
    )

    path_gen = torch.Generator(device=dev).manual_seed(int(seed) + 1)
    h_idx = int(torch.multinomial(w_h, 1, generator=path_gen).item())
    H, init_h, frame_h, edge_h = aug_pots[h_idx]
    kh = len(H)
    K = 7 * kh

    # Flatten (state, level) into K = 7 * kh states for exact FFBS sampling
    init_flat = init_h.reshape(2, K)
    frame_flat = frame_h.reshape(2, T, K)
    edge_flat = edge_h.reshape(2, T - 1, K, K)
    lengths = torch.tensor([T, T], dtype=torch.long, device=dev)
    flat_paths = ffbs_sample_chain(init_flat, frame_flat, edge_flat, lengths, generator=path_gen).cpu().numpy()

    side_episodes = []
    for side in range(2):
        st_path = flat_paths[side] // kh
        lv_idx_path = flat_paths[side] % kh
        lv_path = np.asarray([H[j] for j in lv_idx_path], dtype=np.int64)
        side_episodes.append(episodes_from_coherent_path(st_path, lv_path))

    return {
        "episodes_left": side_episodes[0],
        "episodes_right": side_episodes[1],
        "geom": geom.squeeze(0).detach(),  # [2, 6]
    }


class EndpointPhysicalObjective(nn.Module):
    """Unified objective supporting Configurations A, B, C, D."""

    def __init__(
        self,
        mardm: nn.Module,
        ae: Optional[nn.Module] = None,
        train_mean: Optional[torch.Tensor] = None,
        train_std: Optional[torch.Tensor] = None,
        mode: str = "B",
        sigma0_sq: Optional[float] = None,
        sigma_vel_sq: float = 1e-4,
        sigma_anc_sq: float = 1e-4,
        lambda_anchor: float = 1.0,
        endpoint_subset_size: int = 8,
        norm_scale: float = 10240.0,
        vel_duration_mode: str = "pooled",
    ):
        super().__init__()
        assert mode in ("A", "B", "C", "D")
        assert vel_duration_mode in ("pooled", "inverse_duration")
        self.mardm = mardm
        self.ae = ae
        self.mode = mode
        self.sigma0_sq = sigma0_sq
        self.sigma_vel_sq = float(sigma_vel_sq)
        self.sigma_anc_sq = float(sigma_anc_sq)
        self.lambda_anchor = float(lambda_anchor)
        self.endpoint_subset_size = int(endpoint_subset_size)
        self.norm_scale = float(norm_scale)
        self.vel_duration_mode = vel_duration_mode
        if train_mean is not None:
            self.register_buffer("train_mean", train_mean.float())
        if train_std is not None:
            self.register_buffer("train_std", train_std.float())

        if self.ae is not None:
            self.ae.eval()
            for p in self.ae.parameters():
                p.requires_grad_(False)

    def forward(
        self,
        latents: torch.Tensor,
        y,
        m_lens: torch.Tensor,
        supervision: Optional[List[Dict[str, object]]] = None,
        t_seq: Optional[torch.Tensor] = None,
        noise_seq: Optional[torch.Tensor] = None,
        timestep_probs: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        if self.mode == "A":
            loss_a = self.mardm.forward_loss(latents, y, m_lens)
            return loss_a, {"loss": loss_a.detach()}

        # B, C, D: Coherent sequence-level masking and timestep sampling
        latents_bld = latents.permute(0, 2, 1)
        b, l, d = latents_bld.shape
        device = latents_bld.device
        diff = self.mardm.DiffMLPs.train_diffusion
        T = diff.num_timesteps

        non_pad_mask = lengths_to_mask(m_lens, l)
        latents_bld = torch.where(non_pad_mask.unsqueeze(-1), latents_bld, torch.zeros_like(latents_bld))
        target = latents_bld.clone().detach()
        inp = latents_bld.clone()

        force_mask = False
        if self.mardm.cond_mode == "text":
            with torch.no_grad():
                cond_vector = self.mardm.encode_text(y)
        elif self.mardm.cond_mode == "action":
            cond_vector = self.mardm.enc_action(y).to(device).float()
        else:
            cond_vector = torch.zeros(b, self.mardm.latent_dim, device=device)
            force_mask = True

        # Outer MAR masking (exact same schedule as MARDM.forward_loss)
        from models.MARDM import cosine_schedule, get_mask_subset_prob, uniform
        rand_time = uniform((b,), device=device)
        rand_mask_probs = cosine_schedule(rand_time)
        num_masked = (l * rand_mask_probs).round().clamp(min=1)
        batch_randperm = torch.rand((b, l), device=device).argsort(dim=-1)
        mask = (batch_randperm < num_masked.unsqueeze(-1)) & non_pad_mask
        mask_rlatents = get_mask_subset_prob(mask, 0.1)
        inp = torch.where(mask_rlatents.unsqueeze(-1), torch.randn_like(inp), inp)
        mask_mlatents = get_mask_subset_prob(mask & ~mask_rlatents, 0.88)
        inp = torch.where(mask_mlatents.unsqueeze(-1), self.mardm.mask_latent.repeat(b, l, 1), inp)

        z_cond = self.mardm.forward(inp, cond_vector, ~non_pad_mask, force_mask)

        if t_seq is None:
            k_ep = min(self.endpoint_subset_size, b)
            if k_ep > 0 and k_ep < b:
                perm_b = torch.randperm(b, device=device)
                ep_sel = perm_b[:k_ep]
                inter_sel = perm_b[k_ep:]
                t_seq = torch.empty((b,), dtype=torch.long, device=device)
                t_seq[ep_sel] = 0
                t_seq[inter_sel] = torch.randint(1, T, (b - k_ep,), device=device)
                mc_weight = torch.empty((b,), dtype=latents_bld.dtype, device=device)
                mc_weight[ep_sel] = float(b) / float(k_ep)
                mc_weight[inter_sel] = (float(b) / float(b - k_ep)) * float(T - 1)
            elif k_ep == b:
                t_seq = torch.zeros((b,), dtype=torch.long, device=device)
                mc_weight = torch.ones((b,), dtype=latents_bld.dtype, device=device)
            else:
                t_seq = torch.randint(0, T, (b,), device=device)
                mc_weight = torch.full((b,), float(T), device=device, dtype=latents_bld.dtype)
        elif timestep_probs is None:
            mc_weight = torch.full((b,), float(T), device=device, dtype=latents_bld.dtype)
        else:
            mc_weight = 1.0 / timestep_probs[t_seq]

        t_tok = t_seq[:, None].expand(b, l)
        if noise_seq is None:
            noise_seq = torch.randn_like(target)
        x_t = diff.q_sample(target.reshape(b * l, d), t_tok.reshape(b * l), noise=noise_seq.reshape(b * l, d))
        pred_x0 = self.mardm.DiffMLPs.net(x_t, t_tok.reshape(b * l), c=z_cond.reshape(b * l, -1)).reshape(b, l, d)

        vlb = compute_ddpm_vlb_terms(
            diff,
            target.reshape(b * l, d),
            x_t,
            pred_x0.reshape(b * l, d),
            t_tok.reshape(b * l),
            sigma0_sq=self.sigma0_sq,
        )
        tok_vlb = vlb["L_T"].reshape(b, l) + mc_weight[:, None] * vlb["step_nll"].reshape(b, l)
        seq_vlb = (tok_vlb * mask.float()).sum(dim=1)  # [B] in nats

        # Physical endpoint reconstruction NLL (strictly only at t_seq == 0)
        seq_phys = torch.zeros(b, device=device, dtype=latents_bld.dtype)
        ep_indices = torch.nonzero(t_seq == 0, as_tuple=False).squeeze(-1)
        if self.mode in ("C", "D") and ep_indices.numel() > 0:
            assert self.ae is not None and supervision is not None
            # Coherent endpoint latent: pred_x0 on masked tokens, clean observed context on unmasked valid tokens
            z_coherent = torch.where(mask.unsqueeze(-1), pred_x0, target)
            z_coherent = torch.where(non_pad_mask.unsqueeze(-1), z_coherent, torch.zeros_like(z_coherent))
            z_ep = z_coherent[ep_indices].permute(0, 2, 1)  # [B_ep, D, L]
            motion_ep = self.ae.decode(z_ep)  # [B_ep, T_motion, 67]
            phys_ep = motion_ep * self.train_std + self.train_mean
            joints_ep = recover_from_ric_torch(phys_ep)  # [B_ep, T_motion, 22, 3]

            for local_i, batch_i in enumerate(ep_indices.tolist()):
                sup = supervision[batch_i]
                geom = sup["geom"].to(device=device, dtype=joints_ep.dtype)  # [2, 6]
                j_seq = joints_ep[local_i]  # [T_motion, 22, 3]
                nll_i = j_seq.new_zeros(())
                for side, ankle_idx, toe_idx, ep_key in [
                    (0, LEFT_ANKLE, LEFT_TOE, "episodes_left"),
                    (1, RIGHT_ANKLE, RIGHT_TOE, "episodes_right"),
                ]:
                    pts = support_point_positions_torch(
                        j_seq[None, :, ankle_idx],
                        j_seq[None, :, toe_idx],
                        geom[side : side + 1],
                    ).squeeze(0)  # [T_motion, 3, 3]
                    for lm_idx, a, e in sup[ep_key]:
                        if e - a <= 1:
                            continue
                        p_horiz = pts[a:e, lm_idx][:, [0, 2]]
                        if self.mode == "C":
                            res = velocity_residual(p_horiz)
                            s2_ep = (
                                self.sigma_vel_sq / float((e - a) - 1)
                                if self.vel_duration_mode == "inverse_duration"
                                else self.sigma_vel_sq
                            )
                            nll_i = nll_i + gaussian_episode_nll(res, e - a, s2_ep)
                        else:
                            res = anchor_residual(p_horiz)
                            nll_i = nll_i + self.lambda_anchor * gaussian_episode_nll(res, e - a, self.sigma_anc_sq)
                seq_phys[batch_i] = mc_weight[batch_i] * nll_i

        total_masked_dims = mask.float().sum().clamp_min(1.0) * float(d)
        # Fixed constant normalizer (B * norm_scale) eliminates ratio-estimator bias while preserving 1:1 nat weighting.
        total_loss = (seq_vlb.mean() + seq_phys.mean()) / self.norm_scale
        return total_loss, {
            "loss": total_loss.detach(),
            "vlb_nats": seq_vlb.mean().detach(),
            "phys_nats": seq_phys.mean().detach(),
            "n_endpoint_seqs": torch.tensor(int(ep_indices.numel()), device=device),
            "total_masked_dims": total_masked_dims.detach(),
            "norm_scale": torch.tensor(self.norm_scale, device=device),
            "t_seq": t_seq.detach(),
            "mask": mask.detach(),
            "noise_seq": noise_seq.detach(),
        }


def _save_rng_state() -> Dict[str, object]:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def _restore_rng_state(state: Dict[str, object]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    if state["torch_cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["torch_cuda"])


def compute_validation_panel_sha256(
    captions: Sequence[str],
    motion: torch.Tensor,
    lengths: torch.Tensor,
    supervision: Sequence[Dict[str, object]],
    mask: torch.Tensor,
    noise_seq: torch.Tensor,
) -> str:
    """SHA-256 fingerprint of all fixed validation panel inputs (captions, motions, lengths, B6 sup, mask, noise)."""
    h = hashlib.sha256()
    h.update("\0".join(str(c) for c in captions).encode("utf-8"))
    h.update(motion.detach().cpu().contiguous().numpy().tobytes())
    h.update(lengths.detach().cpu().contiguous().numpy().tobytes())
    for sup in supervision:
        h.update(sup["geom"].detach().cpu().contiguous().numpy().tobytes())
        for key in ("episodes_left", "episodes_right"):
            ep_arr = np.asarray(sup[key], dtype=np.int64)
            h.update(ep_arr.tobytes())
    h.update(mask.detach().cpu().contiguous().numpy().astype(np.uint8).tobytes())
    h.update(noise_seq.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


@torch.no_grad()
def _summarize_physical_episodes(
    joints: torch.Tensor,
    lengths_frames: Sequence[int],
    supervision: Sequence[Dict[str, object]],
    sigma_vel_sq: float,
    vel_duration_mode: str,
    floor_height: float = 0.0,
) -> Dict[str, object]:
    """Compute per-episode, per-transition, duration-stratified physical residuals & nonpenetration (excluding padding)."""
    b = len(lengths_frames)
    device = joints.device
    ep_records: List[Dict[str, float]] = []
    pen_pts: List[torch.Tensor] = []
    valid_joints: List[torch.Tensor] = []

    for bi in range(b):
        T_m = int(lengths_frames[bi])
        valid_joints.append(joints[bi, :T_m])
        sup = supervision[bi]
        geom = sup["geom"].to(device=device, dtype=joints.dtype)
        for side, ankle_idx, toe_idx, ep_key in [
            (0, LEFT_ANKLE, LEFT_TOE, "episodes_left"),
            (1, RIGHT_ANKLE, RIGHT_TOE, "episodes_right"),
        ]:
            pts = support_point_positions_torch(
                joints[bi : bi + 1, :T_m, ankle_idx],
                joints[bi : bi + 1, :T_m, toe_idx],
                geom[side : side + 1],
            ).squeeze(0)
            for lm_idx, a, e in sup[ep_key]:
                n_k = int(e - a)
                if n_k <= 1:
                    continue
                p_3d = pts[a:e, lm_idx]
                pen_pts.append(p_3d)
                res_v = float(velocity_residual(p_3d[:, [0, 2]]).item())
                s2_ep = sigma_vel_sq / float(n_k - 1) if vel_duration_mode == "inverse_duration" else sigma_vel_sq
                nll_v = float(gaussian_episode_nll(p_3d.new_tensor(res_v), n_k, s2_ep).item())
                res_h = float(support_height_residual(p_3d, floor_height).item())
                ep_records.append({
                    "n_k": n_k,
                    "n_trans": n_k - 1,
                    "vel_res": res_v,
                    "vel_nll": nll_v,
                    "h_rss": res_h,
                })

    def _agg(recs: List[Dict[str, float]]) -> Dict[str, float]:
        if not recs:
            return {
                "n_episodes": 0,
                "n_transitions": 0,
                "vel_residual_per_ep_m2": 0.0,
                "vel_residual_per_trans_m2": 0.0,
                "vel_nll_per_ep_nats": 0.0,
                "vel_nll_per_trans_nats": 0.0,
                "support_height_rss_per_ep_m2": 0.0,
                "support_height_rss_per_frame_m2": 0.0,
            }
        tot_t = sum(r["n_trans"] for r in recs)
        tot_f = sum(r["n_k"] for r in recs)
        return {
            "n_episodes": len(recs),
            "n_transitions": int(tot_t),
            "vel_residual_per_ep_m2": float(np.mean([r["vel_res"] for r in recs])),
            "vel_residual_per_trans_m2": float(sum(r["vel_res"] for r in recs) / max(tot_t, 1)),
            "vel_nll_per_ep_nats": float(np.mean([r["vel_nll"] for r in recs])),
            "vel_nll_per_trans_nats": float(sum(r["vel_nll"] for r in recs) / max(tot_t, 1)),
            "support_height_rss_per_ep_m2": float(np.mean([r["h_rss"] for r in recs])),
            "support_height_rss_per_frame_m2": float(sum(r["h_rss"] for r in recs) / max(tot_f, 1)),
        }

    all_p3d = torch.cat(pen_pts, dim=0) if pen_pts else joints.new_zeros((0, 3))
    all_valid_joints = torch.cat(valid_joints, dim=0) if valid_joints else joints.new_zeros((0, 22, 3))
    nonpen = nonpenetration_diagnostics(all_p3d, joints=all_valid_joints, floor_height=floor_height)

    overall = _agg(ep_records)
    by_duration = {
        "short_lt_0.5s": _agg([r for r in ep_records if r["n_k"] < 10]),
        "medium_0.5_to_1.5s": _agg([r for r in ep_records if 10 <= r["n_k"] < 30]),
        "long_ge_1.5s": _agg([r for r in ep_records if r["n_k"] >= 30]),
    }
    return {
        "n_sticking_episodes": overall["n_episodes"],
        "n_sticking_transitions": overall["n_transitions"],
        "vel_residual_m2": overall["vel_residual_per_ep_m2"],
        "vel_residual_per_trans_m2": overall["vel_residual_per_trans_m2"],
        "vel_nll_nats": overall["vel_nll_per_ep_nats"],
        "vel_nll_per_trans_nats": overall["vel_nll_per_trans_nats"],
        "support_height_rss_m2": overall["support_height_rss_per_ep_m2"],
        "support_height_rss_per_frame_m2": overall["support_height_rss_per_frame_m2"],
        "by_duration": by_duration,
        **nonpen,
    }


@torch.no_grad()
def evaluate_endpoint_validation(
    objective: EndpointPhysicalObjective,
    latents: torch.Tensor,
    y,
    m_lens: torch.Tensor,
    supervision: List[Dict[str, object]],
    mask: torch.Tensor,
    noise_seq: torch.Tensor,
    floor_height: float = 0.0,
    panel_sha256: Optional[str] = None,
) -> Dict[str, object]:
    """Fixed-supervision, fixed-randomness endpoint validation separating latent, physical, and decoded motion errors."""
    rng_saved = _save_rng_state()
    mardm = objective.mardm
    was_training = mardm.training
    mardm.eval()
    try:
        latents_bld = latents.permute(0, 2, 1)
        b, l, d = latents_bld.shape
        device = latents_bld.device
        diff = mardm.DiffMLPs.train_diffusion

        non_pad_mask = lengths_to_mask(m_lens, l)
        target = torch.where(non_pad_mask.unsqueeze(-1), latents_bld, torch.zeros_like(latents_bld))
        inp = torch.where(mask.unsqueeze(-1), mardm.mask_latent.repeat(b, l, 1), target)

        if mardm.cond_mode == "text":
            cond_vector = mardm.encode_text(y)
        elif mardm.cond_mode == "action":
            cond_vector = mardm.enc_action(y).to(device).float()
        else:
            cond_vector = torch.zeros(b, mardm.latent_dim, device=device)

        z_cond = mardm.forward(inp, cond_vector, ~non_pad_mask, mardm.cond_mode == "uncond")
        t_seq = torch.zeros((b,), dtype=torch.long, device=device)
        t_tok = t_seq[:, None].expand(b, l)
        x_0 = diff.q_sample(target.reshape(b * l, d), t_tok.reshape(b * l), noise=noise_seq.reshape(b * l, d))
        pred_x0 = mardm.DiffMLPs.net(x_0, t_tok.reshape(b * l), c=z_cond.reshape(b * l, -1)).reshape(b, l, d)

        mask_f = mask.float()
        latent_masked_mse = float((((pred_x0 - target) ** 2) * mask_f.unsqueeze(-1)).sum().item() / max(mask_f.sum().item() * d, 1.0))
        vlb = compute_ddpm_vlb_terms(
            diff, target.reshape(b * l, d), x_0, pred_x0.reshape(b * l, d), t_tok.reshape(b * l), sigma0_sq=objective.sigma0_sq
        )
        tok_vlb = vlb["L_T"].reshape(b, l) + vlb["step_nll"].reshape(b, l)
        endpoint_vlb_nats = float((tok_vlb * mask_f).sum(dim=1).mean().item())

        z_coherent = torch.where(mask.unsqueeze(-1), pred_x0, target)
        z_coherent = torch.where(non_pad_mask.unsqueeze(-1), z_coherent, torch.zeros_like(z_coherent))
        phys_pred = objective.ae.decode(z_coherent.permute(0, 2, 1)) * objective.train_std + objective.train_mean
        phys_gt = objective.ae.decode(target.permute(0, 2, 1)) * objective.train_std + objective.train_mean
        joints_pred = recover_from_ric_torch(phys_pred)
        joints_gt = recover_from_ric_torch(phys_gt)

        lengths_frames = [int(m_lens[bi].item()) * 4 for bi in range(b)]
        feat_se_sum, feat_cnt = 0.0, 0
        joint_err_sum, root_err_sum, frame_cnt = 0.0, 0.0, 0
        for bi, T_m in enumerate(lengths_frames):
            feat_se_sum += float(((phys_pred[bi, :T_m] - phys_gt[bi, :T_m]) ** 2).sum().item())
            feat_cnt += T_m * phys_pred.shape[-1]
            j_diff = torch.linalg.norm(joints_pred[bi, :T_m] - joints_gt[bi, :T_m], dim=-1)
            joint_err_sum += float(j_diff.sum().item())
            root_err_sum += float(j_diff[:, 0].sum().item())
            frame_cnt += T_m

        phys_summary = _summarize_physical_episodes(
            joints_pred,
            lengths_frames,
            supervision,
            objective.sigma_vel_sq,
            objective.vel_duration_mode,
            floor_height=floor_height,
        )
        out: Dict[str, object] = {
            "latent_masked_mse": latent_masked_mse,
            "endpoint_vlb_nats": endpoint_vlb_nats,
            "decoded_feat_mse": feat_se_sum / max(feat_cnt, 1),
            "decoded_joint_mpjpe_mm": (joint_err_sum / max(frame_cnt * 22, 1)) * 1000.0,
            "decoded_root_pos_err_mm": (root_err_sum / max(frame_cnt, 1)) * 1000.0,
            **phys_summary,
        }
        if panel_sha256 is not None:
            out["panel_sha256"] = panel_sha256
        return out
    finally:
        if was_training:
            mardm.train()
        _restore_rng_state(rng_saved)


@torch.no_grad()
def evaluate_reference_physical_validation(
    ae: nn.Module,
    train_mean: torch.Tensor,
    train_std: torch.Tensor,
    motions: torch.Tensor,
    latents: torch.Tensor,
    m_lens: torch.Tensor,
    supervision: List[Dict[str, object]],
    sigma_vel_sq: float,
    vel_duration_mode: str = "pooled",
    floor_height: float = 0.0,
) -> Dict[str, Dict[str, object]]:
    """Evaluate Recorded and frozen AE D(E(X)) physical references under identical supervision."""
    rng_saved = _save_rng_state()
    try:
        lengths_frames = [int(m_lens[bi].item()) * 4 for bi in range(latents.shape[0])]
        phys_rec = motions * train_std + train_mean
        phys_ae = ae.decode(latents) * train_std + train_mean
        joints_rec = recover_from_ric_torch(phys_rec)
        joints_ae = recover_from_ric_torch(phys_ae)

        feat_se, feat_cnt, j_err, r_err, f_cnt = 0.0, 0, 0.0, 0.0, 0
        for bi, T_m in enumerate(lengths_frames):
            feat_se += float(((phys_ae[bi, :T_m] - phys_rec[bi, :T_m]) ** 2).sum().item())
            feat_cnt += T_m * phys_rec.shape[-1]
            jd = torch.linalg.norm(joints_ae[bi, :T_m] - joints_rec[bi, :T_m], dim=-1)
            j_err += float(jd.sum().item())
            r_err += float(jd[:, 0].sum().item())
            f_cnt += T_m

        rec_summary = _summarize_physical_episodes(
            joints_rec, lengths_frames, supervision, sigma_vel_sq, vel_duration_mode, floor_height=floor_height
        )
        ae_summary = _summarize_physical_episodes(
            joints_ae, lengths_frames, supervision, sigma_vel_sq, vel_duration_mode, floor_height=floor_height
        )
        ae_summary["ae_vs_rec_feat_mse"] = feat_se / max(feat_cnt, 1)
        ae_summary["ae_vs_rec_joint_mpjpe_mm"] = (j_err / max(f_cnt * 22, 1)) * 1000.0
        ae_summary["ae_vs_rec_root_pos_err_mm"] = (r_err / max(f_cnt, 1)) * 1000.0
        return {"Recorded": rec_summary, "AE_reconstructed": ae_summary}
    finally:
        _restore_rng_state(rng_saved)
