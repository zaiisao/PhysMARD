"""Frozen P3 posterior adapter for Scheme 2 generator training.

P3 is the omega_weak=0, anatomically anchored provisional adaptation. It is
not identified as an exact weak-supervised Eq. (86) checkpoint. Contact paths
are sampled from the fitted seven-state posterior by exact FFBS.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import torch

from models.foot_contact.manuscript_posterior import (
    ManuscriptContactPosterior, ffbs_sample,
)
from models.foot_contact.source.geometry import load_support_geometry
from utils.motion_process import recover_from_ric


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


class P3PosteriorConditioner:
    """Sample the frozen P3 geometry posterior and coherent contact chains."""
    def __init__(self, checkpoint: str | Path, config_path: str | Path, device):
        self.checkpoint_path = Path(checkpoint)
        self.config_path = Path(config_path)
        self.config = json.loads(self.config_path.read_text())
        if self.config.get('posterior_identity') != 'P3_label_free_anatomically_anchored_adaptation':
            raise ValueError('P3 config must explicitly identify the label-free adaptation')
        if self.config.get('weak_path_likelihood_weight') != 0.0:
            raise ValueError('P3 adaptation must record omega_weak=0')
        actual_sha = sha256_file(self.checkpoint_path)
        if actual_sha != self.config.get('posterior_checkpoint_sha256'):
            raise ValueError('P3 checkpoint SHA-256 does not match its config')
        self.checkpoint_sha256 = actual_sha
        self.calibration_identity = self.config['calibration_identity']
        self.device = torch.device(device)

        saved = torch.load(self.checkpoint_path, map_location='cpu', weights_only=True)
        state = saved['state_dict']
        feature_mean = state['geometry_encoder.feature_mean']
        feature_sd = state['geometry_encoder.feature_sd']
        anatomy = load_support_geometry()
        anatomical_mean = torch.tensor([anatomy[s]['mean'] for s in ('left', 'right')])
        anatomical_cov = torch.tensor([anatomy[s]['covariance'] for s in ('left', 'right')])
        self.posterior = ManuscriptContactPosterior(
            feature_mean, feature_sd, anatomical_mean, anatomical_cov,
        ).to(self.device)
        self.posterior.load_state_dict(state, strict=True)
        self.posterior.eval().requires_grad_(False)
        with torch.no_grad():
            self.calibration = {
                key: float(value.detach().cpu())
                for key, value in self.posterior.scales().items()
            }
        if any(not math.isclose(self.calibration[key], float(value), rel_tol=1e-6, abs_tol=1e-8)
               for key, value in self.config['physical_calibration'].items()):
            raise ValueError('P3 physical calibration differs from the bound config')

    @torch.no_grad()
    def sample(self, motion, frame_lengths, text_embedding, mean, std):
        """Return one matched (g,s) sample for normalized [B,F,67] RIC motions.

        ``motion`` uses HumanML3D training normalization. The posterior sees Y-up
        world-space joints; padding is extended from each last valid frame before
        feature construction and is excluded by ``frame_lengths``.
        """
        batch, frames, channels = motion.shape
        if channels != 67 or text_embedding.shape[0] != batch:
            raise ValueError('P3 conditioning requires paired text and 67D RIC inputs')
        frame_lengths = frame_lengths.to(device=motion.device, dtype=torch.long)
        if (frame_lengths < 2).any() or (frame_lengths > frames).any():
            raise ValueError('invalid P3 motion lengths')
        mean = torch.as_tensor(mean, device=motion.device, dtype=motion.dtype)
        std = torch.as_tensor(std, device=motion.device, dtype=motion.dtype)
        physical = motion * std[None, None, :] + mean[None, None, :]
        joints = recover_from_ric(physical, 22)
        for b in range(batch):
            n = int(frame_lengths[b].item())
            if n < frames:
                joints[b, n:] = joints[b, n - 1:n]

        ankle_ids = (7, 8)
        toe_ids = (10, 11)
        ankle = torch.stack((joints[:, :, ankle_ids[0]], joints[:, :, ankle_ids[1]]), dim=1)
        toe = torch.stack((joints[:, :, toe_ids[0]], joints[:, :, toe_ids[1]]), dim=1)
        flat_ankle = ankle.reshape(batch * 2, frames, 3)
        flat_toe = toe.reshape(batch * 2, frames, 3)
        flat_lengths = frame_lengths[:, None].expand(-1, 2).reshape(-1)
        sides = torch.arange(2, device=motion.device).repeat(batch)
        text = text_embedding.repeat_interleave(2, dim=0)

        q_mu, q_chol = self.posterior.geometry_encoder(
            flat_ankle, flat_toe, flat_lengths, sides,
        )
        eps = torch.randn_like(q_mu)
        geometry = q_mu + torch.matmul(q_chol, eps.unsqueeze(-1)).squeeze(-1)
        frame_ll, edge_ll = self.posterior.compatibility(
            flat_ankle, flat_toe, geometry, flat_lengths,
        )
        init, edge = self.posterior.contact_prior(text, geometry, sides, frames)
        paths = ffbs_sample(init, frame_ll, edge + edge_ll, flat_lengths, 1)[0]
        geometry = geometry.reshape(batch, 2, 6).reshape(batch, 12)
        states = paths.reshape(batch, 2, frames)
        return geometry, states
