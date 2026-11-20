"""Frozen B6 contact teacher and text-only contact sampling for PhysMARD (PDF-aligned)."""

import torch
import torch.nn.functional as F

from models.contact_cvae import sample_geometry_prior
from models.foot_contact.inference import load_model, sample_support_height_posterior
from utils.motion_process import recover_from_ric


class ContactTeacher:
    """Samples (g, s, support heights) from the frozen B6 posterior for recorded motion."""

    def __init__(self, device, checkpoint):
        self.model = load_model(device, checkpoint).eval()

    @torch.no_grad()
    def __call__(self, motion, motion_lengths, mean, std):
        """motion [B, F, 67] normalized. Returns geometry [B, 12], states [B, 2, F] (int64),
        and support heights [B, 2, F]."""
        joints = recover_from_ric(motion * std + mean, 22)
        batch, frames = motion.shape[:2]
        device = motion.device
        geometry = torch.zeros(batch, 12, device=device)
        states = torch.zeros(batch, 2, frames, dtype=torch.long, device=device)
        heights = torch.zeros(batch, 2, frames, device=device)
        for index in range(batch):
            n = int(motion_lengths[index])
            posterior = sample_support_height_posterior(joints[index, :n], self.model)
            geometry[index] = posterior['geometry']
            states[index, :, :n] = posterior['contact_states']
            heights[index, :, :n] = posterior['support_heights']
        return geometry, states, heights


class TextOnlyContactSampler:
    """g ~ p(g) (anatomical prior), s ~ p(s | text) (distilled prior); used by MARDM.generate.

    A plain callable (not an nn.Module) so attaching it to MARDM does not alter its state_dict.
    """

    def __init__(self, prior, foot_model, encode_text):
        self.prior = prior.eval()
        self.geometry_mean = foot_model.geometry_mean
        self.geometry_cov = foot_model.geometry_cov
        self.encode_text = encode_text

    @torch.no_grad()
    def __call__(self, captions, token_lengths):
        token_lengths = torch.as_tensor(token_lengths, device=self.geometry_mean.device)
        batch, frames = len(token_lengths), 4 * int(token_lengths.max())
        sides = torch.arange(2, device=self.geometry_mean.device).repeat(batch)
        geometry = sample_geometry_prior(self.geometry_mean[sides], self.geometry_cov[sides]).reshape(batch, 12)
        states = self.prior.sample(self.encode_text(captions), 4 * token_lengths)
        states = F.pad(states, (0, frames - states.shape[-1]))
        return geometry, states
