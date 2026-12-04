"""Frozen B6 contact teacher and text-only contact sampling for PhysMARD (PDF-aligned)."""

import torch
import torch.nn.functional as F

from models.contact_cvae import sample_geometry_prior
from models.foot_contact.inference import load_model, sample_contact_posterior
from utils.motion_process import recover_from_ric


class ContactTeacher:
    """Samples (g, s, support heights) from the frozen B6 posterior for recorded motion."""

    def __init__(self, device, checkpoint, support_mode='fixed_floor'):
        if support_mode not in ('fixed_floor', 'multilevel'):
            raise ValueError("support_mode must be 'fixed_floor' or 'multilevel'")
        self.model = load_model(device, checkpoint).eval()
        self.support_mode = support_mode

    @torch.no_grad()
    def physical_calibration(self):
        """Return the packaged model's learned Gaussian scales for diagnostics/adaptation.

        These values are not asserted to equal the authoritative manuscript posterior fit.
        """
        emission = self.model.foot_contact_emission
        positive = lambda value: float(F.softplus(value).detach().cpu())
        return {
            'air_height_mean': float(emission.air_mean.detach().cpu()),
            'air_height_sd': positive(emission.raw_air_sd),
            'contact_height_sd': positive(emission.raw_contact_sd),
            'flat_pitch_sd': positive(emission.raw_flat_pitch_sd),
            'other_pitch_mean': float(emission.pitch_mean.detach().cpu()),
            'other_pitch_sd': positive(emission.raw_pitch_sd),
            'stick_speed_sd': positive(emission.raw_stick_speed_sd),
            'slide_speed_sd': positive(emission.raw_slide_speed_sd),
            'free_speed_sd': positive(emission.raw_free_speed_sd),
        }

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
            posterior = sample_contact_posterior(
                joints[index, :n], self.model, support_mode=self.support_mode,
                seed=95095 + index,
            )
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


class GeometryConditionedContactSampler:
    """Sample g from the anatomical prior and s from the manuscript p(s | text, g)."""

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
        geometry = sample_geometry_prior(
            self.geometry_mean[sides], self.geometry_cov[sides]
        ).reshape(batch, 12)
        text = self.encode_text(captions)
        states = self.prior.sample(text, geometry, 4 * token_lengths)
        states = F.pad(states, (0, frames - states.shape[-1]))
        return geometry, states


class TeacherLabeledDataset(torch.utils.data.Dataset):
    """Adds frozen-teacher (g, s, support heights) to each training item, computed in DataLoader workers.

    Same teacher model and sampler as ContactTeacher, run on CPU per item so the per-sequence posterior
    sampling overlaps with GPU training instead of serializing ahead of it. Items are padded motions of
    length F; states and heights are zero beyond the item's length, as ContactTeacher produces them.
    """

    def __init__(self, dataset, checkpoint, mean, std, support_mode='fixed_floor'):
        self.dataset = dataset
        self.checkpoint = checkpoint
        self.mean = torch.as_tensor(mean, dtype=torch.float32)
        self.std = torch.as_tensor(std, dtype=torch.float32)
        self.support_mode = support_mode
        self.teacher = None

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        if self.teacher is None:
            # One single-threaded CPU copy per worker process.
            torch.set_num_threads(1)
            self.teacher = ContactTeacher(
                torch.device('cpu'), self.checkpoint, support_mode=self.support_mode
            )
        caption, motion, length = self.dataset[index]
        motion_tensor = torch.as_tensor(motion, dtype=torch.float32)[None]
        geometry, states, heights = self.teacher(motion_tensor, torch.tensor([length]), self.mean, self.std)
        return caption, motion, length, geometry[0], states[0], heights[0]


class MicrobatchLoader:
    """Draw small teacher-labeled micro-batches from loader workers and concatenate them into full batches.

    Workers own whole batches in torch.utils.data.DataLoader and batches are returned in order, so one slow
    teacher sequence stalls its batch and everything queued behind it. With micro-batches and a deep queue
    the stall is confined to a few sequences while the other workers keep going. Shuffling, the per-item
    teacher draw and the full batch size are unchanged; drop_last applies to full batches.
    """

    def __init__(self, dataset, batch_size, microbatch, num_workers, prefetch, generator=None):
        assert batch_size % microbatch == 0
        self.batch_size = batch_size
        self.parts = batch_size // microbatch
        self.loader = torch.utils.data.DataLoader(
            dataset, batch_size=microbatch, shuffle=True, drop_last=True, num_workers=num_workers,
            prefetch_factor=prefetch, persistent_workers=True, generator=generator)

    def __len__(self):
        return len(self.loader) // self.parts

    def __iter__(self):
        parts = []
        for microbatch in self.loader:
            parts.append(microbatch)
            if len(parts) == self.parts:
                yield [sum((list(p[0]) for p in parts), [])] + [
                    torch.cat([p[i] for p in parts]) for i in range(1, len(parts[0]))]
                parts = []
