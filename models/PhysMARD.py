"""Physics-aware MARDM training with sequence-summed DDPM VLB accounting."""

import torch
from models.foot_contact.source.geometry import FOOT_JOINTS
from models.foot_contact.source.model import (
    GEOMETRY_DIM, flat_ankle_to_toe_angle, foot_frame, support_point_positions,
)

from models.MARDM import MARDM
from utils.motion_process import recover_from_ric
from utils.physics_metrics import get_physics_metrics


class PhysMARD(MARDM):
    """Reuse MARDM architecture and inference; extend its training objective."""

    def __init__(self, *args, physics_ddim_steps=0, use_penetration=False, c_pidm=0.0003890523122530724,
                 nonflat_pitch='none', floor_threshold=0.03, **kwargs):
        super().__init__(*args, **kwargs)
        # PIDM sample estimation: intermediate DDIM jumps before the final x_1 -> x_0 call.
        self.physics_ddim_steps = physics_ddim_steps
        # Optional floor-penetration term; off for the PDF-aligned baseline.
        self.use_penetration = use_penetration
        # Contact virtual observation: c_PIDM * R_contact / (2 Sigma_t), Sigma_t = posterior variance.
        self.c_pidm = c_pidm
        self.nonflat_pitch = nonflat_pitch
        self.floor_threshold = floor_threshold

    def forward_loss(self, latents, y, m_lens, *, decoder=None,
                     reference_motion=None, mean=None, std=None,
                     foot_height_bias=None, foot_height_sigma=None,
                     geometry=None, contact_states=None, support_heights=None):
        """Return the combined training loss and detached logging metrics.

        geometry [B, 12], contact_states [B, 2, 4L] and support_heights [B, 2, 4L] come from the
        frozen B6 teacher; support_heights are required whenever contact states are given.
        """
        if contact_states is not None and support_heights is None:
            raise ValueError('B6 training requires support_heights with contact_states')
        result = super().forward_loss(
            latents, y, m_lens,
            shared_timesteps=True, return_details=True,
            geometry=geometry, contact_states=contact_states,
        )
        data_loss = result["loss"]
        sequence_t = result["sequence_t"]
        clean_sequence = result["clean_sequence"]
        sequence_mask = result["sequence_mask"]
        b, l, d = clean_sequence.shape

        predicted_tokens = result["predicted_tokens"]
        indices = sequence_mask.reshape(-1).nonzero(as_tuple=True)[0]
        num_selected = indices.numel()
        # PIDM sample estimation on the first replica, whose rows follow the order of indices.
        # The data loss above keeps the original x_t and t; only the physics input changes.
        physics_tokens = self.DiffMLPs.ddim_x0(
            result["noisy_tokens"][:num_selected],
            result["token_t"][:num_selected],
            result["token_cond"][:num_selected],
            reduced_steps=self.physics_ddim_steps,
        )
        predicted_sequence = clean_sequence.reshape(b * l, d).index_copy(
            0,
            indices,
            physics_tokens,
        )

        # Decoder expects [batch, latent_channels, sequence_length].
        predicted_latents = predicted_sequence.reshape(b, l, d).permute(0, 2, 1)
        predicted_motion = decoder(predicted_latents)

        physics_nll, physics_metrics = self.physics_nll(
            predicted_motion, reference_motion,
            frame_lengths=m_lens * 4,
            mean=mean,
            std=std,
            foot_height_bias=foot_height_bias,
            foot_height_sigma=foot_height_sigma,
            sequence_t=sequence_t,
            geometry=geometry, contact_states=contact_states,
            support_heights=support_heights,
        )

        loss = data_loss + physics_nll
        physics_metrics.update(data_loss=data_loss.detach(), physics_nll=physics_nll.detach())
        physics_metrics.update(ddim_x0_shift=(
            physics_tokens - predicted_tokens[:num_selected]
        ).detach().norm(dim=-1).mean())

        return loss, physics_metrics

    @staticmethod
    def contact_sticking_residual(joints, geometry, states, lengths, *, support_heights,
                                  ground_height=0.0, floor_threshold=0.03,
                                  nonflat_pitch='none', sigma_height=0.02, sigma_pitch=0.20,
                                  sigma_velocity=0.15, return_terms=False):
        """PIDM contact height, foot pitch, and sticking-velocity residuals.

        support_heights [B, 2, T]: teacher-sampled support level per frame (GT world y). Contact
        height is penalized against the canonical floor only where |level| <= floor_threshold;
        elevated contacts keep pitch and sticking-velocity terms. Required: there is no all-floor default.
        Pitch: flat contact targets the geometry-implied flat angle. nonflat_pitch='none' leaves
        forefoot/toe-tip pitch unpenalized; 'hinge' penalizes only pitch more nose-up than flat.
        """
        batch, frames = joints.shape[:2]
        device, dtype = joints.device, joints.dtype
        valid = torch.arange(frames, device=device)[None, None] < lengths[:, None, None]
        ankle_ids = (FOOT_JOINTS['left'][0], FOOT_JOINTS['right'][0])
        toe_ids = (FOOT_JOINTS['left'][1], FOOT_JOINTS['right'][1])
        ankle = torch.stack((joints[:, :, ankle_ids[0]], joints[:, :, ankle_ids[1]]), dim=1)
        toe = torch.stack((joints[:, :, toe_ids[0]], joints[:, :, toe_ids[1]]), dim=1)
        ankle = torch.where(valid[..., None], ankle, torch.zeros_like(ankle))
        unit_x = torch.zeros_like(ankle)
        unit_x[..., 0] = 1.0
        toe = torch.where(valid[..., None], toe, ankle + unit_x)
        points = support_point_positions(
            ankle.reshape(batch * 2, frames, 3), toe.reshape(batch * 2, frames, 3),
            geometry.reshape(batch * 2, GEOMETRY_DIM),
        ).reshape(batch, 2, frames, 3, 3)

        support = torch.tensor(
            ((0, 0, 0), (1, 1, 0), (1, 1, 0), (0, 1, 0),
             (0, 1, 0), (0, 0, 1), (0, 0, 1)), device=device, dtype=dtype,
        )
        floor = (support_heights.abs() <= floor_threshold).to(dtype)
        active = support[states] * (valid.to(dtype) * floor)[..., None]
        height_error = points[..., 1] - float(ground_height)
        height_residual = ((active * height_error / sigma_height) ** 2).sum((1, 2, 3))

        _, _, _, pitch = foot_frame(
            ankle.reshape(batch * 2, frames, 3), toe.reshape(batch * 2, frames, 3)
        )
        pitch = pitch.reshape(batch, 2, frames)
        flat_angle = flat_ankle_to_toe_angle(geometry.reshape(batch * 2, GEOMETRY_DIM))
        pitch_error = pitch - flat_angle.reshape(batch, 2, 1)
        flat = (states == 1) | (states == 2)
        if nonflat_pitch == 'none':
            pitch_error = torch.where(flat, pitch_error, torch.zeros_like(pitch_error))
        elif nonflat_pitch == 'hinge':
            pitch_error = torch.where(flat, pitch_error, pitch_error.clamp_min(0.0))
        else:
            raise ValueError("nonflat_pitch must be 'none' or 'hinge'")
        pitch_active = (states != 0) & valid
        pitch_residual = ((pitch_error * pitch_active.to(dtype) / sigma_pitch) ** 2).sum((1, 2))

        velocity_active = torch.zeros_like(active)
        if frames > 1:
            sticking = torch.tensor((1, 3, 5), device=device)
            same_sticking = (
                (states[:, :, 1:] == states[:, :, :-1])
                & (states[:, :, 1:, None] == sticking).any(-1)
                & valid[:, :, 1:] & valid[:, :, :-1]
            )
            velocity_active[:, :, 1:] = support[states[:, :, 1:]] * same_sticking[..., None].to(dtype)
            horizontal = points[..., (0, 2)]
            velocity = torch.zeros_like(horizontal)
            velocity[:, :, 1:] = (horizontal[:, :, 1:] - horizontal[:, :, :-1]) / 0.05
            velocity_residual = (
                velocity_active * velocity.norm(dim=-1) / sigma_velocity
            ).square().sum((1, 2, 3))
        else:
            velocity_residual = torch.zeros_like(height_residual)
        if return_terms:
            return dict(height=height_residual, pitch=pitch_residual, velocity=velocity_residual)
        return height_residual + pitch_residual + velocity_residual

    # Added by JA: virtual-observation likelihood on predicted motion.
    def physics_nll(
        self,
        predicted_motion,
        reference_motion,
        frame_lengths,
        mean,
        std,
        foot_height_bias=None,
        foot_height_sigma=None,
        sequence_t=None,
        geometry=None,
        contact_states=None,
        support_heights=None,
    ):
        """Prepare physical motion once and sum the constraint likelihoods."""
        # reference_motion is reserved for future contact supervision.
        # The observation likelihood has no additional timestep weighting.
        if predicted_motion.ndim != 3 or predicted_motion.shape[-1] != 67:
            raise ValueError("Expected HumanML3D motion with shape [B, F, 67]")

        # Fixed normalization and likelihood parameters are validated during calibration.
        b, frames, _ = predicted_motion.shape
        device = predicted_motion.device
        # Float32 recovery and log-CDF evaluation preserve the decoder gradient.
        motion = predicted_motion.float()

        mean = torch.as_tensor(mean, device=device, dtype=motion.dtype)
        std = torch.as_tensor(std, device=device, dtype=motion.dtype)
        lengths = frame_lengths.to(device=device, dtype=torch.long)

        if lengths.shape != (b,) or not ((lengths > 0) & (lengths <= frames)).all():
            raise ValueError("Frame lengths must have shape [B] and lie in [1, F]")

        motion_physical = motion * std[None, None, :] + mean[None, None, :]

        # JA: With joints_num=22, recover_from_ric reads 3 * (22 - 1) position
        # features for the non-root joints, undoes root yaw, adds root XZ
        # translation, and prepends the recovered root position. This gives
        # XYZ positions for all HumanML3D joints with shape [B, F, 22, 3].
        joints = recover_from_ric(motion_physical, 22)
        valid_frames = torch.arange(frames, device=device)[None, :] < lengths[:, None]

        # p(o_ground=1 | x_hat) = Phi((foot_y - bias) / sigma).
        # L_ground = -mean_batch(sum_valid_frames_and_feet(log p)).
        # ELBO contribution: E_q[log p(O_ground | x)]; here evaluated at x_hat.
        ground_penetration_nll = torch.zeros((), device=device)
        if self.use_penetration:
            ground_penetration_nll = self.ground_penetration_nll(
                joints, valid_frames, foot_height_bias, foot_height_sigma, sequence_t,
            )

        # Contact virtual observation (PDF Eq. 43): c_PIDM * R_contact / (2 Sigma_t), with
        # Sigma_t the DDPM posterior variance at the sequence's shared timestep (t=0 -> t=1).
        contact_consistency_nll = 0.0
        contact_terms = {}
        if contact_states is not None:
            contact_terms = self.contact_sticking_residual(
                joints, geometry.reshape(b, 2, -1), contact_states[..., :frames], lengths,
                support_heights=support_heights[..., :frames], ground_height=foot_height_bias,
                floor_threshold=self.floor_threshold, nonflat_pitch=self.nonflat_pitch,
                return_terms=True,
            )
            sigma_t = torch.as_tensor(
                self.DiffMLPs.train_diffusion.posterior_variance, device=device, dtype=torch.float64,
            )[sequence_t.to(device=device, dtype=torch.long).clamp_min(1)]
            residual = sum(contact_terms.values())
            contact_consistency_nll = (self.c_pidm * residual.double() / (2.0 * sigma_t)).mean().float()

        # Balance likelihood p(O_balance | x_hat): formulation pending.
        # L_balance = -mean_batch(log p(O_balance | x_hat)).
        # ELBO contribution: E_q[log p(O_balance | x)]; disabled for now.
        balance_nll = 0.0

        # Energy likelihood p(O_energy | x_hat): formulation pending.
        # L_energy = -mean_batch(log p(O_energy | x_hat)).
        # ELBO contribution: E_q[log p(O_energy | x)]; disabled for now.
        mechanical_energy_consistency_nll = 0.0

        physics_nll = (
            ground_penetration_nll
            + contact_consistency_nll
            + balance_nll
            + mechanical_energy_consistency_nll
        )
        physics_metrics = get_physics_metrics(joints, valid_frames)
        if contact_terms:
            physics_metrics['contact_nll'] = contact_consistency_nll.detach()
            for name, value in contact_terms.items():
                physics_metrics[f'contact_{name}_residual'] = value.mean().detach()
        if self.use_penetration:
            physics_metrics['penetration_nll'] = ground_penetration_nll.detach()

        return physics_nll, physics_metrics

    def ground_penetration_nll(
        self, joints, valid_frames, foot_height_bias, foot_height_sigma, sequence_t,
        return_per_example=False,
    ):
        """Sum calibrated foot-ground NLLs, then average over the batch."""
        foot_y = joints[..., [7, 10, 8, 11], 1]
        valid = valid_frames[..., None]

        # Give padding a benign log-CDF input before excluding its likelihood.
        foot_y = torch.where(
            valid, foot_y, torch.full_like(foot_y, foot_height_bias),
        )
        alpha_bar = torch.as_tensor(
            self.DiffMLPs.train_diffusion.alphas_cumprod,
            device=joints.device,
            dtype=torch.float64,
        )[sequence_t.to(device=joints.device, dtype=torch.long)]
        sigma_phys_t = (
            torch.as_tensor(foot_height_sigma, device=joints.device, dtype=torch.float64)
            / alpha_bar.sqrt()
        )
        # Float64 avoids log-CDF gradient cancellation for extreme early predictions.
        standardized_height = (
            foot_y.double() - foot_height_bias
        ) / sigma_phys_t[:, None, None]
        point_nll = -torch.special.log_ndtr(standardized_height)
        sequence_nll = torch.where(valid, point_nll, torch.zeros_like(point_nll)).sum((1, 2))
        return sequence_nll if return_per_example else sequence_nll.mean()


def physmard_ddpm_xl(**kwargs):
    return PhysMARD(
        latent_dim=1024, ff_size=4096, num_layers=1, num_heads=16,
        dropout=0.2, clip_dim=512, diffmlps_model="DDPM-XL",
        diffmlps_batch_mul=4, cond_drop_prob=0.1, **kwargs,
    )


