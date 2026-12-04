import numpy as np
import torch

from models.MARDM import MARDM
from models.PhysMARD import PhysMARD
from models.contact_cvae import (GeometryContactPrior, geometry_contact_prior_kl,
                                 geometry_contact_prior_distillation_loss)


def _model(contact_conditioning):
    return MARDM(
        ae_dim=8,
        cond_mode='uncond',
        latent_dim=16,
        ff_size=32,
        num_layers=2,
        num_heads=4,
        dropout=0.0,
        clip_dim=8,
        diffmlps_model='DDPM-XL',
        diffmlps_batch_mul=1,
        contact_conditioning=contact_conditioning,
        prediction='xstart',
    )


def test_contact_attention_zero_output_preserves_pretrained_function():
    torch.manual_seed(23)
    base = _model(False).eval()
    extended = _model(True).eval()
    common = {
        name: value for name, value in base.state_dict().items()
        if name in extended.state_dict()
    }
    result = extended.load_state_dict(common, strict=False)
    assert not result.unexpected_keys
    assert all(
        key.startswith(('contact_adapter.', 'MARTransformer.'))
        for key in result.missing_keys
    )

    x = torch.randn(2, 3, 8)
    condition = torch.zeros(2, 16)
    padding = torch.tensor([[False, False, False], [False, False, True]])
    geometry = torch.randn(2, 12)
    states = torch.randint(0, 7, (2, 2, 12))

    base_output = base(x, condition, padding)
    contact = extended.contact_tokens(geometry, states, padding)
    extended_output = extended(x, condition, padding, contact=contact)
    torch.testing.assert_close(extended_output, base_output, rtol=0, atol=0)

    output_loss = extended_output.square().sum()
    output_loss.backward()
    for block in extended.MARTransformer:
        for attention in (block.geometry_cross_attn, block.contact_cross_attn):
            assert torch.count_nonzero(attention.output.weight.detach()) == 0
            assert attention.output.weight.grad is not None
            assert torch.isfinite(attention.output.weight.grad).all()
            assert attention.output.weight.grad.norm() > 0


def test_geometry_conditioned_markov_prior_distillation_is_finite_and_differentiable():
    torch.manual_seed(41)
    batch, frames, states = 2, 5, 7
    q_init = torch.randn(batch, 2, states)
    q_frame = torch.randn(batch, 2, frames, states)
    q_edge = torch.randn(batch, 2, frames - 1, states, states)
    text = torch.randn(batch, 32)
    geometry = torch.randn(batch, 12)
    lengths = torch.tensor([5, 3])
    prior = GeometryContactPrior(text_dim=32, hidden_dim=24)
    kl = geometry_contact_prior_kl(
        q_init, q_frame, q_edge, text, geometry, lengths, prior=prior
    )
    assert kl.shape == (batch,)
    assert torch.isfinite(kl).all()
    assert (kl >= -1e-5).all()
    kl.sum().backward()
    assert prior.initial.weight.grad is not None
    assert torch.isfinite(prior.initial.weight.grad).all()

    prior.zero_grad(set_to_none=True)
    gamma = torch.softmax(q_frame.detach(), -1)
    xi = torch.softmax(q_edge.detach().flatten(-2), -1).reshape(batch, 2, frames - 1, states, states)
    loss = geometry_contact_prior_distillation_loss(
        prior, text, torch.randn(batch, 12), gamma, xi, lengths
    )
    assert loss.ndim == 0 and torch.isfinite(loss)
    loss.backward()
    assert prior.transition.weight.grad is not None
    assert torch.isfinite(prior.transition.weight.grad).all()


def test_eq51_fixed_length_residual_scores_airborne_and_uses_state_specific_velocity():
    batch, frames = 3, 3
    joints = torch.zeros(batch, frames, 22, 3)
    for ankle, toe in ((7, 10), (8, 11)):
        joints[:, :, toe, 0] = 0.2
        joints[:, :, ankle, 1] = 0.4
        joints[:, :, toe, 1] = 0.4
    # Translate both support landmarks at 0.1 m per frame (2 m/s at 20 Hz).
    joints[:, :, [7, 8, 10, 11], 0] += torch.arange(frames)[None, :, None] * 0.1
    geometry = torch.zeros(batch, 12)
    geometry[:, [0, 6]] = -0.2  # heel offset; a_heel != a_ball defines a flat pitch
    geometry[:, [4, 10]] = 0.2  # toe-tip offset
    joints.requires_grad_()
    geometry.requires_grad_()
    lengths = torch.full((batch,), frames, dtype=torch.long)
    states = torch.zeros(batch, 2, frames, dtype=torch.long)
    states[0] = 1  # flat sticking
    states[1] = 2  # flat sliding
    states[2] = 0  # airborne still has a proper height term
    calibration = {
        'air_height_mean': 0.4, 'air_height_sd': 0.1, 'contact_height_sd': 0.1,
        'flat_pitch_sd': 0.2, 'other_pitch_mean': 0., 'other_pitch_sd': 0.3,
        'stick_speed_sd': 0.1, 'slide_speed_sd': 1., 'free_speed_sd': 10.,
    }

    terms = PhysMARD.contact_sticking_residual(
        joints, geometry, states, lengths, contact_calibration=calibration, return_terms=True,
    )
    # The first-frame velocity entries are exactly zero; velocity terms span two dimensions.
    torch.testing.assert_close(terms['velocity'], torch.tensor([1600., 16., 0.16]))
    assert terms['height'][2] == 0  # airborne support height matches its learned mean
    assert terms['height'][0] > 0  # contact remains scored even with a nonzero height error
    assert terms['pitch'][2] == 0  # airborne pitch uses the learned non-flat pitch distribution
    assert torch.isfinite(terms['pitch']).all()
    sum(value.sum() for value in terms.values()).backward()
    assert joints.grad is not None and torch.isfinite(joints.grad).all()
    assert geometry.grad is None  # geometry is detached inside virtual-observation term (B)


def test_eq51_matches_independent_numpy_reference_for_all_states_and_transition_pairs():
    # Every ordered state pair occurs at frame 1; frame 2 repeats the destination
    # to exercise sticking transitions. This covers all seven emissions and all
    # free/sliding/sticking velocity classes without reusing implementation helpers.
    pairs = [(i, j) for i in range(7) for j in range(7)]
    batch, frames = len(pairs), 3
    joints = torch.zeros(batch, frames, 22, 3)
    geometry = torch.tensor([-.30, -.50, .85, -.18, 1.40, .06] * 2).repeat(batch, 1)
    for b in range(batch):
        for t in range(frames):
            angle = .10 + .025 * t
            for ankle_id, toe_id, z_shift in ((7, 10, 0.0), (8, 11, .03)):
                ankle = np.array([.04 * t + .002 * b, .18 + .01 * t, z_shift + .006 * t])
                toe = ankle + .145 * np.array([np.cos(angle), np.sin(angle), .03])
                joints[b, t, ankle_id] = torch.tensor(ankle, dtype=torch.float32)
                joints[b, t, toe_id] = torch.tensor(toe, dtype=torch.float32)
    states = torch.zeros(batch, 2, frames, dtype=torch.long)
    for b, (previous, current) in enumerate(pairs):
        states[b, :, 0] = previous
        states[b, :, 1:] = current
    lengths = torch.full((batch,), frames, dtype=torch.long)
    lengths[0] = 2  # padded final frame and transition must contribute nothing
    calibration = {
        'air_height_mean': .11, 'air_height_sd': .08, 'contact_height_sd': .04,
        'flat_pitch_sd': .17, 'other_pitch_mean': -.22, 'other_pitch_sd': .31,
        'stick_speed_sd': .07, 'slide_speed_sd': .24, 'free_speed_sd': .61,
    }
    got = PhysMARD.contact_sticking_residual(
        joints, geometry, states, lengths, contact_calibration=calibration, return_terms=True,
    )

    ref = {'height': np.zeros(batch), 'pitch': np.zeros(batch), 'velocity': np.zeros(batch)}
    geom_np = geometry.numpy().reshape(batch, 2, 3, 2)
    joints_np = joints.numpy()
    for b in range(batch):
        for side, (ankle_id, toe_id) in enumerate(((7, 10), (8, 11))):
            points_by_t = []
            pitch_by_t = []
            for t in range(frames):
                ankle, toe = joints_np[b, t, ankle_id], joints_np[b, t, toe_id]
                direction = toe - ankle
                length = np.linalg.norm(direction)
                direction = direction / length
                up = np.array([0., 1., 0.]) - direction[1] * direction
                up = up / np.linalg.norm(up)
                coords = geom_np[b, side]
                points_by_t.append(np.stack([
                    ankle + length * (a * direction + n * up) for a, n in coords
                ]))
                pitch_by_t.append(np.arcsin(direction[1]))
            for t in range(int(lengths[b])):
                state = int(states[b, side, t])
                support_id = 2 if state >= 5 else 1
                height = points_by_t[t][support_id, 1]
                if state == 0:
                    ref['height'][b] += ((height - calibration['air_height_mean']) / calibration['air_height_sd']) ** 2
                else:
                    ref['height'][b] += (height / calibration['contact_height_sd']) ** 2
                if state in (1, 2):
                    heel, pad = geom_np[b, side, 0], geom_np[b, side, 1]
                    flat_target = np.arctan(-(heel[1] - pad[1]) / (heel[0] - pad[0]))
                    target, sd = flat_target, calibration['flat_pitch_sd']
                else:
                    target, sd = calibration['other_pitch_mean'], calibration['other_pitch_sd']
                ref['pitch'][b] += ((pitch_by_t[t] - target) / sd) ** 2
            for t in range(1, int(lengths[b])):
                previous, current = int(states[b, side, t - 1]), int(states[b, side, t])
                support_id = 2 if current >= 5 else 1
                velocity = (points_by_t[t][support_id, [0, 2]] -
                            points_by_t[t - 1][support_id, [0, 2]]) / .05
                same_region = ((1 <= previous <= 2 and 1 <= current <= 2) or
                               (3 <= previous <= 4 and 3 <= current <= 4) or
                               (previous >= 5 and current >= 5))
                sticking = previous == current and current in (1, 3, 5)
                if sticking:
                    sd = calibration['stick_speed_sd']
                elif same_region:
                    sd = calibration['slide_speed_sd']
                else:
                    sd = calibration['free_speed_sd']
                ref['velocity'][b] += float(np.square(velocity / sd).sum())
    for name in ref:
        torch.testing.assert_close(got[name], torch.tensor(ref[name], dtype=got[name].dtype), rtol=2e-5, atol=2e-4)


def test_decoder_time_major_accepts_channel_first_autoencoder_output():
    decoded = torch.randn(2, 67, 48)
    converted = PhysMARD.decoder_time_major(decoded)
    assert converted.shape == (2, 48, 67)
    torch.testing.assert_close(converted, decoded.transpose(1, 2))
