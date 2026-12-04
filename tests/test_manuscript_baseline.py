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
