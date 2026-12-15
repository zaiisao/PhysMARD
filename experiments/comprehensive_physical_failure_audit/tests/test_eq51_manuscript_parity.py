"""Independent numerical parity for the four-coordinate manuscript Eq. 51."""
import torch
from models.PhysMARD import PhysMARD
from models.foot_contact.source.geometry import load_support_geometry
from models.foot_contact.source.model import flat_ankle_to_toe_angle, foot_frame, support_point_positions


def independent_eq51(joints, geometry, states, lengths, c):
    batch, frames = joints.shape[:2]
    ankle_ids, toe_ids = (7, 8), (10, 11)
    ankle = joints[:, :, ankle_ids]
    toe = joints[:, :, toe_ids]
    geom = geometry.reshape(batch * 2, 6)
    points = support_point_positions(
        ankle.permute(0, 2, 1, 3).reshape(batch * 2, frames, 3),
        toe.permute(0, 2, 1, 3).reshape(batch * 2, frames, 3), geom,
    ).reshape(batch, 2, frames, 3, 3)
    valid = torch.arange(frames)[None, None, :] < lengths[:, None, None]

    support_id = torch.where(states >= 5, 2, 1)
    chosen = points.gather(3, support_id[..., None, None].expand(-1, -1, -1, 1, 3)).squeeze(3)
    air = states == 0
    hmean = torch.where(air, c['air_height_mean'], 0.0)
    hsd = torch.where(air, c['air_height_sd'], c['contact_height_sd'])
    height = (((chosen[..., 1] - hmean) / hsd).square() * valid).sum((1, 2))

    pitch = foot_frame(
        ankle.permute(0, 2, 1, 3).reshape(batch * 2, frames, 3),
        toe.permute(0, 2, 1, 3).reshape(batch * 2, frames, 3),
    )[-1].reshape(batch, 2, frames)
    flat = (states == 1) | (states == 2)
    flat_angle = flat_ankle_to_toe_angle(geom).reshape(batch, 2)
    pmean = torch.where(flat, flat_angle[..., None], c['other_pitch_mean'])
    psd = torch.where(flat, c['flat_pitch_sd'], c['other_pitch_sd'])
    pitch_term = (((pitch - pmean) / psd).square() * valid).sum((1, 2))

    velocity = torch.zeros(batch, device=joints.device, dtype=joints.dtype)
    if frames > 1:
        prev, cur = states[:, :, :-1], states[:, :, 1:]
        dest = torch.where(cur >= 5, 2, 1)
        pnext = points[:, :, 1:].gather(3, dest[..., None, None].expand(-1, -1, -1, 1, 3)).squeeze(3)
        pprev = points[:, :, :-1].gather(3, dest[..., None, None].expand(-1, -1, -1, 1, 3)).squeeze(3)
        v = 20.0 * (pnext[..., (0, 2)] - pprev[..., (0, 2)])
        flat_pair = ((prev >= 1) & (prev <= 2) & (cur >= 1) & (cur <= 2))
        ball_pair = ((prev >= 3) & (prev <= 4) & (cur >= 3) & (cur <= 4))
        toe_pair = (prev >= 5) & (cur >= 5)
        stick = (prev == cur) & ((cur == 1) | (cur == 3) | (cur == 5))
        slide = (flat_pair | ball_pair | toe_pair) & ~stick
        sd = torch.where(stick, c['stick_speed_sd'], torch.where(slide, c['slide_speed_sd'], c['free_speed_sd']))
        valid_edge = valid[:, :, 1:] & valid[:, :, :-1]
        velocity = ((v / sd[..., None]).square().sum(-1) * valid_edge).sum((1, 2))
    return {'height': height, 'pitch': pitch_term, 'velocity': velocity}


def test_eq51_components_match_independent_paper_equations_with_padding():
    torch.manual_seed(20261216)
    device = torch.device('cpu')
    support = load_support_geometry()
    geometry = torch.tensor(
        [support[side]['mean'] for side in ('left', 'right')], dtype=torch.float32
    ).reshape(1, 12).repeat(3, 1)
    batch, frames = 3, 9
    joints = torch.randn(batch, frames, 22, 3) * 0.025
    joints[:, :, 0, 1] += 0.95
    joints[:, :, 7, 1] += 0.10
    joints[:, :, 8, 1] += 0.10
    joints[:, :, 10, 0] += 0.20
    joints[:, :, 11, 0] += 0.20
    states = torch.randint(0, 7, (batch, 2, frames))
    lengths = torch.tensor([9, 6, 2])
    cal = {
        'air_height_mean': 0.08,
        'air_height_sd': 0.12,
        'contact_height_sd': 0.025,
        'flat_pitch_sd': 0.2,
        'other_pitch_mean': 0.04,
        'other_pitch_sd': 0.3,
        'stick_speed_sd': 0.18,
        'slide_speed_sd': 0.42,
        'free_speed_sd': 1.1,
    }
    got = PhysMARD.contact_sticking_residual(
        joints, geometry, states, lengths, contact_calibration=cal, return_terms=True,
    )
    expected = independent_eq51(joints, geometry, states, lengths, cal)
    for name in ('height', 'pitch', 'velocity'):
        assert torch.allclose(got[name], expected[name], atol=2e-5, rtol=2e-5), name

