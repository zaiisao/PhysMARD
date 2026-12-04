"""Bounded CPU replay of the packaged historical foot-contact model on two stairs clips."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from models.foot_contact.inference import (
    STATE_NAMES,
    load_model,
    support_set_posterior,
)
from models.foot_contact.source.model import chain_marginals, support_point_positions


OUT = Path(__file__).resolve().parent
DATA = Path('/disk4/jaehoon/HumanML3D/new_joints')
SEED = 95095
FPS = 20
torch.set_num_threads(4)
torch.manual_seed(SEED)
model = load_model('cpu').eval()

# HumanML3D 22-joint kinematic tree.
EDGES = [
    (0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7),
    (7, 8), (8, 9), (9, 10), (10, 11), (0, 12), (12, 13), (13, 14),
    (14, 15), (15, 16), (16, 17), (17, 18), (18, 19), (19, 20), (20, 21),
    (0, 22),
]
# Keep valid HumanML3D edges only (joint indices 0..21).
EDGES = [(a, b) for a, b in EDGES if b < 22]


def summarize_motion(motion_id):
    joints = np.load(DATA / f'{motion_id}.npy').astype(np.float32)
    if joints.ndim != 3 or joints.shape[1:] != (22, 3):
        raise ValueError(f'{motion_id}: expected [T,22,3], got {joints.shape}')
    joints_t = torch.from_numpy(joints)
    geometry, levels, hypotheses, potentials, log_q_h, lengths = support_set_posterior(joints_t, model)
    frames = len(joints)
    state_p = torch.zeros((2, frames, 7), dtype=torch.float64)
    level_state_p = torch.zeros((2, frames, 7, len(levels)), dtype=torch.float64)
    weights = log_q_h.exp()
    for h_index, subset in enumerate(hypotheses):
        init, emission, edge = potentials[h_index]
        gamma, _ = chain_marginals(init, emission, edge, lengths)
        gamma = gamma.reshape(2, frames, 7, len(subset)).double()
        state_p += weights[h_index].double() * gamma.sum(-1)
        for local_index, global_index in enumerate(subset):
            level_state_p[..., global_index] += weights[h_index].double() * gamma[..., local_index]

    p_contact = state_p[..., 1:].sum(-1)
    contact_level_p = level_state_p[..., 1:, :].sum(-2)
    contact_level_cond = contact_level_p / p_contact.clamp_min(1e-12)[..., None]
    active = p_contact > 0.5
    level_ids = torch.tensor([float(x.detach()) for x in levels], dtype=torch.float64)
    map_state = state_p.argmax(-1).numpy()
    map_level = contact_level_p.argmax(-1).numpy()
    geometry_np = geometry.detach().cpu().numpy().reshape(2, 6)
    support_points = support_point_positions(
        joints_t[None, :, 7], joints_t[None, :, 10], torch.from_numpy(geometry_np[:1])
    ) if False else None

    # Support points are returned for both feet from the model's learned geometry sample.
    from models.foot_contact.inference import ankle_toe_from_joints
    foot_batch = ankle_toe_from_joints(joints_t.numpy(), torch.device('cpu'))
    points = support_point_positions(foot_batch['ankle'], foot_batch['toe'], torch.from_numpy(geometry_np))
    # State -> support point index: airborne/flat/forefoot use pad, toe-tip states use tip.
    state_to_point = torch.tensor([1, 1, 1, 1, 1, 2, 2])
    state_point = points[:, :, state_to_point, :]
    state_onehot = torch.nn.functional.one_hot(torch.from_numpy(map_state), 7).double()
    selected_point = (state_point.permute(0, 1, 2, 3) * state_onehot[..., None]).sum(2).numpy()

    ankle = foot_batch['ankle'].numpy()
    toe = foot_batch['toe'].numpy()
    ankle_speed = np.linalg.norm(np.diff(ankle, axis=1), axis=-1) * FPS
    toe_speed = np.linalg.norm(np.diff(toe, axis=1), axis=-1) * FPS
    point_speed = np.linalg.norm(np.diff(selected_point, axis=1), axis=-1) * FPS
    same_stick_region = np.isin(map_state[:, :-1], [1, 3, 5]) & np.isin(map_state[:, 1:], [1, 3, 5])
    same_region = (map_state[:, :-1] // 2) == (map_state[:, 1:] // 2)
    sticking_pairs = same_stick_region & same_region & active[:, :-1].numpy() & active[:, 1:].numpy()
    sticking_speed = point_speed[sticking_pairs]

    contact_state_fraction = (state_p[..., 1:] / p_contact.clamp_min(1e-12)[..., None]).mean((0, 1)).numpy()
    region_names = ['flat', 'forefoot', 'toe_tip']
    region_fraction = [float(contact_state_fraction[i * 2:(i + 1) * 2].sum()) for i in range(3)]
    active_pairs = active[:, :-1].numpy() & active[:, 1:].numpy()
    level_switches = int(((map_level[:, 1:] != map_level[:, :-1]) & active_pairs).sum())
    region_switches = int(((map_state[:, 1:] // 2 != map_state[:, :-1] // 2) & active_pairs).sum())
    correct_level_confidence = contact_level_cond.max(-1).values[p_contact > 0.5]

    result = {
        'motion_id': motion_id,
        'frames': frames,
        'device': 'cpu',
        'seed': SEED,
        'checkpoint': str(Path(__file__).resolve().parents[3] / 'models/foot_contact/checkpoints/humanml3d_best.pt'),
        'candidate_support_levels_m': level_ids.tolist(),
        'support_hypotheses': [list(h) for h in hypotheses],
        'support_hypothesis_posterior': weights.tolist(),
        'state_order': list(STATE_NAMES),
        'state_occupancy_all_frames': state_p.mean((0, 1)).tolist(),
        'state_occupancy_given_contact': contact_state_fraction.tolist(),
        'contact_probability_mean': float(p_contact.mean()),
        'sticking_probability_given_contact': float(contact_state_fraction[[0, 2, 4]].sum()),
        'sliding_probability_given_contact': float(contact_state_fraction[[1, 3, 5]].sum()),
        'contact_region_probability_given_contact': dict(zip(region_names, region_fraction)),
        'mean_max_support_level_probability_given_contact': float(correct_level_confidence.mean()),
        'historical_correct_level_accuracy': None,
        'historical_correct_level_accuracy_note': 'No independent framewise reference annotation was found for these two motions; posterior confidence is not accuracy.',
        'support_level_switches_while_contact': level_switches,
        'contact_region_switches_while_contact': region_switches,
        'ankle_displacement_mean_m_per_frame': ankle_speed.mean(1).tolist(),
        'toe_displacement_mean_m_per_frame': toe_speed.mean(1).tolist(),
        'ankle_speed_mean_m_s': ankle_speed.mean(1).tolist(),
        'toe_speed_mean_m_s': toe_speed.mean(1).tolist(),
        'plantar_support_point_speed_mean_m_s': point_speed.mean(1).tolist(),
        'persistent_sticking_support_point_speed_mean_m_s': float(sticking_speed.mean()) if sticking_speed.size else None,
        'persistent_sticking_support_point_speed_p95_m_s': float(np.quantile(sticking_speed, .95)) if sticking_speed.size else None,
        'persistent_sticking_pair_count': int(sticking_speed.size),
    }

    np.savez_compressed(
        OUT / f'{motion_id}_posterior.npz',
        joints=joints,
        candidate_levels_m=level_ids.numpy(),
        state_probability=state_p.numpy(),
        state_level_probability=level_state_p.numpy(),
        contact_level_probability=contact_level_cond.numpy(),
        map_state=map_state,
        map_level=map_level,
        sampled_geometry=geometry_np,
    )
    render_staircase(motion_id, joints, selected_point, map_state, map_level, active.numpy(), level_ids.numpy())
    return result


def render_staircase(motion_id, joints, support_points, map_state, map_level, active, levels):
    width, height = 960, 700
    scale = min((width - 150) / max(np.ptp(joints[..., 0]), 0.5), (height - 170) / max(np.ptp(joints[..., 1]), 0.6))
    x_mid = (float(joints[..., 0].min()) + float(joints[..., 0].max())) / 2
    y_low = min(float(joints[..., 1].min()), float(levels.min())) - .12
    y_high = max(float(joints[..., 1].max()), float(levels.max())) + .12
    x_range = max(float(joints[..., 0].max() - joints[..., 0].min()), .5)

    def px(x): return int(width / 2 + (x - x_mid) * scale)
    def py(y): return int(height - 90 - (y - y_low) * scale)

    colors = [(30, 100, 230), (220, 75, 55)]
    level_colors = [(145, 145, 145)] * len(levels)
    video_path = OUT / f'{motion_id}_fixed_camera.mp4'
    encoder = subprocess.Popen(
        ['/usr/bin/ffmpeg', '-loglevel', 'error', '-y', '-f', 'rawvideo', '-vcodec', 'rawvideo',
         '-pix_fmt', 'rgb24', '-s', f'{width}x{height}', '-r', str(FPS), '-i', '-',
         '-an', '-vcodec', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '20', str(video_path)],
        stdin=subprocess.PIPE,
    )
    for frame in range(len(joints)):
        image = Image.new('RGB', (width, height), (250, 250, 248))
        draw = ImageDraw.Draw(image)
        for li, level in enumerate(levels):
            y = py(float(level))
            draw.line((65, y, width - 50, y), fill=level_colors[li], width=2)
            draw.text((width - 45, y - 8), f'L{li}: {level:.3f} m', fill=(70, 70, 70))
        for a, b in EDGES:
            draw.line((px(joints[frame, a, 0]), py(joints[frame, a, 1]),
                       px(joints[frame, b, 0]), py(joints[frame, b, 1])), fill=(35, 35, 35), width=4)
        for j in range(22):
            x, y = px(joints[frame, j, 0]), py(joints[frame, j, 1])
            draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill=(30, 30, 30))
        for side, (ankle_idx, toe_idx) in enumerate(((7, 10), (8, 11))):
            c = colors[side]
            for j in (ankle_idx, toe_idx):
                x, y = px(joints[frame, j, 0]), py(joints[frame, j, 1])
                draw.ellipse((x - 7, y - 7, x + 7, y + 7), fill=c)
            if active[side, frame]:
                x, y = px(support_points[side, frame, 0]), py(support_points[side, frame, 1])
                draw.ellipse((x - 8, y - 8, x + 8, y + 8), outline=c, width=3)
                draw.text((x + 10, y - 13), f'{side}:{levels[map_level[side, frame]]:.2f}m', fill=c)
        draw.text((30, 20), f'{motion_id}  frame {frame}/{len(joints)-1}  |  original motion, no smoothing', fill=(10, 10, 10))
        draw.text((30, height - 42), 'Blue=left, red=right; circles mark inferred contact support points; horizontal lines are all B6 support levels.', fill=(40, 40, 40))
        encoder.stdin.write(np.asarray(image).tobytes())
    encoder.stdin.close()
    if encoder.wait() != 0:
        raise RuntimeError(f'ffmpeg failed while writing {video_path}')


def main():
    results = [summarize_motion(motion_id) for motion_id in ('005285', '009035')]
    out = {'model': 'packaged original structured foot-contact VAE + current unrestricted B6 support-set inference',
           'inference_seed': SEED, 'geometry_draws': 1, 'device': 'cpu', 'results': results}
    (OUT / 'replay_metrics.json').write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
