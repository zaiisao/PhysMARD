"""Render a small synchronized orthographic contact-review set from saved arrays."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
import numpy as np
import torch

from models.foot_contact.source.model import support_point_positions
from utils.motion_process import recover_from_ric


STATE_LABELS = ('air', 'flat stick', 'flat slide', 'forefoot stick',
                'forefoot slide', 'toe stick', 'toe slide')
STATE_COLORS = ('#a6cee3', '#1f78b4', '#6baed6', '#33a02c',
                 '#b2df8a', '#e31a1c', '#fb9a99')
FOOT_COLORS = ('#d62728', '#1f77b4')
JOINT_LINKS = ((4, 7), (7, 10), (5, 8), (8, 11))
JOINTS = (4, 5, 7, 8, 10, 11)


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def recover_motion(motion):
    tensor = torch.as_tensor(motion, dtype=torch.float32)[None]
    joints = recover_from_ric(tensor, 22)[0].cpu().numpy()
    return joints


def landmarks(joints, geometry):
    ankle = np.stack((joints[:, 7], joints[:, 8]), axis=0)
    toe = np.stack((joints[:, 10], joints[:, 11]), axis=0)
    with torch.no_grad():
        values = support_point_positions(
            torch.as_tensor(ankle, dtype=torch.float32),
            torch.as_tensor(toe, dtype=torch.float32),
            torch.as_tensor(geometry, dtype=torch.float32).reshape(2, 6),
        )
    return values.cpu().numpy()


def project(points, view):
    if view in ('side', 'close'):
        return points[..., 0], points[..., 1]
    if view == 'front':
        return points[..., 2], points[..., 1]
    return points[..., 0], points[..., 2]


def apply_axis(ax, view, bounds):
    xlim, ylim = bounds
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect('equal', adjustable='box')
    ax.grid(True, alpha=0.28, linewidth=0.5)
    if view in ('side', 'front', 'close'):
        ax.axhline(0.0, color='black', linewidth=1.1, zorder=0)
        ax.set_ylabel('world Y (m)')
        ax.set_xlabel('world X (m)' if view != 'front' else 'world Z (m)')
    else:
        ax.set_xlabel('world X (m)')
        ax.set_ylabel('world Z (m)')


def bounds_for(records, view, close=False):
    xs, ys = [], []
    for record in records:
        joints, points = record
        focus_joints = (7, 8, 10, 11) if view == 'close' else JOINTS
        focus = joints[:, focus_joints]
        x, y = project(focus, view)
        xs.extend(np.ravel(x)); ys.extend(np.ravel(y))
        px, py = project(points.reshape(points.shape[0], -1, 3), view)
        xs.extend(np.ravel(px)); ys.extend(np.ravel(py))
    xmin, xmax = float(np.nanmin(xs)), float(np.nanmax(xs))
    ymin, ymax = float(np.nanmin(ys)), float(np.nanmax(ys))
    span_x = max(xmax - xmin, 0.25)
    span_y = max(ymax - ymin, 0.25)
    pad_x = 0.08 * span_x + (0.05 if close else 0.15)
    pad_y = 0.08 * span_y + (0.03 if close else 0.1)
    if view in ('side', 'front', 'close'):
        ymin = min(ymin - pad_y, -0.04)
    else:
        ymin -= pad_y
    return ((xmin - pad_x, xmax + pad_x), (ymin, ymax + pad_y))


def plot_skeleton(ax, joints, points, frame, view, close=False):
    if close:
        use_links = ((4, 7), (7, 10), (5, 8), (8, 11))
    else:
        use_links = JOINT_LINKS
    for foot, color in enumerate(FOOT_COLORS):
        ankle, toe = ((7, 10), (8, 11))[foot]
        for a, b in use_links:
            if (a, b) not in ((4, 7), (7, 10), (5, 8), (8, 11)):
                continue
            x, y = project(joints[frame, [a, b]], view)
            ax.plot(x, y, color=color, linewidth=2.2 if close else 1.6, zorder=3)
        # Recorded HumanML3D joints: ankle and foot/toe endpoint.
        x, y = project(joints[frame, [ankle, toe]], view)
        ax.scatter(x[0], y[0], s=32 if close else 22, marker='o',
                   facecolors='white', edgecolors=color, linewidths=1.3, zorder=5)
        ax.scatter(x[1], y[1], s=34 if close else 24, marker='D',
                   facecolors='white', edgecolors=color, linewidths=1.3, zorder=5)
        # Geometry-derived heel, forefoot pad and toe-tip landmarks.
        symbols = ('^', 's', '*')
        for point_id, symbol in enumerate(symbols):
            qx, qy = project(points[foot, frame, point_id][None], view)
            ax.scatter(qx[0], qy[0], s=(42 if close else 30), marker=symbol,
                       color=color, edgecolors='black', linewidths=0.35, zorder=6)


def load_review_data(args):
    root = Path(args.evaluation_dir)
    panel = json.loads(Path(args.panel).read_text())
    arrays = np.load(root / 'contact_interventions.npz')
    natural = np.load(root / 'p3_conditions.npz')
    records = json.loads((root / 'contact_interventions.json').read_text())
    model_names = arrays['model_names'].tolist()
    kinds = arrays['condition_names'].tolist()
    indices = arrays['panel_indices'].tolist()
    interventions = arrays['generated_physical']
    refs_archive = np.load(args.references)
    eval_mean, eval_std = np.load(args.eval_mean), np.load(args.eval_std)
    refs = refs_archive['normalized_motions'].astype(np.float32) * eval_std[None, None] + eval_mean[None, None]
    generated = {}
    for name in model_names:
        generated[name] = np.load(root / f'natural_{name}.npz')['generated_physical']
    return panel, natural, records, model_names, kinds, indices, interventions, refs, generated


def selected_state_path(records, panel_index, kind):
    row = next(r for r in records if r['panel_index'] == panel_index and r['condition'] == kind)
    return np.asarray((row['path_states_left'], row['path_states_right']), dtype=np.int64), np.asarray(row['geometry'], dtype=np.float32)


def make_video(args, panel, index, kind, natural, records, model_names, kinds,
               indices, intervention_arrays, refs, generated, out_dir, answer_key):
    item = panel['items'][index]
    frame_count = int(item['frames'])
    blinded_names=list(model_names)
    rng=random.Random(args.blinding_seed + 1009*index + sum(ord(c) for c in kind))
    rng.shuffle(blinded_names)
    candidate_labels=[f'Candidate {chr(ord("A")+i)}' for i in range(len(blinded_names))]
    answer_key.extend({'panel_index':index,'motion_id':item['motion_id'],'condition':kind,
                       'candidate_label':label,'model_name':name}
                      for label,name in zip(candidate_labels,blinded_names))
    if kind == 'natural':
        path = natural['contact_states'][index, :, :frame_count]
        geom = natural['geometry'][index]
        motion_list = [refs[index]] + [generated[name][index] for name in blinded_names]
    else:
        path, geom = selected_state_path(records, index, kind)
        example_idx = indices.index(index)
        cond_idx = kinds.index(kind)
        source_order=[model_names.index(name) for name in blinded_names]
        motion_list = [refs[index]] + [intervention_arrays[mi, example_idx, cond_idx]
                                        for mi in source_order]
    joint_list = [recover_motion(motion)[:frame_count] for motion in motion_list]
    point_list = [landmarks(joints, geom) for joints in joint_list]
    records_for_bounds = list(zip(joint_list, point_list))
    views = ('side', 'front', 'top', 'close')
    view_bounds = {view: bounds_for(records_for_bounds, view, view == 'close') for view in views}
    fig = plt.figure(figsize=(18, 12), constrained_layout=True)
    grid = fig.add_gridspec(5, 4, height_ratios=(1, 1, 0.78, 1.35, 0.16))
    axes = {}
    titles = ('Recorded reference', *candidate_labels)
    for col in range(4):
        for row, view in enumerate(views):
            ax = fig.add_subplot(grid[row, col])
            axes[(row, col)] = ax
            apply_axis(ax, view, view_bounds[view])
            if row == 0:
                ax.set_title(titles[col], fontsize=11)
            if col == 0:
                label = {'side': 'side, axis aligned', 'front': 'front, axis aligned',
                         'top': 'top down, axis aligned', 'close': 'feet and lower legs'}[view]
                ax.text(-0.12, 0.5, label, transform=ax.transAxes, rotation=90,
                        va='center', ha='center', fontsize=10)
            if view == 'close':
                ax.axhline(0.0, color='black', linewidth=1.4, zorder=0)
                ax.set_title('foot close-up' if col == 0 else ax.get_title(), fontsize=10)

    band = fig.add_subplot(grid[4, :])
    cmap = ListedColormap(STATE_COLORS)
    norm = BoundaryNorm(np.arange(-0.5, 7.5, 1), cmap.N)
    band.imshow(path, aspect='auto', interpolation='nearest', cmap=cmap, norm=norm,
                extent=(0, frame_count, 1.5, -0.5))
    band.set_yticks((0, 1), ('left', 'right'))
    band.set_xlim(0, frame_count)
    band.set_xlabel('frame (20 Hz; no interpolation)')
    cursor = band.axvline(0, color='black', linewidth=1.5)
    title = f"{item['motion_id']} | {item['category']} | {kind} | {item['caption']}"
    fig.suptitle(title, fontsize=12)
    legend = [
        Patch(facecolor=FOOT_COLORS[0], label='left foot'),
        Patch(facecolor=FOOT_COLORS[1], label='right foot'),
        Line2D([0], [0], marker='o', markerfacecolor='white', markeredgecolor='black',
                   linestyle='None', label='recorded ankle joint'),
        Line2D([0], [0], marker='D', markerfacecolor='white', markeredgecolor='black',
                   linestyle='None', label='recorded toe joint'),
        Line2D([0], [0], marker='^', color='black', linestyle='None', label='inferred heel'),
        Line2D([0], [0], marker='s', color='black', linestyle='None', label='inferred forefoot pad'),
        Line2D([0], [0], marker='*', color='black', linestyle='None', label='inferred toe tip'),
    ] + [Patch(facecolor=STATE_COLORS[i], label=f'{i} {STATE_LABELS[i]}') for i in range(7)]
    fig.legend(handles=legend, loc='lower center', ncol=7, fontsize=8, frameon=True)

    def update(frame):
        cursor.set_xdata((frame, frame))
        for col in range(4):
            for row, view in enumerate(views):
                ax = axes[(row, col)]
                ax.clear()
                apply_axis(ax, view, view_bounds[view])
                if row == 0:
                    ax.set_title(titles[col], fontsize=11)
                if col == 0:
                    label = {'side': 'side, axis aligned', 'front': 'front, axis aligned',
                             'top': 'top down, axis aligned', 'close': 'feet and lower legs'}[view]
                    ax.text(-0.12, 0.5, label, transform=ax.transAxes, rotation=90,
                            va='center', ha='center', fontsize=10)
                plot_skeleton(ax, joint_list[col], point_list[col], frame, view, view == 'close')
        return [cursor]

    # No coordinate transform follows the data: every panel uses one fixed world-space camera.
    anim = animation.FuncAnimation(fig, update, frames=frame_count, interval=50, blit=False)
    base = f"{item['motion_id']}_{item['category']}_{kind}"
    for speed, fps in (('normal', 20), ('half_speed', 10)):
        destination = out_dir / f'{base}_{speed}.mp4'
        writer = animation.FFMpegWriter(fps=fps, codec='libx264', bitrate=4500,
                                        extra_args=['-pix_fmt', 'yuv420p'])
        anim.save(destination, writer=writer, dpi=100)
        print(f'wrote {destination}', flush=True)
    plt.close(fig)


def main(args):
    out_dir = Path(args.output)
    if out_dir.exists():
        raise FileExistsError(f'refusing to replace visual review output: {out_dir}')
    out_dir.mkdir(parents=True)
    panel, natural, records, names, kinds, indices, interventions, refs, generated = load_review_data(args)
    videos = ((31, 'natural'), (20, 'flat_slide'), (73, 'airborne'), (88, 'toe_tip_stick'))
    if args.examples:
        videos = tuple((int(token.split(':')[0]), token.split(':')[1]) for token in args.examples)
    answer_key=[]
    review_sheet=[]
    review_manifest={'selection':'fixed panel/category IDs before inspecting generated results',
        'blinding_seed':args.blinding_seed,'panel_sha256':sha256(Path(args.panel)),
        'models_anonymized_per_clip':True,'videos':[]}
    for index, kind in videos:
        if index not in indices and kind != 'natural':
            raise ValueError(f'no saved intervention for panel index {index}, kind {kind}')
        make_video(args, panel, index, kind, natural, records, names, kinds, indices,
                   interventions, refs, generated, out_dir, answer_key)
        for label in (f'Candidate {chr(ord("A")+i)}' for i in range(len(names))):
            review_sheet.append({'panel_index':index,'motion_id':panel['items'][index]['motion_id'],
                'category':panel['items'][index]['category'],'condition':kind,'candidate':label,
                'caption_correctness_1_to_5':'','naturalness_1_to_5':'',
                'contact_adherence_1_to_5':'','legitimate_foot_lift_1_to_5':'',
                'overall_preference_1_to_5':'','comments':''})
        review_manifest['videos'].append({'panel_index':index,'motion_id':panel['items'][index]['motion_id'],
            'category':panel['items'][index]['category'],'condition':kind,
            'caption':panel['items'][index]['caption']})
    with (out_dir/'ANSWER_KEY_DO_NOT_OPEN_UNTIL_REVIEW_COMPLETE.csv').open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=('panel_index','motion_id','condition','candidate_label','model_name'))
        writer.writeheader();writer.writerows(answer_key)
    with (out_dir/'review_sheet.csv').open('w',newline='') as handle:
        fields=('panel_index','motion_id','category','condition','candidate','caption_correctness_1_to_5',
                'naturalness_1_to_5','contact_adherence_1_to_5','legitimate_foot_lift_1_to_5',
                'overall_preference_1_to_5','comments')
        writer=csv.DictWriter(handle,fieldnames=fields);writer.writeheader();writer.writerows(review_sheet)
    (out_dir/'review_manifest.json').write_text(json.dumps(review_manifest,indent=2)+'\n')
    readme = [
        'PhysMARD Scheme 2 orthographic contact review',
        'Each clip synchronizes the recorded reference and three generated candidates in separate columns.',
        'Rows are side, front, top-down, and feet/lower-legs close-up; each is an exact axis-aligned orthographic projection.',
        'Ground Y=0 and grid remain stationary. Axes share the same world scale across all models in a clip.',
        'Recorded ankle/toe joints are shown as open circles/diamonds. Heel, forefoot pad, and toe-tip markers are geometry-inferred.',
        'Contact state timeline uses codes: ' + '; '.join(f'{i}={STATE_LABELS[i]}' for i in range(7)),
        'Normal-speed videos are 20 fps; half-speed videos are 10 fps. No motion smoothing or snapping is applied.',
        'Generated candidates are independently anonymized in each clip. Do not open the answer key until scoring is complete.',
        'Use review_sheet.csv to record blinded ratings; the prior package and its answer key are unchanged.',
        'Video SHA-256:',
    ]
    for path in sorted(out_dir.glob('*.mp4')):
        readme.append(f'{path.name}  {sha256(path)}')
    (out_dir / 'README.txt').write_text('\n'.join(readme) + '\n')
    zip_path = out_dir.parent / 'PHYSMARD_SCHEME2_ORTHOGRAPHIC_CONTACT_REVIEW.zip'
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED, compresslevel=3) as archive:
        for path in sorted(out_dir.iterdir()):
            archive.write(path, path.name)
    print(f'created {zip_path} ({sha256(zip_path)})', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--evaluation-dir', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--panel', default='private/experiments/recovery_closeout_20261203/dev_panel_256.json')
    parser.add_argument('--references', default='/disk3/jaehoon/physmard_recovery_closeout_20261203/evaluation_assets/dev_generated/validation_reference_panel_256.npz')
    parser.add_argument('--eval-mean', default='utils/eval_mean_std/t2m/eval_mean.npy')
    parser.add_argument('--eval-std', default='utils/eval_mean_std/t2m/eval_std.npy')
    parser.add_argument('--examples', nargs='*', help='optional panel_index:condition pairs')
    parser.add_argument('--blinding-seed',type=int,default=241208)
    main(parser.parse_args())
