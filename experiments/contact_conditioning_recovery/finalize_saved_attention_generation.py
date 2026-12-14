#!/usr/bin/env python3
"""Finish scoring the already saved attention-generation arrays; never regenerates."""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path.cwd()))
import physmard_attention_generation_probe as probe
import physmard_dropout_probe as assets
from models.foot_contact.source.model import support_point_positions
from utils.motion_process import recover_from_ric


def read_rows(path):
    rows = []
    with Path(path).open(newline='') as handle:
        for row in csv.DictReader(handle):
            for key, value in list(row.items()):
                if key in ('arm', 'variant', 'mode', 'plan', 'motion_id', 'category'):
                    continue
                row[key] = int(value) if key in ('panel_index', 'seed') else float(value)
            rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', default='physmard_attention_generation_probe_results')
    ap.add_argument('--device', default='cuda:0')
    args = ap.parse_args()
    root = Path(args.input)
    archive = np.load(root / 'generated_motions.npz', allow_pickle=False)
    motions = archive['generated_physical']
    rows = read_rows(root / 'per_case.csv')
    if len(rows) != len(motions):
        raise RuntimeError(f'Rows/array mismatch: {len(rows)} != {len(motions)}')
    panel = json.loads(assets.PANEL.read_text())['items']
    items = [panel[int(row['panel_index'])] for row in rows]
    lengths = np.asarray([int(row['lengths']) for row in rows]) if 'lengths' in rows[0] else archive['lengths']
    em, es = (np.load(assets.EVAL / f'eval_{k}.npy').astype(np.float32) for k in ('mean', 'std'))
    device = torch.device(args.device)
    scores = probe.semantic_scores(motions, items, lengths, em, es, device, 32)
    for row, (clip_alignment, matching_distance) in zip(rows, scores):
        row.update(clip_alignment=clip_alignment, matching_distance=matching_distance)

    indices = archive['case_indices']
    case_lookup = {int(index): i for i, index in enumerate(indices)}
    intervals, interiors = archive['case_intervals'], archive['case_interiors']
    geometry = archive['case_geometry']
    case_data = {int(index): dict(interval=tuple(map(int, intervals[i])),
                                  interior=tuple(map(int, interiors[i])))
                 for i, index in enumerate(indices)}
    worlds, supports = [], []
    for i, row in enumerate(rows):
        n = int(archive['lengths'][i])
        case_i = case_lookup[int(row['panel_index'])]
        physical = torch.as_tensor(motions[i, :n], dtype=torch.float32)[None]
        joints = recover_from_ric(physical, 22)[0]
        points = support_point_positions(
            joints[:, [7, 8]].transpose(0, 1), joints[:, [10, 11]].transpose(0, 1),
            torch.as_tensor(geometry[case_i].reshape(2, 6), dtype=torch.float32),
        )
        worlds.append(joints.numpy())
        supports.append(points.numpy())

    lookup = {(row['arm'], row['variant'], row['mode'], row['panel_index'], row['seed'], row['plan']): i
              for i, row in enumerate(rows)}
    meta = ('arm', 'variant', 'mode', 'plan', 'motion_id', 'panel_index', 'seed', 'category')
    fields = [key for key in rows[0] if key not in meta]
    contrasts = []
    for key, hi in lookup.items():
        arm, variant, mode, panel_index, seed, plan = key
        for high, low in (('shifted', 'natural'), ('slide', 'stick'), ('air', 'stick')):
            if plan != high:
                continue
            lo = lookup[(arm, variant, mode, panel_index, seed, low)]
            case = case_data[panel_index]
            row = dict(arm=arm, variant=variant, mode=mode,
                       motion_id=rows[hi]['motion_id'], panel_index=panel_index, seed=seed,
                       contrast=high + '_minus_' + low)
            row.update({'delta_' + field: rows[hi][field] - rows[lo][field] for field in fields})
            row.update({'response_' + field: value for field, value in probe.response(
                worlds[lo], worlds[hi], supports[lo], supports[hi],
                case['interval'], case['interior']).items()})
            contrasts.append(row)

    probe.write_csv(root / 'per_case.csv', rows)
    probe.write_csv(root / 'paired_contrasts.csv', contrasts)
    summary = probe.summarize(rows, contrasts, assets.cluster_ci)
    summary['manifest'] = dict(
        indices=list(probe.INDICES), plans=list(probe.PLANS), modes=list(probe.MODES),
        seeds=list(probe.SEEDS), outer=probe.OUTER, cfg=probe.CFG, FPS=probe.FPS,
        n_generated=len(rows), n_plan_contrasts=len(contrasts),
        inner_sampler='native p_sample_loop (DDPM)', inner_steps=50,
        source_arrays='previously saved generated_motions.npz; no generation rerun',
        intervals={str(index): dict(edit=case_data[int(index)]['interval'],
                                    score=case_data[int(index)]['interior']) for index in indices},
    )
    (root / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    print(f'Completed semantic scoring and paired summaries for {len(rows)} saved motions.', flush=True)


if __name__ == '__main__':
    main()
