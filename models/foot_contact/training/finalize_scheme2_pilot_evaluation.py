"""Summarize saved Scheme 2 development-panel arrays without regenerating motions."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from models.foot_contact.training.evaluate_scheme2_pilot import (
    bootstrap_paired_differences, motion_quality, summarize_interventions,
    summarize_physical,
)


def main(args):
    root = Path(args.evaluation_dir)
    panel = json.loads(Path(args.panel).read_text())
    if panel.get('split') != 'HumanML3D/val.txt' or panel.get('item_count') != 256:
        raise ValueError('expected the immutable 256-item HumanML3D validation panel')
    ids = [row['motion_id'] for row in panel['items']]
    lengths = np.asarray([row['frames'] for row in panel['items']], dtype=np.int64)
    seeds = np.asarray([row['paired_generation_seed'] for row in panel['items']], dtype=np.int64)
    eval_mean = np.load(args.eval_mean).astype(np.float32)
    eval_std = np.load(args.eval_std).astype(np.float32)
    refs = np.load(args.references)['normalized_motions'].astype(np.float32)
    reference_physical = refs * eval_std[None, None] + eval_mean[None, None]

    conditions = np.load(root / 'p3_conditions.npz')
    geometry = conditions['geometry'].astype(np.float32)
    states = conditions['contact_states'].astype(np.int64)
    if conditions['motion_ids'].tolist() != ids or not np.array_equal(conditions['lengths'], lengths):
        raise ValueError('saved P3 conditions do not match the fixed panel order/lengths')
    natural = {'recorded_reference': reference_physical}
    expected_state = {'recorded_reference': (geometry, states)}
    for model, stem in (('48k_reference', 'natural_48k_reference'),
                        ('S2-A', 'natural_S2-A'), ('S2-B', 'natural_S2-B')):
        z = np.load(root / f'{stem}.npz')
        if (z['motion_ids'].tolist() != ids or not np.array_equal(z['target_lengths'], lengths)
                or not np.array_equal(z['generation_seeds'], seeds)):
            raise ValueError(f'{stem} metadata differs from the immutable panel')
        if not np.array_equal(z['p3_geometry'], geometry) or not np.array_equal(z['p3_contact_states'], states):
            raise ValueError(f'{stem} did not reuse the common paired P3 conditions')
        natural[model] = z['generated_physical'].astype(np.float32)

    physical_summary, physical_items = summarize_physical(panel, natural, geometry, states, lengths)
    quality = motion_quality(SimpleNamespace(), panel, reference_physical,
                             {k: v for k, v in natural.items() if k != 'recorded_reference'},
                             lengths, eval_mean, eval_std, torch.device(args.device))
    paired = bootstrap_paired_differences(panel, physical_items)
    paired_vs_initializer = bootstrap_paired_differences(
        panel, physical_items, reference_name='48k_reference', seed=20261211,
    )
    paired_s2b_vs_s2a = bootstrap_paired_differences(
        panel, physical_items, reference_name='S2-A', seed=20261212,
    )
    interventions = np.load(root / 'contact_interventions.npz')
    descriptions = json.loads((root / 'contact_interventions.json').read_text())
    intervention_metrics = summarize_interventions(
        panel, interventions['generated_physical'], geometry,
        interventions['model_names'].tolist(), interventions['condition_names'].tolist(),
        interventions['panel_indices'].tolist(), descriptions,
    )
    report = {
        'evaluation_manifest': json.loads((root / 'evaluation_manifest.json').read_text()),
        'model_quality': quality,
        'physical_summary': physical_summary,
        'paired_motion_bootstrap': paired,
        'paired_motion_bootstrap_vs_48k_initializer': paired_vs_initializer,
        'paired_motion_bootstrap_S2B_vs_S2A': paired_s2b_vs_s2a.get('S2-B', {}),
        'representative_interventions': {
            'panel_indices': interventions['panel_indices'].tolist(),
            'model_names': interventions['model_names'].tolist(),
            'condition_names': interventions['condition_names'].tolist(),
            'captions': [panel['items'][i]['caption'] for i in interventions['panel_indices']],
            'array_shape': list(interventions['generated_physical'].shape),
        },
        'contact_intervention_metrics': intervention_metrics,
        'uncertainty_note': 'Motion-level generation-paired bootstrap; no independent training-seed replication.',
        'small_panel_fid_note': '256-item validation FID is a development diagnostic, not a standard full-dataset benchmark.',
        'test_partition_accessed': False,
    }
    (root / 'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    manifest_path = root / 'evaluation_manifest.json'
    manifest = json.loads(manifest_path.read_text())
    manifest['status'] = 'complete'
    manifest['outputs'] = {
        'summary': str(root / 'summary.json'),
        'P3_conditions': str(root / 'p3_conditions.npz'),
        'interventions': str(root / 'contact_interventions.npz'),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps({'status': 'complete', 'output': str(root), 'quality': quality}, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--evaluation-dir', required=True)
    parser.add_argument('--panel', default='private/experiments/recovery_closeout_20261203/dev_panel_256.json')
    parser.add_argument('--references', default='/disk3/jaehoon/physmard_recovery_closeout_20261203/evaluation_assets/dev_generated/validation_reference_panel_256.npz')
    parser.add_argument('--eval-mean', default='utils/eval_mean_std/t2m/eval_mean.npy')
    parser.add_argument('--eval-std', default='utils/eval_mean_std/t2m/eval_std.npy')
    parser.add_argument('--device', default='cuda:0')
    main(parser.parse_args())
