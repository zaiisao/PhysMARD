#!/usr/bin/env python3
"""Calibrate standalone temporal derivative likelihoods on the frozen Stage 5 panel.

This is a read-only diagnostic. It uses the saved Arm C clean-prediction joint
sequences and the exact Stage 5 calibration/held-out source-motion split. The
two variances are fitted separately; this does not assert joint independence.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
DIAG = ROOT / 'experiments/from_scratch/diagnostics/probabilistic_trajectory_likelihood'
STAGE5 = ROOT / 'experiments/from_scratch/scripts/run_stage5_denoiser_validation.py'
sys.path.insert(0, str(ROOT))


def load_stage5():
    spec = importlib.util.spec_from_file_location('stage5_derivative_calibration', STAGE5)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def fit_component(errors, lengths, order, root_relative):
    """Fit isotropic variance by MLE, pooling coordinates/stencils per source."""
    sums = {i: 0.0 for i in order}
    counts = {i: 0 for i in order}
    for i in order:
        e = errors[i]
        n = int(lengths[i])
        if root_relative:
            e = e[:, 1:] - e[:, :1]
        d = e[1:n] - e[:n-1] if not root_relative else e[2:n] - 2 * e[1:n-1] + e[:n-2]
        sums[i] = float(np.square(d).sum(dtype=np.float64))
        counts[i] = int(d.size)
    total_sse = sum(sums.values())
    total_count = sum(counts.values())
    return total_sse / total_count, sums, counts


def nll_rows(errors, lengths, indices, variance, order, root_relative):
    rows = []
    for i in indices:
        n = int(lengths[i])
        e = errors[i]
        if root_relative:
            e = e[:, 1:] - e[:, :1]
            d = e[2:n] - 2 * e[1:n-1] + e[:n-2]
            unit = 'm^2/frame^4'
        else:
            d = e[1:n] - e[:n-1]
            unit = 'm^2/frame^2'
        count = int(d.size)
        sse = float(np.square(d).sum(dtype=np.float64))
        nll = 0.5 * (sse / variance + count * np.log(2 * np.pi * variance))
        rows.append({'panel_index': int(i), 'n_coordinates_or_stencils': count,
                     'squared_error_sum': sse, 'nll_nats': float(nll)})
    return rows


def main():
    d = json.loads((DIAG / 'calibration_C.json').read_text())
    pred = np.load(DIAG / 'actual_predictions_C.npz', allow_pickle=False)
    s5 = load_stage5()
    motion, lengths, _, items, cal, held, _, _ = s5.prepare(torch.device('cpu'))
    from models.endpoint_reconstruction import recover_from_ric_torch
    with torch.no_grad():
        target_joints = recover_from_ric_torch(torch.as_tensor(motion, dtype=torch.float64)).numpy()

    contexts = ('partial', 'all_mask')
    out = {'provenance': {
        'source': 'saved actual_predictions_C.npz; Stage 5 C-directory EMA at update 101000',
        'checkpoint_sha256': d['checkpoint_sha256'],
        'panel_ids': d['panel_ids'], 'calibration_indices': d['calibration_indices'],
        'evaluation_indices': d['evaluation_indices'], 'split_seed': d['split_seed'],
        'contexts': list(contexts), 'sequence_units': 'world-space metres; differences per frame, no FPS scaling',
        'fit': 'isotropic Gaussian maximum likelihood, pooled over the two fixed contexts and calibration source motions',
        'caveat': 'Velocity and root-relative acceleration are deterministic transforms of the same trajectory residual; these are separately calibrated marginal objectives, not independent observations.'},
        'calibrations': {}, 'heldout': {}}
    for name, root_relative in [('world_velocity', False), ('root_relative_acceleration', True)]:
        errs_by_context = {}
        lengths_by_context = {}
        for ctx in contexts:
            errs = []
            for i, item in enumerate(items):
                p = pred[f'{i}_{ctx}_joints'].astype(np.float64)
                n = int(item['length'])
                errs.append(target_joints[i, :n] - p[:n])
            errs_by_context[ctx] = errs
            lengths_by_context[ctx] = lengths
        cal_errs = [errs_by_context[c][i] for c in contexts for i in cal]
        cal_lens = [lengths_by_context[c][i] for c in contexts for i in cal]
        all_order = list(range(len(cal_errs)))
        variance, sse, counts = fit_component(cal_errs, cal_lens, all_order, root_relative)
        cal_rows, held_rows = [], []
        for ctx in contexts:
            cal_rows.extend(nll_rows(errs_by_context[ctx], lengths, cal, variance, cal, root_relative))
            held_rows.extend(nll_rows(errs_by_context[ctx], lengths, held, variance, held, root_relative))
        out['calibrations'][name] = {
            'variance': variance,
            'standard_deviation': float(np.sqrt(variance)),
            'variance_unit': 'm^2/frame^2' if not root_relative else 'm^2/frame^4',
            'residual_definition': ('D1(world-space joint position error), all 22 joints including root, XYZ'
                                    if not root_relative else 'D2(root-relative non-root joint position error), 21 joints, XYZ'),
            'fit_source_motion_count': len(cal), 'fit_context_observations': len(cal) * len(contexts),
            'fit_squared_error_sum': float(sum(sse.values())), 'fit_scalar_count': int(sum(counts.values())),
            'calibration_mean_nll_per_source_context': float(np.mean([r['nll_nats'] for r in cal_rows])),
            'heldout_mean_nll_per_source_context': float(np.mean([r['nll_nats'] for r in held_rows])),
            'calibration_per_motion_context': cal_rows,
        }
        out['heldout'][name] = held_rows

    path = DIAG / 'derivative_likelihood_calibration.json'
    path.write_text(json.dumps(out, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'output': str(path), 'calibrations': out['calibrations']}, indent=2))


if __name__ == '__main__':
    main()
