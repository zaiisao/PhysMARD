#!/usr/bin/env python3
"""Hash external adapter checkpoints and the representative trace archive."""
import json

from common import ARTIFACT_ROOT, ROOT, sha256


def main():
    checkpoints = []
    for arm in ['T0', 'T1']:
        for step in [0, 16, 100, 300, 1000]:
            path = ARTIFACT_ROOT / 'checkpoints' / f'{arm}_step{step:04d}.pt'
            checkpoints.append({'arm': arm, 'step': step, 'path': str(path),
                                'size_bytes': path.stat().st_size, 'sha256': sha256(path)})
    trace = ARTIFACT_ROOT / 'traces/mar1_ddpm50_clean_estimate_traces.npz'
    manifest = {
        'base_checkpoint_sha256': '142d99be16d04761f648101b9b627a7749332442902863163444e4021d116526',
        'autoencoder_checkpoint_sha256': 'a2a11568045df6ae3daa5b68a4f0ecaa138f349c0fe355dd7f13d6e87931be79',
        'adapter_checkpoints': checkpoints,
        'reverse_trace': {
            'path': str(trace), 'size_bytes': trace.stat().st_size, 'sha256': sha256(trace),
            'shape': [5, 50, 5, 196, 67],
            'description': '5 activity prompts x 50 reverse steps x 5 model/weight states x 196 frames x 67 features',
        },
        'generated_arrays': {
            'directory': str(ARTIFACT_ROOT / 'generations'),
            'manifests': 'results/manifests/grid_step*.json',
            'note': 'Each grid manifest stores per-archive path, SHA-256, size, arm, raw/EMA, MAR, CFG, seed and panel size.',
        },
    }
    out = ROOT / 'experiments/temporal_diffusion_head/manifests/checkpoint_artifacts.json'
    out.write_text(json.dumps(manifest, indent=2) + '\n')
    print(out)


if __name__ == '__main__':
    main()
