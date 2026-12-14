#!/usr/bin/env python3
"""Recover panel references through the canonical HumanML3D dataset loader."""
import json
import random
import math
from pathlib import Path

import numpy as np

from common import DATA_ROOT, ROOT
from utils.datasets import Text2MotionDataset


def main():
    random.seed(18701); np.random.seed(18701)
    manifest_path = ROOT / 'experiments/temporal_diffusion_head/manifests/dev_panel64.json'
    panel = json.loads(manifest_path.read_text())['items']
    mean = np.load(DATA_ROOT / 'Mean.npy')
    std = np.load(DATA_ROOT / 'Std.npy')
    dataset = Text2MotionDataset(mean, std, DATA_ROOT / 'val.txt', 't2m',
                                 DATA_ROOT / 'new_joint_vecs', DATA_ROOT / 'texts',
                                 4, 196, 20, evaluation=False)
    eval_mean = np.load(ROOT / 'utils/eval_mean_std/t2m/eval_mean.npy').astype(np.float32)
    eval_std = np.load(ROOT / 'utils/eval_mean_std/t2m/eval_std.npy').astype(np.float32)
    normalized = np.zeros((len(panel), 196, 67), dtype=np.float32)
    physical = np.zeros_like(normalized)
    for i, row in enumerate(panel):
        key = row['motion_key']
        if key in dataset.data_dict:
            motion = dataset.data_dict[key]['motion']
        else:
            # Segment keys use a loader-generated random prefix. Recover the
            # corresponding segment deterministically from the same caption
            # and timestamp tags instead of guessing from the base ID alone.
            motion_id = row['motion_id']
            source = np.load(DATA_ROOT / 'new_joint_vecs' / f'{motion_id}.npy')
            text_path = DATA_ROOT / 'texts' / f'{motion_id}.txt'
            match = None
            for line in text_path.read_text().splitlines():
                parts = line.strip().split('#')
                if len(parts) < 4 or parts[0] != row['caption']:
                    continue
                f_tag, to_tag = float(parts[2]), float(parts[3])
                if f_tag == 0.0 and to_tag == 0.0:
                    match = source
                elif not (math.isnan(f_tag) or math.isnan(to_tag)):
                    match = source[int(f_tag * 20):int(to_tag * 20)]
                if match is not None:
                    break
            if match is None:
                raise KeyError(f'could not resolve exact caption segment for {key!r}')
            motion = match
        start = int(row.get('reference_crop_start', 0))
        n = int(row['frames'])
        if start < 0 or start + n > len(motion):
            raise ValueError(f'crop is outside loader motion: {key} start={start} length={n} source={len(motion)}')
        clip = np.asarray(motion[start:start+n, :67], dtype=np.float32)
        physical[i, :n] = clip
        normalized[i, :n] = (clip - eval_mean) / eval_std
    out_dir = Path('/disk4/jaehoon/MARDM/temporal_diffusion_head/references')
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / 'dev_panel64_reference.npz'
    np.savez_compressed(out, normalized_motions=normalized, recorded_physical=physical,
                        lengths=np.asarray([int(r['frames']) for r in panel], dtype=np.int32),
                        captions=np.asarray([r['caption'] for r in panel]),
                        motion_keys=np.asarray([r['motion_key'] for r in panel]),
                        motion_ids=np.asarray([r['motion_id'] for r in panel]),
                        panel_indices=np.arange(len(panel), dtype=np.int32),
                        normalization=np.asarray('normalized by existing HumanML3D evaluation Mean/Std'),
                        loader=np.asarray('Text2MotionDataset from val.txt; exact motion_key including segment prefixes'))
    print(json.dumps({'archive': str(out), 'shape': list(normalized.shape), 'panel_count': len(panel)}, indent=2))


if __name__ == '__main__':
    main()
