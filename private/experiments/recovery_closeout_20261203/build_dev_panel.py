#!/usr/bin/env python3
"""Build and freeze a caption/length paired panel from HumanML3D val only."""
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

import numpy as np

from utils.datasets import Text2MotionDataset

ROOT = Path('/disk4/jaehoon/HumanML3D')
OUT = Path('/home/sogang/jaehoon/MARDM/private/experiments/recovery_closeout_20261203/dev_panel_256.json')
SEED = 20261203
N = 256


def category(text):
    s = text.lower()
    if re.search(r'\b(danc\w*|waltz|salsa|ballet|tango)\b', s): return 'dancing'
    if re.search(r'\b(run\w*|jog\w*|sprint\w*)\b', s): return 'running'
    if re.search(r'\b(jump\w*|leap\w*|hop\w*|skip\w*)\b', s): return 'jumping'
    if re.search(r'\b(walk\w*|stroll\w*|march\w*)\b', s): return 'walking'
    if re.search(r'\b(kick\w*|climb\w*|stairs?|crawl\w*|cartwheel|somersault|limp\w*|lift\w+ (?:his|her|their|one|a) foot)\b', s): return 'deliberate_foot_lift'
    if re.search(r'\b(stand\w*|sit\w*|kneel\w*|remain\w* still|stay\w* still|stationary|wait\w*)\b', s): return 'stationary'
    return 'other'


def main():
    split = ROOT / 'val.txt'
    split_hash = hashlib.sha256(split.read_bytes()).hexdigest()
    random.seed(SEED)
    np.random.seed(SEED)
    mean = np.load(ROOT / 'Mean.npy')
    std = np.load(ROOT / 'Std.npy')
    ds = Text2MotionDataset(np.load('utils/eval_mean_std/t2m/eval_mean.npy'),
                            np.load('utils/eval_mean_std/t2m/eval_std.npy'),
                            str(split), 't2m', str(ROOT / 'new_joint_vecs'), str(ROOT / 'texts'),
                            4, 196, 20, evaluation=True)
    # Every key is a validation full motion or a caption-tagged validation crop.
    # Caption, crop start, and length are selected once and recorded before generation.
    rng = random.Random(SEED)
    records = []
    for key in ds.name_list:
        row = ds.data_dict[key]
        motion = row['motion']
        L = (int(row['length']) // 4) * 4
        if L < 40 or L > 196:
            continue
        caprow = rng.choice(row['text'])
        caption = caprow['caption'].strip()
        if not caption:
            continue
        start = rng.randint(0, len(motion) - L)
        records.append({'motion_key': key, 'caption': caption, 'frames': L,
                        'reference_crop_start': start, 'category': category(caption)})
    if len(records) < N:
        raise RuntimeError(f'Only {len(records)} eligible validation items')
    # Balanced primary categories, deterministic randomized order within each stratum.
    targets = {'walking': 48, 'running': 40, 'jumping': 40, 'dancing': 40,
               'deliberate_foot_lift': 32, 'stationary': 24, 'other': 32}
    buckets = {k: [] for k in targets}
    for r in records:
        buckets[r['category']].append(r)
    for k in buckets:
        rng.shuffle(buckets[k])
    chosen = []
    used = set()
    for k, n in targets.items():
        for r in buckets[k]:
            if r['motion_key'] not in used:
                chosen.append(r); used.add(r['motion_key'])
                if sum(x['category'] == k for x in chosen) >= n:
                    break
    if len(chosen) < N:
        remainder = [r for r in records if r['motion_key'] not in used]
        rng.shuffle(remainder)
        chosen.extend(remainder[:N-len(chosen)])
    chosen = chosen[:N]
    rng.shuffle(chosen)
    for i, r in enumerate(chosen):
        r['panel_index'] = i
        r['paired_generation_seed'] = 730000 + i // 8
        r['generation_batch'] = i // 8
    payload = {
        'panel_name': 'HumanML3D_validation_fixed_256_v1', 'split': 'HumanML3D/val.txt',
        'split_sha256': split_hash, 'selection_seed': SEED, 'item_count': len(chosen),
        'immutable_before_generation': True,
        'sampling': {'prediction': 'xstart', 'ddim_steps': 18, 'cfg': 4.5, 'temperature': 1.0,
                     'batching': 8, 'identical_captions_lengths_and_per_item_seeds': True},
        'category_counts': dict(Counter(r['category'] for r in chosen)), 'items': chosen,
    }
    OUT.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps({'output': str(OUT), 'eligible': len(records),
                      'panel': len(chosen), 'counts': payload['category_counts'],
                      'split_sha256': split_hash}, indent=2))


if __name__ == '__main__':
    main()
