#!/usr/bin/env python3
"""Hash each named major checkpoint once, after atomic publication."""
import hashlib
import json
import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
MANIFEST = ROOT / 'experiments/from_scratch/manifests/checkpoint_hashes.json'
ARMS = {
    'A_DDPM_EPS': Path('/disk1/jaehoon/MARDM/from_scratch_runs/A_DDPM_EPS'),
    'B_SIT': ROOT / 'experiments/from_scratch/runs/B_SIT',
    'C_DDPM_Z0': ROOT / 'experiments/from_scratch/runs/C_DDPM_Z0',
}
STEPS = (1000, 5000, 12000, 24000, 48000, 96000, 191500)


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(16 << 20), b''):
            h.update(block)
    return h.hexdigest()


def main():
    data = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {'checkpoints': {}}
    while True:
        changed = False
        for arm, run_dir in ARMS.items():
            entries = data['checkpoints'].setdefault(arm, {})
            for step in STEPS:
                key = str(step)
                if key in entries:
                    continue
                path = run_dir / f'update{step:06d}.tar'
                if not path.is_file():
                    continue
                stat = path.stat()
                entries[key] = {'path': str(path), 'bytes': stat.st_size,
                                'sha256': digest(path), 'hardlink_count': stat.st_nlink}
                tmp = MANIFEST.with_suffix('.json.tmp')
                tmp.write_text(json.dumps(data, indent=2) + '\n')
                os.replace(tmp, MANIFEST)
                changed = True
        if not changed and not MANIFEST.exists():
            MANIFEST.write_text(json.dumps(data, indent=2) + '\n')
        time.sleep(30)


if __name__ == '__main__':
    main()
