#!/usr/bin/env python3
"""Export raw and EMA weights from completed Stage 6 resumable checkpoints."""
import argparse
import hashlib
import json
from pathlib import Path

import torch


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, default=Path('/disk2/janine/endpoint_recon_preflight/probabilistic_trajectory_stage6'))
    a = p.parse_args()
    manifest = {}
    for arm in 'ABCD':
        src = a.root / f'arm_{arm}/latest.tar'
        ck = torch.load(src, map_location='cpu', weights_only=False)
        if int(ck['total_it']) != 101300:
            raise ValueError(f'{arm}: expected update 101300, got {ck["total_it"]}')
        rec = {'source': str(src), 'source_sha256': sha256(src), 'total_it': int(ck['total_it']), 'weights': {}}
        for kind, key in [('raw', 'mardm'), ('ema', 'ema_mardm')]:
            dst = a.root / f'arm_{arm}/{kind}_101300.pt'
            torch.save(ck[key], dst)
            rec['weights'][kind] = {'path': str(dst), 'bytes': dst.stat().st_size, 'sha256': sha256(dst)}
        rec['config'] = ck['config']
        rec['provenance'] = ck['provenance']
        manifest[arm] = rec
        print(json.dumps({'arm': arm, 'step': rec['total_it'], 'raw_bytes': rec['weights']['raw']['bytes'], 'ema_bytes': rec['weights']['ema']['bytes']}), flush=True)
        del ck
    (a.root / 'checkpoint_exports.json').write_text(json.dumps(manifest, indent=2) + '\n')


if __name__ == '__main__':
    main()
