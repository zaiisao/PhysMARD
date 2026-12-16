#!/usr/bin/env python3
"""Record input provenance without copying checkpoint files."""
import hashlib,json
from pathlib import Path
from summarize import ROOT
R=ROOT/'results'
base=Path('/disk4/jaehoon/physmard_scheme1_joint_training_20261216')
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
      for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()
def main():
    entries=[]
    for arm in ('J0','J1','J2','J3'):
      for step in (0,100,300,1000):
        p=base/arm/f'checkpoint_{step:06d}.pt'
        entries.append(dict(path=str(p),bytes=p.stat().st_size,sha256=sha(p)))
    original=json.loads((base/'J3/manifest.json').read_text())
    paths=[ROOT/'results/training_matched/fixed_conditions.npz',ROOT/'results/training_matched/panel.json']
    out=dict(base_commit='81f79751c82727d753ac532c9cec7a2c4c0ce9f9',checkpoint_files=entries,training_manifest=original,
      fixed_artifacts=[dict(path=str(p.relative_to(ROOT)),sha256=sha(p)) for p in paths],
      screen_archive='/disk4/jaehoon/physmard_scheme1_joint_training_20261216/generation/J0/J0_ema_step1000_generated.npz',
      generated_storage='/disk4/jaehoon/physmard_physical_failure_attribution_20261216/',
      notes='Checkpoint hashes are computed from existing files. No checkpoint contents are included.')
    (R/'provenance.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
