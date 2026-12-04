#!/usr/bin/env python3
"""Reuse each frozen 256 array and append its independently generated 768-item extension."""
import hashlib,json
from pathlib import Path
import numpy as np
ROOT=Path('/disk3/jaehoon/physmard_recovery_closeout_20261203/evaluation_assets/dev_generated')
PANEL=Path('/home/sogang/jaehoon/MARDM/private/experiments/recovery_closeout_20261203/dev_panel_1024.json')
ARMS=['xstart_48k_ema','z0u_A_control','z0u_B_r0.1','z0u_C_r0.3','z0u_D_r1.0']

def main():
 panel=json.loads(PANEL.read_text());sha=hashlib.sha256(PANEL.read_bytes()).hexdigest();rows=panel['items']
 for arm in ARMS:
  p=ROOT/arm;old=np.load(p/'generated_dev_panel_256.npz');ext=np.load(p/'generated_dev_panel_1024_extension_from_256.npz')
  if not np.array_equal(ext['panel_indices'],np.arange(256,1024)):raise ValueError(f'{arm}: extension index gap')
  if not np.array_equal(old['panel_indices'],np.arange(256)):raise ValueError(f'{arm}: initial panel indices unexpected')
  joined=np.concatenate([old['normalized_motions'],ext['normalized_motions']])
  if not np.array_equal(joined[:256],old['normalized_motions']):raise RuntimeError(f'{arm}: original 256 array changed')
  cats=np.asarray([r['category'] for r in rows]);caps=np.asarray([r['caption'] for r in rows]);ids=np.asarray([r['motion_id'] for r in rows]);lens=np.asarray([r['frames'] for r in rows],np.int32)
  np.savez_compressed(p/'generated_dev_panel_1024.npz',normalized_motions=joined,lengths=lens,captions=caps,motion_ids=ids,categories=cats,panel_indices=np.arange(1024))
  q0=json.loads((p/'quality_profile.json').read_text());qe=json.loads((p/'quality_profile_1024_extension_from_256.json').read_text())
  pr0=q0['profile'];pre=qe['profile'];profile={'generation_seconds_total':pr0['generation_seconds_total']+pre['generation_seconds_total'],'generation_seconds_per_batch':(pr0['generation_seconds_total']+pre['generation_seconds_total'])/128,'generation_seconds_per_item':(pr0['generation_seconds_total']+pre['generation_seconds_total'])/1024,'ae_decode_seconds_total':pr0['ae_decode_seconds_total']+pre['ae_decode_seconds_total'],'evaluator_embedding_seconds_total':pr0['evaluator_embedding_seconds_total']+pre['evaluator_embedding_seconds_total'],'gpu_peak_allocated_bytes':max(pr0['gpu_peak_allocated_bytes'],pre['gpu_peak_allocated_bytes']),'gpu_peak_reserved_bytes':max(pr0['gpu_peak_reserved_bytes'],pre['gpu_peak_reserved_bytes']),'cuda_device':pr0['cuda_device'],'batch_size':8,'ddim_steps':18,'cfg':4.5,'temperature':1.0,'multimodality':'disabled','generation_policy':'256 initial saved motions reused; 768 additional panel rows generated once'}
  stats={'arm':arm,'panel_sha256':sha,'n':1024,'quality':qe['quality'],'profile':profile,'notes':'Quality fields are temporary extension-only until evaluate_saved_quality_pairs.py computes final metrics on merged 1,024 saved arrays. First 256 motions are the original frozen outputs, byte-identical.'}
  (p/'quality_profile_1024.json').write_text(json.dumps(stats,indent=2)+'\n')
 print('merged 5 model arrays; first 256 reused exactly')
if __name__=='__main__':main()
