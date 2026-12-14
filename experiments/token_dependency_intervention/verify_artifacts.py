#!/usr/bin/env python3
"""Verify stored ensemble shape, all assignment permutations, and metric identities."""
import argparse, csv, json
from pathlib import Path
import numpy as np

from experiments.token_dependency_intervention.token_dependency_interventions import apply


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--root',type=Path,default=Path('/disk4/jaehoon/MARDM/token_dependency_intervention'))
    a=ap.parse_args(); root=a.root
    base=np.load(root/'base_latent_ensembles.npz',allow_pickle=False)
    assignments=np.load(root/'intervention_assignments.npz',allow_pickle=False)
    decoded=np.load(root/'decoded_motions.npz',allow_pickle=False)
    token_lengths=base['token_lengths'].astype(int)
    names=assignments['intervention'].astype(str)
    src_map={'mar1':'mar1','mar18':'mar18'}
    checked=0; maxerr=0.0
    for i in range(len(names)):
        ci=int(assignments['caption_index'][i]); name=names[i]
        source_name='mar1' if name.startswith('mar1_') else 'mar18'
        t=int(token_lengths[ci]); assn=assignments['assignment'][i,:,:t].astype(np.int64)
        expected=np.broadcast_to(np.arange(32)[:,None],(32,t))
        if not np.array_equal(np.sort(assn,axis=0),expected):
            raise AssertionError(f'non-permutation at caption={ci}, name={name}')
        source=base[source_name][ci,:,:t]
        rebuilt=apply(source,assn)
        # apply's inverse recovery verifies bitwise equality to the full source
        # vector multiset at each token position. Check output's decoded key too.
        maxerr=max(maxerr,float(np.max(np.abs(rebuilt-source[assn,np.arange(t)[None]]))))
        checked+=1
    decoded_count=0
    for key in decoded.files:
        if key.startswith('c') and '__' in key:
            ci=int(key[1:3]); x=decoded[key]
            if x.shape!=(32,196,67): raise AssertionError((key,x.shape))
            if not np.isfinite(x).all(): raise AssertionError(f'non-finite decoded motion {key}')
            if np.any(x[:,int(base['lengths'][ci]):] != 0): raise AssertionError(f'nonzero padding {key}')
            decoded_count+=1
    rows=list(csv.DictReader((root/'per_motion_metrics.csv').open()))
    if len(rows)!=18944: raise AssertionError(f'expected 18944 rows, got {len(rows)}')
    if not all(np.isfinite(float(r[k])) for r in rows for k in (
        'root_velocity_energy_m2_s2','relative_support_velocity_energy_m2_s2',
        'world_support_velocity_energy_m2_s2','root_relative_velocity_cross_term_m2_s2')):
        raise AssertionError('nonfinite decomposition metric')
    residuals=[abs(float(r['world_support_velocity_energy_m2_s2'])-
                   float(r['root_velocity_energy_m2_s2'])-
                   float(r['relative_support_velocity_energy_m2_s2'])-
                   float(r['root_relative_velocity_cross_term_m2_s2'])) for r in rows]
    summary=json.loads((root/'paired_summary.json').read_text())
    if not summary['all_sham_checks_pass']: raise AssertionError('whole-sequence sham not invariant')
    result={'assignment_records':checked,'all_token_position_permutations_valid':True,
            'assignment_source_reconstruction_max_abs_error':maxerr,
            'decoded_array_count':decoded_count,'per_motion_rows':len(rows),
            'all_decoded_finite_and_padding_zero':True,
            'root_relative_world_energy_identity_max_abs_error':max(residuals),
            'whole_sequence_shams_invariant':summary['all_sham_checks_pass'],
            'caption_count':len(base['captions']),'samples_per_caption':int(base['mar1'].shape[1]),
            'latent_shapes':{k:list(base[k].shape) for k in ('mar1','mar18','reference')}}
    (root/'artifact_verification.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
