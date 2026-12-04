#!/usr/bin/env python3
"""Paired motion-ID cluster bootstrap; uncertainty is not training-seed uncertainty."""
import json
from pathlib import Path
import numpy as np
ROOT=Path('/disk3/jaehoon/physmard_recovery_closeout_20261203/evaluation_assets')
ARMS=['xstart_48k_ema','z0u_A_control','z0u_B_r0.1','z0u_C_r0.3','z0u_D_r1.0']
NBOOT=5000
SEED=20261203
QMET=['top1','top2','top3','matching_distance','clip_alignment']
PMET=['joint_pen_rate','joint_pen_mean_mm','airborne_posterior','airborne_map','both_feet_airborne_fraction','root_path_length_m','root_displacement_m','joint_displacement_rms_m','foot_speed_ms','foot_height_p95_m','foot_height_p99_m','foot_height_max_m','root_vertical_displacement_m','near_floor','clearance_20mm','clearance_50mm']

def cluster_matrix(records, metric, ids):
    by={}
    for r in records: by.setdefault(str(r['motion_id']),[]).append(float(r[metric]))
    return np.array([np.mean(by[x]) for x in ids],dtype=float)

def paired_ci(base, arm, ids, rng):
    dif=arm-base; n=len(dif)
    boot=dif[rng.integers(0,n,size=(NBOOT,n))].mean(1)
    return {'paired_cluster_mean_difference':float(dif.mean()),'ci95_motion_id_cluster_bootstrap':[float(np.percentile(boot,2.5)),float(np.percentile(boot,97.5))],'n_motion_id_clusters':n}

def main():
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('--panel-size',type=int,default=256);a=ap.parse_args();n=a.panel_size
    qname='quality_profile.json' if n==256 else f'quality_profile_{n}.json'
    quality={arm:json.loads((ROOT/'dev_generated'/arm/qname).read_text())['paired_per_item_quality'] for arm in ARMS}
    physical=json.loads((ROOT/f'dev_physical_results_{n}.json').read_text())['results']
    panel=json.loads(Path(f'/home/sogang/jaehoon/MARDM/private/experiments/recovery_closeout_20261203/dev_panel_{n}.json').read_text())
    id_by_index={r['panel_index']:r['motion_id'] for r in panel['items']}
    for arm_result in physical:
        for r in arm_result['per_sequence']: r['motion_id']=id_by_index[int(r['index'])]
    phys={x['arm']:x['per_sequence'] for x in physical}
    base=ARMS[0]; rng=np.random.default_rng(SEED); result={'uncertainty_unit':'motion-ID cluster, paired across models','resamples':NBOOT,'seed':SEED,'explicit_caveat':'One generation per checkpoint and one training seed. This is motion-panel sampling uncertainty, not generation-seed or training-seed replication.','overall':{},'by_category':{}}
    cats=sorted(set(r['category'] for r in quality[base]))
    groups={'overall':None,**{c:c for c in cats}}
    for group,cat in groups.items():
      qrows={a:[r for r in quality[a] if cat is None or r['category']==cat] for a in ARMS}
      prows={a:[r for r in phys[a] if cat is None or r['category']==cat] for a in ARMS}
      ids=sorted(set(str(r['motion_id']) for r in qrows[base]))
      dst={}
      for a in ARMS[1:]:
        dst[a]={'quality':{},'physical':{}}
        for m in QMET:
          b=cluster_matrix(qrows[base],m,ids); x=cluster_matrix(qrows[a],m,ids)
          dst[a]['quality'][m]=paired_ci(b,x,ids,rng)
        for m in PMET:
          b=cluster_matrix(prows[base],m,ids); x=cluster_matrix(prows[a],m,ids)
          dst[a]['physical'][m]=paired_ci(b,x,ids,rng)
      result['overall' if group=='overall' else 'by_category'][group if group!='overall' else 'trained_arm_differences']=dst
    out=ROOT/f'paired_motion_cluster_bootstrap_{n}.json';out.write_text(json.dumps(result,indent=2)+'\n');print(out)
if __name__=='__main__':main()
