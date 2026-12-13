#!/usr/bin/env python3
"""Paired source-motion bootstrap summaries for frozen B6 screening outputs."""
import json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[3];OUT=ROOT/'research/acmdm_foundation_evaluation';src=OUT/'results/b6_auxiliary_metrics.json';d=json.load(open(src));rows=d['per_motion'];metrics=['posterior_sticking_coverage','factorized_sticking_transition_probability_mean','B6_posterior_weighted_support_speed_m_s','hard_state_change_count','posterior_weighted_support_penetration_mm']
pairs={'ACMDM_CFG1_minus_MARDM_original':(['ACMDM_S_cfg1_seed712046','ACMDM_S_cfg1_seed712047'],['MARDM_original_seed712046','MARDM_original_seed712047']),'ACMDM_CFG3_minus_MARDM_original':(['ACMDM_S_cfg3_seed712046','ACMDM_S_cfg3_seed712047'],['MARDM_original_seed712046','MARDM_original_seed712047']),'ACMDM_CFG3_minus_E3_velocity':(['ACMDM_S_cfg3_seed712046','ACMDM_S_cfg3_seed712047'],['E3_B_ema_seed712046','E3_B_ema_seed712047']),'ACMDM_CFG3_minus_E3_acceleration':(['ACMDM_S_cfg3_seed712046','ACMDM_S_cfg3_seed712047'],['E3_C_ema_seed712046','E3_C_ema_seed712047'])}
def val(row,k):return .5*(row['left'][k]+row['right'][k])
out={};rng=np.random.RandomState(20261213)
for name,(left,right) in pairs.items():
 out[name]={}
 for k in metrics:
  pairs_motion=[]
  for i in range(len(rows[left[0]])):
   a=np.mean([val(rows[t][i],k) for t in left]);b=np.mean([val(rows[t][i],k) for t in right]);pairs_motion.append((rows[left[0]][i]['motion_id'],a-b))
  clusters=sorted({x for x,_ in pairs_motion});cvals=np.asarray([np.mean([v for c,v in pairs_motion if c==cid]) for cid in clusters]);boot=np.asarray([rng.choice(cvals,len(cvals),replace=True).mean() for _ in range(4000)])
  diff=np.asarray([v for _,v in pairs_motion]);out[name][k]={'left_minus_right_mean':float(diff.mean()),'source_motion_cluster_bootstrap_95ci':[float(x) for x in np.percentile(boot,[2.5,97.5])],'n_pairs':len(diff),'n_clusters':len(cvals)}
dst=OUT/'results/b6_auxiliary_paired_contrasts.json';dst.write_text(json.dumps({'source':str(src.relative_to(ROOT)),'metrics':metrics,'comparisons':out,'caveat':'B6 is a frozen auxiliary predictor; transition probabilities use factorized adjacent marginals, not exact pair posteriors.'},indent=2)+'\n');print(json.dumps(out,indent=2))
