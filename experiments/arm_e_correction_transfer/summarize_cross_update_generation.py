#!/usr/bin/env python3
"""Paired generation summary; bootstrap source prompts, retaining both seeds."""
import argparse,csv,json
from pathlib import Path
import numpy as np
def main():
 p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);a=p.parse_args();rows=list(csv.DictReader((a.input/'paired_generation.csv').open()));rng=np.random.default_rng(91477);methods=sorted({r['method'] for r in rows});metrics=['fixed_B6_speed_m_s','fixed_B6_nll_nats','mean_allfoot_speed_m_s','root_travel_m','root_speed_rms_m_s','penetration_fraction','mean_penetration_depth_m','bone_length_temporal_sd_m'];out={'source_motion_clusters':len({r['panel_index'] for r in rows}),'seeds':sorted({int(r['seed']) for r in rows}),'metrics':{},'bootstrap_unit':'prompt/source motion, retaining paired seeds within cluster','limitations':'four generated prompts; inference-only reversible model deltas; exploratory, not a quality benchmark'}
 base={(r['panel_index'],r['seed']):r for r in rows if r['method']=='Hbase_no_update'}
 for m in methods:
  q=[r for r in rows if r['method']==m];out['metrics'][m]={}
  for met in metrics:
   vals=np.array([float(r[met]) for r in q]);clusters=sorted({r['panel_index'] for r in q});by=[]
   for ci in clusters:by.append(np.mean([float(r[met]) for r in q if r['panel_index']==ci]))
   b=[]
   for _ in range(10000):b.append(np.mean(rng.choice(by,len(by),replace=True)))
   ent={'mean_run':float(vals.mean()),'mean_prompt':float(np.mean(by)),'median_prompt':float(np.median(by)),'motion_cluster_bootstrap_95ci':[float(np.quantile(b,.025)),float(np.quantile(b,.975))]}
   if m!='Hbase_no_update':
    diffs=[]
    for r in q:
     br=base[(r['panel_index'],r['seed'])];diffs.append((r['panel_index'],float(r[met])-float(br[met])))
    dby=[np.mean([v for ci,v in diffs if ci==x]) for x in clusters];bb=[np.mean(rng.choice(dby,len(dby),replace=True)) for _ in range(10000)];ent['paired_delta_vs_base_mean_run']=float(np.mean([v for _,v in diffs]));ent['paired_delta_prompt_bootstrap_95ci']=[float(np.quantile(bb,.025)),float(np.quantile(bb,.975))]
   out['metrics'][m][met]=ent
 (a.input/'summary.json').write_text(json.dumps(out,indent=2)+'\n');print(a.input/'summary.json')
if __name__=='__main__':main()
