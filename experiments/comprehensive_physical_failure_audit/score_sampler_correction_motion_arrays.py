#!/usr/bin/env python3
"""CPU post-hoc independent geometry scores for saved sampler interventions."""
import argparse,csv,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'experiments/comprehensive_physical_failure_audit'))
from sampler_correction_survival import metrics
from physmard_attention_generation_probe import make_plans

FIELDS=('support_speed_mps','geometric_near_ground_speed_mps',
        'geometric_near_ground_left_interval_speed_mps',
        'geometric_near_ground_right_interval_speed_mps','root_travel_m',
        'swing_speed_mps','pose_amplitude_m','penetration_depth_m',
        'sticking_height_abs_m','max_leg_bone_change_m')

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--input',required=True,type=Path)
    ap.add_argument('--output',default=None,type=Path)
    ap.add_argument('--bootstrap',type=int,default=10000)
    ap.add_argument('--seed',type=int,default=2026121622)
    a=ap.parse_args();out=a.output or a.input;out.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((a.input/'manifest.json').read_text())
    cond=np.load(manifest['conditions'],allow_pickle=False);arr=np.load(a.input/'motions.npz',allow_pickle=False)
    base=arr['baseline_world_joints'];final=arr['terminal_world_joints'];rows=list(csv.DictReader((a.input/'per_case.csv').open()))
    scored=[]
    for i,r0 in enumerate(rows):
        r=dict(r0);idx=int(arr['panel_index'][i]);n=int(arr['lengths'][i]);states=arr['states'][i,:,:n]
        g=cond['geometry'][idx].astype('f').reshape(2,6)
        natural=cond['contact_states'][idx,:,:n].astype('int64');_,interval,_=make_plans(natural)
        m0=metrics(base[i,:n],states,g,interval);m1=metrics(final[i,:n],states,g,interval)
        for key in FIELDS:
            bkey='generated_before_'+key;akey='generated_terminal_'+key;dkey='generated_delta_'+key
            r[bkey]=m0[key];r[akey]=m1[key];r[dkey]=m1[key]-m0[key]
        scored.append(r)
    with (out/'generated_metric_per_case.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(scored[0]));w.writeheader();w.writerows(scored)
    rng=np.random.default_rng(a.seed); groups={'all':scored}
    for stage in sorted({int(r['mar_stage']) for r in scored}):groups['mar_stage='+str(stage)]=[r for r in scored if int(r['mar_stage'])==stage]
    summaries=[]
    for name,rr in groups.items():
        mids=sorted({r['motion_id'] for r in rr});rec={'group':name,'rows':len(rr),'source_motions':len(mids)}
        for metric in FIELDS:
            key='generated_delta_'+metric
            vals=np.array([np.nanmean([float(r[key]) for r in rr if r['motion_id']==mid]) for mid in mids])
            finite=vals[np.isfinite(vals)]
            if not len(finite):
                rec[key+'_mean']=None;rec[key+'_ci95']=[None,None];continue
            boots=np.empty(a.bootstrap)
            for b in range(a.bootstrap):boots[b]=np.mean(rng.choice(finite,len(finite),replace=True))
            rec[key+'_mean']=float(finite.mean());rec[key+'_ci95']=[float(x) for x in np.quantile(boots,[.025,.975])]
        summaries.append(rec)
    result={'status':'complete','input':str(a.input),'checkpoint_identity':manifest.get('checkpoint_sha256'),
      'contact_handling':'fixed saved geometry; no contact-state labels used by the geometric near-ground speed; for each support landmark, count a frame transition only when its height is <= 0.05 m at both endpoints',
      'bootstrap_unit':'source motion ID; repeated seeds and MAR injection stages averaged within source before resampling',
      'bootstrap_replicates':a.bootstrap,'groups':summaries}
    (out/'generated_metric_summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'status':'complete','rows':len(scored),'source_motions':len({r['motion_id'] for r in scored}),'output':str(out)},indent=2))
if __name__=='__main__':main()
