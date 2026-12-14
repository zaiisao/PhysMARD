#!/usr/bin/env python3
"""Motion-cluster summaries for the paired denoising utilization CSV."""
import argparse,csv,json,sys
from collections import defaultdict
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import physmard_dropout_probe as assets

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--input',nargs='+',required=True);ap.add_argument('--output',required=True);a=ap.parse_args()
    rows=[]
    for path in a.input:
        with open(path,newline='') as f: rows.extend(csv.DictReader(f))
    for r in rows:r['panel_index']=int(r['panel_index']);r['mse']=float(r['mse'])
    cell={(r['arm'],r['checkpoint_step'],r['variant'],r['context'],r['plan'],r['panel_index']):r['mse'] for r in rows}
    result={'records':len(rows),'motions':len({r['panel_index'] for r in rows}),'cells':[],'paired_L_minus_S':[],'paired_P0_minus_P1':[]}
    conditions=sorted({(r['arm'],r['checkpoint_step'],r['variant'],r['context']) for r in rows})
    for arm,step,var,ctx in conditions:
        ids=sorted({r['panel_index'] for r in rows if (r['arm'],r['checkpoint_step'],r['variant'],r['context'])==(arm,step,var,ctx)})
        def paired_delta(a,b):return [cell[(arm,step,var,ctx,a,i)]-cell[(arm,step,var,ctx,b,i)] for i in ids]
        correct=[cell[(arm,step,var,ctx,'correct',i)] for i in ids]
        wrong_delta=paired_delta('shifted','correct')
        disabled_delta=paired_delta('contact_disabled','correct')
        result['cells'].append(dict(arm=arm,step=step,variant=var,context=ctx,
            mse_correct=assets.cluster_ci(correct),delta_contact_wrong_minus_correct=assets.cluster_ci(wrong_delta),
            delta_contact_disabled_minus_correct=assets.cluster_ci(disabled_delta),
            wrong_plan_degradation_only=bool(np.mean(wrong_delta)>0 and np.mean(disabled_delta)<=0)))
    for first,second,label in (('L','S','L_minus_S'),('P0','P1','P0_minus_P1')):
        for step,var,ctx in sorted({(r['checkpoint_step'],r['variant'],r['context']) for r in rows}):
            present={r['arm'] for r in rows if r['checkpoint_step']==step and r['variant']==var and r['context']==ctx}
            if first not in present or second not in present: continue
            ids=sorted({r['panel_index'] for r in rows if r['checkpoint_step']==step and r['variant']==var and r['context']==ctx})
            use_a=[];use_b=[];mse_ab=[]
            for i in ids:
                use_a.append(cell[(first,step,var,ctx,'shifted',i)]-cell[(first,step,var,ctx,'correct',i)])
                use_b.append(cell[(second,step,var,ctx,'shifted',i)]-cell[(second,step,var,ctx,'correct',i)])
                mse_ab.append(cell[(first,step,var,ctx,'correct',i)]-cell[(second,step,var,ctx,'correct',i)])
            result['paired_'+label].append(dict(step=step,variant=var,context=ctx,
                utilization_advantage_first_minus_second=assets.cluster_ci(np.asarray(use_a)-np.asarray(use_b)),
                correct_mse_first_minus_second=assets.cluster_ci(mse_ab)))
    Path(a.output).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(f"Summarized {result['records']} records across {result['motions']} source motions.",flush=True)
if __name__=='__main__':main()
