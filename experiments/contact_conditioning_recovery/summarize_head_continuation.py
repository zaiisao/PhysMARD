#!/usr/bin/env python3
"""Export paired training curves and optimizer summaries for the +1k head stage."""
import argparse,csv,json
from pathlib import Path
import torch

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',required=True);ap.add_argument('--output',required=True);a=ap.parse_args()
    root=Path(a.root);out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    arms={}; ckpts={}
    for arm in ('L','S'):
        ckpts[arm]=torch.load(root/f'{arm}_head/checkpoint_004000.pt',map_location='cpu',weights_only=False)
        arms[arm]=ckpts[arm]['history']
    rows=[dict(arm=arm,**item) for arm,h in arms.items() for item in h]
    with (out/'head_stage_training_curves.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    lm={r['step']:r['batch_sha256'] for r in arms['L']};sm={r['step']:r['batch_sha256'] for r in arms['S']}
    common=sorted(set(lm)&set(sm));mismatch=[s for s in common if lm[s]!=sm[s]]
    init={arm:torch.load(root/f'{arm}/checkpoint_003000.pt',map_location='cpu',weights_only=False) for arm in ('L','S')}
    base=torch.load('/disk3/jaehoon/physmard_scheme2_20261204/generator_pilot_20261204/runs/t2m/S2-B/model/it003000.tar',map_location='cpu',weights_only=False)
    summaries=[];moments=[]
    for arm in ('L','S'):
        ck=ckpts[arm]; start=init[arm]['raw_contact']; raw=ck['raw_contact'];ema=ck['ema_contact']
        common_names=set(raw)&set(ema); contact=set(start); head=common_names-contact
        dist=lambda x,y,keys:float(torch.sqrt(sum((x[k].float()-y[k].float()).square().sum() for k in keys)))
        base_ema=base['ema_mardm']
        summaries.append(dict(arm=arm,step=4000,
            contact_raw_from_3000_l2=dist(raw,start,contact),
            contact_ema_from_3000_l2=dist(ema,init[arm]['ema_contact'],contact),
            head_raw_from_H2_ema_l2=dist(raw,base_ema,head),
            head_ema_from_H2_ema_l2=dist(ema,base_ema,head),
            raw_ema_l2=dist(raw,ema,common_names),checkpoint=str(root/f'{arm}_head/checkpoint_004000.pt')))
        names=ck['optimizer_param_names']; opt=ck['optimizer']; ids=[pid for g in opt['param_groups'] for pid in g['params']]
        for name,pid in zip(names,ids):
            st=opt['state'].get(pid,{})
            moments.append(dict(arm=arm,step=4000,parameter=name,
                group_lr=next(g['lr'] for g in opt['param_groups'] if pid in g['params']),
                first_moment_l2=float(st['exp_avg'].float().norm()) if 'exp_avg' in st else None,
                second_moment_l2=float(st['exp_avg_sq'].float().norm()) if 'exp_avg_sq' in st else None,
                optimizer_step=float(st['step']) if 'step' in st else None))
    for name,data in [('head_stage_parameter_summary.csv',summaries),('head_stage_optimizer_moments.csv',moments)]:
        with (out/name).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    grad={arm:[float(r['grad_norm']) for r in hist] for arm,hist in arms.items()}
    result={'status':'complete','latest_update':{arm:max(r['step'] for r in hist) for arm,hist in arms.items()},
        'common_hash_count':len(common),'stream_hash_mismatch_steps':mismatch,'stream_hashes_match':not mismatch,
        'gradient_norm_quantiles':{arm:{str(q):float(torch.quantile(torch.tensor(vals),q)) for q in (.5,.9,.95,.99,1.)} for arm,vals in grad.items()},
        'head_stage_steps':1000,'head_stage_trainable_parameters':ckpts['L']['metadata']['trainable_names'],
        'head_stage_optimizer':'AdamW; inherited contact moments retained, new condition-head moments initialized at zero',
        'learning_rates':{'contact':1e-4,'conditioning_head':1e-5},'ema_decay':{'contact':0.99,'conditioning_head':0.999}}
    (out/'head_stage_training_summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2),flush=True)
if __name__=='__main__':main()
