#!/usr/bin/env python3
"""Compact paired summary for the P0/P1 Eq. (111) continuation."""
import argparse, csv, json
from pathlib import Path
import torch

def l2(a,b,keys):
    return float(torch.sqrt(sum((a[k].float()-b[k].float()).square().sum() for k in keys)))
def norm(sd,keys):
    return float(torch.sqrt(sum(sd[k].float().square().sum() for k in keys)))
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--root',required=True); ap.add_argument('--output',required=True); a=ap.parse_args()
    root=Path(a.root); out=Path(a.output); out.mkdir(parents=True,exist_ok=True)
    start=torch.load(root/'L_head/checkpoint_004000.pt',map_location='cpu',weights_only=False)
    ck={x:torch.load(root/f'{x}/checkpoint_005000.pt',map_location='cpu',weights_only=False) for x in ('P0','P1')}
    hist={x:ck[x]['history'] for x in ck}
    h={x:{int(r['step']):r for r in hist[x]} for x in hist}
    common=sorted(set(h['P0'])&set(h['P1']))
    mism=[s for s in common if h['P0'][s].get('batch_sha256')!=h['P1'][s].get('batch_sha256')]
    curves=[]
    for arm in ('P0','P1'):
        for r in hist[arm]:
            if int(r['step'])>4000: curves.append({'arm':arm,**r})
    with (out/'paired_training_curves.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(curves[0]));w.writeheader();w.writerows(curves)
    keys=set(ck['P0']['raw_contact']) & set(ck['P1']['raw_contact'])
    contact={k for k in keys if 'contact_adapter' in k}
    head=keys-contact
    params=[]
    for arm in ('P0','P1'):
        q=ck[arm]
        for name,subset in [('contact_modules',contact),('conditioning_head',head),('all_trainable',keys)]:
            params.append(dict(arm=arm,component=name,
                raw_displacement_from_L4000=l2(q['raw_contact'],start['raw_contact'],subset),
                ema_displacement_from_L4000=l2(q['ema_contact'],start['ema_contact'],subset),
                raw_ema_divergence=l2(q['raw_contact'],q['ema_contact'],subset),
                raw_parameter_norm=norm(q['raw_contact'],subset),ema_parameter_norm=norm(q['ema_contact'],subset)))
    with (out/'parameter_displacement_summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(params[0]));w.writeheader();w.writerows(params)
    opt=[]
    for arm,q in ck.items():
        ids=[pid for g in q['optimizer']['param_groups'] for pid in g['params']]
        for name,pid in zip(q['optimizer_param_names'],ids):
            st=q['optimizer']['state'].get(pid,{})
            opt.append(dict(arm=arm,parameter=name,step=float(st['step']) if 'step' in st else None,
                exp_avg_l2=float(st['exp_avg'].float().norm()) if 'exp_avg' in st else None,
                exp_avg_sq_l2=float(st['exp_avg_sq'].float().norm()) if 'exp_avg_sq' in st else None))
    with (out/'optimizer_moment_summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(opt[0]));w.writeheader();w.writerows(opt)
    metrics={}
    for arm in ('P0','P1'):
        rows=[r for r in hist[arm] if int(r['step'])>4000]
        for k in ('loss','native_loss','physics_nll','grad_norm'):
            vals=torch.tensor([float(r.get(k,0.)) for r in rows])
            metrics.setdefault(arm,{})[k]={str(q):float(torch.quantile(vals,q)) for q in (.5,.9,.95,.99,1.)}
    summary={'status':'complete','steps':{'P0':ck['P0']['step'],'P1':ck['P1']['step']},
        'history_common_steps':len(common),'stream_hash_mismatch_steps':mism,'stream_hashes_match':not mism,
        'step5000_batch_hashes':{x:ck[x]['history'][-1]['batch_sha256'] for x in ck},
        'gradient_and_loss_quantiles_updates_4001_5000':metrics,
        'trainable_parameter_count':len(keys),'contact_parameter_count':len(contact),'conditioning_head_parameter_count':len(head),
        'physics_coefficient_P1':ck['P1']['metadata'].get('pidm_coefficient'),
        'physics_coefficient_P0':ck['P0']['metadata'].get('pidm_coefficient'),
        'optimizer':'AdamW; inherited moments from common L_head update 4000; no reset',
        'checkpoints':{x:{'path':str(root/f'{x}/checkpoint_005000.pt'),'step':ck[x]['step']} for x in ck}}
    (out/'training_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
