#!/usr/bin/env python3
"""Export compact learning curves, parity checks, and adapter displacement summaries."""
import argparse,csv,json
from pathlib import Path
import numpy as np,torch
import matplotlib.pyplot as plt

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',required=True);ap.add_argument('--output',required=True);a=ap.parse_args()
    root=Path(a.root);out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    histories={};summaries=[];moments=[]
    ckpts={arm:{int(p.stem.split('_')[-1]):p for p in (root/arm).glob('checkpoint_*.pt')} for arm in ('L','S')}
    start={arm:torch.load(paths[0],map_location='cpu',weights_only=False) for arm,paths in ((k,[ckpts[k][0]]) for k in ckpts)}
    for arm in ('L','S'):
        histories[arm]=[]
        for step,path in sorted(ckpts[arm].items()):
            x=torch.load(path,map_location='cpu',weights_only=False)
            if step==0: histories[arm]=x['history']
            else: histories[arm].extend(x['history'][len(histories[arm]):])
            init=start[arm][0]['raw_contact']
            def dist(state_a,state_b):return float(torch.sqrt(sum((state_a[k].float()-state_b[k].float()).square().sum() for k in state_a)))
            raw=x['raw_contact'];ema=x['ema_contact']
            summaries.append(dict(arm=arm,step=step,raw_from_init_l2=dist(raw,init),ema_from_init_l2=dist(ema,init),raw_ema_l2=dist(raw,ema),checkpoint=str(path)))
            if step==max(ckpts[arm]):
                names=x['optimizer_param_names'];opt=x['optimizer'];ids=opt['param_groups'][0]['params']
                for name,pid in zip(names,ids):
                    st=opt['state'].get(pid,{})
                    moments.append(dict(arm=arm,step=step,parameter=name,
                        first_moment_l2=float(st['exp_avg'].float().norm()) if 'exp_avg' in st else None,
                        second_moment_l2=float(st['exp_avg_sq'].float().norm()) if 'exp_avg_sq' in st else None,
                        optimizer_step=float(st['step']) if 'step' in st else None))
    rows=[dict(arm=arm,**r) for arm,h in histories.items() for r in h]
    with (out/'training_curves.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    for name,vals in [('checkpoint_parameter_summary.csv',summaries),('optimizer_moments.csv',moments)]:
        with (out/name).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(vals[0]));w.writeheader();w.writerows(vals)
    lm={r['step']:r['batch_sha256'] for r in histories['L']};sm={r['step']:r['batch_sha256'] for r in histories['S']}
    common=sorted(set(lm)&set(sm));mismatch=[s for s in common if lm[s]!=sm[s]]
    grad={arm:np.asarray([r['grad_norm'] for r in h],dtype=float) for arm,h in histories.items()}
    summary=dict(status='complete',updates={a:max((r['step'] for r in h),default=0) for a,h in histories.items()},
        common_hash_count=len(common),stream_hash_mismatch_steps=mismatch,stream_hashes_match=not mismatch,
        gradient_norm_quantiles={a:{str(q):float(np.quantile(v,q)) for q in (.5,.9,.95,.99,1.)} for a,v in grad.items()},
        latest_checkpoint=max(ckpts['L']),parameters='contact conditioner only; backbone frozen')
    (out/'training_dynamics_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    plt.figure(figsize=(9,4));
    for arm,h in histories.items():
        x=np.asarray([r['step'] for r in h]);loss=np.asarray([r['loss'] for r in h]);
        if len(loss)>=51:loss=np.convolve(loss,np.ones(51)/51,mode='valid');x=x[50:]
        plt.plot(x,loss,label=f'{arm} 51-step mean')
    plt.xlabel('update');plt.ylabel('native reconstruction loss');plt.legend();plt.tight_layout();plt.savefig(out/'native_loss_curve.png',dpi=160);plt.close()
    plt.figure(figsize=(9,4));
    for arm,h in histories.items():plt.plot([r['step'] for r in h],[r['grad_norm'] for r in h],alpha=.55,label=arm)
    plt.yscale('log');plt.xlabel('update');plt.ylabel('contact-module gradient norm');plt.legend();plt.tight_layout();plt.savefig(out/'gradient_norm_curve.png',dpi=160);plt.close()
    print(json.dumps(summary),flush=True)
if __name__=='__main__':main()
