#!/usr/bin/env python3
"""Summarize E3 logs, checkpoint displacement/moments, stream pairing, and curves."""
import argparse, json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

def read_jsonl(p):
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]

def main():
    p=argparse.ArgumentParser();p.add_argument('--run-root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    arms={}; training={}
    for arm in 'ABC':
      d=a.run_root/arm; train=read_jsonl(d/'train.jsonl'); milestones=read_jsonl(d/'milestone_metrics.jsonl')
      arms[arm]={'training_rows':len(train),'last_training_row':train[-1] if train else None,
        'milestones':milestones,'nonfinite_loss_rows':[r for r in train if not np.isfinite(r['loss_mean50'])],
        'nonfinite_gradient_rows':[r for r in train if not np.isfinite(r['grad_norm_mean50'])]}
      training[arm]=train
    pairing={}
    for kind in ('sample_stream','stochastic_stream'):
      files={arm:(a.run_root/arm/f'{kind}.sha256').read_text().splitlines() for arm in 'ABC'}
      n=min(map(len,files.values())); pairing[kind]={'line_counts':{k:len(v) for k,v in files.items()},
        'common_prefix_rows':n,'common_prefix_exact':all(files[x][:n]==files['A'][:n] for x in 'BC'),
        'all_complete_streams_exact':len(set(map(len,files.values())))==1 and all(files[x]==files['A'] for x in 'BC')}
    summary={'run_root':str(a.run_root),'arms':arms,'matched_stream_audit':pairing,
      'milestone_relative_updates':[0,300,1000,3000,10000]}
    a.out.mkdir(parents=True,exist_ok=True);(a.out/'training_summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    fig,axs=plt.subplots(1,3,figsize=(14,4.2))
    colors={'A':'#333333','B':'#2878B5','C':'#D65F00'}
    for arm,rows in training.items():
      if not rows: continue
      x=[r['relative_update'] for r in rows]
      axs[0].plot(x,[r['loss_mean50'] for r in rows],label=arm,color=colors[arm])
      axs[1].plot(x,[r['grad_norm_mean50'] for r in rows],label=arm,color=colors[arm])
      axs[1].plot(x,[r['grad_norm_p95_window'] for r in rows],color=colors[arm],alpha=.25,linestyle='--')
      if arm in 'BC': axs[2].plot(x,[r['endpoint_nll_mean_last'] for r in rows],label=arm,color=colors[arm])
    axs[0].set(title='Training objective',xlabel='Additional updates',ylabel='Mean loss / 50 updates')
    axs[1].set(title='Gradient norm (solid mean, dashed p95)',xlabel='Additional updates',ylabel='L2 norm')
    axs[2].set(title='Endpoint derivative NLL (last batch)',xlabel='Additional updates',ylabel='Sequence-summed nats')
    for ax in axs: ax.grid(alpha=.25); ax.legend()
    fig.tight_layout();fig.savefig(a.out/'learning_curves.png',dpi=180);plt.close(fig)
    print(json.dumps({'summary':str(a.out/'training_summary.json'),'plot':str(a.out/'learning_curves.png'),
      'stream_pairing':pairing},indent=2))
if __name__=='__main__':main()
