#!/usr/bin/env python3
"""Aggregate diagnostic phases with motion cluster bootstrap and plot decoder curves."""
import argparse,csv
from collections import defaultdict
from pathlib import Path
import numpy as np
from summarize import ROOT, METRICS, finite,stats,write
M=[x for x in METRICS if x not in ('native_loss','B_scheme1_nll','contact_nll','contact_height_residual','contact_pitch_residual','contact_velocity_residual')]
M+=['latent_rms','decoded_joint_rms_to_ae_m']
def load(p):
    if not p.exists():return []
    return list(csv.DictReader(p.open()))
def reduce_rows(rows,keys):
    groups=defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
    for r in rows:
        k=tuple(r.get(x,'') for x in keys)
        for m in M:
            v=finite(r.get(m))
            if v is not None:groups[k][m][r['id']].append(v)
    return groups
def summarize(groups,keys):
    out=[]
    for k,ms in groups.items():
        for m,by in ms.items():
            n,mu,lo,hi=stats([np.mean(v) for v in by.values()])
            out.append(dict(zip(keys,k))|dict(metric=m,n=n,mean=mu,ci_low=lo,ci_high=hi))
    return out
def contrasts(groups,keys,pairs):
    out=[]
    for ka,kb,label in pairs:
        if ka not in groups or kb not in groups:continue
        for m in groups[ka].keys()&groups[kb].keys():
            a,b=groups[ka][m],groups[kb][m]
            ds=[np.mean(a[i])-np.mean(b[i]) for i in a.keys()&b.keys()]
            n,mu,lo,hi=stats(ds)
            out.append(dict(contrast=label,group_a='|'.join(ka),group_b='|'.join(kb),metric=m,n=n,mean_delta=mu,ci_low=lo,ci_high=hi))
    return out
def main():
    out=ROOT/'results'
    rows=load(out/'cfg/per_case.csv');keys=['arm','cfg'];g=reduce_rows(rows,keys)
    if g:
        write(out/'cfg/summary.csv',summarize(g,keys))
        ps=[]
        for cfg in ('1.0','2.0','3.0','4.5'):
            for a,b in [('J1','J0'),('J3','J2')]:ps.append(((a,cfg),(b,cfg),a+'-'+b))
        for arm in ('J0','J1','J2','J3'):
            for cfg in ('2.0','3.0','4.5'):ps.append(((arm,cfg),(arm,'1.0'),'CFG minus 1'))
        write(out/'cfg/paired_contrasts.csv',contrasts(g,keys,ps))
    rows=load(out/'reverse_decoder/reverse_per_case.csv');keys=['arm','context','initialization','reverse_step'];g=reduce_rows(rows,keys)
    if g:
        write(out/'reverse_decoder/reverse_summary.csv',summarize(g,keys))
        ps=[]
        for context in ('all_mask','half_oracle'):
            for init in ('q_reference','gaussian'):
                for t in ('49','35','20','5','0'):
                    for a,b in [('J1','J0'),('J3','J2')]:ps.append(((a,context,init,t),(b,context,init,t),a+'-'+b))
        write(out/'reverse_decoder/reverse_contrasts.csv',contrasts(g,keys,ps))
    rows=load(out/'reverse_decoder/decoder_per_case.csv');keys=['arm','timestep','control','alpha'];g=reduce_rows(rows,keys)
    if g:
        write(out/'reverse_decoder/decoder_summary.csv',summarize(g,keys))
        ps=[]
        for arm in ('J0','J1','J2','J3'):
            for t in ('5','25','45'):
                for alpha in ('0.05','0.1','0.25','0.5','1.0'):
                    for c in ('temporal_shuffle','covariance_matched','isotropic'):
                        ps.append(((arm,t,'actual',alpha),(arm,t,c,alpha),'actual minus '+c))
        write(out/'reverse_decoder/decoder_contrasts.csv',contrasts(g,keys,ps))
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,axs=plt.subplots(1,3,figsize=(11,3.3),sharey=True)
        for ax,t in zip(axs,('5','25','45')):
            for control in ('actual','temporal_shuffle','covariance_matched','isotropic'):
                xx=[];yy=[]
                for alpha in ('0.05','0.1','0.25','0.5','1.0'):
                    ms=g.get(('J3',t,control,alpha),{})
                    if 'fixed_stick_support_speed_mps' in ms:
                        xx.append(float(alpha));yy.append(np.mean([np.mean(v) for v in ms['fixed_stick_support_speed_mps'].values()]))
                ax.plot(xx,yy,marker='o',label=control)
            ax.set_title('t='+t);ax.set_xlabel('Error multiplier');ax.grid(alpha=.25)
        axs[0].set_ylabel('Fixed sticking speed (m/s)');axs[-1].legend(fontsize=7)
        fig.tight_layout();fig.savefig(out/'reverse_decoder/decoder_sensitivity.svg');plt.close(fig)
if __name__=='__main__':main()
