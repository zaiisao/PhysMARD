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
        for m in sorted(groups[ka].keys()&groups[kb].keys()):
            a,b=groups[ka][m],groups[kb][m]
            ds=[np.mean(a[i])-np.mean(b[i]) for i in sorted(a.keys()&b.keys())]
            n,mu,lo,hi=stats(ds)
            out.append(dict(contrast=label,group_a='|'.join(ka),group_b='|'.join(kb),metric=m,n=n,mean_delta=mu,ci_low=lo,ci_high=hi))
    return out
def interactions(groups, specs):
    out=[]
    for terms,label in specs:
        if any(k not in groups for _,k in terms):continue
        metrics=set.intersection(*(set(groups[k]) for _,k in terms))
        for m in sorted(metrics):
            ids=set.intersection(*(set(groups[k][m]) for _,k in terms))
            vals=[sum(w*np.mean(groups[k][m][i]) for w,k in terms) for i in sorted(ids)]
            n,mu,lo,hi=stats(vals)
            out.append(dict(contrast=label,metric=m,n=n,mean_delta=mu,ci_low=lo,ci_high=hi))
    return out
def main():
    out=ROOT/'results'
    rows=load(out/'cfg/per_case.csv');keys=['arm','cfg']
    sem=defaultdict(dict)
    for r in load(out/'cfg/semantics.csv') + load(out/'cfg/motion_quality.csv'):
        sem[(r['arm'],r['cfg'],r['id'],r['seed'])].update(r)
    for r in rows:r.update({k:v for k,v in sem.get((r['arm'],r['cfg'],r['id'],r['seed']),{}).items() if k in ('clip_alignment','matching_distance','pose_temporal_rms_m','root_vertical_range_m','joint_penetration_fraction','joint_penetration_max_m','bone_length_rmse_to_reference_m','bone_length_temporal_std_m')})
    global M
    M+=['clip_alignment','matching_distance','pose_temporal_rms_m','root_vertical_range_m','joint_penetration_fraction','joint_penetration_max_m','bone_length_rmse_to_reference_m','bone_length_temporal_std_m']
    g=reduce_rows(rows,keys)
    if g:
        write(out/'cfg/summary.csv',summarize(g,keys))
        ps=[]
        for cfg in ('1.0','2.0','3.0','4.5'):
            for a,b in [('J1','J0'),('J3','J2')]:ps.append(((a,cfg),(b,cfg),a+'-'+b))
        for arm in ('J0','J1','J2','J3'):
            for cfg in ('2.0','3.0','4.5'):ps.append(((arm,cfg),(arm,'1.0'),'CFG minus 1'))
        write(out/'cfg/paired_contrasts.csv',contrasts(g,keys,ps))
        specs=[]
        for a,b in [('J1','J0'),('J3','J2')]:
            for cfg in ('2.0','3.0','4.5'):
                specs.append(([(1,(a,cfg)),(-1,(a,'1.0')),(-1,(b,cfg)),(1,(b,'1.0'))],a+'-'+b+' CFG'+cfg+' interaction'))
        write(out/'cfg/interactions.csv',interactions(g,specs))
    rows=load(out/'rollout/per_case.csv');keys=['arm','condition','inner','outer','mar_pass'];g=reduce_rows(rows,keys)
    if g:
        write(out/'rollout/summary.csv',summarize(g,keys))
        ps=[]
        for k in g:
            arm,cond,inner,outer,step=k
            if arm in ('J1','J3'):
                control={'J1':'J0','J3':'J2'}[arm]
                ps.append((k,(control,cond,inner,outer,step),arm+'-'+control))
        for arm in ('J0','J1','J2','J3'):
            for inner in ('DDPM','DDIM'):
                ps.append(((arm,'fixed_P3',inner,'10','9'),(arm,'fixed_P3',inner,'18','17'),'MAR10 minus MAR18'))
            for outer,step in [('10','9'),('18','17')]:
                ps.append(((arm,'fixed_P3','DDIM',outer,step),(arm,'fixed_P3','DDPM',outer,step),'DDIM minus DDPM'))
            ps.append(((arm,'text_prior','DDPM','18','17'),(arm,'fixed_P3','DDPM','18','17'),'text prior minus fixed P3'))
        write(out/'rollout/paired_contrasts.csv',contrasts(g,keys,ps))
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
        matplotlib.use('Agg');matplotlib.rcParams['svg.hashsalt']='physmard'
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
        fig.tight_layout();fig.savefig(out/'reverse_decoder/decoder_sensitivity.svg',metadata={'Date':None});plt.close(fig)
        path=out/'reverse_decoder/decoder_sensitivity.svg';path.write_text('\n'.join(line.rstrip() for line in path.read_text().splitlines())+'\n')
if __name__=='__main__':main()
