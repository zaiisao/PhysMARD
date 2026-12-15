#!/usr/bin/env python3
"""E3 cross-arm latent dependency transplantation. No generation or training.
Run score once per (source seed, MAR), then merge. Uses pinned historical scorer.
"""
import argparse, csv, hashlib, json, os, sys
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.optimize import linear_sum_assignment

BASE = Path('/disk4/jaehoon/MARDM/analysis/e3_contact_independent_temporal_training/dependency_bridge_20261220')
REPO = Path('/home/sogang/jaehoon/MARDM/token_dependency_workspace')
AE = Path('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar')
DATA = Path('/disk4/jaehoon/HumanML3D')
SEEDS = (2026122001, 2026122002)
PRIMARY = ['near_floor_foot_speed_m_s','high_frequency_foot_jitter_rms_m','near_ground_lag4_displacement_m','b6_sticking_weighted_ankle_toe_proxy_speed_m_s','b6_sticking_weighted_root_foot_cancellation_efficiency','b6_sticking_probability_mean','root_travel_m','swing_foot_speed_m_s','pose_amplitude_root_relative_rms_m','clip_alignment','near_floor_foot_frame_fraction','ground_penetration_fraction','within_caption_diversity','b6_sticking_transition_weight_mass','root_velocity_energy_m2_s2','relative_support_velocity_energy_m2_s2','root_relative_velocity_cross_term_m2_s2','world_support_velocity_energy_m2_s2']
MOVEMENT = ['root_travel_m','swing_foot_speed_m_s','pose_amplitude_root_relative_rms_m']

def write_csv(p, rows):
    if not rows: raise ValueError(f'No rows: {p}')
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def dep_stats(z):
    # Position-centered across samples. Adjacent and lag-2 sample Gram alignment:
    # same row identity, invariant to a common whole-trajectory permutation.
    x=z.astype(np.float64)-z.mean(0,dtype=np.float64,keepdims=True)
    g=np.einsum('std,utd->tsu',x,x)
    # Off-diagonal only: removes similarity due solely to sample norm.
    off=~np.eye(len(z),dtype=bool); g=g[:,off]; g-=g.mean(1,keepdims=True)
    g/=np.maximum(np.linalg.norm(g,axis=1,keepdims=True),1e-12)
    return {f'gram_lag{k}':float(np.mean(np.sum(g[k:]*g[:-k],axis=1))) if len(g)>k else np.nan for k in (1,2,4)}

def validate_archives(ds):
    d0=next(iter(ds.values()))
    for (arm,seed),d in ds.items():
        assert str(d['arm'])==arm and int(d['seed'])==seed
        for k in ('lengths','captions','motion_keys','categories','panel_indices'):
            assert np.array_equal(d[k],d0[k]),k
        for k in ('mar1','mar18'):
            assert d[k].shape==d0[k].shape and d[k].shape[:2]==(16,32)
        assert np.all(d['lengths']%4==0)

def score(a):
    sys.path.insert(0,str(a.repo)); import torch
    from models.AE import AE_models
    from utils.motion_process import recover_from_ric
    from experiments.token_dependency_intervention import score_outputs as S
    from experiments.token_dependency_intervention.token_dependency_interventions import apply,shuffle_assignment,template_assignment
    dev=torch.device(a.device); torch.cuda.set_device(dev); torch.set_num_threads(4)
    ds={}
    for arm in 'AB':
        for si,seed in enumerate(SEEDS,1):
            with np.load(a.base/f'{arm}_s{si}'/'ensembles.npz',allow_pickle=False) as d:
                ds[arm,seed]={k:d[k] for k in d.files}
    validate_archives(ds); other=SEEDS[1-SEEDS.index(a.seed)]
    ae=AE_models['AE_Model'](input_width=67); ae.load_state_dict(torch.load(AE,map_location='cpu',weights_only=False)['ae'],strict=True); ae.to(dev).eval().requires_grad_(False)
    b6=S.load_b6_model(dev,checkpoint=S.B6_CHECKPOINT).eval().requires_grad_(False)
    mean=torch.tensor(np.load(DATA/'Mean.npy'),dtype=torch.float32,device=dev); std=torch.tensor(np.load(DATA/'Std.npy'),dtype=torch.float32,device=dev)
    os.chdir(str(S.EVAL_CHECKPOINT_ROOT)); from utils.evaluators import Evaluators
    evaluator=Evaluators('t2m',dev); clip=evaluator.contrast_model.eval()
    evmean=torch.tensor(np.load(a.repo/'utils/eval_mean_std/t2m/eval_mean.npy'),dtype=torch.float32,device=dev); evstd=torch.tensor(np.load(a.repo/'utils/eval_mean_std/t2m/eval_std.npy'),dtype=torch.float32,device=dev)
    ref=ds['A',a.seed]; rows=[]; dep=[]; assignments={}
    with torch.no_grad():
        for i,n in enumerate(ref['lengths']):
            n=int(n); nt=n//4; caption=str(ref['captions'][i]); key=str(ref['motion_keys'][i]); category=str(ref['categories'][i]); contact_seed=int(hashlib.sha256(f'b6:{key}'.encode()).hexdigest()[:8],16)
            z={s:ds[s,a.seed][f'mar{a.mar}'][i,:,:nt] for s in 'AB'}
            t={s:ds[s,other][f'mar{a.mar}'][i,:,:nt] for s in 'AB'}
            sample=len(z['A']); te=torch.nn.functional.normalize(clip.encode_text([caption]*sample),dim=-1)
            conds=[(s,'native',0,-1,z[s],None,None) for s in 'AB']
            for block in a.blocks:
                for donor in 'AB':
                    templates=[('intact',-1,t[donor])]
                    for ps in (31415,27182):
                        # Same permutation maps for both donors and both recipients.
                        p=shuffle_assignment(sample,nt,np.random.default_rng(ps+1009*i),block)
                        templates.append(('shuffled',ps,apply(t[donor],p)))
                    for typ,ps,template in templates:
                        for src in 'AB':
                            ass=template_assignment(z[src],template,block=block)
                            out=apply(z[src],ass) # exact full-vector token marginals checked in apply
                            conds.append((src,donor+'_'+typ,block,ps,out,ass,template))
            for src,condition,block,ps,x,ass,template in conds:
                common=dict(seed=a.seed,template_seed=other,caption_index=i,motion_key=key,category=category,mar=a.mar,source=src,condition=condition,block=block,perm_seed=ps)
                stats=dep_stats(x); target=dep_stats(template) if template is not None else {k:np.nan for k in stats}
                dep.append(dict(**common,**stats,**{'template_'+k:v for k,v in target.items()}))
                if ass is not None: assignments[f'c{i}_{src}_{condition}_b{block}_p{ps}']=ass
                feat=(ae.decode(torch.tensor(x,device=dev,dtype=torch.float32).permute(0,2,1)).float()*std+mean)[:,:n]
                assert feat.shape==(sample,n,67)
                j=recover_from_ric(feat.cpu(),22).numpy(); probs=S.batch_contact_probabilities(j,b6,contact_seed)
                lens=torch.full((sample,),n,dtype=torch.long,device=dev)
                emb,ce=evaluator.get_motion_embeddings((feat-evmean)/evstd,lens)
                emb=torch.nn.functional.normalize(emb,dim=-1); distances=(1-emb@emb.T).cpu().numpy(); diversity=float(distances[np.triu_indices(sample,1)].mean())
                align=(ce*te).sum(-1).cpu().numpy()
                stick=np.stack([probs[:,:,:,1]+probs[:,:,:,3],probs[:,:,:,5]],axis=-1)
                mass=(stick[:,:,:-1]*stick[:,:,1:]).sum(axis=(1,2,3))
                for k in range(sample):
                    rows.append(dict(**common,sample=k,clip_alignment=float(align[k]),within_caption_diversity=diversity,b6_sticking_transition_weight_mass=float(mass[k]),**S.metrics_for_one(j[k],probs[k])))
            print(f'seed={a.seed} MAR={a.mar} caption={i} conditions={len(conds)}',flush=True)
    a.output.mkdir(parents=True,exist_ok=True); write_csv(a.output/'metrics.csv',rows); write_csv(a.output/'dependency_metrics.csv',dep); np.savez_compressed(a.output/'assignments.npz',**assignments)
    (a.output/'manifest.json').write_text(json.dumps(dict(seed=a.seed,template_seed=other,mar=a.mar,blocks=a.blocks,base=str(a.base),repo=str(a.repo),rows=len(rows),training=False,generation=False),indent=2))

def match(x,y,caliper=.5):
    # Maximize number of admissible one-to-one pairs, then minimize standardized distance.
    # Matching is descriptive: movement is post-intervention, not a causal covariate.
    x=np.asarray(x); y=np.asarray(y); scale=np.std(np.vstack([x,y]),axis=0,ddof=1)
    scale=np.where(scale>1e-12,scale,1e-12); d=np.abs((x[:,None]-y[None,:])/scale)
    admissible=np.all(d<=caliper,axis=-1); cost=(d*d).sum(-1)
    r,c=linear_sum_assignment(np.where(admissible,cost,1e9)); good=admissible[r,c]; return r[good],c[good]

def pairs(block):
    # Tuple is (source, condition, block). Positive effect = second minus first.
    p=lambda s,d,t='intact':(s,d+'_'+t,block)
    yield 'donor_B_minus_A_on_A',p('A','A'),p('A','B')
    yield 'donor_B_minus_A_on_B',p('B','A'),p('B','B')
    yield 'source_B_minus_A_given_A',p('A','A'),p('B','A')
    yield 'source_B_minus_A_given_B',p('A','B'),p('B','B')
    for s in 'AB':
        for d in 'AB':
            yield f'{s}_donor_{d}_intact_minus_shuffled',p(s,d,'shuffled'),p(s,d)
        yield f'{s}_same_arm_transport_minus_native',(s,'native',0),p(s,s)
        yield f'{s}_cross_arm_transport_minus_native',(s,'native',0),p(s,'B' if s=='A' else 'A')

def aggregate(rows,metrics):
    g=defaultdict(list); cats={}
    for r in rows:
        i=int(r['caption_index']); cats[i]=r['category']; key=(int(r['seed']),int(r['mar']),i,r['source'],r['condition'],int(r['block']))
        g[key].append([float(r[m]) for m in metrics])
    means={k:np.nanmean(v,axis=0) for k,v in g.items()}; return g,means,cats

def merge(a):
    rows=[]; deps=[]; manifests=[]
    for p in a.inputs:
        for filename,target in [('metrics.csv',rows),('dependency_metrics.csv',deps)]:
            with (p/filename).open() as f: target.extend(csv.DictReader(f))
        manifests.append(json.loads((p/'manifest.json').read_text()))
    assert {(m['seed'],m['mar']) for m in manifests}=={(s,m) for s in SEEDS for m in (1,18)} and len(manifests)==4
    blocks=manifests[0]['blocks']; assert all(m['blocks']==blocks for m in manifests)
    a.output.mkdir(parents=True,exist_ok=True); allout=[]; matchedout=[]; coverage=[]; seedout=[]
    def process(records,metrics,kind):
        raw,means,cats=aggregate(records,metrics); caps=sorted(cats); assert len(caps)==16
        rng=np.random.default_rng(9821); boot=np.concatenate([rng.choice([caps.index(i) for i in caps if cats[i]==c],size=(a.bootstrap,sum(cats[i]==c for i in caps)),replace=True) for c in sorted(set(cats.values()))],axis=1)
        def emit(out,label,mar,block,arr):
            # arr [seed,caption,metric]; equal caption weighting, then average seeds.
            with np.errstate(invalid='ignore'):
                import warnings
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore',RuntimeWarning); v=np.nanmean(arr,axis=0); bs=np.nanmean(v[boot],axis=1); mu=np.nanmean(v,axis=0); lo,hi=np.nanquantile(bs,[.025,.975],axis=0)
            for k,m in enumerate(metrics):
                out.append(dict(kind=kind,contrast=label,mar=mar,block=block,metric=m,mean=mu[k],ci_low=lo[k],ci_high=hi[k],captions=int(np.isfinite(v[:,k]).sum()),seed_caption_cells=int(np.isfinite(arr[:,:,k]).sum())))
                if out is allout:
                    for si,s in enumerate(SEEDS): seedout.append(dict(kind=kind,contrast=label,mar=mar,block=block,metric=m,seed=s,mean=float(np.nanmean(arr[si,:,k]))))
        def val(s,m,i,key):return means[(s,m,i,*key)]
        def contrasts(mar,block):
            for label,x,y in pairs(block): yield label,[(x,y,1.)]
            p=lambda s,d:(s,d+'_intact',block)
            yield 'donor_main_effect',[(p('A','A'),p('A','B'),.5),(p('B','A'),p('B','B'),.5)]
            yield 'source_main_effect',[(p('A','A'),p('B','A'),.5),(p('A','B'),p('B','B'),.5)]
            yield 'source_donor_interaction',[(p('B','A'),p('B','B'),1.),(p('A','A'),p('A','B'),-1.)]
            # Difference in intact-vs-shuffled donor advantage: controls assignment artifacts.
            for src in 'AB':
                yield f'{src}_donor_difference_intact_minus_shuffled',[(p(src,'A'),p(src,'B'),1.),((src,'A_shuffled',block),(src,'B_shuffled',block),-1.)]
        for mar in (1,18):
            x=('A','native',0); y=('B','native',0)
            specs=[(0,'native_B_minus_A',[(x,y,1.)])]+[(b,l,terms) for b in blocks for l,terms in contrasts(mar,b)]
            for b,label,terms in specs:
                arr=np.array([[sum(w*(val(s,mar,i,y)-val(s,mar,i,x)) for x,y,w in terms) for i in caps] for s in SEEDS]); emit(allout,label,mar,b,arr)
                if kind!='motion' or len(terms)!=1: continue
                x,y,w=terms[0]
                # No matching on B6 support outcomes; only movement. Shuffled controls are pooled 64 motions;
                # restrict matched sensitivity to equal-sized, intact/native comparisons.
                if 'shuffled' in x[1] or 'shuffled' in y[1]:continue
                cov=[metrics.index(m) for m in MOVEMENT]; matched=[]
                for s in SEEDS:
                    per=[]
                    for i in caps:
                        u=np.array(raw[(s,mar,i,*x)]); v=np.array(raw[(s,mar,i,*y)]); rr,cc=match(u[:,cov],v[:,cov],a.caliper)
                        coverage.append(dict(contrast=label,mar=mar,block=b,seed=s,caption_index=i,pairs=len(rr),n_source=len(u),n_target=len(v)))
                        delta=np.mean(v[cc]-u[rr],axis=0)*w if len(rr)>=a.min_pairs else np.full(len(metrics),np.nan); per.append(delta)
                    matched.append(per)
                emit(matchedout,label,mar,b,np.array(matched))
    process(rows,PRIMARY,'motion'); process(deps,['gram_lag1','gram_lag2','gram_lag4'],'dependency')
    write_csv(a.output/'contrasts.csv',allout);write_csv(a.output/'movement_matched_contrasts.csv',matchedout);write_csv(a.output/'movement_match_coverage.csv',coverage);write_csv(a.output/'seed_contrasts.csv',seedout)
    write_csv(a.output/'per_motion_metrics.csv',rows);write_csv(a.output/'dependency_metrics.csv',deps)
    (a.output/'manifest.json').write_text(json.dumps(dict(workers=manifests,caliper=a.caliper,min_pairs=a.min_pairs,bootstrap=a.bootstrap,movement_matching='post-treatment descriptive sensitivity, captions with insufficient matches excluded'),indent=2))
    lines=['# E3 cross-arm transplantation','', 'All differences are second minus first as named. Caption-stratified bootstrap, two generation seeds, one trained checkpoint per arm. Same-arm transport is an assignment-artifact control. Shuffled donor controls retain all donor token-position marginals. Movement matching is descriptive and subject to selection bias.','', '| MAR | Block | Contrast | Metric | Mean [95% CI] |','|---|---|---|---|---|']
    for r in allout:
        if r['metric'] in ('near_floor_foot_speed_m_s','b6_sticking_weighted_ankle_toe_proxy_speed_m_s','b6_sticking_weighted_root_foot_cancellation_efficiency','root_travel_m','swing_foot_speed_m_s','gram_lag1') and (r['contrast'] in ('native_B_minus_A','donor_main_effect','source_main_effect','source_donor_interaction') or 'difference_intact_minus_shuffled' in r['contrast']):
            lines.append(f"| {r['mar']} | {r['block']} | {r['contrast']} | {r['metric']} | {r['mean']:+.5g} [{r['ci_low']:+.5g}, {r['ci_high']:+.5g}] |")
    (a.output/'REPORT.md').write_text('\n'.join(lines)+'\n')

def selftest():
    rng=np.random.default_rng(1); z=rng.normal(size=(32,8,12)); assert abs(dep_stats(z)['gram_lag1'])<.2
    x=np.repeat(z[:,:1],8,axis=1); assert dep_stats(x)['gram_lag1']>.99
    rr,cc=match(np.array([[0.],[1.],[10.]]),np.array([[0.],[1.],[100.]])); assert len(rr)==2
    assert len(list(pairs(1)))==12
    print('PASS dependency statistic, movement matching and contrast definitions')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['score','merge','selftest']);p.add_argument('--base',type=Path,default=BASE);p.add_argument('--repo',type=Path,default=REPO);p.add_argument('--device',default='cuda:0');p.add_argument('--seed',type=int,choices=SEEDS);p.add_argument('--mar',type=int,choices=[1,18]);p.add_argument('--blocks',type=int,nargs='+',default=[1,2]);p.add_argument('--output',type=Path);p.add_argument('--inputs',type=Path,nargs='+');p.add_argument('--bootstrap',type=int,default=5000);p.add_argument('--caliper',type=float,default=.5);p.add_argument('--min-pairs',type=int,default=8);a=p.parse_args()
    if a.mode=='selftest':selftest();return
    if a.output is None:p.error('--output required')
    a.output=a.output.resolve();a.repo=a.repo.resolve();a.base=a.base.resolve()
    if a.mode=='score':
        if a.seed is None or a.mar is None:p.error('--seed and --mar required')
        score(a)
    else:
        if not a.inputs:p.error('--inputs required')
        merge(a)
if __name__=='__main__':main()
