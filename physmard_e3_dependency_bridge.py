#!/usr/bin/env python3
"""Frozen E3 A/B dependency bridge. Separate generation and scoring worktrees.
No training. Uses historical E3 generation and dependency-intervention evaluators.
Run --help; see accompanying Codex prompt for four matched workers.
"""
import argparse, csv, importlib.util, json, random, sys
from pathlib import Path
from collections import defaultdict
import numpy as np

E3=Path('/disk4/jaehoon/MARDM/analysis/e3_contact_independent_temporal_training/restart_from_B')
PANEL=Path('/disk4/jaehoon/MARDM/temporal_diffusion_head/references/heldout_denoising_inputs.npz')
AE=Path('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar')
DATA=Path('/disk4/jaehoon/HumanML3D')
IDX=[1,2,5,6,16,18,20,24,30,31,40,44,51,56,58,63]

def module(path,name):
    s=importlib.util.spec_from_file_location(name,path); m=importlib.util.module_from_spec(s); s.loader.exec_module(m); return m

def seed_all(seed,torch):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

def generate(a):
    sys.path.insert(0,str(a.repo.resolve()))
    import torch
    from models.MARDM import MARDM_models
    device=torch.device(a.device); torch.cuda.set_device(device); torch.set_num_threads(4)
    model=MARDM_models['MARDM-DDPM-XL'](ae_dim=512,cond_mode='text',diffmlps_predict_xstart=True).to(device).eval()
    ck=Path(a.checkpoint) if a.checkpoint else E3/a.arm/'update010000.tar'
    state=torch.load(ck,map_location='cpu',weights_only=False)
    missing,unexpected=model.load_state_dict(state['ema_mardm'],strict=False)
    invalid=[k for k in missing if not k.startswith('clip_model.')]
    if invalid or unexpected: raise RuntimeError(f'Checkpoint mismatch {invalid} {unexpected}')
    del state; model.requires_grad_(False)
    panel=np.load(a.panel,allow_pickle=False)
    sel=json.loads(a.selection.read_text()); cats={int(i):c for c,ii in sel['categories'].items() for i in ii}
    assert sorted(cats)==IDX
    lengths=panel['lengths'][IDX].astype(int); caps=panel['captions'][IDX].astype(str); keys=panel['loader_keys'][IDX].astype(str)
    if np.any(lengths%4): raise ValueError('Expected length multiple of four, matching historical panel')
    arrays={}
    for mar in (1,18):
        rows=np.zeros((len(IDX),a.samples,49,512),np.float32)
        for i,(caption,n) in enumerate(zip(caps,lengths//4)):
            seed_all(a.seed+1000003*mar+1009*i,torch)
            with torch.no_grad():
                z=model.generate([caption]*a.samples,torch.full((a.samples,),int(n),device=device,dtype=torch.long),timesteps=mar,cond_scale=1.,temperature=1.)
            z=z.permute(0,2,1).float().cpu().numpy(); assert z.shape==(a.samples,n,512)
            rows[i,:,:n]=z
            print(f'{a.arm} seed={a.seed} MAR={mar} caption={i}',flush=True)
        arrays[f'mar{mar}']=rows
    a.output.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(a.output/'ensembles.npz',**arrays,lengths=lengths,captions=caps,motion_keys=keys,categories=np.array([cats[i] for i in IDX]),panel_indices=np.array(IDX),arm=np.array(a.arm),seed=np.array(a.seed))
    (a.output/'generation_manifest.json').write_text(json.dumps({'checkpoint':str(ck),'weight_key':'ema_mardm','repo':str(a.repo),'seed':a.seed,'samples':a.samples,'cfg':1,'mar':[1,18],'panel':str(a.panel)},indent=2))

def boundary_metrics(joints,probs):
    # t indexes transition from frame t to t+1. Token-boundary destinations are 4,8,...
    root=joints[:,0][:,[0,2]]; foot=joints[:,[7,8,10,11]]
    world=np.diff(foot[:,:,[0,2]],axis=0)*20.; u=np.diff(root,axis=0)[:,None,:]*20.; w=world-u
    speed=np.linalg.norm(world,axis=-1); near=np.minimum(foot[:-1,:,1],foot[1:,:,1])<=.05
    stick=np.stack([probs[:,:,1]+probs[:,:,3],probs[:,:,5]],axis=-1)
    # scorer foot ordering is ankle L/R followed by toe L/R.
    weights=(stick[:,:-1]*stick[:,1:]).transpose(1,2,0).reshape(len(world),4)
    cancel=1-speed/(np.linalg.norm(u,axis=-1)+np.linalg.norm(w,axis=-1)+1e-8)
    result={}
    for phase in range(4):
        m=(np.arange(1,len(joints))%4)==phase
        for tag,q,weight in [('near_speed',speed,near.astype(float)),('stick_speed',speed,weights),('stick_cancel',cancel,weights)]:
            den=weight[m].sum(); result[f'{tag}_phase{phase}']=float((q[m]*weight[m]).sum()/den) if den>1e-12 else float('nan')
            result[f'{tag}_mass_phase{phase}']=float(den)
    return result

def score(a):
    sys.path.insert(0,str(a.repo.resolve()))
    import torch, os
    from models.AE import AE_models
    from utils.motion_process import recover_from_ric
    from experiments.token_dependency_intervention import score_outputs as S
    from experiments.token_dependency_intervention.token_dependency_interventions import apply,shuffle_assignment
    dev=torch.device(a.device); torch.cuda.set_device(dev); torch.set_num_threads(4)
    ae=AE_models['AE_Model'](input_width=67); ae.load_state_dict(torch.load(AE,map_location='cpu',weights_only=False)['ae'],strict=True); ae.to(dev).eval().requires_grad_(False)
    b6=S.load_b6_model(dev,checkpoint=S.B6_CHECKPOINT).eval().requires_grad_(False)
    mean=torch.tensor(np.load(DATA/'Mean.npy'),dtype=torch.float32,device=dev); std=torch.tensor(np.load(DATA/'Std.npy'),dtype=torch.float32,device=dev)
    # Same frozen semantic evaluator as original intervention. Absolute paths are retained.
    os.chdir(str(S.EVAL_CHECKPOINT_ROOT))
    from utils.evaluators import Evaluators
    evaluator=Evaluators('t2m',dev); clip=evaluator.contrast_model.eval()
    evmean=torch.tensor(np.load(a.repo/'utils/eval_mean_std/t2m/eval_mean.npy'),dtype=torch.float32,device=dev); evstd=torch.tensor(np.load(a.repo/'utils/eval_mean_std/t2m/eval_std.npy'),dtype=torch.float32,device=dev)
    d=np.load(a.output/'ensembles.npz',allow_pickle=False); rows=[]; arm=str(d['arm']); seed=int(d['seed'])
    import hashlib
    with torch.no_grad():
        for i,n in enumerate(d['lengths']):
            n=int(n); nt=n//4; caption=str(d['captions'][i]); key=str(d['motion_keys'][i]); category=str(d['categories'][i]); contact_seed=int(hashlib.sha256(f'b6:{key}'.encode()).hexdigest()[:8],16)
            for mar in (1,18):
                z=d[f'mar{mar}'][i,:,:nt]; sample=len(z)
                conditions=[('original',-1,z)]
                # Same shuffle maps across A/B and MAR regimes for each seed/caption.
                for block in (1,2,4,8):
                    for ps in (31415,27182):
                        ass=shuffle_assignment(sample,nt,np.random.default_rng(ps+1009*i),block)
                        conditions.append((f'block{block}',ps,apply(z,ass)))
                # One sham exactly verified in latent space; decoded scores are invariant to row ordering in expectation.
                sham=shuffle_assignment(sample,nt,np.random.default_rng(999+i),nt)
                assert np.array_equal(apply(z,sham),z[sham[:,0]])
                for cond,ps,x in conditions:
                    feat=(ae.decode(torch.tensor(x,device=dev,dtype=torch.float32).permute(0,2,1)).float()*std+mean)[:,:n]
                    if feat.shape!=(sample,n,67): raise RuntimeError(f'AE shape {feat.shape}')
                    j=recover_from_ric(feat.cpu(),22).numpy(); probs=S.batch_contact_probabilities(j,b6,contact_seed)
                    lens=torch.full((sample,),n,dtype=torch.long,device=dev)
                    emb,ce=evaluator.get_motion_embeddings((feat-evmean)/evstd,lens)
                    te=torch.nn.functional.normalize(clip.encode_text([caption]*sample),dim=-1)
                    align=(ce*te).sum(-1).cpu().numpy()
                    for k in range(sample):
                        rows.append(dict(arm=arm,seed=seed,caption_index=i,category=category,motion_key=key,mar=mar,condition=cond,perm_seed=ps,sample=k,clip_alignment=float(align[k]),**S.metrics_for_one(j[k],probs[k]),**boundary_metrics(j[k],probs[k])))
            print(f'SCORE {arm} {seed} {i}',flush=True)
    with (a.output/'metrics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def summarize(records, reps=5000):
    # Average samples and permutation repetitions within each caption/arm/seed/MAR/condition.
    metrics=['near_floor_foot_speed_m_s','high_frequency_foot_jitter_rms_m','near_ground_lag4_displacement_m','b6_sticking_weighted_ankle_toe_proxy_speed_m_s','b6_sticking_weighted_root_foot_cancellation_efficiency','b6_sticking_probability_mean','b6_contact_transition_mass','root_travel_m','swing_foot_speed_m_s','clip_alignment','pose_amplitude_root_relative_rms_m']+[f'{m}_phase{p}' for m in ('near_speed','stick_speed','stick_cancel') for p in range(4)]
    group=defaultdict(list); categories={}
    for r in records:
        i=int(r['caption_index']); categories[i]=r['category']; key=(r['arm'],int(r['seed']),i,int(r['mar']),r['condition']);group[key].append([float(r.get(m,'nan')) for m in metrics])
    means={k:np.nanmean(v,axis=0) for k,v in group.items()}; seeds=sorted({k[1] for k in means}); caps=sorted(categories)
    rng=np.random.default_rng(9821); strata=[[i for i in caps if categories[i]==c] for c in sorted(set(categories.values()))]
    boot=np.concatenate([rng.choice([caps.index(i) for i in s],size=(reps,len(s)),replace=True) for s in strata],axis=1)
    results=[]
    def value(arm,seed,i,mar,cond):return means[(arm,seed,i,mar,cond)]
    def emit(label,fn):
        v=np.array([np.mean([fn(seed,i) for seed in seeds],axis=0) for i in caps]); mu=np.nanmean(v,axis=0); bs=np.nanmean(v[boot],axis=1); lo,hi=np.nanquantile(bs,[.025,.975],axis=0)
        for k,m in enumerate(metrics): results.append(dict(contrast=label,metric=m,mean=float(mu[k]),ci_low=float(lo[k]),ci_high=float(hi[k]),captions=len(caps),seeds=len(seeds)))
    for mar in (1,18):
        for cond in ('original','block1','block2','block4','block8'):
            emit(f'B_minus_A_MAR{mar}_{cond}',lambda s,i:value('B',s,i,mar,cond)-value('A',s,i,mar,cond))
            if cond!='original':
                # Difference-in-differences: does destroying dependence alter the B-vs-A improvement?
                emit(f'interaction_MAR{mar}_{cond}',lambda s,i:(value('B',s,i,mar,cond)-value('A',s,i,mar,cond))-(value('B',s,i,mar,'original')-value('A',s,i,mar,'original')))
        for arm in ('A','B'):
            for cond in ('block1','block2','block4','block8'):
                emit(f'{arm}_MAR{mar}_{cond}_minus_intact',lambda s,i:value(arm,s,i,mar,cond)-value(arm,s,i,mar,'original'))
    return results

def merge(a):
    rows=[]
    for p in a.inputs:
        with (p/'metrics.csv').open() as f: rows.extend(csv.DictReader(f))
    arms={r['arm'] for r in rows}; seeds={int(r['seed']) for r in rows}
    if arms!={'A','B'} or len(seeds)<2: raise ValueError('Need matched A/B workers for at least two seeds')
    results=summarize(rows,a.bootstrap);a.output.mkdir(parents=True,exist_ok=True)
    with (a.output/'paired_contrasts.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(results[0]));w.writeheader();w.writerows(results)
    primary={'near_floor_foot_speed_m_s','b6_sticking_weighted_ankle_toe_proxy_speed_m_s','b6_sticking_weighted_root_foot_cancellation_efficiency','b6_sticking_probability_mean','root_travel_m','swing_foot_speed_m_s','clip_alignment'}
    lines=['# E3 dependency bridge','', 'A=native VLB; B=velocity reconstruction; two matched training checkpoints. Positive interaction on lower-is-better metrics means the B advantage becomes smaller after shuffling; not proof of mediation. CIs bootstrap caption clusters, not independent training runs. Phase 0 is a nominal token boundary, not a proven decoder receptive-field boundary.','', '| Contrast | Metric | Mean [95% CI] |','|---|---|---:|']
    for r in results:
        if r['metric'] in primary and (r['contrast'].endswith('original') or r['contrast'].startswith('interaction_MAR18_block1')):lines.append(f"| {r['contrast']} | {r['metric']} | {r['mean']:+.5g} [{r['ci_low']:+.5g}, {r['ci_high']:+.5g}] |")
    (a.output/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print(a.output/'REPORT.md')

def selftest():
    j=np.zeros((12,22,3)); j[:,0,0]=np.arange(12)*.01; j[:,[7,8,10,11],0]=np.arange(12)[:,None]*.02
    p=np.zeros((2,12,7));p[:,:,1]=1
    m=boundary_metrics(j,p); assert abs(m['near_speed_phase0']-.4)<1e-10; assert abs(m['stick_speed_phase1']-.4)<1e-10
    assert m['near_speed_mass_phase0']==8
    rows=[]
    for arm in 'AB':
        for seed in (1,2):
            for i in range(3):
                for mar in (1,18):
                    for c in ('original','block1','block2','block4','block8'):
                        rows.append(dict(arm=arm,seed=seed,caption_index=i,category='walk',mar=mar,condition=c,near_floor_foot_speed_m_s=(1 if arm=='A' else .8) if c=='original' else 1.2))
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning); r=summarize(rows,100)
    d={(x['contrast'],x['metric']):x['mean'] for x in r}
    assert abs(d['interaction_MAR18_block1','near_floor_foot_speed_m_s']-.2)<1e-10
    print('PASS: boundary phase indexing, velocity units, weighted masks, matched difference-in-differences and bootstrap')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['generate','score','merge','selftest']);p.add_argument('--repo',type=Path,default=Path.cwd());p.add_argument('--device',default='cuda:0');p.add_argument('--output',type=Path);p.add_argument('--arm',choices=['A','B']);p.add_argument('--checkpoint');p.add_argument('--seed',type=int,default=2026122001);p.add_argument('--samples',type=int,default=32);p.add_argument('--panel',type=Path,default=PANEL);p.add_argument('--selection',type=Path);p.add_argument('--inputs',type=Path,nargs='+');p.add_argument('--bootstrap',type=int,default=5000);a=p.parse_args();a.repo=a.repo.resolve()
    if a.mode!='selftest':
        if a.output is None:p.error('--output required')
        a.output=a.output.resolve()
    if a.mode=='generate' and (not a.arm or a.selection is None):p.error('generate requires --arm and --selection')
    if a.mode=='merge' and not a.inputs:p.error('merge requires --inputs')
    {'generate':generate,'score':score,'merge':merge,'selftest':lambda _:selftest()}[a.mode](a)
if __name__=='__main__':main()
