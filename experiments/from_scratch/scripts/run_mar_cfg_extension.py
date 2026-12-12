#!/usr/bin/env python3
"""Selected inference-only MAR/CFG dose-response and Arm B transfer extension."""
import json,sys,time,random
from pathlib import Path
import numpy as np
import torch
ROOT=Path('/home/sogang/jaehoon/MARDM/endpoint_recon_workspace');sys.path.insert(0,str(ROOT))
sys.path.extend(['/disk4/jaehoon/physmard_recovery_closeout_20261203/fatcat_import/data/ssd0/jaehoon/physmard_b6_historical_replay_20261127/git_sources/afd61a4cd23ebefe4e0068048c6a0cdaeed8970f','/disk4/jaehoon/physmard_recovery_closeout_20261203/teacher_provenance'])
from original_raw_B6_source.inference import load_model as load_b6_model
from models.AE import AE_models
from models.MARDM import MARDM_models
from experiments.from_scratch.scripts.run_mar_cfg_ablation import (text_tensors,get_evaluator,embeddings,semantic_metrics,per_motion_physics,category_summaries,DEVICE,SEED,CKPT as C_CKPT,AE_PATH,DATA,REF,SUBSET)
PANEL=ROOT/'experiments/from_scratch/manifests/dev_panel_256.json';OUT=ROOT/'experiments/from_scratch/diagnostics/mar_cfg_ablation/extension';OUT.mkdir(parents=True,exist_ok=True);(OUT/'generations').mkdir(exist_ok=True)
B_CKPT=Path('/disk2/janine/endpoint_recon_preflight/arm_B_96500/latest.tar')
EVAL_MEAN=np.load(ROOT/'utils/eval_mean_std/t2m/eval_mean.npy');EVAL_STD=np.load(ROOT/'utils/eval_mean_std/t2m/eval_std.npy')
UI_PATH='/home/sogang/jaehoon/MARDM/private/physmard_source_review/unrestricted_support_height_inference.py'

def paired_delta(ra,rb,key,category=None,nboot=4000,seed=81731):
    vals=[]
    def val(r):
        x=r
        for p in key.split('.'):x=x[p]
        return float(x) if isinstance(x,(int,float,np.number)) and np.isfinite(x) else None
    for a,b in zip(ra,rb):
        if category and a['category']!=category:continue
        x,y=val(a),val(b)
        if x is None or y is None:continue
        cl=a['motion_id'].split('_')[-1].lstrip('M');vals.append((cl,x-y))
    if not vals:return {'n':0}
    clusters=sorted({x[0] for x in vals});by={c:[v for cc,v in vals if cc==c] for c in clusters};rng=np.random.default_rng(seed+len(key));boot=[]
    for _ in range(nboot):
        cs=rng.choice(clusters,len(clusters),replace=True);boot.append(np.mean([v for c in cs for v in by[c]]))
    return {'n_motions':len(vals),'n_clusters':len(clusters),'mean_delta':float(np.mean([v for _,v in vals])),'ci95':np.percentile(boot,[2.5,97.5]).tolist()}

def main():
    t0=time.time();torch.set_num_threads(4);torch.cuda.set_device(DEVICE)
    panel=json.load(open(PANEL))['items'];rows=sorted(json.load(open(SUBSET)),key=lambda x:int(x['panel_index']));idx=np.asarray([int(r['panel_index']) for r in rows]);lengths=np.asarray([int(r['frames']) for r in rows],np.int32);m_lens=torch.tensor(lengths//4,device=DEVICE,dtype=torch.long);caps=[r['caption'] for r in rows]
    refz=np.load(REF,allow_pickle=False);ref_eval=refz['normalized_motions'][idx].astype(np.float32)
    ev,glove=get_evaluator(DEVICE);_,ref_emb,_=embeddings(ref_eval,rows,ev,glove)
    ae=AE_models['AE_Model'](input_width=67);ae.load_state_dict(torch.load(AE_PATH,map_location='cpu',weights_only=False)['ae']);ae.eval().to(DEVICE)
    model=MARDM_models['MARDM-DDPM-XL'](ae_dim=512,cond_mode='text',diffmlps_predict_xstart=True).to(DEVICE).eval()
    means,stds=np.load(DATA/'Mean.npy'),np.load(DATA/'Std.npy')
    spec=__import__('importlib.util').util.spec_from_file_location('ui_mar_ext',UI_PATH);ui=__import__('importlib.util').util.module_from_spec(spec);sys.modules[spec.name]=ui;spec.loader.exec_module(ui)
    b6=load_b6_model('cpu',checkpoint='/home/sogang/jaehoon/MARDM/models/foot_contact/checkpoints/humanml3d_best.pt').eval();b6.requires_grad_(False);cfg_ui=ui.Config(name='mar_cfg_extension',arm='unrestricted')
    # Selected dose response: outer-step counts 2/4/8/12 at CFG 1/4.5, plus CFG 2/3 at 18 steps.
    configs=[('C',k,c) for k in (2,4,8,12) for c in (1.0,4.5)]+[('C',18,c) for c in (2.0,3.0)]+[('B',18,c) for c in (1.0,4.5)]
    allp={};sem={};meta={}
    for arm,iters,cfg in configs:
        tag=f'{arm}_MAR{iters}_CFG{cfg:g}';ckpt_path=C_CKPT if arm=='C' else B_CKPT
        ck=torch.load(ckpt_path,map_location='cpu',weights_only=False)
        model.load_state_dict(ck['ema_mardm'],strict=False);model.eval()
        assert int(ck['total_it'])==101000
        torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED);np.random.seed(SEED);random.seed(SEED)
        with torch.no_grad():
            lat=model.generate(caps,m_lens,timesteps=iters,cond_scale=cfg,temperature=1.0,hard_pseudo_reorder=False)
            tn=ae.decode(lat).cpu().numpy().astype(np.float32)
        phys=tn*stds+means;evn=np.zeros((len(rows),max(lengths),67),np.float32)
        for i,L in enumerate(lengths):evn[i,:L]=(phys[i,:L]-EVAL_MEAN)/EVAL_STD
        np.savez_compressed(OUT/'generations'/f'{tag}.npz',latents=lat.cpu().to(torch.float16).numpy(),train_normalized_motions=tn,physical_motions=phys.astype(np.float32),eval_normalized_motions=evn,lengths=lengths,motion_ids=np.asarray([r['motion_id'] for r in rows]),panel_indices=idx,captions=np.asarray(caps))
        sem[tag]=semantic_metrics(evn,rows,ref_emb,ev,glove,seed=SEED)
        allp[tag]=per_motion_physics(phys,rows,b6,ui,cfg_ui)
        meta[tag]={'arm':arm,'checkpoint':str(ckpt_path),'checkpoint_total_it':int(ck['total_it']),'outer_mar_iterations':iters,'cfg':cfg,'inner_ddpm_steps':int(model.DiffMLPs.gen_diffusion.num_timesteps),'temperature':1.0,'seed':SEED,'native_inference':True}
        print(f'{tag}: done',flush=True)
        del ck
    base_report=json.load(open(ROOT/'experiments/from_scratch/diagnostics/mar_cfg_ablation/mar_cfg_ablation_report.json'))
    base_per=json.load(open(ROOT/'experiments/from_scratch/diagnostics/mar_cfg_ablation/per_motion_physics.json'))
    for a in ('M0','M1','M2','M3'):allp[a]=base_per[a];sem[a]=base_report['semantic_metrics'][a]
    # Pair selected extension configurations against the primary C settings and B/C at identical inference settings.
    comparisons={}
    keys=['phase8d.contact_motion_speed_cm_s','phase8d.coverage_fraction','b6.sticking_probability_mean','b6.sliding_probability_mean','all_grounded_horizontal_speed_mps','contact_low_frequency_drift_cm_s','contact_high_frequency_jitter_cm','grounded_geometry.grounded_weighted_abs_clearance_mm_mean','airborne_swing_foot_speed_mps','root_speed_mps','joint_acceleration_mps2']
    pairs=[]
    for cfg in (1.0,4.5):
        for iters in (2,4,8,12):pairs.append((f'C_MAR{iters}_CFG{cfg:g}_minus_C_MAR18_CFG{cfg:g}',f'C_MAR{iters}_CFG{cfg:g}',f'M2' if cfg==1.0 else 'M0'))
    for cfg in (1.0,4.5):pairs.append((f'B_CFG{cfg:g}_minus_C_CFG{cfg:g}',f'B_MAR18_CFG{cfg:g}',f'M2' if cfg==1.0 else 'M0'))
    for cfg in (2.0,3.0):pairs.append((f'C_CFG{cfg:g}_minus_C_CFG4.5',f'C_MAR18_CFG{cfg:g}','M0'))
    for name,a,b in pairs:
        comparisons[name]={k:{cat:paired_delta(allp[a],allp[b],k,category=None if cat=='all' else cat) for cat in ('all','walking','stationary','running','jumping','dancing')} for k in keys}
        comparisons[name]['semantic']={}
        for k in ('matching_distance','clip_alignment'):
            va=sem[a]['per_motion'][k];vb=sem[b]['per_motion'][k];vals=[(rows[i]['motion_id'].split('_')[-1].lstrip('M'),float(va[i])-float(vb[i])) for i in range(len(rows))];clusters=sorted({x[0] for x in vals});by={c:[v for cc,v in vals if cc==c] for c in clusters};rng=np.random.default_rng(78231+len(name)+len(k));boot=[]
            for _ in range(4000):
                cs=rng.choice(clusters,len(clusters),replace=True);boot.append(np.mean([v for c in cs for v in by[c]]))
            comparisons[name]['semantic'][k]={'mean_delta':float(np.mean([v for _,v in vals])),'ci95':np.percentile(boot,[2.5,97.5]).tolist()}
    report={'experiment':'selected MAR dose-response and CFG transfer; inference only','panel_n':64,'motion_ids':[r['motion_id'] for r in rows],'seed':SEED,'configs':meta,'semantic_metrics':{k:{x:y for x,y in v.items() if x!='per_motion'} for k,v in sem.items()},'physical_category_summary':{k:category_summaries(v) for k,v in allp.items()},'paired_bootstrap':comparisons,'limitations':['64-item screen; no full 256-panel or second-seed confirmation.','FID and diversity on 64 items are descriptive and should not drive a superiority claim.','B6 state probabilities are posterior proxies, not load-bearing contact labels.','Later DDPM noise draws are not identical across different MAR iteration counts.'],'runtime_s':time.time()-t0}
    (OUT/'extension_report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    (OUT/'extension_per_motion_physics.json').write_text(json.dumps(allp,allow_nan=False))
    (OUT/'extension_semantic_per_motion.json').write_text(json.dumps({k:v['per_motion'] for k,v in sem.items()}))
    print('saved selected extension report',flush=True)
if __name__=='__main__':main()
