#!/usr/bin/env python3
"""Validate selected CFG=3 candidate on full 256 panel and a second paired 64 seed."""
import json,sys,random,time
from pathlib import Path
import numpy as np
import torch
ROOT=Path('/home/sogang/jaehoon/MARDM/endpoint_recon_workspace');sys.path.insert(0,str(ROOT))
from models.AE import AE_models
from models.MARDM import MARDM_models
from experiments.from_scratch.scripts.run_mar_cfg_ablation import (text_tensors,get_evaluator,embeddings,semantic_metrics,per_motion_physics,category_summaries,DEVICE,SEED,CKPT,AE_PATH,DATA,REF,SUBSET)
from experiments.from_scratch.scripts.run_mar_cfg_extension import paired_delta
PANEL=ROOT/'experiments/from_scratch/manifests/dev_panel_256.json';GEN=ROOT/'experiments/from_scratch/diagnostics/phase7_pilot/generations/C_101000_ema_mardm_256.npz'
OUT=ROOT/'experiments/from_scratch/diagnostics/mar_cfg_ablation/full_panel';OUT.mkdir(parents=True,exist_ok=True);(OUT/'generations').mkdir(exist_ok=True)
EVAL_MEAN=np.load(ROOT/'utils/eval_mean_std/t2m/eval_mean.npy');EVAL_STD=np.load(ROOT/'utils/eval_mean_std/t2m/eval_std.npy')

def gen_batches(model,ae,rows,seed_base,cfg):
    tr=[];zall=[];m_lens_all=np.asarray([int(x['frames'])//4 for x in rows]);caps=[x['caption'] for x in rows]
    for start in range(0,len(rows),64):
        torch.manual_seed(seed_base+start);torch.cuda.manual_seed_all(seed_base+start)
        ml=torch.tensor(m_lens_all[start:start+64],device=DEVICE,dtype=torch.long)
        with torch.no_grad():
            z=model.generate(caps[start:start+64],ml,timesteps=18,cond_scale=cfg,temperature=1.0,hard_pseudo_reorder=False)
            x=ae.decode(z).cpu().numpy()
        zall.append(z.cpu().to(torch.float16).numpy());tr.append(x.astype(np.float32))
    return np.concatenate(zall),np.concatenate(tr)

def to_eval(train_norm,rows,mean,std):
    phys=train_norm*std+mean;ev=np.zeros_like(train_norm)
    for i,r in enumerate(rows):
        L=int(r['frames']);ev[i,:L]=(phys[i,:L]-EVAL_MEAN)/EVAL_STD
    return phys,ev

def save_gen(tag,z,train,rows,mean,std):
    phys,ev=to_eval(train,rows,mean,std)
    np.savez_compressed(OUT/'generations'/f'{tag}.npz',latents=z,train_normalized_motions=train,physical_motions=phys.astype(np.float32),eval_normalized_motions=ev.astype(np.float32),lengths=np.asarray([r['frames'] for r in rows],np.int32),motion_ids=np.asarray([r['motion_id'] for r in rows]),panel_indices=np.asarray([r['panel_index'] for r in rows]),captions=np.asarray([r['caption'] for r in rows]))
    return phys,ev

def main():
    t0=time.time();torch.set_num_threads(4);torch.cuda.set_device(DEVICE)
    rows=json.load(open(PANEL))['items'];subset=sorted(json.load(open(SUBSET)),key=lambda r:int(r['panel_index']))
    refz=np.load(REF,allow_pickle=False);ref_eval=refz['normalized_motions'].astype(np.float32)
    mean,std=np.load(DATA/'Mean.npy'),np.load(DATA/'Std.npy')
    ev,glove=get_evaluator(DEVICE);_,ref_emb,_=embeddings(ref_eval,rows,ev,glove)
    ae=AE_models['AE_Model'](input_width=67);ae.load_state_dict(torch.load(AE_PATH,map_location='cpu',weights_only=False)['ae']);ae.eval().to(DEVICE)
    model=MARDM_models['MARDM-DDPM-XL'](ae_dim=512,cond_mode='text',diffmlps_predict_xstart=True).to(DEVICE).eval()
    ck=torch.load(CKPT,map_location='cpu',weights_only=False);assert int(ck['total_it'])==101000;model.load_state_dict(ck['ema_mardm'],strict=False);del ck
    old=np.load(GEN,allow_pickle=False);m0train=old['train_normalized_motions']
    if 'train_normalized_motions' not in old: raise RuntimeError('historical M0 panel missing train-normalized motions')
    m0phys,m0eval=to_eval(m0train,rows,mean,std)
    np.savez_compressed(OUT/'generations'/'M0_CFG4.5_historical_seed.npz',train_normalized_motions=m0train,physical_motions=m0phys.astype(np.float32),eval_normalized_motions=m0eval.astype(np.float32),lengths=old['lengths'],motion_ids=old['motion_ids'],captions=old['captions'],panel_indices=np.arange(len(rows)),latent_available=np.asarray(False))
    # Candidate CFG3 with the exact Phase 7 batch composition and per-batch seeds.
    full_tag='C_CFG3_MAR18_seed3407_full256'
    full_path=OUT/'generations'/f'{full_tag}.npz'
    if full_path.exists():
        saved=np.load(full_path,allow_pickle=False);z3=saved['latents'];tr3=saved['train_normalized_motions'];p3=saved['physical_motions'];e3=saved['eval_normalized_motions']
    else:
        z3,tr3=gen_batches(model,ae,rows,3407,3.0);p3,e3=save_gen(full_tag,z3,tr3,rows,mean,std)
    # Second paired seed on the same stratified 64 items, for both CFG settings.
    seed2=990017; rngruns={}
    for cfg in (3.0,4.5):
        tag=f'C_CFG{cfg:g}_MAR18_seed{seed2}_subset64';path=OUT/'generations'/f'{tag}.npz'
        if path.exists():
            saved=np.load(path,allow_pickle=False);ph=saved['physical_motions'];en=saved['eval_normalized_motions'];z=saved['latents'];x=saved['train_normalized_motions']
        else:
            z,x=gen_batches(model,ae,subset,seed2,cfg);ph,en=save_gen(tag,z,x,subset,mean,std)
        rngruns[tag]={'phys':ph,'eval':en,'z':z,'train':x}
    print('generation complete; evaluating physical and semantic metrics',flush=True)
    # Load B6 posterior machinery for matched full-panel metrics.
    sys.path.extend(['/disk4/jaehoon/physmard_recovery_closeout_20261203/fatcat_import/data/ssd0/jaehoon/physmard_b6_historical_replay_20261127/git_sources/afd61a4cd23ebefe4e0068048c6a0cdaeed8970f','/disk4/jaehoon/physmard_recovery_closeout_20261203/teacher_provenance'])
    from original_raw_B6_source.inference import load_model as load_b6_model
    import importlib.util
    sp=importlib.util.spec_from_file_location('ui_cfg3_full','/home/sogang/jaehoon/MARDM/private/physmard_source_review/unrestricted_support_height_inference.py');ui=importlib.util.module_from_spec(sp);sys.modules[sp.name]=ui;sp.loader.exec_module(ui)
    b6=load_b6_model('cpu',checkpoint='/home/sogang/jaehoon/MARDM/models/foot_contact/checkpoints/humanml3d_best.pt').eval();b6.requires_grad_(False);uicfg=ui.Config(name='cfg3_full256',arm='unrestricted')
    # 256-paired comparison re-evaluates M0 and CFG3 under the same current physical code.
    per={'M0_CFG4.5':per_motion_physics(m0phys,rows,b6,ui,uicfg),'CFG3':per_motion_physics(p3,rows,b6,ui,uicfg)}
    sem={'M0_CFG4.5':semantic_metrics(m0eval,rows,ref_emb,ev,glove),'CFG3':semantic_metrics(e3,rows,ref_emb,ev,glove)}
    # Second-seed 64 panel uses same caption IDs and matched batch / seed between CFG3 and CFG4.5.
    per64={};sem64={}
    for cfg in (3.0,4.5):
        tag=f'C_CFG{cfg:g}_MAR18_seed{seed2}_subset64';per64[tag]=per_motion_physics(rngruns[tag]['phys'],subset,b6,ui,uicfg);sem64[tag]=semantic_metrics(rngruns[tag]['eval'],subset,ref_emb[np.asarray([r['panel_index'] for r in subset])],ev,glove,seed=seed2)
    pkeys=['phase8d.contact_motion_speed_cm_s','phase8d.coverage_fraction','b6.sticking_probability_mean','b6.sliding_probability_mean','all_grounded_horizontal_speed_mps','contact_low_frequency_drift_cm_s','contact_high_frequency_jitter_cm','grounded_geometry.grounded_weighted_abs_clearance_mm_mean','airborne_swing_foot_speed_mps','root_speed_mps','joint_acceleration_mps2']
    paired256={k:paired_delta(per['CFG3'],per['M0_CFG4.5'],k,nboot=4000,seed=98012) for k in pkeys}
    paired64={k:paired_delta(per64[f'C_CFG3_MAR18_seed{seed2}_subset64'],per64[f'C_CFG4.5_MAR18_seed{seed2}_subset64'],k,nboot=4000,seed=98013) for k in pkeys}
    report={'panel_n':256,'checkpoint':str(CKPT),'checkpoint_total_it':101000,'cuda_device':torch.cuda.get_device_name(DEVICE),'full_panel_seed_protocol':'seed=3407+batch_start, batches of64, matched Phase7 M0 composition','additional_seed':seed2,'additional_seed_panel_n':64,
      'full_panel_semantic':{k:{x:y for x,y in v.items() if x!='per_motion'} for k,v in sem.items()},'full_panel_physical_by_category':{k:category_summaries(v) for k,v in per.items()},'full_panel_paired_CFG3_minus_M0':paired256,
      'additional_seed_semantic':{k:{x:y for x,y in v.items() if x!='per_motion'} for k,v in sem64.items()},'additional_seed_physical_by_category':{k:category_summaries(v) for k,v in per64.items()},'additional_seed_paired_CFG3_minus_CFG4.5':paired64,
      'limitations':['Second seed is on the 64-item stratified subset, while the first is full 256.','FID and diversity are aggregate sample-distribution metrics and not causal motion-level quantities.','B6 labels are posterior proxies, not direct load-bearing observations.'],'runtime_s':time.time()-t0}
    (OUT/'cfg3_full_panel_report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    (OUT/'cfg3_full_panel_per_motion.json').write_text(json.dumps(per,allow_nan=False))
    (OUT/'cfg3_second_seed_per_motion.json').write_text(json.dumps(per64,allow_nan=False))
    (OUT/'cfg3_full_panel_semantic_per_motion.json').write_text(json.dumps({k:v['per_motion'] for k,v in sem.items()}))
    print('saved full-panel confirmation',flush=True)
if __name__=='__main__':main()
