#!/usr/bin/env python3
"""Generate and quality-evaluate one model on the frozen validation panel."""
import argparse, hashlib, json, os, random, sys, time
from pathlib import Path

import numpy as np
import torch

SRC = Path('/tmp/physmard_validation_source_20261203')
sys.path.insert(0, str(SRC))
os.chdir(SRC)
from models.AE import AE_models
from models.MARDM import MARDM_models
from models.contact_cvae import TextContactPrior
from utils.contact_teacher import ContactTeacher, TextOnlyContactSampler
from utils.datasets import Text2MotionDataset
from utils.eval_utils import (calculate_activation_statistics, calculate_diversity,
    calculate_frechet_distance, calculate_R_precision, euclidean_distance_matrix)
from utils.evaluators import Evaluators
from utils.glove import GloVe, POS_enumerator

PANEL = Path('/home/sogang/jaehoon/MARDM/private/experiments/recovery_closeout_20261203/dev_panel_256.json')
DATA = Path('/disk4/jaehoon/HumanML3D')
CKPT = Path('/disk4/jaehoon/physmard_recovery_closeout_20261203/evaluation_assets/checkpoints/t2m')
OUT = Path('/disk3/jaehoon/physmard_recovery_closeout_20261203/evaluation_assets/dev_generated')
PRIOR = Path('/disk1/jaehoon/MARDM/checkpoints/t2m/contact_prior/contact_prior_best.pt')
TEACHER = Path('/home/sogang/jaehoon/MARDM/models/foot_contact/checkpoints/humanml3d_best.pt')
ARMS = ['xstart_48k_ema','z0u_A_control','z0u_B_r0.1','z0u_C_r0.3','z0u_D_r1.0']


def tensorize_text(rows, glove, device):
    wes=[]; pos=[]; lens=[]
    for r in rows:
        tok=['sos/OTHER']+r['tokens'][:20]+['eos/OTHER']
        lens.append(len(tok))
        tok += ['unk/OTHER']*(22-len(tok))
        w=[]; q=[]
        for t in tok:
            a,b=glove[t]; w.append(a[None]); q.append(b[None])
        wes.append(np.concatenate(w,0)); pos.append(np.concatenate(q,0))
    return torch.from_numpy(np.stack(wes)).float().to(device), torch.from_numpy(np.stack(pos)).float().to(device), torch.tensor(lens,device=device)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--arm',choices=ARMS,required=True)
    ap.add_argument('--device',default='cuda:0')
    ap.add_argument('--batch-size',type=int,default=8)
    ap.add_argument('--panel',type=Path,default=PANEL)
    ap.add_argument('--start-index',type=int,default=0)
    a=ap.parse_args(); device=torch.device(a.device)
    if device.type!='cuda' or not torch.cuda.is_available(): raise RuntimeError('CUDA is required and unavailable')
    panel=json.loads(a.panel.read_text()); panel_sha=hashlib.sha256(a.panel.read_bytes()).hexdigest(); rows=panel['items']
    if a.start_index < 0 or a.start_index >= len(rows) or a.start_index % a.batch_size:
        raise ValueError('start-index must be a batch-aligned index within the panel')
    # Reproduce the deterministic validation dataset name expansion used to construct the panel.
    random.seed(panel['selection_seed']); np.random.seed(panel['selection_seed'])
    ds=Text2MotionDataset(np.load(SRC/'utils/eval_mean_std/t2m/eval_mean.npy'),np.load(SRC/'utils/eval_mean_std/t2m/eval_std.npy'),
        str(DATA/'val.txt'),'t2m',str(DATA/'new_joint_vecs'),str(DATA/'texts'),4,196,20,evaluation=True)
    index={k:v for k,v in ds.data_dict.items()}
    eval_mean=np.load(SRC/'utils/eval_mean_std/t2m/eval_mean.npy').astype(np.float32)
    eval_std=np.load(SRC/'utils/eval_mean_std/t2m/eval_std.npy').astype(np.float32)
    train_mean=np.load(DATA/'Mean.npy').astype(np.float32); train_std=np.load(DATA/'Std.npy').astype(np.float32)
    refs=np.zeros((len(rows),196,67),np.float32)
    for i,r in enumerate(rows):
        m=index[r['motion_key']]['motion']; L=r['frames']; s=r['reference_crop_start']
        crop=m[s:s+L,:67]
        refs[i,:L]=(crop-eval_mean)/eval_std
    glove=GloVe(str(SRC/'glove'),'our_vab')
    ae=AE_models['AE_Model'](input_width=67)
    ae_state=torch.load(CKPT/'AE/model/latest.tar',map_location='cpu',weights_only=False)['ae']; ae.load_state_dict(ae_state)
    ae=ae.to(device).eval()
    model=MARDM_models['MARDM-DDPM-XL'](ae_dim=ae.output_emb_width,cond_mode='text',prediction='xstart',contact_conditioning=True)
    model_ckpt=torch.load(CKPT/a.arm/'model/latest.tar',map_location='cpu',weights_only=False)
    # The original 48k initializer is stored under `mardm`; November EMA runs use `ema_mardm`.
    state=model_ckpt.get('ema_mardm',model_ckpt.get('mardm'))
    missing,unexpected=model.load_state_dict(state,strict=False)
    if unexpected or any(not k.startswith(('clip_model.','contact_adapter.')) for k in missing):
        raise RuntimeError(f'incompatible checkpoint: missing={missing}, unexpected={unexpected}')
    if any(k.startswith('contact_adapter.') for k in missing): model.contact_adapter.zero_output()
    model=model.to(device).eval()
    teacher=ContactTeacher(device,str(TEACHER)); prior=TextContactPrior().to(device)
    prior.load_state_dict(torch.load(PRIOR,map_location=device,weights_only=False)['prior'])
    model.contact_sampler=TextOnlyContactSampler(prior,teacher.model,model.encode_text)
    ev=Evaluators('t2m',device=device)
    torch.cuda.reset_peak_memory_stats(device)
    gen=np.zeros((len(rows)-a.start_index,196,67),np.float32)
    reference_embed=[]; generated_embed=[]; p1=p2=p3=match=clip_align=0.0
    gen_sec=decode_sec=embed_sec=0.0; batches=0
    with torch.no_grad():
      for start in range(a.start_index,len(rows),a.batch_size):
        batch=rows[start:start+a.batch_size]
        # The legacy packed text encoder requires captions sorted by token length.
        batch=sorted(batch,key=lambda r:len(r['tokens'])+2,reverse=True)
        n=len(batch); panel_ix=np.array([r['panel_index'] for r in batch],dtype=np.int64)
        lengths=torch.tensor([r['frames'] for r in batch],device=device)
        seed=batch[0]['paired_generation_seed']
        torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
        captions=[r['caption'] for r in batch]
        torch.cuda.synchronize(); t=time.perf_counter()
        latent=model.generate(captions,lengths//4,timesteps=18,cond_scale=4.5,temperature=1.0)
        torch.cuda.synchronize(); gen_sec+=time.perf_counter()-t
        torch.cuda.synchronize(); t=time.perf_counter()
        decoded=ae.decode(latent).float()
        # Convert AE's train normalization to the evaluator's normalization.
        denorm=decoded*torch.as_tensor(train_std,device=device)+torch.as_tensor(train_mean,device=device)
        eval_norm=(denorm-torch.as_tensor(eval_mean,device=device))/torch.as_tensor(eval_std,device=device)
        torch.cuda.synchronize(); decode_sec+=time.perf_counter()-t
        arr=eval_norm.detach().cpu().numpy()
        arr=arr[:,:196,:67]
        local_ix=panel_ix-a.start_index
        gen[local_ix,:arr.shape[1]]=arr[:n]
        words,pos,cap_lens=tensorize_text(batch,glove,device)
        ref=torch.from_numpy(refs[panel_ix]).to(device)
        pred=torch.from_numpy(gen[local_ix]).to(device)
        torch.cuda.synchronize(); t=time.perf_counter()
        (et_r,em_r),(clip_t,clip_r)=ev.get_co_embeddings(words,pos,cap_lens,captions,ref,lengths)
        (et_p,em_p),(clip_t2,clip_p)=ev.get_co_embeddings(words,pos,cap_lens,captions,pred,lengths)
        torch.cuda.synchronize(); embed_sec+=time.perf_counter()-t
        p=calculate_R_precision(et_p.cpu().numpy(),em_p.cpu().numpy(),top_k=3,sum_all=True)
        p1+=p[0];p2+=p[1];p3+=p[2]
        match+=euclidean_distance_matrix(et_p.cpu().numpy(),em_p.cpu().numpy()).trace()
        clip_align+=float((clip_t2*clip_p).sum().item())
        reference_embed.append(em_r.cpu().numpy()); generated_embed.append(em_p.cpu().numpy()); batches+=1
        print(f'{a.arm} batch={batches}/{(len(rows)+a.batch_size-1)//a.batch_size} gen={gen_sec:.3f}s decode={decode_sec:.3f}s embed={embed_sec:.3f}s',flush=True)
    re=np.concatenate(reference_embed); ge=np.concatenate(generated_embed)
    rmu,rcov=calculate_activation_statistics(re); gmu,gcov=calculate_activation_statistics(ge)
    fid=calculate_frechet_distance(rmu,rcov,gmu,gcov)
    div=calculate_diversity(ge,300 if len(ge)>300 else 100)
    out=OUT/a.arm; out.mkdir(parents=True,exist_ok=True)
    suffix=f'{len(rows)}' if a.start_index==0 else f'{len(rows)}_extension_from_{a.start_index}'
    selected=rows[a.start_index:]
    output_name=f'generated_dev_panel_{suffix}.npz'
    np.savez_compressed(out/output_name,normalized_motions=gen,lengths=np.array([r['frames'] for r in selected],np.int32),captions=np.asarray([r['caption'] for r in selected]),motion_ids=np.asarray([r['motion_id'] for r in selected]),categories=np.asarray([r['category'] for r in selected]),panel_indices=np.arange(a.start_index,len(rows)))
    reference_path=OUT/f'validation_reference_panel_{len(rows)}.npz'
    if not reference_path.exists():
        np.savez_compressed(reference_path,normalized_motions=refs,lengths=np.array([r['frames'] for r in rows],np.int32),captions=np.asarray([r['caption'] for r in rows]),motion_ids=np.asarray([r['motion_id'] for r in rows]),categories=np.asarray([r['category'] for r in rows]),panel_indices=np.arange(len(rows)))
    n=len(selected)
    stats={'arm':a.arm,'panel_sha256':panel_sha,'n':n,'panel_range':[a.start_index,len(rows)],'quality':{'fid_dev_diagnostic':float(fid),'r_precision_top1_top2_top3':[p1/n,p2/n,p3/n],'matching_distance':match/n,'diversity':float(div),'clip_alignment':clip_align/n},'profile':{'generation_seconds_total':gen_sec,'generation_seconds_per_batch':gen_sec/batches,'generation_seconds_per_item':gen_sec/n,'ae_decode_seconds_total':decode_sec,'ae_decode_seconds_per_batch':decode_sec/batches,'evaluator_embedding_seconds_total':embed_sec,'evaluator_embedding_seconds_per_batch':embed_sec/batches,'gpu_peak_allocated_bytes':torch.cuda.max_memory_allocated(device),'gpu_peak_reserved_bytes':torch.cuda.max_memory_reserved(device),'cuda_device':torch.cuda.get_device_name(device),'batch_size':a.batch_size,'ddim_steps':18,'cfg':4.5,'temperature':1.0,'multimodality':'disabled'},'notes':'Generation produced once; all reported metrics use this saved array. FID is a small-panel development diagnostic, not a standard benchmark.'}
    profile_name='quality_profile.json' if len(rows)==256 and a.start_index==0 else f'quality_profile_{suffix}.json'
    (out/profile_name).write_text(json.dumps(stats,indent=2)+'\n')
    print(json.dumps(stats,indent=2),flush=True)

if __name__=='__main__': main()
