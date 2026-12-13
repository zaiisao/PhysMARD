#!/usr/bin/env python3
"""Matched contact-independent velocity/acceleration continuation (E3).

Forks the complete saved Stage 6B direct-z0 state, preserving optimizer,
scheduler, sample order and RNG. Only the selected t=0 endpoint reconstruction
likelihood differs between arms. Intended for the MARDM CUDA environment.
"""
import argparse, copy, hashlib, json, math, os, platform, random, socket, subprocess, sys, time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data._utils.collate import default_collate

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from models.AE import AE_models
from models.MARDM import MARDM_models, lengths_to_mask, cosine_schedule, get_mask_subset_prob, uniform
from models.endpoint_reconstruction import compute_ddpm_vlb_terms, recover_from_ric_torch
from utils.datasets import Text2MotionDataset
from utils.train_utils import update_ema

INIT = Path('/disk2/janine/endpoint_recon_preflight/arm_B_96500/latest.tar')
DATA = Path('/disk4/jaehoon/HumanML3D')
AE_PATH = Path('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar')
BATCH, NORM, K_ENDPOINTS = 64, 10240.0, 8
VELOCITY_VAR = 6.498516929237361e-6
ACCELERATION_VAR = 1.0124493196252296e-5
TARGET_UPDATES = 10000
MILESTONES = {300, 1000, 3000, 10000}

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(8<<20),b''): h.update(b)
    return h.hexdigest()

def rng_state(order_gen):
    return {'python':random.getstate(),'numpy':np.random.get_state(),'torch_cpu':torch.get_rng_state(),
            'torch_cuda':torch.cuda.get_rng_state_all(),'order_generator':order_gen.get_state()}

def restore_rng(s,order_gen):
    random.setstate(s['python']); np.random.set_state(s['numpy']); torch.set_rng_state(s['torch_cpu'])
    torch.cuda.set_rng_state_all(s['torch_cuda']); order_gen.set_state(s['order_generator'])

def atomic_save(obj,path):
    path=Path(path); tmp=path.with_name(path.name+f'.tmp.{os.getpid()}')
    torch.save(obj,tmp); os.replace(tmp,path)

def endpoint_nll(pred_j, target_j, lengths_frames, arm):
    """Per-sequence normalized Gaussian NLL sums over valid derivative residuals."""
    results=[]
    for i,n0 in enumerate(lengths_frames.tolist()):
        n=int(n0); e=pred_j[i,:n]-target_j[i,:n]
        if arm=='B':
            r=e[1:]-e[:-1]
            s2=VELOCITY_VAR
        else:
            rel=e[:,1:]-e[:,:1]
            r=rel[2:]-2.0*rel[1:-1]+rel[:-2]
            s2=ACCELERATION_VAR
        dof=r.numel()
        results.append(r.square().sum()/(2.0*s2)+0.5*dof*math.log(2.0*math.pi*s2))
    return torch.stack(results)

def save_checkpoint(model,ema,opt,sched,state,path):
    payload={'mardm':{k:v.detach() for k,v in model.state_dict().items() if not k.startswith('clip_model.')},
      'ema_mardm':{k:v.detach() for k,v in ema.state_dict().items() if not k.startswith('clip_model.')},
      'opt_mardm':opt.state_dict(),'scheduler':sched.state_dict(),'epoch':state['epoch'],
      'total_it':state['step'],'sample_presentations':state['step']*BATCH,'epoch_order':state['order'],
      'cursor':state['cursor'],'rng':state['rng'],'config':state['config'],'provenance':state['provenance'],
      'metrics':state['metrics']}
    atomic_save(payload,path)

@torch.no_grad()
def parameter_and_moment_summary(model,ema,optimizer,base_raw,base_ema):
    ema_sd=ema.state_dict()
    sums={'raw_delta_sq':0.0,'raw_base_sq':0.0,'ema_delta_sq':0.0,'ema_base_sq':0.0,
          'raw_ema_sq':0.0,'raw_sq':0.0,'n_parameters':0}
    for k,p in model.named_parameters():
        if k.startswith('clip_model.'): continue
        v=p.detach().float().cpu(); r=base_raw[k].float(); e=base_ema[k].float()
        sums['raw_delta_sq']+=(v-r).square().sum().item(); sums['raw_base_sq']+=r.square().sum().item()
        ve=ema_sd[k].detach().float().cpu()
        sums['ema_delta_sq']+=(ve-e).square().sum().item()
        sums['ema_base_sq']+=e.square().sum().item(); sums['raw_ema_sq']+=(v-ve).square().sum().item()
        sums['raw_sq']+=v.square().sum().item(); sums['n_parameters']+=v.numel()
    ms={'exp_avg_sq_sum':0.0,'exp_avg_sq_sumsq':0.0,'exp_avg_sum_sq':0.0,'n':0,'max_step':0}
    for st in optimizer.state.values():
        if 'exp_avg' in st:
            q=st['exp_avg'].detach().float(); ms['exp_avg_sum_sq']+=q.square().sum().item()
            q2=st['exp_avg_sq'].detach().float(); ms['exp_avg_sq_sum']+=q2.sum().item()
            ms['exp_avg_sq_sumsq']+=q2.square().sum().item(); ms['n']+=q2.numel()
            if 'step' in st: ms['max_step']=max(ms['max_step'],int(st['step'].item()))
    n=max(ms['n'],1)
    return {'parameter_count':sums['n_parameters'],
      'raw_cumulative_relative_displacement':math.sqrt(sums['raw_delta_sq']/max(sums['raw_base_sq'],1e-30)),
      'ema_cumulative_relative_displacement':math.sqrt(sums['ema_delta_sq']/max(sums['ema_base_sq'],1e-30)),
      'raw_ema_relative_divergence':math.sqrt(sums['raw_ema_sq']/max(sums['raw_sq'],1e-30)),
      'adam_exp_avg_l2':math.sqrt(ms['exp_avg_sum_sq']),
      'adam_exp_avg_sq_mean':ms['exp_avg_sq_sum']/n,
      'adam_exp_avg_sq_rms':math.sqrt(ms['exp_avg_sq_sumsq']/n),'adam_state_step_max':ms['max_step']}

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--arm',choices=['A','B','C'],required=True)
    p.add_argument('--device',type=int,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--target-updates',type=int,default=TARGET_UPDATES)
    a=p.parse_args(); assert a.target_updates==TARGET_UPDATES
    torch.cuda.set_device(a.device); dev=torch.device('cuda',a.device)
    torch.backends.cudnn.benchmark=False; torch.backends.cuda.matmul.allow_tf32=True; torch.backends.cudnn.allow_tf32=True
    seed=3407; random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    mean=np.load(DATA/'Mean.npy').astype(np.float32); std=np.load(DATA/'Std.npy').astype(np.float32)
    train=Text2MotionDataset(mean,std,str(DATA/'train.txt'),'t2m',str(DATA/'new_joint_vecs'),str(DATA/'texts'),4,196,20,evaluation=False)
    val=Text2MotionDataset(mean,std,str(DATA/'val.txt'),'t2m',str(DATA/'new_joint_vecs'),str(DATA/'texts'),4,196,20,evaluation=False)
    assert len(train)==24546
    ae=AE_models['AE_Model'](input_width=67)
    ae_ck=torch.load(AE_PATH,map_location='cpu',weights_only=False); ae.load_state_dict(ae_ck['ae']); ae.to(dev).eval().requires_grad_(False)
    model=MARDM_models['MARDM-DDPM-XL'](ae_dim=ae.output_emb_width,cond_mode='text',diffmlps_predict_xstart=True).to(dev)
    ck=torch.load(INIT,map_location='cpu',weights_only=False)
    miss,unexpected=model.load_state_dict(ck['mardm'],strict=False)
    assert not unexpected and set(miss)=={k for k in model.state_dict() if k.startswith('clip_model.')},(miss,unexpected)
    ema=copy.deepcopy(model).eval()
    ema.load_state_dict(ck['ema_mardm'],strict=False); ema.requires_grad_(False)
    opt=torch.optim.AdamW(model.parameters(),lr=2e-4,betas=(0.9,0.99),weight_decay=1e-5)
    opt.load_state_dict(ck['opt_mardm'])
    for pg in opt.param_groups: pg['lr']=2e-6
    sched=torch.optim.lr_scheduler.MultiStepLR(opt,milestones=[50000],gamma=.1); sched.load_state_dict(ck['scheduler'])
    order_gen=torch.Generator(device='cpu')
    restore_rng(ck['rng'],order_gen)
    # The parent 101k run was on physical GPU 2. Seed the active device's CUDA
    # stream from that exact saved generator state so separate GPU processes
    # draw the same MAR masks, timesteps, noise and conditioning dropout.
    torch.cuda.set_rng_state(ck['rng']['torch_cuda'][2],device=dev)
    state={'step':int(ck['total_it']),'epoch':int(ck['epoch']),'cursor':int(ck['cursor']),
      'order':ck['epoch_order'],'rng':ck['rng'],'metrics':{'train':[]},'config':{},'provenance':{}}
    base_raw=ck['mardm']; base_ema=ck['ema_mardm']
    config={'experiment':'E3 contact-independent temporal reconstruction','arm':a.arm,
      'objective':{'A':'DDPM direct-z0 VLB only','B':'DDPM direct-z0 VLB + normalized world-space velocity reconstruction NLL at t=0',
                   'C':'DDPM direct-z0 VLB + normalized root-relative acceleration reconstruction NLL at t=0'}[a.arm],
      'variance':{'world_velocity_m2_per_frame2':VELOCITY_VAR,'root_relative_acceleration_m2_per_frame4':ACCELERATION_VAR},
      'gaussian_normalizer':'retained; 0.5 * n_dof * log(2*pi*sigma^2)','fps_conversion':'none',
      'endpoint_mc':{'batch_size':BATCH,'endpoint_sequences':K_ENDPOINTS,'inverse_probability':BATCH/K_ENDPOINTS,
                     'likelihood_multiplier':BATCH/K_ENDPOINTS},'sequence_reduction':'sequence sums; batch mean; /10240',
      'initial_total_it':state['step'],'additional_updates':TARGET_UPDATES,'learning_rate':2e-6,
      'inherited_optimizer':'AdamW state preserved from common Stage 6B checkpoint; lr overridden equally for E3',
      'scheduler':'inherited MultiStepLR state; milestone 50000 gamma .1','ema_decay':0.9999,
      'batch_size':BATCH,'dataset_order':'checkpoint saved permutation/cursor and RNG; identical fork per arm',
      'mask_t_noise_caption_rng':'restored from identical common checkpoint RNG; objective likelihood is deterministic',
      'normalization':'HumanML3D Mean.npy / Std.npy; decoder input denormalized before world-joint conversion',
      'context':'existing MAR corruption and selected-token VLB mask; additional NLL only on t=0 endpoint subset',
      'checkpoint_ancestry':'exploratory continuation; historical C-directory checkpoint B6 ancestry unresolved per E2 audit'}
    prov={'hostname':socket.gethostname(),'python':sys.version,'torch':torch.__version__,'torch_cuda':torch.version.cuda,
      'gpu':torch.cuda.get_device_name(dev),'cuda_visible_devices':os.environ.get('CUDA_VISIBLE_DEVICES'),
      'platform':platform.platform(),'source_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
      'init_checkpoint':str(INIT),'init_checkpoint_sha256':sha(INIT),'init_total_it':int(ck['total_it']),
      'ae_checkpoint':str(AE_PATH),'ae_checkpoint_sha256':sha(AE_PATH),
      'mean_sha256':sha(DATA/'Mean.npy'),'std_sha256':sha(DATA/'Std.npy'),
      'train_list_sha256':sha(DATA/'train.txt'),'train_source_sha256':sha(Path(__file__)),
      'mardm_source_sha256':sha(ROOT/'models/MARDM.py'),'diffmlps_source_sha256':sha(ROOT/'models/DiffMLPs.py')}
    state['config']=config; state['provenance']=prov
    out=a.out.resolve(); out.mkdir(parents=True,exist_ok=True)
    (out/'config.json').write_text(json.dumps({'config':config,'provenance':prov},indent=2)+'\n')
    # The t=0 state, with the E3 LR and inherited moment tensors, is a full resume point.
    state['rng']=rng_state(order_gen)
    save_checkpoint(model,ema,opt,sched,state,out/'update000000.tar')
    m0={'relative_update':0,'total_it':state['step'],'lr':opt.param_groups[0]['lr'],
        **parameter_and_moment_summary(model,ema,opt,base_raw,base_ema)}
    with open(out/'milestone_metrics.jsonl','a') as mf: mf.write(json.dumps(m0)+'\n')
    state['step_start']=state['step']
    with open(out/'train.jsonl','a') as log:
      model.train(); win=[]; grads=[]; t0=time.time(); recent=[]
      while state['step'] < state['step_start']+TARGET_UPDATES:
        if state['cursor']>=len(train) or len(train)-state['cursor']<BATCH:
          state['epoch']+=1; state['cursor']=0
          state['order']=torch.randperm(len(train),generator=order_gen)
        ids=state['order'][state['cursor']:state['cursor']+BATCH].tolist(); state['cursor']+=BATCH
        captions,motion,lengths=default_collate([train[i] for i in ids])
        fp=hashlib.sha256(); fp.update(np.asarray(ids,dtype=np.int32).tobytes())
        fp.update('\0'.join(captions).encode('utf-8')); fp.update(lengths.numpy().tobytes())
        fp.update(motion[:,::4,::8].contiguous().numpy().tobytes())
        with open(out/'sample_stream.sha256','a') as f: f.write(f'{state["step"]+1} {fp.hexdigest()}\n')
        motion=motion.float().to(dev); lengths=lengths.long().to(dev)
        with torch.no_grad(): latent=ae.encode(motion)
        x=latent.permute(0,2,1); b,l,d=x.shape; valid=lengths_to_mask(lengths//4,l)
        target=torch.where(valid[...,None],x,torch.zeros_like(x)); inp=target.clone()
        with torch.no_grad(): cond=model.encode_text(captions)
        rt=uniform((b,),device=dev); nmask=(l*cosine_schedule(rt)).round().clamp(min=1)
        ranks=torch.rand((b,l),device=dev).argsort(dim=-1); mar_mask=(ranks<nmask[:,None])&valid
        rand_mask=get_mask_subset_prob(mar_mask,.1); inp=torch.where(rand_mask[...,None],torch.randn_like(inp),inp)
        mask_mask=get_mask_subset_prob(mar_mask&~rand_mask,.88); inp=torch.where(mask_mask[...,None],model.mask_latent.repeat(b,l,1),inp)
        # Same endpoint/intermediate stratification and forward noise stream in all arms.
        perm=torch.randperm(b,device=dev); ep=perm[:K_ENDPOINTS]; inter=perm[K_ENDPOINTS:]
        T=model.DiffMLPs.train_diffusion.num_timesteps
        t=torch.empty((b,),dtype=torch.long,device=dev); t[ep]=0; t[inter]=torch.randint(1,T,(b-K_ENDPOINTS,),device=dev)
        tt=t[:,None].expand(b,l); noise=torch.randn_like(target)
        sf=hashlib.sha256(); sf.update(t.detach().cpu().numpy().tobytes())
        sf.update(mar_mask.detach().cpu().numpy().astype(np.uint8).tobytes())
        sf.update(noise[:,::4,::16].contiguous().detach().cpu().numpy().tobytes())
        with open(out/'stochastic_stream.sha256','a') as f: f.write(f'{state["step"]+1} {sf.hexdigest()}\n')
        xt=model.DiffMLPs.train_diffusion.q_sample(target.reshape(b*l,d),tt.reshape(b*l),noise=noise.reshape(b*l,d))
        context=model(inp,captions if False else cond,~valid)
        pred=model.DiffMLPs.net(xt,tt.reshape(b*l),c=context.reshape(b*l,-1)).reshape(b,l,d)
        terms=compute_ddpm_vlb_terms(model.DiffMLPs.train_diffusion,target.reshape(b*l,d),xt,pred.reshape(b*l,d),tt.reshape(b*l))
        LT=terms['L_T'].reshape(b,l); step=terms['step_nll'].reshape(b,l)
        mc=torch.full((b,),float(b)/(b-K_ENDPOINTS)*(T-1),device=dev); mc[ep]=float(b/K_ENDPOINTS)
        vlb_seq=((LT+mc[:,None]*step)*mar_mask.float()).sum(dim=1)
        total=vlb_seq
        aux_mean=0.0
        if a.arm in ('B','C'):
          coherent=torch.where(mar_mask[...,None],pred,target); coherent=torch.where(valid[...,None],coherent,torch.zeros_like(coherent))
          # AE.decode returns [B, frames, 67].
          rec=ae.decode(coherent[ep].permute(0,2,1))*torch.from_numpy(std).to(dev).view(1,1,67)+torch.from_numpy(mean).to(dev).view(1,1,67)
          target_phys=motion[ep]*torch.from_numpy(std).to(dev).view(1,1,67)+torch.from_numpy(mean).to(dev).view(1,1,67)
          rec_j=recover_from_ric_torch(rec); target_j=recover_from_ric_torch(target_phys)
          nframes=(lengths[ep]//4)*4
          per=endpoint_nll(rec_j,target_j,nframes,a.arm)
          obs=torch.zeros(b,device=dev,dtype=total.dtype); obs[ep]=per
          total=total+mc*obs; aux_mean=float(per.detach().mean())
        loss=total.mean()/NORM
        if not torch.isfinite(loss): raise FloatingPointError(f'nonfinite loss at {state["step"]+1}')
        opt.zero_grad(set_to_none=True); loss.backward()
        g2=torch.zeros((),device=dev); gmax=torch.zeros((),device=dev)
        for p0 in model.parameters():
          if p0.grad is not None:
            q=p0.grad.detach().float().square().sum(); g2+=q; gmax=torch.maximum(gmax,q.sqrt())
        gn=g2.sqrt()
        if not torch.isfinite(gn): raise FloatingPointError(f'nonfinite gradient at {state["step"]+1}')
        opt.step(); sched.step(); update_ema(model,ema,.9999)
        state['step']+=1; win.append(float(loss.detach())); grads.append(float(gn));
        if state['step']%50==0:
          rec_log={'step':state['step'],'relative_update':state['step']-state['step_start'],'epoch':state['epoch'],
            'loss_mean50':float(np.mean(win)),'grad_norm_mean50':float(np.mean(grads)),
            'grad_norm_p95_window':float(np.quantile(grads,.95)),'largest_parameter_grad_norm_last':float(gmax),
            'endpoint_nll_mean_last':aux_mean,'lr':opt.param_groups[0]['lr'],
            'updates_per_sec':50/max(time.time()-t0,1e-6),'gpu_memory_peak_bytes':torch.cuda.max_memory_allocated(dev)}
          log.write(json.dumps(rec_log)+'\n'); log.flush(); print(json.dumps(rec_log),flush=True)
          recent.append(rec_log); win.clear(); grads.clear(); t0=time.time()
        if state['step']-state['step_start'] in MILESTONES:
          state['rng']=rng_state(order_gen)
          rel=state['step']-state['step_start']; cp=out/f'update{rel:06d}.tar'
          save_checkpoint(model,ema,opt,sched,state,cp)
          mm={'relative_update':rel,'total_it':state['step'],'lr':opt.param_groups[0]['lr'],
              **parameter_and_moment_summary(model,ema,opt,base_raw,base_ema)}
          with open(out/'milestone_metrics.jsonl','a') as mf: mf.write(json.dumps(mm)+'\n'); mf.flush()
          # Keep a rolling resumable alias and compact progress/status metadata.
          tmp=out/'latest.tmp'; tmp.unlink(missing_ok=True); os.link(cp,tmp); os.replace(tmp,out/'latest.tar')
          (out/'status.json').write_text(json.dumps({'arm':a.arm,'relative_update':rel,'total_it':state['step'],
            'checkpoint':str(cp),'gpu':prov['gpu'],'recent':recent[-3:]},indent=2)+'\n')
          print(json.dumps({'saved':str(cp),'bytes':cp.stat().st_size,'relative_update':rel}),flush=True)
    print(json.dumps({'complete':True,'arm':a.arm,'relative_updates':TARGET_UPDATES,'output':str(out)}),flush=True)

if __name__=='__main__': main()
