#!/usr/bin/env python3
"""Validation-only fixed-panel motion generation for checkpoint evaluation."""
import argparse, hashlib, json, random, sys, time
from types import MethodType
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[3]; sys.path.insert(0,str(ROOT))
from models.AE import AE_models
from models.MARDM import MARDM_models
from diffusions.diffusion import create_diffusion, space_timesteps

PANEL_DEFAULT=ROOT/'experiments/from_scratch/manifests/dev_panel_256.json'
AE_PATH=Path('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar')
DATA_ROOT=Path('/disk4/jaehoon/HumanML3D')
OUT_ROOT=ROOT/'experiments/from_scratch/generations'

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(8<<20),b''): h.update(b)
    return h.hexdigest()

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--name',required=True)
    ap.add_argument('--variant',choices=['ddpm_eps','sit','ddpm_z0'],required=True)
    ap.add_argument('--checkpoint',required=True)
    ap.add_argument('--state-key',default='ema_mardm')
    ap.add_argument('--panel',type=Path,default=PANEL_DEFAULT)
    ap.add_argument('--sampler',choices=['native','ddim18'],default='native')
    ap.add_argument('--device',type=int,default=0)
    ap.add_argument('--outer-steps',type=int,default=18)
    ap.add_argument('--cfg',type=float,default=4.5)
    ap.add_argument('--temperature',type=float,default=1.0)
    args=ap.parse_args()
    torch.cuda.set_device(args.device); device=torch.device('cuda',args.device)
    # Match the upstream text-to-motion sampler, which disables TF32.
    torch.backends.cudnn.benchmark=False; torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
    panel=json.loads(args.panel.read_text()); rows=panel['items']; n=len(rows)
    panel_hash=sha(args.panel); ckpt_path=Path(args.checkpoint)
    ae=AE_models['AE_Model'](input_width=67)
    ae_ckpt=torch.load(AE_PATH,map_location='cpu',weights_only=False)
    ae.load_state_dict(ae_ckpt['ae']); ae.eval().to(device)
    for p in ae.parameters(): p.requires_grad_(False)
    direct=args.variant=='ddpm_z0'
    ddim_step_ids=sorted(space_timesteps(50, [18])) if args.sampler=='ddim18' else None
    name='MARDM-SiT-XL' if args.variant=='sit' else 'MARDM-DDPM-XL'
    kw={'ae_dim':ae.output_emb_width,'cond_mode':'text'}
    if direct: kw['diffmlps_predict_xstart']=True
    model=MARDM_models[name](**kw)
    ck=torch.load(str(ckpt_path),map_location='cpu',mmap=True,weights_only=False)
    state=ck[args.state_key] if args.state_key else ck
    missing,unexpected=model.load_state_dict(state,strict=False)
    assert not unexpected and all(k.startswith('clip_model.') for k in missing),(missing,unexpected)
    model.eval().to(device)
    if args.sampler=='ddim18':
        if args.variant=='sit': raise ValueError('DDIM is not a SiT sampler')
        # The upstream ``ddimN`` shorthand only permits integer strides. Fifty
        # base steps cannot yield exactly eighteen that way, so use the
        # supported uniform 18-section spacing (fractional spacing rounded to
        # original timestep indices) for the requested DDIM18 diagnostic.
        diffusion=create_diffusion(timestep_respacing=[18],noise_schedule='cosine',predict_xstart=direct)
        # DiffMLPs.sample normally calls p_sample_loop (ancestral). Route this
        # evaluation-only diffusion object to the actual DDIM eta=0 loop.
        def ddim_loop(self, model_fn, shape, noise=None, clip_denoised=True,
                      denoised_fn=None, cond_fn=None, model_kwargs=None,
                      device=None, progress=False, temperature=1.0):
            return self.ddim_sample_loop(model_fn, shape, noise=noise,
                clip_denoised=clip_denoised, denoised_fn=denoised_fn,
                cond_fn=cond_fn, model_kwargs=model_kwargs, device=device,
                progress=progress, eta=0.0)
        diffusion.p_sample_loop=MethodType(ddim_loop, diffusion)
        model.DiffMLPs.gen_diffusion=diffusion
    mean=np.load(DATA_ROOT/'Mean.npy'); std=np.load(DATA_ROOT/'Std.npy')
    eval_mean=np.load(ROOT/'utils/eval_mean_std/t2m/eval_mean.npy')
    eval_std=np.load(ROOT/'utils/eval_mean_std/t2m/eval_std.npy')
    latents=np.zeros((n,512,49),dtype=np.float32)
    train_norm=np.zeros((n,196,67),dtype=np.float32)
    eval_norm=np.zeros((n,196,67),dtype=np.float32)
    lengths=np.array([r['frames'] for r in rows],dtype=np.int32)
    captions=np.array([r['caption'] for r in rows],dtype=str)
    motion_ids=np.array([r['motion_id'] for r in rows],dtype=str)
    seeds=np.array([r.get('paired_generation_seed',0) for r in rows],dtype=np.int64)
    batch_timings=[]; batch_network_evals=[]; nfe=[0]
    hook=model.DiffMLPs.net.register_forward_hook(lambda *_: nfe.__setitem__(0,nfe[0]+1))
    # CFG calls ``forward_with_cfg`` as a Python method, which bypasses the
    # Module forward hook. Wrap it too so reported call counts are meaningful.
    original_cfg_forward = model.DiffMLPs.net.forward_with_cfg
    def counted_cfg_forward(*a, **kw):
        nfe[0] += 1
        return original_cfg_forward(*a, **kw)
    model.DiffMLPs.net.forward_with_cfg = counted_cfg_forward
    generation_start=time.perf_counter()
    with torch.no_grad():
        for start in range(0,n,8):
            batch=rows[start:start+8]
            if len(batch)!=8: raise ValueError('fixed panel batch size must divide exactly by eight')
            seed=int(batch[0].get('paired_generation_seed',20261206))
            torch.manual_seed(seed); torch.cuda.manual_seed_all(seed); random.seed(seed); np.random.seed(seed)
            texts=[r['caption'] for r in batch]
            token_lengths=torch.tensor([int(r['frames'])//4 for r in batch],device=device,dtype=torch.long)
            torch.cuda.synchronize(device); batch_start=time.perf_counter(); before_nfe=nfe[0]
            z=model.generate(texts,token_lengths,args.outer_steps,args.cfg,temperature=args.temperature)
            torch.cuda.synchronize(device)
            batch_timings.append(time.perf_counter()-batch_start); batch_network_evals.append(nfe[0]-before_nfe)
            dec=ae.decode(z)
            zcpu=z.float().cpu().numpy()
            d=dec.float().cpu().numpy()
            for j,r in enumerate(batch):
                ix=int(r['panel_index']); frames=int(r['frames']); nt=frames//4
                if zcpu.shape[1]!=512 or nt>zcpu.shape[2] or frames>d.shape[1]: raise ValueError('unexpected generation shape')
                latents[ix,:,:nt]=zcpu[j,:,:nt]
                raw=d[j,:frames]
                train_norm[ix,:frames]=raw
                physical=raw*std+mean
                eval_norm[ix,:frames]=(physical-eval_mean)/eval_std
            print(json.dumps({'generated':min(start+8,n),'total':n,'seed':seed,
                'batch_seconds':batch_timings[-1],'diffusion_network_evals':batch_network_evals[-1]}),flush=True)
    hook.remove()
    generation_seconds=time.perf_counter()-generation_start
    meta={'name':args.name,'variant':args.variant,'checkpoint':str(ckpt_path),'checkpoint_sha256':sha(ckpt_path),
        'state_key':args.state_key,'panel':str(args.panel),'panel_sha256':panel_hash,'panel_split':'HumanML3D validation only',
        'sampler':('ddim_eta0' if args.sampler=='ddim18' else args.sampler),
        'outer_steps':args.outer_steps,'cfg':args.cfg,'temperature':args.temperature,
        'ddim_timestep_indices':ddim_step_ids,
        'batch_size':8,'inner_sampler':{'ddpm':'ancestral 50 steps' if args.sampler=='native' else 'DDIM eta=0, 18 uniformly spaced original timesteps',
            'sit':'official Dopri5, 50 saved points, atol=1e-6, rtol=1e-3'}[args.variant if args.variant=='sit' else 'ddpm'],
        'randomness':'per-batch fixed panel seed; same seeds and ordered items across models',
        'generation_seconds':generation_seconds,'seconds_per_motion':generation_seconds/n,
        'diffusion_network_forward_calls_total':int(sum(batch_network_evals)),
        'diffusion_network_evals_per_batch':batch_network_evals,
        'batch_seconds':batch_timings,
        'autoencoder_sha256':sha(AE_PATH),'train_mean_sha256':sha(DATA_ROOT/'Mean.npy'),'train_std_sha256':sha(DATA_ROOT/'Std.npy'),
        'eval_mean_sha256':sha(ROOT/'utils/eval_mean_std/t2m/eval_mean.npy'),'eval_std_sha256':sha(ROOT/'utils/eval_mean_std/t2m/eval_std.npy'),
        'latent_shape':list(latents.shape),'decoded_normalized_shape':list(train_norm.shape),'test_partition_accessed':False}
    out=OUT_ROOT/args.name; out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out/'generated_dev_panel_256.npz',latents=latents,train_normalized_motions=train_norm,
        normalized_motions=eval_norm,lengths=lengths,captions=captions,motion_ids=motion_ids,seeds=seeds)
    (out/'generation_manifest.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(json.dumps(meta,indent=2))

if __name__=='__main__': main()
