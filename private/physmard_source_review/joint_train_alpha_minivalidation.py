"""Small, controlled HumanML3D CVAE/GSNN experiment for the sandbox only."""
from __future__ import annotations
import json, random, time
from pathlib import Path
import numpy as np
import torch

ROOT=Path('/tmp/MARDM-contact-cvae-sandbox'); DATA=Path('/disk4/jaehoon/HumanML3D')
AE_CKPT=Path('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar')
BASE_CKPT=Path('/disk1/jaehoon/MARDM/checkpoints/t2m/DDPM_KL/model/latest.tar')
RUN=ROOT/'experiments/contact_cvae/runs/joint16_seed20261028'
DEVICE=torch.device('cuda:0'); SEED=20261028; ALPHAS=(1.,.5,0.)
TRAIN_IDS=('000003','000005','000034','000002','000036','001257','000011','000017','000527','000015','000671','000596','000047','000023','000009','000007')
TRAIN_TAGS=('standing/reaching','walking','running/jumping','jumping','turning','sliding','balance','kicking','dancing','bending','lying','crouching','reaching','stepping','waving','uneven gait')
VAL_IDS=('000382','000211','000133','000550','001742','001583')
VAL_TAGS=('standing','walking','running/jumping','side-step','sliding','sitting')

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

def load_system(seed=SEED):
    from models.AE import AE_models
    from models.MARDM import MARDM_models
    from models.contact_cvae import TextContactPrior
    from models.foot_contact_vae.inference import load_model
    seed_all(seed)
    ae_blob=torch.load(AE_CKPT,map_location='cpu',weights_only=False)
    ae=AE_models['AE_Model'](input_width=67); ae.load_state_dict(ae_blob['ae'],strict=True)
    ae.to(DEVICE).eval().requires_grad_(False); del ae_blob
    foot=load_model(DEVICE,ROOT/'models/foot_contact_vae/checkpoints/humanml3d_best.pt').eval().requires_grad_(True)
    prior=TextContactPrior(text_dim=512,hidden_dim=256).to(DEVICE)
    model=MARDM_models['MARDM-DDPM-XL'](ae_dim=512,cond_mode='text',use_kl=True,
        clip_version=str(ROOT/'cache/clip/ViT-B-32.pt'),contact_conditioning=True).to(DEVICE).eval()
    blob=torch.load(BASE_CKPT,map_location='cpu',weights_only=False)
    missing,unexpected=model.load_state_dict(blob['mardm'],strict=False); del blob
    allowed=lambda key:key.startswith('clip_model.') or key.startswith('contact_adapter.') or key.startswith('ar_index_embedding.')
    if unexpected or any(not allowed(k) for k in missing): raise RuntimeError((missing,unexpected))
    for n,p in model.named_parameters(): p.requires_grad_(not n.startswith('clip_model.'))
    return ae,foot,prior,model,{'missing':missing,'unexpected':unexpected}

def choose_caption(mid,tag):
    rows=(DATA/'texts'/f'{mid}.txt').read_text(errors='ignore').splitlines(); caps=[]
    for row in rows:
        f=row.split('#')
        if len(f)<4 or not f[0].strip(): continue
        try:
            if float(f[2])==0 and float(f[3])==0:caps.append(f[0].strip())
        except ValueError: pass
    if not caps:raise RuntimeError(f'no caption for {mid}')
    words={'standing/reaching':['stand'],'walking':['walk'],'running/jumping':['run'],'jumping':['jump'],
      'turning':['turn'],'sliding':['slide'],'balance':['balance','stumble'],'kicking':['kick'],'dancing':['dance'],
      'bending':['bend'],'lying':['lie'],'crouching':['crouch'],'reaching':['reach'],'stepping':['step'],
      'waving':['wave'],'uneven gait':['walk'],'standing':['stand'],'side-step':['side'],'sitting':['sit']}.get(tag,[])
    for c in caps:
        if words and all(w in c.lower() for w in words):return c
    return caps[0]

def load_example(mid,tag,ae,mean,std):
    from models.foot_contact_vae.source.geometry import FOOT_JOINTS
    from utils.motion_process import recover_from_ric
    raw=np.load(DATA/'new_joint_vecs'/f'{mid}.npy').astype(np.float32); frames=(len(raw)//4)*4
    if frames<40 or frames>160:raise RuntimeError(f'bad motion length {mid}: {frames}')
    raw=raw[:frames,:len(mean)]; norm=(raw-mean)/np.maximum(std,1e-8)
    motion=torch.from_numpy(norm[None]).to(DEVICE)
    with torch.no_grad():latents=ae.encode(motion)
    joints=recover_from_ric(torch.from_numpy(raw[None]).to(DEVICE),22)[0]
    la,lt=FOOT_JOINTS['left'];ra,rt=FOOT_JOINTS['right']
    ankle=torch.stack((joints[:,la],joints[:,ra]),0)[None]; toe=torch.stack((joints[:,lt],joints[:,rt]),0)[None]
    return {'motion_id':mid,'tag':tag,'caption':choose_caption(mid,tag),'frames':frames,'raw':raw,
        'latents':latents.detach(),'latent_lengths':torch.tensor([latents.shape[-1]],device=DEVICE),
        'motion_lengths':torch.tensor([frames],device=DEVICE),'ankle':ankle,'toe':toe,
        'joints':joints.detach()}

def exact_stats(foot,prior,text,example,geometry):
    from models.contact_cvae import hmm_marginals_and_xi
    b,feet,frames,_=example['ankle'].shape; lens=example['motion_lengths'][:,None].expand(-1,feet).reshape(-1)
    ankle=example['ankle'].reshape(-1,frames,3); toe=example['toe'].reshape(-1,frames,3)
    sides=torch.arange(feet,device=DEVICE)[None].expand(b,-1).reshape(-1)
    qi,qe0=foot.state_prior_log_potentials(lens,frames)
    qf,qee=foot.foot_contact_emission(ankle,toe,geometry.reshape(-1,6),lens); qe=qe0+qee
    gamma,xi=hmm_marginals_and_xi(qi,qf,qe,lens)
    pi,pe=prior.log_probs(text); pi=pi.reshape(-1,7); pe=pe.reshape(-1,7,7)
    pg,_=hmm_marginals_and_xi(pi,torch.zeros_like(qf),pe[:,None].expand(-1,frames-1,-1,-1),lens)
    h=-(gamma[:,0]*gamma[:,0].clamp_min(1e-12).log()).sum(-1)
    if frames>1:
        cond=xi/gamma[:,:-1,:,None].clamp_min(1e-12)
        ht=-(xi*cond.clamp_min(1e-12).log()).sum((-1,-2))
        valid=torch.arange(frames-1,device=DEVICE)[None]<(lens[:,None]-1); h+= (ht*valid).sum(-1)
    vf=torch.arange(frames,device=DEVICE)[None]<lens[:,None]
    agree=((gamma.argmax(-1)==pg.argmax(-1))&vf).sum()/vf.sum().clamp_min(1)
    tv=(.5*(gamma-pg).abs().sum(-1)*vf).sum()/vf.sum().clamp_min(1)
    return {'posterior_entropy_nats':float(h.sum().cpu()),'q_p_argmax_agreement':float(agree.cpu()),
            'q_p_mean_tv':float(tv.cpu()),'q_marginals':gamma.reshape(b,feet,frames,7).detach()}

def objective(model,foot,prior,ex,alpha,seed,copies=1):
    from experiments.contact_cvae.hybrid import sample_cvae_conditions,sample_gsnn_conditions,combine_hybrid_nll
    with torch.no_grad():text=model.encode_text([ex['caption']])
    gen=torch.Generator(device=DEVICE).manual_seed(seed+1); og=torch.Generator(device=DEVICE).manual_seed(seed+2)
    q=sample_cvae_conditions(foot,prior,ex['ankle'],ex['toe'],ex['motion_lengths'],text,generator=gen)
    p=sample_gsnn_conditions(foot,prior,text,ex['motion_lengths'],generator=gen)
    order=model._sample_ar_order(ex['latent_lengths'],ex['latents'].shape[-1],DEVICE,og)
    c=model.forward_autoregressive_nll(ex['latents'],[ex['caption']],ex['latent_lengths'],geometry=q['geometry'],contact_states=q['contact_states'],order=order,copies=copies)
    g=model.forward_autoregressive_nll(ex['latents'],[ex['caption']],ex['latent_lengths'],geometry=p['geometry'],contact_states=p['contact_states'],order=order,copies=copies)
    obj=combine_hybrid_nll(c['per_example_nll_bound'],g['per_example_nll_bound'],q['geometry_kl'],q['contact_kl'],alpha,
        posterior_path_log_q=q['posterior_path_log_q'],prior_path_log_p=p['prior_path_log_p'])
    stats=exact_stats(foot,prior,text,ex,q['geometry'])
    metrics={k:float(v.detach().cpu()) for k,v in obj.items() if torch.is_tensor(v) and v.numel()==1}
    metrics.update(cvae_nll_bound=float(c['nll_bound'].detach().cpu()),gsnn_nll_bound=float(g['nll_bound'].detach().cpu()),
        posterior_entropy_nats=stats['posterior_entropy_nats'],q_p_argmax_agreement=stats['q_p_argmax_agreement'],
        q_p_mean_tv=stats['q_p_mean_tv'],posterior_path_entropy_proxy=float(-q['posterior_path_log_q'].mean().detach().cpu()))
    return obj['loss'],metrics,q,p,order,stats

def norm(params):
    a=[p.grad.detach().float().norm() for p in params if p.grad is not None]
    return float(torch.stack(a).norm().cpu()) if a else 0.

def state_cpu(module,skip_clip=False):
    return {k:v.detach().cpu().clone() for k,v in module.state_dict().items() if not(skip_clip and k.startswith('clip_model.'))}

def save_ckpt(path,model,foot,prior,alpha,step):
    torch.save({'mardm':state_cpu(model,True),'foot':state_cpu(foot),'text_prior':state_cpu(prior),
                'alpha':alpha,'step':step,'seed':SEED},path)

def main():
    if not torch.cuda.is_available():raise RuntimeError('MARDM GPU is required')
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=True;seed_all(SEED);RUN.mkdir(parents=True,exist_ok=True)
    ae,foot,prior,model,audit=load_system();mean=np.load(DATA/'Mean.npy').astype(np.float32);std=np.load(DATA/'Std.npy').astype(np.float32)
    train=[load_example(i,t,ae,mean,std) for i,t in zip(TRAIN_IDS,TRAIN_TAGS)]
    val=[load_example(i,t,ae,mean,std) for i,t in zip(VAL_IDS,VAL_TAGS)]
    init_prior_seed=SEED+41;torch.manual_seed(init_prior_seed);prior=type(prior)(text_dim=512,hidden_dim=256).to(DEVICE)
    init={'mardm':state_cpu(model,True),'foot':state_cpu(foot),'text_prior':state_cpu(prior),'seed':SEED}
    init_path=RUN/'shared_initial.pt';torch.save(init,init_path)
    cfg={'seed':SEED,'gpu':torch.cuda.get_device_name(DEVICE),'alphas':ALPHAS,'epochs':2,'updates_per_alpha':32,'batch_size':1,
        'optimizer':'AdamW lr 1e-6; global norm clip 1','training_motion_ids':TRAIN_IDS,'training_tags':TRAIN_TAGS,
        'training_captions':[e['caption'] for e in train],'validation_motion_ids':VAL_IDS,'validation_tags':VAL_TAGS,
        'validation_captions':[e['caption'] for e in val],'mardm_checkpoint':str(BASE_CKPT),'ae_checkpoint':str(AE_CKPT),
        'foot_checkpoint_sha256':'7639918ea80f2a47754adfb65a35c69dd8099a21f73cb681d2b21284081f6b12',
        'checkpoint_interval_updates':16,'pretrained_load_audit':audit,'initial_checkpoint':str(init_path),
        'sampler':'likelihood-matched AR DDPM, including final continuous Gaussian draw'}
    (RUN/'configuration.json').write_text(json.dumps(cfg,indent=2))
    from models.foot_contact_vae.inference import load_model as load_foot
    evaluator=load_foot(DEVICE,ROOT/'models/foot_contact_vae/checkpoints/humanml3d_best.pt')
    def evaluate(m,f,p,stage,a):
        rows=[];m.eval();f.eval();p.eval()
        with torch.no_grad():
            for i,ex in enumerate(val):
                seed=SEED+20000+i;torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
                _,met,q,gs,order,stats=objective(m,f,p,ex,a,seed,copies=4)
                rows.append({'motion_id':ex['motion_id'],'tag':ex['tag'],'caption':ex['caption'],'seed':seed,
                    'order':order[0].cpu().tolist(),**met})
        bounds.setdefault(stage,{})[str(a)]=rows
    bounds={}
    for a in ALPHAS:evaluate(model,foot,prior,'initial',a)
    curves={};started=time.time(); order_rng=random.Random(SEED+70)
    for alpha in ALPHAS:
        tag=str(alpha).replace('.','p');rundir=RUN/f'alpha_{tag}';rundir.mkdir(exist_ok=True)
        model.load_state_dict(init['mardm'],strict=False);foot.load_state_dict(init['foot'],strict=True);prior.load_state_dict(init['text_prior'],strict=True)
        model.eval();foot.eval();prior.train()
        for n,p in model.named_parameters():p.requires_grad_(not n.startswith('clip_model.'))
        foot.requires_grad_(True)
        opt=torch.optim.AdamW([p for mod in (model,foot,prior) for p in mod.parameters() if p.requires_grad],lr=1e-6)
        link=rundir/'checkpoint_step_0000.pt'
        if link.exists() or link.is_symlink():link.unlink()
        link.symlink_to(init_path)
        schedule=[];curve=[]
        for epoch in range(2):
            ids=list(range(len(train)));order_rng.shuffle(ids);schedule.append([TRAIN_IDS[i] for i in ids])
            for pos,idx in enumerate(ids):
                step=epoch*len(train)+pos+1;ex=train[idx];seed=SEED+100000+epoch*1000+idx
                opt.zero_grad(set_to_none=True);torch.manual_seed(seed)
                loss,met,q,g,order,stats=objective(model,foot,prior,ex,alpha,seed)
                if not torch.isfinite(loss):raise RuntimeError(f'nonfinite {alpha} {step}')
                loss.backward()
                groups={'geometry_posterior':[p for n,p in foot.named_parameters() if n.startswith('geometry_posterior.')],
                    'hmm_emission':[p for n,p in foot.named_parameters() if n.startswith('foot_contact_emission.') or n in ('prior_init_logits','prior_transition_logits')],
                    'text_prior':list(prior.parameters()),
                    'transformer':[p for n,p in model.named_parameters() if 'MARTransformer' in n],
                    'contact_adapter':[p for n,p in model.named_parameters() if 'contact_adapter' in n or 'ar_index_embedding' in n],
                    'diffusion_mlp':[p for n,p in model.named_parameters() if 'DiffMLPs' in n]}
                gn={k:norm(v) for k,v in groups.items()};pre=torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g['params'] if p.grad is not None],1.)
                opt.step();row={'step':step,'epoch':epoch+1,'motion_id':ex['motion_id'],'category':ex['tag'],'caption':ex['caption'],
                    'sample_seed':seed,'order':order[0].cpu().tolist(),'preclip_gradient_norms':gn,'global_preclip_gradient_norm':float(pre.cpu()),**met}
                curve.append(row);print(f'alpha={alpha:g} {step}/32 {ex["motion_id"]} CVAE={met["cvae_base_objective"]:.1f} GSNN={met["gsnn_base_objective"]:.1f}',flush=True)
                if step%16==0:save_ckpt(rundir/f'checkpoint_step_{step:04d}.pt',model,foot,prior,alpha,step)
            (rundir/'training_order.json').write_text(json.dumps(schedule,indent=2))
        curves[str(alpha)]=curve;evaluate(model,foot,prior,'final',alpha)
        (RUN/'training_curves_inprogress.json').write_text(json.dumps({'curves':curves},indent=2))
        (RUN/'validation_bounds_inprogress.json').write_text(json.dumps(bounds,indent=2))
        del opt;torch.cuda.empty_cache()
    train_seconds=time.time()-started
    (RUN/'training_curves.json').write_text(json.dumps({'curves':curves,'elapsed_seconds':train_seconds,
        'peak_gpu_allocated_gib':torch.cuda.max_memory_allocated(DEVICE)/1024**3},indent=2))
    (RUN/'validation_bounds.json').write_text(json.dumps(bounds,indent=2))
    # Fixed-order, fixed-noise posterior and prior generations for every common validation caption.
    from experiments.contact_cvae.hybrid import sample_cvae_conditions,sample_gsnn_conditions
    from utils.motion_process import recover_from_ric
    gen={'comparisons':{},'seed':SEED};arrays={}
    for alpha in ALPHAS:
        tag=str(alpha).replace('.','p');ck=torch.load(RUN/f'alpha_{tag}'/'checkpoint_step_0032.pt',map_location='cpu',weights_only=False)
        model.load_state_dict(ck['mardm'],strict=False);foot.load_state_dict(ck['foot'],strict=True);prior.load_state_dict(ck['text_prior'],strict=True)
        model.eval();foot.eval();prior.eval()
        for i,ex in enumerate(val):
            with torch.no_grad():
                text=model.encode_text([ex['caption']]);q=sample_cvae_conditions(foot,prior,ex['ankle'],ex['toe'],ex['motion_lengths'],text,generator=torch.Generator(device=DEVICE).manual_seed(SEED+30000+i))
                p=sample_gsnn_conditions(foot,prior,text,ex['motion_lengths'],generator=torch.Generator(device=DEVICE).manual_seed(SEED+31000+i))
                order=model._sample_ar_order(ex['latent_lengths'],ex['latents'].shape[-1],DEVICE,torch.Generator(device=DEVICE).manual_seed(SEED+32000+i))
                gen['comparisons'][f'{ex["motion_id"]}/alpha_{tag}']={}
                for branch,cond in [('posterior',q),('gsnn_prior',p)]:
                    torch.manual_seed(SEED+33000+i);torch.cuda.manual_seed_all(SEED+33000+i)
                    z=model.generate_autoregressive([ex['caption']],ex['latent_lengths'],geometry=cond['geometry'],contact_states=cond['contact_states'],order=order,temperature=1.)
                    motion=ae.decode(z)*torch.as_tensor(std,device=DEVICE)[None,None,:]+torch.as_tensor(mean,device=DEVICE)[None,None,:]
                    joints=recover_from_ric(motion,22)[0]
                    arrays[f'{ex["motion_id"]}__alpha_{tag}__{branch}__geometry']=cond['geometry'][0].cpu().numpy()
                    arrays[f'{ex["motion_id"]}__alpha_{tag}__{branch}__states']=cond['contact_states'][0].cpu().numpy()
                    arrays[f'{ex["motion_id"]}__alpha_{tag}__{branch}__order']=order[0].cpu().numpy()
                    arrays[f'{ex["motion_id"]}__alpha_{tag}__{branch}__latents']=z[0].cpu().numpy()
                    arrays[f'{ex["motion_id"]}__alpha_{tag}__{branch}__motion']=motion[0].cpu().numpy()
                    arrays[f'{ex["motion_id"]}__alpha_{tag}__{branch}__joints']=joints.cpu().numpy()
                    stats=exact_stats(foot,prior,text,ex,cond['geometry']) if branch=='posterior' else {}
                    gen['comparisons'][f'{ex["motion_id"]}/alpha_{tag}'][branch]={
                        'caption':ex['caption'],'motion_id':ex['motion_id'],'alpha':alpha,
                        'condition_seed':SEED+(30000+i if branch=='posterior' else 31000+i),
                        'order_seed':SEED+32000+i,'diffusion_seed':SEED+33000+i,'order':order[0].cpu().tolist(),
                        'posterior_entropy_nats':stats.get('posterior_entropy_nats'),
                        'finite':bool(torch.isfinite(z).all() and torch.isfinite(motion).all())}
    np.savez_compressed(RUN/'validation_generations.npz',**arrays)
    (RUN/'validation_generation_manifest.json').write_text(json.dumps(gen,indent=2))
    print(json.dumps({'run':str(RUN),'GPU':torch.cuda.get_device_name(DEVICE),'updates_per_alpha':32,
        'validation_examples':len(val),'generation_branches':len(gen['comparisons'])*2,
        'train_wall_seconds':train_seconds,'peak_gpu_gib':torch.cuda.max_memory_allocated(DEVICE)/1024**3},indent=2))

if __name__=='__main__':main()
