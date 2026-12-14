#!/usr/bin/env python3
"""P2: reversible shared-parameter AdamW updates, calibration -> held-out response."""
from __future__ import annotations
import argparse,csv,hashlib,json,math,random,sys
from pathlib import Path
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from models.AE import AE_models
from models.MARDM import MARDM_models
from models.foot_contact.inference import load_model as load_b6_model, sample_support_height_posterior
from experiments.root_detached_physical_supervision.objective import recover_from_ric_torch, sticking_velocity_nll
from experiments.separated_velocity_supervision.velocity_components import components,FEET,FPS
from experiments.separated_velocity_supervision.run_p1_decoder_corrections import (
    BASE_CKPT,AE_CKPT,DATA_ROOT,PANEL,NOISE_BASE,source_cluster,split_clusters,
    deterministic_query,objective_vectors,metrics_per_motion,sha256)

LR=2e-6; WEIGHT_DECAY=1e-5; BETAS=(0.9,0.99); EPS=1e-8
EVAL_OUTPUT_CACHE={}
SCALES=(0.01,0.1,0.3,1.0)
MODES=('partial_50','all'); TIMES=(0,24); REPS=(0,1)
OBJECTIVES=('B_world_foot','E_root_plus_relative_foot','F_hybrid_foot')


def rng_state():
    return (random.getstate(),np.random.get_state(),torch.get_rng_state(),torch.cuda.get_rng_state_all())
def restore_rng(x):
    random.setstate(x[0]);np.random.set_state(x[1]);torch.set_rng_state(x[2]);torch.cuda.set_rng_state_all(x[3])
def rng_equal(a,b):
    return (a[0]==b[0] and a[1][0]==b[1][0] and np.array_equal(a[1][1],b[1][1])
            and a[1][2:]==b[1][2:] and torch.equal(a[2],b[2])
            and len(a[3])==len(b[3]) and all(torch.equal(x,y) for x,y in zip(a[3],b[3])))
def grad_norm(gs):
    return math.sqrt(sum(float(g.double().square().sum()) for g in gs if g is not None))
def grad_dot(a,b):
    return sum(float((x.double()*y.double()).sum()) for x,y in zip(a,b) if x is not None and y is not None)
def cpu_grads(gs): return [None if g is None else g.detach().float().cpu().clone() for g in gs]
def dict_norm(d): return math.sqrt(sum(float(x.double().square().sum()) for x in d.values()))
def dict_diff(a,b): return {k:(a[k]-b[k]) for k in a}
def state_hash_tensors(state):
    h=hashlib.sha256()
    for k in sorted(state):
        h.update(k.encode());h.update(state[k].contiguous().numpy().tobytes())
    return h.hexdigest()

def seed_noise(z,lengths,device):
    reps=np.zeros((2,len(lengths)),dtype=np.int64)
    out=torch.zeros((2,len(lengths),z.shape[1],z.shape[2]),device=device)
    valid=torch.arange(z.shape[1],device=device)[None]<(torch.as_tensor(lengths,device=device)//4)[:,None]
    for r in range(2):
      for i in range(len(lengths)):
        s=NOISE_BASE+r*1000003+i*1009;reps[r,i]=s
        g=torch.Generator(device=device).manual_seed(int(s));out[r,i]=torch.randn(z.shape[1:],device=device,generator=g)
        out[r,i,~valid[i]]=0
    return out,reps,valid

def capture_base(model):
    params=[(n,p) for n,p in model.named_parameters() if p.requires_grad]
    base={n:p.detach().cpu().clone() for n,p in params}
    buffers={n:b.detach().cpu().clone() for n,b in model.named_buffers()}
    return params,base,buffers

def restore_model(model,params,base,buffers):
    with torch.no_grad():
      for n,p in params:p.copy_(base[n].to(device=p.device,dtype=p.dtype));p.grad=None
      for n,b in model.named_buffers():b.copy_(buffers[n].to(device=b.device,dtype=b.dtype))

def run_adam_step(model,params,base,buffers,grads,device):
    restore_model(model,params,base,buffers)
    opt=torch.optim.AdamW([p for _,p in params],lr=LR,betas=BETAS,eps=EPS,weight_decay=WEIGHT_DECAY)
    initial=opt.state_dict()
    opt.zero_grad(set_to_none=True)
    with torch.no_grad():
      for (name,p),g in zip(params,grads):p.grad=None if g is None else g.to(device=device,dtype=p.dtype)
    rng=rng_state();opt.step()
    delta={}
    with torch.no_grad():
      for n,p in params:delta[n]=(p.detach().cpu().float()-base[n].float())
    after_states=len(opt.state)
    opt.load_state_dict(initial)
    restored_optimizer=(len(opt.state)==len(initial['state'])==0)
    restore_rng(rng);rng_restored=rng_equal(rng,rng_state());restore_model(model,params,base,buffers)
    restored_model=all(torch.equal(p.detach().cpu(),base[n]) for n,p in params)
    restored_buffers=all(torch.equal(b.detach().cpu(),buffers[n]) for n,b in model.named_buffers())
    del opt
    if not restored_model or not restored_buffers or not restored_optimizer or not rng_restored:
      raise RuntimeError('Model/optimizer/RNG restoration failed')
    return delta,{'optimizer_state_entries_after_step':after_states,'optimizer_restored_to_fresh_state':restored_optimizer,
                  'model_restored_exactly':restored_model,'buffers_restored_exactly':restored_buffers,
                  'rng_restored_exactly':rng_restored}

def make_evaluation_conditions(model,ae,motions,lengths,captions,keys,split,zref,txt,mean,std,noise,valid,device,batch_size,method='D0_native_adamw'):
    all_rows=[]; base_outputs={}
    for mode in MODES:
      query=deterministic_query(lengths//4,zref.shape[1],mode,device)
      for timestep in TIMES:
       for rep in REPS:
        condkey=(mode,timestep,rep)
        for start in range(0,len(lengths),batch_size):
         end=min(start+batch_size,len(lengths)); qb=query[start:end];zb=zref[start:end];vb=valid[start:end]
         inp=zb.clone();inp[qb]=model.mask_latent.reshape(1,512)
         context=model.forward(inp,txt[start:end],~vb,force_mask=False)
         sid,pos=torch.nonzero(qb,as_tuple=True);global_s=sid+start
         target=zb[sid,pos];eps=noise[rep,global_s,pos]
         t=torch.full((len(pos),),timestep,device=device,dtype=torch.long)
         xt=model.DiffMLPs.train_diffusion.q_sample(target,t,noise=eps)
         epshat=model.DiffMLPs.net(xt,t,context[sid,pos])
         token_losses=(epshat-eps).square().mean(-1)
         x0hat=model.DiffMLPs.train_diffusion._predict_xstart_from_eps(xt,t,epshat)
         zhat=zb.clone().reshape(-1,512);loc=sid*zref.shape[1]+pos
         zhat.index_copy_(0,loc,x0hat);zhat=zhat.view_as(zb)
         decoded=ae.decode(zhat.permute(0,2,1))*std+mean
         joints=recover_from_ric_torch(decoded)
         lensb=torch.as_tensor(lengths[start:end],device=device)
         metrics=metrics_per_motion(joints,REF_JOINTS[start:end],decoded,PHYSICAL[start:end],zhat,zb,qb,lensb)
         b6_metrics=[]
         for bi,gi in enumerate(range(start,end)):
          b6nll,b6coverage=sticking_velocity_nll(joints[bi],B6_SUPERVISION[gi],int(lengths[gi]))
          b6_metrics.append({'b6_fixed_reference_sticking_nll_nats':float(b6nll.detach()),
                             'b6_fixed_reference_episodes':b6coverage['episodes'],
                             'b6_fixed_reference_transitions':b6coverage['transitions']})
         token_mse=[]
         for bi in range(end-start):
          token_mse.append(float(token_losses[sid==bi].mean().detach()))
         for bi,gi in enumerate(range(start,end)):
          row={'motion_index':gi,'loader_key':str(keys[gi]),'source_cluster':source_cluster(keys[gi]),'split':split[gi],
               'condition':f'{mode}_t{timestep}_rep{rep}','mask_mode':mode,'timestep':timestep,'replication':rep,
               'method':method,'native_epsilon_mse':token_mse[bi],**metrics[bi],**b6_metrics[bi]}
          all_rows.append(row)
          saved_output={'joints':joints[bi].detach().cpu().numpy(),
               'features':decoded[bi].detach().cpu().numpy(),'latents':zhat[bi].detach().cpu().numpy(),
               'epsilon_mse':token_mse[bi]}
          EVAL_OUTPUT_CACHE[(condkey,gi)]=saved_output
          base_outputs[(condkey,gi)]=saved_output
    return all_rows,base_outputs

# Shared reference tensors are bound for the evaluator helper.
REF_JOINTS=None; PHYSICAL=None; B6_SUPERVISION=None

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--device',default='cuda:0');ap.add_argument('--batch-size',type=int,default=4)
    ap.add_argument('--limit',type=int,default=0,help='small smoke-test panel prefix; zero uses all 64 motions')
    ap.add_argument('--output',type=Path,default=ROOT/'experiments/separated_velocity_supervision/results/p2');args=ap.parse_args()
    if not torch.cuda.is_available():raise RuntimeError('CUDA required; refusing CPU fallback')
    device=torch.device(args.device);torch.cuda.set_device(device);torch.set_num_threads(2)
    panel=np.load(PANEL,allow_pickle=False);motions=panel['normalized_motions'].astype(np.float32);lengths=panel['lengths'].astype(np.int32)
    captions=panel['captions'].astype(str);keys=panel['loader_keys'].astype(str)
    if args.limit:
        motions,lengths,captions,keys=motions[:args.limit],lengths[:args.limit],captions[:args.limit],keys[:args.limit]
    splits=split_clusters(keys)
    cal_ids=np.asarray([i for i,s in enumerate(splits) if s=='calibration'],dtype=int)
    held_ids=np.asarray([i for i,s in enumerate(splits) if s=='heldout'],dtype=int)
    mean_np=np.load(DATA_ROOT/'Mean.npy').astype(np.float32);std_np=np.load(DATA_ROOT/'Std.npy').astype(np.float32)
    mean=torch.as_tensor(mean_np,device=device);std=torch.as_tensor(std_np,device=device)
    ae_state=torch.load(AE_CKPT,map_location='cpu',weights_only=False);ae=AE_models['AE_Model'](input_width=67);ae.load_state_dict(ae_state['ae'],strict=True);ae.to(device).eval().requires_grad_(False)
    b6_checkpoint=Path('/home/sogang/jaehoon/MARDM/models/foot_contact/checkpoints/humanml3d_best.pt')
    b6=load_b6_model(device,checkpoint=b6_checkpoint).eval().requires_grad_(False)
    model=MARDM_models['MARDM-DDPM-XL'](ae_dim=ae.output_emb_width,cond_mode='text',use_kl=False,contact_conditioning=False).to(device)
    cp=torch.load(BASE_CKPT,map_location='cpu',weights_only=False);model.load_state_dict(cp['ema_mardm'],strict=False)
    optimizer_ckpt_has_state='opt_mardm' in cp;del cp,ae_state
    model.requires_grad_(True);model.clip_model.requires_grad_(False);model.eval();model.clip_model.eval()
    diffusion=model.DiffMLPs.train_diffusion
    x=torch.as_tensor(motions,device=device);lens=torch.as_tensor(lengths,device=device,dtype=torch.long)
    with torch.no_grad():
      zref=ae.encode(x).permute(0,2,1).contiguous().float();valid=torch.arange(zref.shape[1],device=device)[None]<(lens//4)[:,None]
      zref=torch.where(valid[...,None],zref,torch.zeros_like(zref));txt=model.encode_text(list(captions));physical=x*std+mean
      physical=torch.where((torch.arange(196,device=device)[None,:,None]<lens[:,None,None]),physical,torch.zeros_like(physical))
      global REF_JOINTS;REF_JOINTS=recover_from_ric_torch(physical)
    global B6_SUPERVISION
    B6_SUPERVISION=[]
    for i,n in enumerate(lengths):
      with torch.random.fork_rng(devices=[device.index]):
       torch.manual_seed(8137+i*7919)
       B6_SUPERVISION.append(sample_support_height_posterior(REF_JOINTS[i,:int(n)].detach().cpu().numpy(),b6))
    noise,noise_seeds,valid=seed_noise(zref,lengths,device)
    # Shared optimizer calibration input: partial 50%, t=0, replication 0 on calibration sources.
    query=deterministic_query((lengths//4)[cal_ids],zref.shape[1],'partial_50',device)
    ids=torch.as_tensor(cal_ids,device=device);zb=zref[ids];vb=valid[ids];inp=zb.clone();inp[query]=model.mask_latent.reshape(1,512)
    # One controlled train-mode forward (same dropout/RNG for every loss component).
    rng_for_intervention=rng_state()
    model.train();model.clip_model.eval();torch.manual_seed(271214);torch.cuda.manual_seed_all(271214)
    cond=model.forward(inp,txt[ids],~vb,force_mask=False)
    sid,pos=torch.nonzero(query,as_tuple=True);target=zb[sid,pos];eps=noise[0,ids[sid],pos]
    t=torch.zeros(len(pos),device=device,dtype=torch.long);xt=diffusion.q_sample(target,t,noise=eps)
    pred=model.DiffMLPs.net(xt,t,cond[sid,pos]);native_loss=(pred-eps).square().mean()
    x0hat=diffusion._predict_xstart_from_eps(xt,t,pred);zhat=zb.clone().reshape(-1,512);loc=sid*zref.shape[1]+pos
    zhat.index_copy_(0,loc,x0hat);zhat=zhat.view_as(zb)
    decoded=ae.decode(zhat.permute(0,2,1))*std+mean;joints=recover_from_ric_torch(decoded)
    phys_losses,phys_metrics=objective_vectors(joints,REF_JOINTS[ids],lens[ids])
    params,base_state,base_buffers=capture_base(model)
    names=[n for n,_ in params]
    g_native=cpu_grads(torch.autograd.grad(native_loss, [p for _,p in params],retain_graph=True,allow_unused=True))
    physical_grads={}
    for oi,name in enumerate(OBJECTIVES):
      raw=torch.autograd.grad(phys_losses[name].mean(),[p for _,p in params],retain_graph=(oi<len(OBJECTIVES)-1),allow_unused=True)
      physical_grads[name]=cpu_grads(raw)
    restore_rng(rng_for_intervention);model.eval();model.clip_model.eval()
    # Report norms/cosines and choose one shared lambda by setting B's gradient ratio to 0.1.
    n_norm=grad_norm(g_native);g_norm={k:grad_norm(v) for k,v in physical_grads.items()}
    lam=0.1*n_norm/max(g_norm['B_world_foot'],1e-30)
    grad_summaries={}
    for name,g in physical_grads.items():
      cos=grad_dot(g_native,g)/(n_norm*max(grad_norm(g),1e-30))
      groups={}
      for group in ('MARTransformer','DiffMLPs.net','input_process','position_enc','cond_emb','mask_latent'):
        selected=[(n,v) for n,v in zip(names,g) if n.startswith(group) or (group=='mask_latent' and n=='mask_latent')]
        groups[group]=math.sqrt(sum(float(v.double().square().sum()) for _,v in selected if v is not None))
      grad_summaries[name]={'physical_gradient_norm':g_norm[name],'physical_to_native_gradient_ratio':g_norm[name]/max(n_norm,1e-30),
                            'cosine_with_native_gradient':cos,'parameter_group_norms':groups}
    native_groups={}
    for group in ('MARTransformer','DiffMLPs.net','input_process','position_enc','cond_emb','mask_latent'):
      vals=[(n,v) for n,v in zip(names,g_native) if n.startswith(group) or (group=='mask_latent' and n=='mask_latent')]
      native_groups[group]=math.sqrt(sum(float(v.double().square().sum()) for _,v in vals if v is not None))

    # Fresh, identical AdamW zero-moment state for all directions. Official optimizer
    # moments belong to raw mardm parameters; model starts from EMA so they are incompatible.
    d0,restore0=run_adam_step(model,params,base_state,base_buffers,g_native,device)
    d0norm=dict_norm(d0); updates={'D0_native':d0}; restore_info={'D0_native':restore0}
    combined={}; phys_only={}; norms={}
    for name,g in physical_grads.items():
      combo=[None if gn is None and gp is None else (gn if gp is None else (lam*gp if gn is None else gn+lam*gp)) for gn,gp in zip(g_native,g)]
      d1,ri=run_adam_step(model,params,base_state,base_buffers,combo,device)
      phys_delta=dict_diff(d1,d0); combined[name]=d1; updates[name+'_incremental']=phys_delta; restore_info[name+'_combined']=ri
      dp,ri2=run_adam_step(model,params,base_state,base_buffers,g,device)
      phys_only[name]=dp;restore_info[name+'_physical_only']=ri2
      norms[name]={'combined_update_norm':dict_norm(d1),'incremental_physical_update_norm':dict_norm(phys_delta),
                   'physical_only_update_norm':dict_norm(dp),'matched_parameter_factor':d0norm/max(dict_norm(d1),1e-30)}
      del combo,d1,dp
    target_inc=min(norms[k]['incremental_physical_update_norm'] for k in OBJECTIVES)
    # Keep only requested B/E/F delta vectors for reversible evaluation.
    for name in OBJECTIVES:
      inc=updates[name+'_incremental']; total=combined[name]
      param_factor=norms[name]['matched_parameter_factor']
      inc_factor=target_inc/max(norms[name]['incremental_physical_update_norm'],1e-30)
      # Store update sources for application.
      updates[name+'_incremental']=inc;updates[name+'_physical_only']=phys_only[name]
      norms[name]['matched_incremental_factor']=inc_factor
      norms[name]['matched_incremental_target_norm']=target_inc
    # Convert specs to references: (name, native_scale, increment_scale, increment_key)
    specs=[('D0_native_adamw',1.,0.,None)]
    for name in OBJECTIVES:
      specs.append((name+'_physical_only_adamw',0.,1.,name+'_physical_only'))
      for scale in SCALES:
        if scale==1.0: specs.append((name+'_actual_combined_adamw',1.,1.,name+'_incremental'))
        else: specs.append((name+f'_incremental_scale_{scale:g}',1.,scale,name+'_incremental'))
      specs.append((name+'_matched_parameter_norm',norms[name]['matched_parameter_factor'],norms[name]['matched_parameter_factor'],name+'_incremental'))
      specs.append((name+'_matched_incremental_norm',1.,norms[name]['matched_incremental_factor'],name+'_incremental'))
    # Create held-out/ calibration prediction outputs under each reversible parameter delta.
    global PHYSICAL; PHYSICAL=physical
    eval_rows=[];d0_by_condition={}
    for vi,(variant,native_scale,inc_scale,inc_key) in enumerate(specs):
      restore_model(model,params,base_state,base_buffers)
      applied={n:native_scale*d0[n] for n in d0}
      if inc_key is not None:
       for n in applied: applied[n]=applied[n]+inc_scale*updates[inc_key][n]
      actual_update_norm=dict_norm(applied)
      incremental_update_norm=inc_scale*(dict_norm(updates[inc_key]) if inc_key else 0.)
      with torch.no_grad():
       for n,p in params:
        delta=native_scale*d0[n]
        if inc_key is not None: delta=delta+inc_scale*updates[inc_key][n]
        p.add_(delta.to(device=device,dtype=p.dtype))
      model.eval()
      if variant=='D0_native_adamw':
        rows,base_out=make_evaluation_conditions(model,ae,motions,lengths,captions,keys,splits,zref,txt,mean,std,noise,valid,device,args.batch_size)
        eval_rows.extend(rows);d0_by_condition=base_out
      else:
        EVAL_OUTPUT_CACHE.clear()
        rows,_=make_evaluation_conditions(model,ae,motions,lengths,captions,keys,splits,zref,txt,mean,std,noise,valid,device,args.batch_size,method=variant)
        # Re-evaluate output deviation relative to exact D0 predictions, paired by condition/motion.
        for r in rows:
          condkey=(r['mask_mode'],int(r['timestep']),int(r['replication'])); gi=int(r['motion_index']); baseout=d0_by_condition[(condkey,gi)]
          # Rows produced by the evaluator retain internal decoded arrays in its module global cache.
          candidate=EVAL_OUTPUT_CACHE[(condkey,gi)]
          jp=torch.as_tensor(candidate['joints']);jb=torch.as_tensor(baseout['joints'])
          n=int(lengths[gi]);delta_j=jp[:n]-jb[:n]
          rootdelta=delta_j[:,0][:,(0,2)].square().mean().sqrt()
          feet=[7,8,10,11]
          _,qv,wv,_=components(jp[None,:n],torch.tensor([n]))
          _,qb,wb,_=components(jb[None,:n],torch.tensor([n]))
          inc_rel=(qv-qb)[:,:, [j-1 for j in feet]].square().mean().sqrt()
          inc_world=(wv-wb)[:,:, [j-1 for j in feet]].square().mean().sqrt()
          others=[j for j in range(1,22) if j not in feet]
          noncontact=delta_j[:,others].square().mean().sqrt()
          inc_lat=(torch.as_tensor(candidate['latents'])-torch.as_tensor(baseout['latents'])).square().mean().sqrt()
          r.update({'update_variant':variant,'incremental_root_position_rmse_m':float(rootdelta),
                    'incremental_relative_foot_velocity_rms_m_s':float(inc_rel),
                    'incremental_world_foot_velocity_rms_m_s':float(inc_world),
                    'incremental_noncontact_position_rmse_m':float(noncontact),
                    'incremental_latent_rmse':float(inc_lat),
                    'actual_parameter_update_norm':actual_update_norm,
                    'incremental_parameter_update_norm':incremental_update_norm})
          eval_rows.append(r)
      # Make sure reversible state is exact after each variant.
      restore_model(model,params,base_state,base_buffers)
      if not all(torch.equal(p.detach().cpu(),base_state[n]) for n,p in params): raise RuntimeError(f'parameter restore failed for {variant}')
      print(json.dumps({'event':'variant_evaluated','variant':variant,'index':vi+1,'total':len(specs)}),flush=True)
    args.output.mkdir(parents=True,exist_ok=True)
    fields=list(dict.fromkeys(k for r in eval_rows for k in r))
    with (args.output/'per_motion_responses.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=fields,lineterminator='\n');w.writeheader();w.writerows(eval_rows)
    summary={'objective':'Native epsilon MSE plus equal-component velocity MSE; reversible one-step AdamW; no persistent training',
      'device':torch.cuda.get_device_name(device),'torch':torch.__version__,'cuda':torch.version.cuda,
      'checkpoint':{'path':str(BASE_CKPT),'sha256':sha256(BASE_CKPT),'weights':'ema_mardm',
                    'raw_optimizer_state_present':optimizer_ckpt_has_state,'optimizer_moments_used':False,
                    'reason':'saved opt_mardm moments correspond to raw mardm weights; the canonical evaluation initializer is EMA, so all arms use the same fresh zero-moment AdamW state'},
      'autoencoder_sha256':sha256(AE_CKPT),'panel_sha256':sha256(PANEL),
      'b6_checkpoint_path':str(b6_checkpoint),'b6_checkpoint_sha256':sha256(b6_checkpoint),
      'fixed_reference_contact_paths':'Support geometry and bilateral state/level paths sampled once from each reference motion with seed 8137 + 7919*motion_index; held fixed across variants',
      'calibration_motion_indices':cal_ids.tolist(),'heldout_motion_indices':held_ids.tolist(),
      'update_conditions':{'mask':'partial_50','timestep':0,'replication':0,'dropout':'model.train; one fixed dropout/conditioning-dropout realization shared across losses','seed':271214},
      'evaluation_conditions':[f'{m}_t{t}_rep{r}' for m in MODES for t in TIMES for r in REPS],
      'adamw':{'lr':LR,'weight_decay':WEIGHT_DECAY,'betas':BETAS,'eps':EPS,'steps':1,'initial_state':'fresh zero moments, identical per intervention'},
      'lambda_phys':lam,'native_gradient_norm':n_norm,'native_parameter_group_norms':native_groups,
      'physical_gradient_summaries':grad_summaries,'adam_update_norms':norms,'restore_checks':restore_info,
      'matched_incremental_target_norm':target_inc,'attenuation_scales':SCALES,
      'variant_count':len(specs),'evaluation_rows':len(eval_rows),'panel_limit':args.limit or 64,
      'limitations':'Single reversible update and one calibration noise/mask/timestep; this is a directional feasibility screen, not evidence for persistent training.'}
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    (args.output/'manifest.json').write_text(json.dumps({'seed_noise_by_rep_motion':noise_seeds.tolist(),'source_cluster_split':{str(keys[i]):splits[i] for i in range(len(keys))},'fps':FPS,'units':'positions m; velocity m/s; acceleration m/s^2','restoration':'exact parameter equality and empty optimizer-state restoration checked per intervention'},indent=2)+'\n')
    print(json.dumps({'complete':True,'variants':len(specs),'rows':len(eval_rows),'lambda':lam,'out':str(args.output)},indent=2),flush=True)

if __name__=='__main__':main()
