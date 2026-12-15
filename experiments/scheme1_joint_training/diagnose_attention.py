#!/usr/bin/env python3
"""Checkpoint-only geometry/contact cross-attention and utilization diagnostics."""
import argparse,csv,json,math,sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from train_scheme1 import BASE,P0,P3,P3CFG,AE,DATA,model_state_from_p0,sha256_file
from models.AE import AE_models
from models.PhysMARD import physmard_manuscript,PhysMARD
from models.foot_contact.p3_conditioner import P3PosteriorConditioner
from models.foot_contact.manuscript_posterior import ffbs_sample
from models.foot_contact.source.model import chain_log_partition_forward
from utils.motion_process import recover_from_ric

PANEL=ROOT/'private/experiments/recovery_closeout_20261203/dev_panel_256.json'
GEN=Path('/disk3/jaehoon/physmard_scheme2_20261204/generator_pilot_20261204/evaluation_teacher_conditioned_dev256_v3/natural_48k_reference.npz')
COND=GEN.with_name('p3_conditions.npz')

def rms(x):return float(x.detach().float().square().mean().sqrt().cpu())
def stratified(panel,n=8):
    groups={}
    for i,x in enumerate(panel):groups.setdefault(x['category'],[]).append(i)
    cats=sorted(groups);q={c:n//len(cats) for c in cats}
    for c in cats[:n%len(cats)]:q[c]+=1
    out=[]
    for c in cats:
        if q[c]:out.extend(groups[c][j] for j in np.linspace(0,len(groups[c])-1,q[c],dtype=int))
    return sorted(out)

def attention_stats(module,q,k,pad,mode,query_ids):
    d=q.shape[-1];h=module.attention.num_heads;dh=d//h;att=module.attention
    nq=module.norm(q);w=att.in_proj_weight;b=att.in_proj_bias
    qv=F.linear(nq,w[:d],None if b is None else b[:d]);kv=F.linear(k,w[d:2*d],None if b is None else b[d:2*d]);vv=F.linear(k,w[2*d:],None if b is None else b[2*d:])
    qh=qv.reshape(q.shape[0],q.shape[1],h,dh).transpose(1,2);kh=kv.reshape(k.shape[0],k.shape[1],h,dh).transpose(1,2);vh=vv.reshape(k.shape[0],k.shape[1],h,dh).transpose(1,2)
    logits=qh@kh.transpose(-2,-1)/math.sqrt(dh)
    key_valid=torch.ones((q.shape[0],k.shape[1]),dtype=torch.bool,device=q.device) if pad is None else ~pad
    if module.aligned_local:
        qidx=torch.arange(q.shape[1],device=q.device)[:,None];kidx=torch.arange(k.shape[1],device=q.device)[None,:]//2
        local=(qidx-kidx).abs()<=1
        accessible=key_valid[:,None,:]&local[None]
    else:
        accessible=key_valid[:,None,:].expand(-1,q.shape[1],-1)
        local=None
    logits=logits.masked_fill(~accessible[:,None],-torch.inf);p=logits.softmax(-1)
    count=accessible.sum(-1).clamp_min(1).float();ent=-(p*p.clamp_min(1e-30).log()).sum(-1)/count.log().clamp_min(1e-8)[:,None,:]
    result={'attn_normalized_entropy':float(ent.mean().detach()),'accessible_keys_mean':float(count.mean()),
      'query_rms':rms(qv),'key_rms':rms(kv),'value_rms':rms(vv),
      'query_proj_weight_fro':float(w[:d].norm().detach()),'key_proj_weight_fro':float(w[d:2*d].norm().detach()),
      'value_proj_weight_fro':float(w[2*d:].norm().detach()),'out_proj_weight_fro':float(att.out_proj.weight.norm().detach()),
      'output_projection_weight_fro':float(module.output.weight.norm().detach())}
    if local is not None:
        # Contact keys are interleaved [token0-left, token0-right, ...].
        localmass=(p*local[None,None]).sum(-1);localcount=accessible.sum(-1).clamp_min(1).float();uniform=localcount/count
        exact=(qidx-kidx)==0;adjacent=(qidx-kidx).abs()==1
        exactmass=(p*exact[None,None]).sum(-1);exact_uniform=(accessible&exact[None]).sum(-1).float()/localcount
        adjacentmass=(p*adjacent[None,None]).sum(-1)
        dist=(qidx-kidx).abs().float()
        expected_distance=(p*dist[None,None]).sum(-1)
        result.update(local_mass=float(localmass.mean().detach()),uniform_local_mass=float(uniform.mean()),
                      local_mass_enrichment=float((localmass.mean()/uniform.mean().clamp_min(1e-8)).detach()),
                      same_time_mass=float(exactmass.mean().detach()),uniform_same_time_mass=float(exact_uniform.mean()),
                      same_time_enrichment=float((exactmass.mean()/exact_uniform.mean().clamp_min(1e-8)).detach()),
                      adjacent_time_mass=float(adjacentmass.mean().detach()),expected_token_distance=float(expected_distance.mean().detach()))
        result['left_key_mass']=float(p[...,0::2].sum(-1).mean().detach());result['right_key_mass']=float(p[...,1::2].sum(-1).mean().detach())
    else:
        result.update(left_key_mass=float(p[...,0].sum(-1).mean().detach()),right_key_mass=float(p[...,1].sum(-1).mean().detach()))
    return result

def get_world(decoded,mean,std,device):
    physical=decoded.float()*std[None,None,:]+mean[None,None,:]
    return recover_from_ric(physical,22),physical

def localization(base_j,other_j,base_phys,other_phys):
    jdelta=(other_j-base_j).square().mean(-1).sqrt()
    groups={'root':[0],'left_foot':[7,10],'right_foot':[8,11],
      'upper_body':[3,6,9,12,13,14,15,16,17,18,19,20,21]}
    out={'heading_feature_rms':rms(other_phys[...,0]-base_phys[...,0])}
    for name,ids in groups.items():out[f'{name}_world_rms']=float(jdelta[:,:,ids].mean().detach())
    t=jdelta.shape[1];bounds=[(0,max(1,t//3)),(t//3,max(t//3+1,2*t//3)),(2*t//3,t)]
    for name,(a,b) in zip(('early','middle','late'),bounds):out[f'{name}_all_joint_rms']=float(jdelta[:,a:b].mean().detach())
    return out

def load_model(armck,variant,device,ae_dim=512):
    model=physmard_manuscript(ae_dim=ae_dim,cond_mode='text',prediction='xstart',use_kl=False,contact_conditioning=True,
      contact_attention_mode='aligned_local',physics_weighting='inverse_variance',physics_mask='full',physics_ddim_steps=0,c_pidm=0.,use_penetration=False).to(device).eval()
    p0=model_state_from_p0(model)
    ck=torch.load(armck,map_location='cpu',weights_only=False);delta=ck[f'{variant}_contact']
    current=model.state_dict();current.update(delta);model.load_state_dict(current,strict=True)
    post=P3PosteriorConditioner(P3,P3CFG,device).posterior;post.load_state_dict(ck['posterior'],strict=True);post.eval().requires_grad_(False)
    return model,post,ck

def run_one(model,ae,posterior,physical,caption,g0,s0,length,mean,std,device,donor_g,seed):
    norm=(physical[None,:length].to(device)-mean)/std
    with torch.no_grad():clean=ae.encode(norm).transpose(1,2).contiguous();text=model.encode_text([caption])
    l=clean.shape[1];pad=torch.zeros((1,l),device=device,dtype=torch.bool);masked=model.mask_latent.expand(1,l,-1)
    g0=g0.reshape(1,12);s0=s0[:,:4*l].long().reshape(1,2,4*l)
    states={};saved={};handles=[]
    for name,mod in [('geometry',model.MARTransformer[0].geometry_cross_attn),('contact',model.MARTransformer[0].contact_cross_attn)]:
        def pre(m,inputs,n=name):saved[n+'_inputs']=inputs
        def post(m,inputs,output,n=name):saved[n+'_output']=output
        handles += [mod.register_forward_pre_hook(pre),mod.register_forward_hook(post)]
    def denoise(g,s):
        tok=model.contact_tokens(g,s,pad);hidden=model(masked,text,pad,contact=tok)
        tt=torch.full((l,),24,device=device,dtype=torch.long);generator=torch.Generator(device=device).manual_seed(seed)
        noise=torch.randn(clean[0].shape,device=device,dtype=clean.dtype,generator=generator)
        xt=model.DiffMLPs.train_diffusion.q_sample(clean[0],tt,noise=noise)
        pred=model.DiffMLPs.net(xt,tt,c=hidden.reshape(l,-1))
        decoded=PhysMARD.decoder_time_major(ae.decode(pred[None].permute(0,2,1)))
        world,phys=get_world(decoded,mean,std,device)
        return hidden,pred,world,phys
    with torch.no_grad():
        h,pred,j,phys=denoise(g0,s0)
        for module in ('geometry','contact'):
            q,k=saved[module+'_inputs'][:2];kp=saved[module+'_inputs'][2] if module=='contact' and len(saved[module+'_inputs'])>2 else None
            stats=attention_stats(getattr(model.MARTransformer[0],module+'_cross_attn'),q,k,kp,module,torch.arange(l,device=device))
            stats['residual_to_hidden_rms']=rms(saved[module+'_output']-q)/max(rms(q),1e-8)
            states[module]=stats
        # Geometry-only intervention uses a donor geometry while holding s fixed.
        hg,pg,jg,xg=denoise(donor_g.reshape(1,12),s0)
        # Contact-only intervention shifts the entire state sequence by one token.
        ss=s0.clone();ss[:,:,:length]=torch.roll(ss[:,:,:length],4,dims=-1)
        hs,ps,js,xs=denoise(g0,ss)
        response=[]
        for name,pp,jj,xx in [('geometry_swap',pg,jg,xg),('contact_shift',ps,js,xs)]:
            row={'intervention':name,'denoising_output_rms':rms(pp-pred),**localization(j,jj,phys,xx)};response.append(row)
    for hnd in handles:hnd.remove()
    return states,response

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--arm',required=True,choices=['J0','J1','J2','J3']);ap.add_argument('--checkpoint',required=True);ap.add_argument('--device',default='cuda:0');ap.add_argument('--output',required=True);ap.add_argument('--motions',type=int,default=8);args=ap.parse_args()
    dev=torch.device(args.device);torch.cuda.set_device(dev);torch.set_num_threads(2);np.random.seed(2026121601);torch.manual_seed(2026121601)
    panel=json.loads(PANEL.read_text())['items'];ids=stratified(panel,args.motions);data=np.load(GEN,allow_pickle=False);conds=np.load(COND,allow_pickle=False)
    if len(panel)!=256 or len(ids)!=args.motions:raise RuntimeError('Validation-panel mismatch')
    mean=torch.as_tensor(np.load(Path(DATA)/'Mean.npy').astype(np.float32),device=dev);std=torch.as_tensor(np.load(Path(DATA)/'Std.npy').astype(np.float32),device=dev)
    ae=AE_models['AE_Model'](input_width=67);ae.load_state_dict(torch.load(AE,map_location='cpu',weights_only=False)['ae'],strict=True);ae.to(dev).eval().requires_grad_(False)
    # Checkpoint payload stores generator deltas under raw_contact / ema_contact.
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True);att_rows=[];cf_rows=[];post_rows=[]
    for variant in ('raw','ema'):
        model,posterior,ck=load_model(args.checkpoint,variant,dev)
        for i in ids:
            n=int(data['target_lengths'][i]);g=torch.as_tensor(conds['geometry'][i],device=dev,dtype=torch.float32);s=torch.as_tensor(conds['contact_states'][i,:,:n],device=dev,dtype=torch.long)
            donor=torch.as_tensor(conds['geometry'][ids[(ids.index(i)+1)%len(ids)]],device=dev,dtype=torch.float32)
            stat,responses=run_one(model,ae,posterior,torch.as_tensor(data['generated_physical'][i],device=dev),panel[i]['caption'],g,s,n,mean,std,dev,donor,71000+i)
            for module,values in stat.items():att_rows.append({'arm':args.arm,'step':ck['step'],'variant':variant,'motion_id':str(data['motion_ids'][i]),'module':module,**values})
            for row in responses:cf_rows.append({'arm':args.arm,'step':ck['step'],'variant':variant,'motion_id':str(data['motion_ids'][i]),**row})
    # Posterior drift on the same panel-conditioned geometry population.  This
    # is kept distinct from fixed-P3 generator counterfactual sensitivity above.
    if args.arm in ('J2','J3'):
        for i in ids:
            n=int(data['target_lengths'][i]);phys=torch.as_tensor(data['generated_physical'][i:i+1,:n],device=dev)
            joints=recover_from_ric(phys,22);ank=torch.stack([joints[:,:,7],joints[:,:,8]],1).reshape(2,n,3);toe=torch.stack([joints[:,:,10],joints[:,:,11]],1).reshape(2,n,3)
            lengths=torch.full((2,),n,device=dev,dtype=torch.long);sides=torch.arange(2,device=dev);txt=model.encode_text([panel[i]['caption']]).repeat_interleave(2,0)
            with torch.no_grad():
                mu,chol=posterior.geometry_encoder(ank,toe,lengths,sides);frame,edge_ll=posterior.compatibility(ank,toe,mu,lengths);init,edge=posterior.contact_prior(txt,mu,sides,n)
                path=ffbs_sample(init,frame,edge+edge_ll,lengths,1,generator=torch.Generator(device=dev).manual_seed(88000+i))[0]
                prior_mu,prior_chol=posterior.geometry_population(txt,sides)
                from models.foot_contact.manuscript_posterior import full_covariance_kl
                kl=full_covariance_kl(mu,chol,prior_mu,prior_chol)
            p3states=torch.as_tensor(conds['contact_states'][i,:,:n],device=dev);p3occ=torch.bincount(p3states.reshape(-1),minlength=7).float()/p3states.numel();ownocc=torch.bincount(path.reshape(-1),minlength=7).float()/path.numel()
            p3g=torch.as_tensor(conds['geometry'][i],device=dev).reshape(2,6)
            post_rows.append({'arm':args.arm,'step':ck['step'],'motion_id':str(data['motion_ids'][i]),
              'q_mean_vs_saved_P3_geometry_rms':float((mu.reshape(2,6)-p3g).square().mean().sqrt()),
              'q_to_text_prior_kl_nats_per_foot':float(kl.mean()),'state_occupancy_total_variation_vs_saved_P3':float(.5*(ownocc-p3occ).abs().sum()),
              'q_state_occupancy':ownocc.cpu().tolist(),'saved_P3_state_occupancy':p3occ.cpu().tolist()})
    def write(path,rows):
        if not rows:return
        fields=[]
        for row in rows:
            for key in row:
                if key not in fields:fields.append(key)
        with path.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=fields,extrasaction='raise');w.writeheader();w.writerows(rows)
    write(out/'attention_modules.csv',att_rows);write(out/'counterfactual_responses.csv',cf_rows);write(out/'posterior_shift.csv',post_rows)
    manifest={'arm':args.arm,'step':int(ck['step']),'variant':'raw and EMA generator checkpoints','motion_indices':ids,
      'panel':str(PANEL),'panel_split':'HumanML3D validation','reference_motion_source':str(GEN),'conditions_source':str(COND),
      'condition_source_for_counterfactuals':'fixed saved P3 conditions across arms, isolating generator sensitivity',
      'denoising_probe':'all-mask denoising at DDPM index 24, common motion-specific Gaussian noise across counterfactuals',
      'geometry_intervention':'exchange P3 geometry with next stratified validation-panel case; contact state held fixed',
      'contact_intervention':'circular one-token (four-frame) state shift; geometry held fixed',
      'previous_attention_diagnostic':'manuscript_reconciliation_workspace/physmard_attention_probe_results/summary.json; S2-A raw native contact attention had normalized entropy 0.999997, local mass 0.106384 vs uniform 0.106393; aligned-local mask yielded normalized entropy 0.433569 and 11.39x local-mass enrichment. Prior probe did not separately measure geometry attention.',
      'notes':'Reference motions are saved 48k-model generations for the validation prompt panel; they are reused only as denoising probes. The P3 conditions are fixed for counterfactual comparisons, avoiding posterior reclassification as evidence of generator utilization.'}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps({'status':'complete','arm':args.arm,'step':int(ck['step']),'rows':{'attention':len(att_rows),'counterfactual':len(cf_rows),'posterior_shift':len(post_rows)},'out':str(out)},indent=2))
if __name__=='__main__':main()
