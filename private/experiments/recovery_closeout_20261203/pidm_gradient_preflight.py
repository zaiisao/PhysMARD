#!/usr/bin/env python3
"""Fixed validation-only all-50-step gradient audit; no optimizer step or checkpoint write."""
import json,math,random,sys,time
from pathlib import Path
import numpy as np
import torch

SRC=Path('/tmp/physmard_validation_source_20261203');sys.path.insert(0,str(SRC));sys.path.insert(0,'/home/sogang/jaehoon/MARDM/private/experiments/recovery_closeout_20261203')
from models.AE import AE_models
from models.contact_cvae import sample_geometry_prior
from utils.contact_teacher import ContactTeacher
from professor_pidm_baseline import ProfessorContactMARDM,eq9_contact_residual_ric,sample_physics_draws

REPO=Path('/home/sogang/jaehoon/MARDM');ROOT=Path('/disk3/jaehoon/physmard_recovery_closeout_20261203/evaluation_assets')
DATA=Path('/disk4/jaehoon/HumanML3D');CKPT=Path('/disk4/jaehoon/MARDM/analysis/xstart_pilot/runs/xstart_ext2/init_z0_48k_ema.tar')
TEACHER=Path('/home/sogang/jaehoon/MARDM/models/foot_contact/checkpoints/humanml3d_best.pt')
PANEL=REPO/'private/experiments/recovery_closeout_20261203/dev_panel_256.json'
OUT=ROOT/'pidm_gradient_preflight'
PANEL_IDS=[3,2,0,5]
SEED=20261204

def seed(v):random.seed(v);np.random.seed(v);torch.manual_seed(v);torch.cuda.manual_seed_all(v)
def gnorm(gs):return math.sqrt(sum(float(g.detach().double().square().sum()) for g in gs if g is not None))
def flatten(gs):
    vs=[g.detach().reshape(-1).float() for g in gs if g is not None]
    return torch.cat(vs) if vs else torch.zeros(1)
def cosine(a,b):
    na=torch.linalg.vector_norm(a);nb=torch.linalg.vector_norm(b)
    return float(torch.dot(a,b)/(na*nb).clamp_min(1e-30))

def synthetic_mask_checks(device):
    b,t=4,4;j=torch.zeros(b,t,22,3,device=device)
    for side,(ankle,toe) in enumerate(((7,10),(8,11))):
        j[:,:,ankle,0]=torch.arange(t,device=device)[None,:]*.02
        j[:,:,toe,0]=j[:,:,ankle,0]+.2
        j[:,:,ankle,1]=0.;j[:,:,toe,1]=0.
    g=torch.zeros(b,12,device=device)
    states=torch.zeros(b,2,t,device=device,dtype=torch.long)
    states[1]=2 # flat sliding
    states[2]=1 # unchanged flat sticking
    states[3,:,1:]=2 # transition from sticking to sliding; no transition-frame no-slip
    r=eq9_contact_residual_ric(j,g,states,torch.full((b,),t,device=device,dtype=torch.long))
    assert torch.equal(r['total'][0],torch.tensor(0.,device=device)) and torch.equal(r['total'][1],torch.tensor(0.,device=device))
    assert torch.equal(r['sticking_velocity'][1],torch.tensor(0.,device=device))
    assert r['sticking_velocity'][2]>0 and r['sticking_velocity'][3]==0
    return {'airborne_equality_penalty_zero':True,'sliding_velocity_penalty_zero':True,'persistent_sticking_velocity_penalty_positive':True,
            'sticking_to_sliding_transition_velocity_penalty_zero':True}

def main():
    if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable; refusing CPU fallback')
    device=torch.device('cuda:2');seed(SEED)
    residual_checks=synthetic_mask_checks(device)
    manifest=json.loads(PANEL.read_text())['items'];rows=[manifest[i] for i in PANEL_IDS]
    refs=np.load(ROOT/'dev_generated/validation_reference_panel_256.npz')['normalized_motions'][PANEL_IDS]
    eval_mean=np.load(SRC/'utils/eval_mean_std/t2m/eval_mean.npy').astype(np.float32);eval_std=np.load(SRC/'utils/eval_mean_std/t2m/eval_std.npy').astype(np.float32)
    train_mean=np.load(DATA/'Mean.npy').astype(np.float32);train_std=np.load(DATA/'Std.npy').astype(np.float32)
    ref=torch.as_tensor(refs,device=device,dtype=torch.float32);length_frames=torch.tensor([r['frames'] for r in rows],device=device,dtype=torch.long);lengths=length_frames//4
    mean_t=torch.as_tensor(eval_mean,device=device);std_t=torch.as_tensor(eval_std,device=device)
    seed(SEED+1);teacher=ContactTeacher(device,TEACHER)
    geometry,states,_=teacher(ref,length_frames,mean_t,std_t)

    ae=AE_models['AE_Model'](input_width=67)
    ae_state=torch.load('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar',map_location='cpu',weights_only=False)['ae']
    ae.load_state_dict(ae_state,strict=True);ae=ae.to(device).eval().requires_grad_(False)
    model=ProfessorContactMARDM(ae_dim=ae.output_emb_width,cond_mode='text',prediction='xstart').to(device)
    ck=torch.load(CKPT,map_location='cpu',weights_only=False);state=ck.get('ema_mardm',ck.get('mardm',ck))
    missing,unexpected=model.load_state_dict(state,strict=False)
    allowed_new=('clip_model.','condition_token_encoder.','geometry_attention.','contact_attention.')
    if unexpected or any(not k.startswith(allowed_new) for k in missing):raise RuntimeError(f'incompatible 48k initialization missing={missing} unexpected={unexpected}')
    model.eval()
    for p in model.parameters():p.requires_grad_(True)
    for p in model.clip_model.parameters():p.requires_grad_(False)
    if model.DiffMLPs.prediction!='xstart' or model.DiffMLPs.train_diffusion.loss_type.is_vb():raise RuntimeError('Expected direct-x0 DDPM MSE objective')
    # Align with saved normalized validation references and the AE's frozen training normalization.
    phys=ref*std_t[None,None,:]+mean_t[None,None,:]
    xtrain=(phys-torch.as_tensor(train_mean,device=device)[None,None,:])/torch.as_tensor(train_std,device=device)[None,None,:]
    with torch.no_grad():z0=ae.encode(xtrain).transpose(1,2).contiguous()
    groups={
      'geometry_and_state_token_encoders':list(model.condition_token_encoder.parameters()),
      'geometry_cross_attention_all_blocks':[p for m in model.geometry_attention for p in m.parameters()],
      'contact_cross_attention_all_blocks':[p for m in model.contact_attention for p in m.parameters()],
      'pretrained_transformer_block_0':list(model.MARTransformer[0].parameters()),
      'pretrained_direct_x0_head':list(model.DiffMLPs.net.final_layer.parameters()),
    }
    names=list(groups);params=[p for n in names for p in groups[n]]
    # Independent native objective draw; ordinary random mask/noise/timestep remains untouched.
    native_result=model.forward_loss(z0.permute(0,2,1),[r['caption'] for r in rows],lengths,geometry=geometry,contact_states=states,return_details=True)
    data_loss=native_result['loss'];native_token_t=native_result['token_t'].detach().cpu().tolist()
    data_grads=torch.autograd.grad(data_loss,params,retain_graph=False,allow_unused=True)
    data_flat=flatten(data_grads);data_norm=gnorm(data_grads)
    data_group={};off=0
    for name in names:
        count=len(groups[name]);data_group[name]=gnorm(data_grads[off:off+count]);off+=count

    diffusion=model.DiffMLPs.train_diffusion
    sigma=np.asarray(diffusion.posterior_variance,dtype=np.float64)
    paper_sigma=np.array([sigma[max(t,1)] for t in range(50)])
    if not np.isfinite(paper_sigma).all() or np.any(paper_sigma<=0):raise RuntimeError('nonpositive virtual observation variance')
    per_t=[];ratio_by_t=[];all_finite=True;physics_nonzero=False;decoder_grad_count=0;teacher_grad_count=0
    for t in range(50):
        seed(SEED+1000+t)
        physics_t=torch.full((len(rows),),t,device=device,dtype=torch.long)
        physics_noise=torch.randn(z0.shape,device=device,dtype=z0.dtype)
        # A new physics-noise tensor and sequence-level t are sampled independently after native loss.
        out=model.estimate_clean_latents(z0,[r['caption'] for r in rows],lengths,geometry,states,physics_t,physics_noise,
            decoder=ae.decode,train_mean=torch.as_tensor(train_mean,device=device),train_std=torch.as_tensor(train_std,device=device),
            eval_mean=mean_t,eval_std=std_t)
        zhat=out['z0_hat'];res=out['residual'];assert torch.isfinite(zhat).all() and torch.isfinite(out['decoded_eval_normalized']).all()
        valid=torch.arange(zhat.shape[1],device=device)[None,:]<lengths[:,None]
        expected=torch.where(valid[...,None],model.mask_latent.expand_as(zhat),torch.zeros_like(zhat))
        if not torch.equal(out['context_input'],expected):raise RuntimeError('physics branch leaked clean contextual latents')
        if out['sigma'].shape!=(len(rows),) or not torch.all(out['sigma']>0):raise RuntimeError('invalid Sigma_k')
        losses={name:(res[name]/(2*out['sigma'])).mean() for name in ('height','pitch','sticking_velocity')}
        grads={};group_norms={};flat_components={};zhat_grad_norms={}
        for j,(name,loss) in enumerate(losses.items()):
            got=torch.autograd.grad(loss,params+[zhat],retain_graph=(j<len(losses)-1),allow_unused=True)
            g=got[:-1];zgrad=got[-1]
            grads[name]=g;all_finite &= all(torch.isfinite(x).all().item() for x in g if x is not None)
            flat_components[name]=flatten(g);group_norms[name]={};off=0
            zhat_grad_norms[name]=float(zgrad.norm().item()) if zgrad is not None else 0.0
            for gn in names:
                count=len(groups[gn]);group_norms[name][gn]=gnorm(g[off:off+count]);off+=count
            physics_nonzero |= gnorm(g)>0
        total_flat=flat_components['height']+flat_components['pitch']+flat_components['sticking_velocity']
        total_norm=float(torch.linalg.vector_norm(total_flat).item());ratio=total_norm/max(data_norm,1e-30);ratio_by_t.append(ratio)
        per_t.append({'pytorch_t_zero_based':t,'paper_k_one_based':t+1,'Sigma_k':float(out['sigma'][0].item()),
          'c_pidm_1_gradient_norm_by_component':{k:gnorm(v) for k,v in grads.items()},
          'component_gradient_norm_by_parameter_group':group_norms,
          'total_physics_gradient_norm_c1_selected_params':total_norm,'data_gradient_norm_selected_params':data_norm,
          'physics_to_data_gradient_ratio_c1':ratio,'component_cosine_with_data':{k:cosine(v,data_flat) for k,v in flat_components.items()},
          'total_physics_cosine_with_data':cosine(total_flat,data_flat),'z0_estimate_finite':True,
          'decoder_input_gradient_norm_by_component':zhat_grad_norms,'decoder_input_gradient_norm_total':float(sum(zhat_grad_norms.values()))})
        del out,zhat,res,grads,flat_components,total_flat
    if not all_finite or not physics_nonzero:raise RuntimeError('nonfinite or zero physics gradient')
    c_pidm=0.05/max(ratio_by_t)
    for row in per_t:row['calibrated_physics_to_data_ratio']=c_pidm*row['physics_to_data_gradient_ratio_c1']
    decoder_grad_count=sum(p.grad is not None for p in ae.parameters())
    teacher_grad_count=sum(p.grad is not None for p in teacher.model.parameters())
    # Exact mask checks for state edge cases use a tiny synthetic RIC joint fixture.
    # Airborne gets zero equality residual; sliding excludes velocity; only same sticking has velocity active.
    report={'manuscript':str(REPO/'private/Phys_Informed_MDM_contact_aware_MARDM.pdf'),'device':torch.cuda.get_device_name(device),'cuda':torch.version.cuda,'torch':torch.__version__,
      'validation_only':True,'training_or_optimizer_step':False,'checkpoint':'original 48k EMA direct-x0 initializer','fixed_panel_items':[{'panel_index':i,'motion_id':r['motion_id'],'category':r['category']} for i,r in zip(PANEL_IDS,rows)],
      'objective':'native MARDM masked x0-MSE + mean_b[c_PIDM R_EQ9_RIC(z0_hat_b,g_b,s_b)/(2 Sigma[k_b])]. No Eq31/nonpenetration or VLB.',
      'architecture':'isolated 8-block, width-256, separate 8-head geometry and contact cross-attention after each inherited block; zero output projections; no canonical files modified.',
      'representation_limit':'67D HumanML3D RIC ankle/toe support-point proxy instead of manuscript 69D axis-angle FK; not exact physical-coordinate reproduction.',
      'diffusion':{'steps':50,'prediction':'direct x0','loss_type':'MSE','Sigma_rule':'posterior_variance[max(t_zero_based,1)]','Sigma_min':float(paper_sigma.min()),'Sigma_max':float(paper_sigma.max()),'virtual_weight_max_at_c1':float((1/(2*paper_sigma)).max()),'independent_physics_noise_and_timestep':True},
      'synthetic_mask_checks':residual_checks,
      'native_data_loss':float(data_loss.detach().item()),'native_token_timestep_draw_zero_based_first_64':native_token_t[:64],
      'native_gradient_norm_by_parameter_group':data_group,'c_pidm_calibration_rule':'c = 0.05 / max_t ||grad_theta[R/(2 Sigma_t)]|| / ||grad_theta[L_native]|| over this fixed panel and declared parameter groups; no timestep cap.',
      'recommended_c_pidm_for_preflight_scale':float(c_pidm),'calibrated_ratio_max':float(max(c_pidm*np.asarray(ratio_by_t))),'calibrated_ratio_median':float(np.median(c_pidm*np.asarray(ratio_by_t))),
      'finite_nonzero_physics_gradients_to_MARDM':bool(all_finite and physics_nonzero),'decoder_parameter_grad_count':decoder_grad_count,'teacher_parameter_grad_count':teacher_grad_count,
      'per_timestep':per_t,'limitation':'Coefficient is a conservative local gradient-balance calibration on four validation motions and selected MARDM parameter groups; it is not a training-stability guarantee or replication across training seeds.'}
    OUT.mkdir(parents=True,exist_ok=True);(OUT/'pidm_gradient_preflight.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
    (OUT/'pidm_gradient_preflight.md').write_text('# PIDM gradient preflight\n\n```json\n'+json.dumps(report,indent=2,ensure_ascii=False)+'\n```\n')
    print(json.dumps({k:v for k,v in report.items() if k!='per_timestep'},indent=2,ensure_ascii=False))

if __name__=='__main__':main()
