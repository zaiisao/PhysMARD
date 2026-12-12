#!/usr/bin/env python3
"""B6-fixed-mask branch disagreement, signed residual and latent JVP diagnostics."""
import importlib.util,json,sys,time
from pathlib import Path
import numpy as np,torch
ROOT=Path('/home/sogang/jaehoon/MARDM/endpoint_recon_workspace');sys.path.insert(0,str(ROOT));sys.path.extend(['/disk4/jaehoon/physmard_recovery_closeout_20261203/fatcat_import/data/ssd0/jaehoon/physmard_b6_historical_replay_20261127/git_sources/afd61a4cd23ebefe4e0068048c6a0cdaeed8970f','/disk4/jaehoon/physmard_recovery_closeout_20261203/teacher_provenance'])
from original_raw_B6_source.inference import load_model as load_b6_model
from models.AE import AE_models
from models.endpoint_reconstruction import LEFT_ANKLE,LEFT_TOE,RIGHT_ANKLE,RIGHT_TOE,recover_from_ric_torch,support_point_positions_torch
from experiments.from_scratch.scripts.run_representation_diagnostic import recover_from_ric
from experiments.from_scratch.scripts.run_phase8d_trajectory_analysis import infer_coherent_paths_and_points,coherent_episodes_for_states,PAD_STICK,PAD_SLIDE,TOE_STICK,TOE_SLIDE
OUT=ROOT/'experiments/from_scratch/diagnostics/cfg_origin';UI_PATH='/home/sogang/jaehoon/MARDM/private/physmard_source_review/unrestricted_support_height_inference.py';B6_PATH='/home/sogang/jaehoon/MARDM/models/foot_contact/checkpoints/humanml3d_best.pt';AE_PATH=Path('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar');DEVICE=torch.device('cuda:0');FPS=20.;CONTACT=set(range(1,7));STICK={1,3,5};SLIDE={2,4,6};INNER=(0,24,49);SCALES=(0.,1.,2.,3.,4.5)
def load_ui():
 sp=importlib.util.spec_from_file_location('ui_cfg_branch_eval',UI_PATH);ui=importlib.util.module_from_spec(sp);sys.modules[sp.name]=ui;sp.loader.exec_module(ui);return ui
def phys_joints(x,L):return recover_from_ric(np.asarray(x[:L],np.float32))
def metrics_and_post(phys,L,b6,ui,cfg,seed):
 j=phys_joints(phys,L);pot=ui.foot_potentials(b6,j,samples=2,seed=seed);post=ui.infer(pot,cfg);return j,pot,post
def transition_specs(st,lv):
 specs=[]
 for side in range(2):
  for t in range(len(st[side])-1):
   a,b=int(st[side,t]),int(st[side,t+1]);la,lb=int(lv[side,t]),int(lv[side,t+1])
   if a not in CONTACT or b not in CONTACT or la!=lb:continue
   lma=1 if a in (1,2,3,4) else 2;lmb=1 if b in (1,2,3,4) else 2
   if lma!=lmb:continue
   specs.append((side,lma,t,a,b,la))
 return specs
def point_arrays(j,geom,device):
 j=torch.as_tensor(j,dtype=torch.float32,device=device);geom=geom.to(device=device,dtype=torch.float32)
 return torch.stack([support_point_positions_torch(j[None,:,LEFT_ANKLE],j[None,:,LEFT_TOE],geom[0:1]).squeeze(0),support_point_positions_torch(j[None,:,RIGHT_ANKLE],j[None,:,RIGHT_TOE],geom[1:2]).squeeze(0)],dim=1)
def residual_metrics(phys,L,base_paths,geom,cfg):
 j=phys_joints(phys,L);st,lv=base_paths;specs=transition_specs(st,lv);pts=point_arrays(j,geom,DEVICE).detach().cpu().numpy();
 out={'n_fixed_contact_transitions':len(specs),'all_contact':{},'sticking':{},'sliding':{},'height':{},'root_and_local':{}}
 for name,allowed in [('all_contact',CONTACT),('sticking',STICK),('sliding',SLIDE)]:
  ss=[s for s in specs if s[3] in allowed and s[4] in allowed]
  arr=[];roots=[];locals_=[]
  root=j[:,0]
  for side,lm,t,*_ in ss:
   delta=pts[t+1,side,lm,[0,2]]-pts[t,side,lm,[0,2]];rdelta=root[t+1,[0,2]]-root[t,[0,2]];local0=pts[t,side,lm,[0,2]]-root[t,[0,2]];local1=pts[t+1,side,lm,[0,2]]-root[t+1,[0,2]]
   arr.append(delta);roots.append(rdelta);locals_.append(local1-local0)
  A=np.asarray(arr).reshape(-1,2);R=np.asarray(roots).reshape(-1,2);Q=np.asarray(locals_).reshape(-1,2)
  out[name]={'transition_count':len(A),'mean_signed_delta_xz_m':A.mean(0).tolist() if len(A) else [0.,0.],'mean_speed_mps':float(np.linalg.norm(A,axis=-1).mean()*FPS) if len(A) else 0.,'rms_speed_mps':float(np.sqrt(np.mean(np.sum(A*A,axis=-1)))*FPS) if len(A) else 0.,'path_displacement_m':float(np.linalg.norm(A,axis=-1).sum()) if len(A) else 0.,'net_signed_delta_xz_m':A.sum(0).tolist() if len(A) else [0.,0.],'root_signed_delta_xz_m':R.sum(0).tolist() if len(R) else [0.,0.],'local_signed_delta_xz_m':Q.sum(0).tolist() if len(Q) else [0.,0.]}
 # fixed contact-point signed vertical clearances to B6's per-frame support levels
 clear=[];pen=[];float_=[]
 for side,lm,t,a,b,li in specs:
  floor=float(cfg and 0.)
  # candidate level values are recorded by the base inference caller below
  clear.extend([pts[t,side,lm,1],pts[t+1,side,lm,1]])
 if clear:out['height']={'mean_signed_y_m':float(np.mean(clear)),'penetration_below_5mm_fraction':float(np.mean(np.asarray(clear)<-.005)),'floating_above_20mm_fraction':float(np.mean(np.asarray(clear)>.020))}
 return out,specs
def posterior_metrics(post):
 p=np.asarray(post['state'],np.float64);flat=p[:,:,1]+p[:,:,2];contact=p[:,:,1:].sum(-1);stick=p[:,:,1]+p[:,:,3]+p[:,:,5];slide=p[:,:,2]+p[:,:,4]+p[:,:,6]
 partial=p[:,:,3:].sum(-1);lv=np.asarray(post['levels'],np.float64);sl=np.asarray(post['state_level'],np.float64);pw=sl[:,:,1:,:].sum((2,3));height=(sl[:,:,1:,:].sum(2)*lv[None,None,:]).sum(-1)/np.maximum(pw,1e-12)
 boundary=np.logical_xor(contact[:,1:]>=.5,contact[:,:-1]>=.5) if contact.shape[-1]>1 else np.zeros((2,0),bool)
 return {'grounded_probability':float(contact.mean()),'sticking_probability':float(stick.mean()),'sliding_probability':float(slide.mean()),'flat_probability':float(flat.mean()),'partial_probability':float(partial.mean()),'flat_slide_probability_given_flat':float(p[:,:,2].sum()/max(flat.sum(),1e-12)),'mean_binary_ground_air_entropy':float((-(contact*np.log(np.clip(contact,1e-12,1))+(1-contact)*np.log(np.clip(1-contact,1e-12,1)))).mean()),'mean_expected_support_height_m':float(height[pw>.05].mean()) if np.any(pw>.05) else 0.,'grounded_airborne_boundary_rate':float(boundary.mean()) if boundary.size else 0.},p,height,contact
def main():
 torch.set_num_threads(4);torch.cuda.set_device(DEVICE);ui=load_ui();cfg=ui.Config(name='cfg_branch_fixed',arm='unrestricted');b6=load_b6_model('cuda:0',checkpoint=B6_PATH).eval();b6.requires_grad_(False)
 d=np.load(OUT/'branch_decomposition_representatives.npz',allow_pickle=False);meta=json.loads(str(d['metadata_json']));motions=d['physical_motions'].astype(np.float32);refs=d['recorded_reference_physical'].astype(np.float32);ids=d['motion_ids'].tolist();Lmax=motions.shape[2];branch_manifest=json.loads((OUT/'branch_decomposition_manifest.json').read_text())
 lookup={}
 for i,m in enumerate(meta):lookup[(m['model'],m['context'],m.get('outer_pass'),m.get('inner_reverse_index'),m.get('w'))]=i
 outer_lookup={}
 for i,m in enumerate(meta):
  if m['context']=='generated_outer_progression':outer_lookup[(m['model'],m['outer_pass'])]=i
 # fixed geometry and coherent contact paths from recorded reference or actual native post-pass motion.
 base_info={};posterior={};physical={};t0=time.time()
 groups=[(m,c,p,ri) for m in ('Original_pretrained','C_VLB_physics') for c in ('recorded','generated_native_CFG4.5') for p in (1,4,8,18) for ri in (0,24,49)]
 # B6 posterior on each branch and fixed-mask physical residuals.
 for gi,(model,context,p,ri) in enumerate(groups):
  sample_phys=[];lens=[]
  for k in range(4):
   if context=='recorded':base=refs[k]
   else:base=motions[outer_lookup[(model,p)],k]
   rowmeta=branch_manifest['representative_rows'][k];L=int(rowmeta['frames']);lens.append(L);sample_phys.append(base)
  fixed=[]
  for k in range(4):
   j,_,_=metrics_and_post(sample_phys[k],lens[k],b6,ui,cfg,seed=81000+gi*4+k)
   st,lv,geom,pts=infer_coherent_paths_and_points(b6,ui,j,cfg,seed=81000+gi*4+k)
   fixed.append({'st':st,'lv':lv,'geom':geom,'levels':np.asarray(ui.candidate_levels(ui.foot_potentials(b6,j,samples=1,seed=81000+gi*4+k)['mean_points'],cfg)[0]),'base_j':j})
   base_info[(model,context,p,ri,k)]=fixed[-1]
  wposts={};wstates={};wsupport={};wground={}
  for w in (0.,1.,2.,3.,4.5):
   ix=lookup[(model,context,p,ri,w)];pmet=[];rmet=[]
   for k in range(4):
    L=lens[k];j,pot,post=metrics_and_post(motions[ix,k],L,b6,ui,cfg,seed=81000+gi*4+k);summary,stateprob,supportheight,groundprob=posterior_metrics(post);pmet.append(summary)
    rm,specs=residual_metrics(motions[ix,k],L,(fixed[k]['st'],fixed[k]['lv']),fixed[k]['geom'],cfg)
    # report support-plane signed clearance only on the fixed point and level at each contact frame
    pts=point_arrays(j,fixed[k]['geom'],DEVICE).detach().cpu().numpy();cl=[]
    for side,lm,t,a,b,li in transition_specs(fixed[k]['st'],fixed[k]['lv']):
     h=float(fixed[k]['levels'][li]);cl.extend([pts[t,side,lm,1]-h,pts[t+1,side,lm,1]-h])
    if cl:rm['height']={'mean_signed_clearance_m':float(np.mean(cl)),'penetration_below_5mm_fraction':float(np.mean(np.asarray(cl)<-.005)),'floating_above_20mm_fraction':float(np.mean(np.asarray(cl)>.020))}
    rmet.append(rm)
    if k==0:wstates[w]=[stateprob];wsupport[w]=[supportheight];wground[w]=[groundprob]
    else:wstates[w].append(stateprob);wsupport[w].append(supportheight);wground[w].append(groundprob)
   wposts[w]={'b6_per_motion':pmet,'fixed_mask_physical_per_motion':rmet}
  # posterior branch disagreement w=0 vs w=1, and Cfg residual response on the shared fixed masks
  def delta_post(a,b,key):return float(np.mean([abs(x[key]-y[key]) for x,y in zip(a,b)]))
  u=wposts[0.]['b6_per_motion'];c=wposts[1.]['b6_per_motion'];diff={'grounded_probability_abs_delta':delta_post(u,c,'grounded_probability'),'sticking_probability_abs_delta':delta_post(u,c,'sticking_probability'),'sliding_probability_abs_delta':delta_post(u,c,'sliding_probability'),'flat_probability_abs_delta':delta_post(u,c,'flat_probability'),'partial_probability_abs_delta':delta_post(u,c,'partial_probability'),'flat_slide_given_flat_abs_delta':delta_post(u,c,'flat_slide_probability_given_flat'),'support_height_expected_abs_delta_m':float(np.mean([np.abs(a-b).mean() for a,b in zip(wsupport[0.],wsupport[1.])])),'grounded_probability_temporal_abs_delta':float(np.mean([np.abs(a-b).mean() for a,b in zip(wground[0.],wground[1.])])),'grounded_airborne_boundary_rate_abs_delta':delta_post(u,c,'grounded_airborne_boundary_rate'),'per_motion_state_posterior_tv':[],'argmax_state_disagreement':[]}
  for k in range(4):
   pu=np.asarray(wstates[0.][k]);pc=np.asarray(wstates[1.][k]);diff['per_motion_state_posterior_tv'].append(float(.5*np.abs(pu-pc).sum(-1).mean()));diff['argmax_state_disagreement'].append(float((pu.argmax(-1)!=pc.argmax(-1)).mean()))
  residual_curve={str(w):float(np.mean([x['all_contact']['rms_speed_mps'] for x in wposts[w]['fixed_mask_physical_per_motion']])) for w in (0.,1.,2.,3.,4.5)}
  physical[(model,context,p,ri)]={'model':model,'context':context,'outer_pass':p,'inner_reverse_index':ri,'branch_contact_disagreement':diff,'fixed_mask_rms_contact_speed_mps_by_w':residual_curve,'per_motion_by_w':wposts}
  if (gi+1)%8==0:print('branch/contact groups',gi+1,'/',len(groups),flush=True)
 # Nonlinear residual and root/local decomposition from signed vector displacement.
 nonlinear=[]
 for key,row in physical.items():
  m,c,p,ri=key;curve=row['per_motion_by_w'];
  for typ in ('all_contact','sticking','sliding'):
   r0=np.mean([x[typ]['mean_signed_delta_xz_m'] for x in curve[0.]['fixed_mask_physical_per_motion']],axis=0);r1=np.mean([x[typ]['mean_signed_delta_xz_m'] for x in curve[1.]['fixed_mask_physical_per_motion']],axis=0)
   for w in (2.,3.,4.5):
    rw=np.mean([x[typ]['mean_signed_delta_xz_m'] for x in curve[w]['fixed_mask_physical_per_motion']],axis=0);line=r0+w*(r1-r0)
    root0=np.mean([x[typ]['root_signed_delta_xz_m'] for x in curve[0.]['fixed_mask_physical_per_motion']],axis=0);root1=np.mean([x[typ]['root_signed_delta_xz_m'] for x in curve[1.]['fixed_mask_physical_per_motion']],axis=0);rootw=np.mean([x[typ]['root_signed_delta_xz_m'] for x in curve[w]['fixed_mask_physical_per_motion']],axis=0);local0=np.mean([x[typ]['local_signed_delta_xz_m'] for x in curve[0.]['fixed_mask_physical_per_motion']],axis=0);local1=np.mean([x[typ]['local_signed_delta_xz_m'] for x in curve[1.]['fixed_mask_physical_per_motion']],axis=0);localw=np.mean([x[typ]['local_signed_delta_xz_m'] for x in curve[w]['fixed_mask_physical_per_motion']],axis=0)
    nonlinear.append({'model':m,'context':c,'outer_pass':p,'inner_reverse_index':ri,'mask':typ,'w':w,'r_unconditional_xz_m':r0.tolist(),'r_conditional_xz_m':r1.tolist(),'r_actual_xz_m':rw.tolist(),'r_linear_xz_m':line.tolist(),'nonlinear_discrepancy_xz_m':(rw-line).tolist(),'nonlinear_discrepancy_norm_m':float(np.linalg.norm(rw-line)),'root_motion_nonlinear_discrepancy_xz_m':(rootw-(root0+w*(root1-root0))).tolist(),'local_foot_nonlinear_discrepancy_xz_m':(localw-(local0+w*(local1-local0))).tolist()})
 # AE decoder nonlinearity in the decoded 67-channel physical representation, separated into root channels and local joint channels.
 decoded_nonlinearity=[]
 for model in ('Original_pretrained','C_VLB_physics'):
  for context in ('recorded','generated_native_CFG4.5'):
   for p in (1,4,8,18):
    for ri in INNER:
     ix={w:lookup[(model,context,p,ri,w)] for w in SCALES};rows_w={w:motions[ix[w]].astype(np.float64) for w in SCALES};valid_len=[int(r['frames']) for r in branch_manifest['representative_rows']]
     for w in (2.,3.,4.5):
      err=rows_w[w]-(rows_w[0.]+w*(rows_w[1.]-rows_w[0.]));flat=np.concatenate([err[k,:valid_len[k]].reshape(-1,67) for k in range(4)],axis=0)
      decoded_nonlinearity.append({'model':model,'context':context,'outer_pass':p,'inner_reverse_index':ri,'w':w,'all_channel_rms':float(np.sqrt(np.mean(flat**2))),'root_feature_rms_channels_0_3':float(np.sqrt(np.mean(flat[:,:4]**2))),'local_joint_feature_rms_channels_4_66':float(np.sqrt(np.mean(flat[:,4:]**2))),'max_abs_feature_error':float(np.max(np.abs(flat)))})
 # Local Jacobian-vector products for 4 representative full-sequence cases.
 comp=np.load(OUT/'branch_latent_components.npz',allow_pickle=False);bm=json.loads(str(comp['metadata_json']));jvp_rows=[]
 ae=AE_models['AE_Model'](input_width=67);ae.load_state_dict(torch.load(AE_PATH,map_location='cpu',weights_only=False)['ae']);ae.eval().to(DEVICE);ae.requires_grad_(False)
 train_mean=torch.as_tensor(np.load('/disk4/jaehoon/HumanML3D/Mean.npy'),device=DEVICE,dtype=torch.float32);train_std=torch.as_tensor(np.load('/disk4/jaehoon/HumanML3D/Std.npy'),device=DEVICE,dtype=torch.float32)
 for mi,model_name in enumerate(('Original_pretrained','C_VLB_physics')):
  ckpath=Path('/disk1/jaehoon/MARDM/official_repro_assets/MARDM_DDPM_XL/model/latest.tar') if model_name=='Original_pretrained' else Path('/disk2/janine/endpoint_recon_preflight/arm_C_96500/latest.tar');z0=model_name!='Original_pretrained';ck=torch.load(ckpath,map_location='cpu',weights_only=False);model=__import__('models.MARDM',fromlist=['MARDM_models']).MARDM_models['MARDM-DDPM-XL'](ae_dim=512,cond_mode='text',diffmlps_predict_xstart=z0).to(DEVICE).eval();model.load_state_dict(ck['ema_mardm'],strict=False)
  for context in ('recorded','generated_native_CFG4.5'):
   idxb=next(i for i,x in enumerate(bm) if x['model']==model_name and x['context']==context and x['outer_pass']==18 and x['inner_reverse_index']==49);md=bm[idxb];a=int(comp['offsets'][idxb]);b=int(comp['offsets'][idxb+1]);coords=torch.as_tensor(comp['coords'][a:b].astype(np.int64),device=DEVICE);zu=comp['base_latents'][idxb].astype(np.float32);zc=zu.copy();zun=torch.as_tensor(zu,device=DEVICE);zcn=zun.clone();mask=torch.as_tensor(comp['masks'][idxb].astype(bool),device=DEVICE);x_u=torch.as_tensor(comp['x0_unconditional'][a:b].astype(np.float32),device=DEVICE);x_c=torch.as_tensor(comp['x0_conditional'][a:b].astype(np.float32),device=DEVICE);zun[coords[:,0],coords[:,1]]=x_u;zcn[coords[:,0],coords[:,1]]=x_c;direction=zcn-zun
   k=0;info=base_info[(model_name,context,18,49,k)];st,lv,geom=info['st'],info['lv'],info['geom'];specs=transition_specs(st,lv)
   def physical_residual(z):
    motion=ae.decode(z.permute(0,2,1))*train_std+train_mean;joints=recover_from_ric_torch(motion)[0];geom_d=geom.to(device=DEVICE,dtype=joints.dtype);pts=torch.stack([support_point_positions_torch(joints[None,:,LEFT_ANKLE],joints[None,:,LEFT_TOE],geom_d[0:1]).squeeze(0),support_point_positions_torch(joints[None,:,RIGHT_ANKLE],joints[None,:,RIGHT_TOE],geom_d[1:2]).squeeze(0)],dim=1);out=[]
    for side,lm,t,*_ in specs:out.append(torch.stack([pts[t+1,side,lm,0]-pts[t,side,lm,0],pts[t+1,side,lm,2]-pts[t,side,lm,2]]))
    return torch.stack(out).reshape(-1)
   base_z=zun.detach();vec=direction.detach();_,jv=torch.autograd.functional.jvp(physical_residual,base_z,vec,create_graph=False,strict=False);r0=physical_residual(base_z);r45=physical_residual(base_z+4.5*vec);linear=r0+4.5*jv
   jvp_rows.append({'model':model_name,'context':context,'outer_pass':18,'inner_reverse_index':49,'motion_id':str(d['motion_ids'][0]),'fixed_contact_transitions':len(specs),'actual_cfg45_minus_uncond_norm_m':float(torch.linalg.vector_norm(r45-r0).detach().cpu()),'jvp_cfg45_delta_norm_m':float(torch.linalg.vector_norm(4.5*jv).detach().cpu()),'jvp_to_actual_relative_error':float((torch.linalg.vector_norm((r45-r0)-4.5*jv)/(torch.linalg.vector_norm(r45-r0)+1e-8)).detach().cpu()),'latent_cfg_direction_norm':float(torch.linalg.vector_norm(vec).detach().cpu())})
  del model,ck;torch.cuda.empty_cache()
 output={'device':torch.cuda.get_device_name(DEVICE),'contexts':'recorded clean reference MAR context with fixed forward q-noise; generated context captured inside native CFG4.5 DDPM trajectories for representative stationary/walk/jump/limp motions','fixed_contact_mask':'coherent B6 state/level path and one sampled geometry draw inferred once from recorded base or native outer-pass decoded motion; all guidance predictions use these same contact transitions, support point and floor path','branch_contact_disagreement':{str(k):v['branch_contact_disagreement'] for k,v in physical.items() if k[3]==49},'fixed_mask_physical_curves':{str(k):v['fixed_mask_rms_contact_speed_mps_by_w'] for k,v in physical.items()},'nonlinear_signed_residuals':nonlinear,'decoded_AE_feature_nonlinearity':decoded_nonlinearity,'jacobian_vector_products':jvp_rows,'all_group_details':{str(k):v for k,v in physical.items()},'runtime_s':time.time()-t0}
 (OUT/'branch_contact_nonlinearity_report.json').write_text(json.dumps(output,indent=2,allow_nan=False)+'\n');print('saved branch evaluation',flush=True)
if __name__=='__main__':main()
