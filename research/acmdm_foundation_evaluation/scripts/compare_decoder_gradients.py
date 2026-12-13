#!/usr/bin/env python3
"""Small paired output/latent gradient and one-step reconstruction probes.

These are deterministic decoder probes, not training. The derivative objectives
are the calibrated E2 reconstruction likelihoods. Contact labels are HumanML3D's
binary preprocessing flags; this is not the B6 posterior-conditioned objective.
"""
import hashlib,json,sys,importlib.util,os
from pathlib import Path
import numpy as np,torch
ROOT=Path(__file__).resolve().parents[3];VENDOR=ROOT/'third_party/ACMDM';B6ROOT=ROOT/'research/acmdm_foundation_evaluation/vendor';sys.path.insert(0,str(VENDOR));sys.path.insert(1,str(ROOT));sys.path.insert(2,str(B6ROOT));os.chdir(VENDOR)
from utils.motion_process import recover_from_ric
from models.AE_2D_Causal import AE_models as A_AE
from b6.inference import load_model as load_b6, predict_contacts
from b6.source.model import support_point_positions
spec=importlib.util.spec_from_file_location('mardm_frozen_ae',ROOT/'models/AE.py');m_module=importlib.util.module_from_spec(spec);spec.loader.exec_module(m_module);M_AE=m_module.AE_models
OUT=ROOT/'research/acmdm_foundation_evaluation';PANEL=json.loads((OUT/'manifests/screening_panel_128.json').read_text())['items'];DATA=Path('/disk4/jaehoon/HumanML3D');E3=Path('/disk4/jaehoon/MARDM/analysis/e3_contact_independent_temporal_training/final256/reference_conditions/seed0')
DEVICE=torch.device('cuda');torch.set_num_threads(4)
VVAR=6.498516929237361e-6;AVAR=1.0124493196252296e-5
FEET=[7,8,10,11];REGIONS={'root':[0],'sticking_leg':[1,4,7,10],'contralateral_leg':[2,5,8,11],'upper_body':list(range(12,22))}
def nll(e,var):return .5*(e.square()/var+np.log(2*np.pi*var)).mean()
def motion_losses(x,gt,mask):
    err=x-gt;v=torch.diff(err,dim=0);rel=err[:,1:]-err[:,:1];acc=rel[2:]-2*rel[1:-1]+rel[:-2]
    velterm=nll(v,VVAR);accterm=nll(acc,AVAR)
    feet_err=v[:,FEET];cm=torch.as_tensor(mask[1:]|mask[:-1],device=x.device)
    stick=nll(feet_err[cm],VVAR) if cm.any() else x.new_zeros(())
    penetration=torch.relu(-x[:,FEET,1]).square().mean()
    return {'position':err.square().mean(),'velocity':velterm,'acceleration':accterm,'sticking_velocity':stick,'penetration':penetration}
def metrics(x,gt,mask):
    e=x-gt;v=torch.diff(e,dim=0);rel=e[:,1:]-e[:,:1];acc=rel[2:]-2*rel[1:-1]+rel[:-2]
    cm=torch.as_tensor(mask[1:]|mask[:-1],device=x.device);sv=torch.diff(x[:,FEET],dim=0)[cm] if cm.any() else x.new_zeros((0,3))
    return {'position_rmse_m':float(e.square().mean().sqrt()),'velocity_residual_rmse_m_per_frame':float(v.square().mean().sqrt()),'root_relative_acceleration_residual_rmse_m_per_frame2':float(acc.square().mean().sqrt()),'root_position_rmse_m':float(e[:,0].square().mean().sqrt()),'root_relative_limb_rmse_m':float((e[:,1:]-e[:,:1]).square().mean().sqrt()),'gt_contact_foot_velocity_m_per_frame_rms':float(torch.diff(x[:,FEET],dim=0)[cm].square().mean().sqrt()) if cm.any() else None,'penetration_fraction_foot_joint':float((x[:,FEET,1]<0).float().mean()),'pose_rms_m':float((x[:,1:]-x[:,1:].mean(0,keepdim=True)).square().mean().sqrt())}
def grads(y,gt,mask,latent):
    terms=motion_losses(y,gt,mask);out={};
    for name,loss in terms.items():
        gy=torch.autograd.grad(loss,y,retain_graph=True)[0]
        gz=torch.autograd.grad(loss,latent,retain_graph=True)[0]
        spatial={}
        for region,inds in REGIONS.items():spatial[region]=float(gy[:,inds].norm())
        temporal=gy.square().sum((1,2)).sqrt();out[name]={'likelihood':float(loss.detach()),'output_gradient_l2':float(gy.norm()),'output_gradient_rms':float(gy.square().mean().sqrt()),'latent_gradient_l2':float(gz.norm()),'latent_gradient_rms':float(gz.square().mean().sqrt()),'output_gradient_region_l2':spatial,'output_gradient_frame_rms':temporal.cpu().numpy().tolist()}
    return terms,out
def b6_expected_emission_nll(y,q,model):
    t=len(y);ankles=torch.stack([y[:,7],y[:,8]],dim=0);toes=torch.stack([y[:,10],y[:,11]],dim=0)
    lengths=torch.full((2,),t,dtype=torch.long,device=y.device);geom=model.geometry_mean
    frame,edge=model.foot_contact_emission(ankles,toes,geom,lengths)
    q=torch.as_tensor(q,device=y.device,dtype=y.dtype);pair=q[:,:-1,:,None]*q[:,1:,None,:]
    return -((q*frame).sum()+(pair*edge).sum())/float(2*t+2*(t-1))
def main():
    if not torch.cuda.is_available():raise RuntimeError('CUDA required and must be visible for this declared GPU probe.')
    mcp=Path('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar');acp=ROOT/'third_party/ACMDM/checkpoints/t2m/AE_2D_Causal/model/latest.tar'
    mck=torch.load(mcp,map_location='cpu',weights_only=False);ack=torch.load(acp,map_location='cpu',weights_only=False)
    mae=M_AE['AE_Model'](input_width=67).to(DEVICE).eval();mae.load_state_dict(mck['ae']);mae.requires_grad_(False)
    aae=A_AE['AE_Model'](input_width=3).to(DEVICE).eval();aae.load_state_dict(ack['ae']);aae.requires_grad_(False)
    b6=load_b6(DEVICE,checkpoint=OUT/'artifacts/checkpoints/B6/humanml3d_best.pt').eval()
    train_mean=torch.as_tensor(np.load('/disk4/jaehoon/HumanML3D/Mean.npy'),device=DEVICE,dtype=torch.float32);train_std=torch.as_tensor(np.load('/disk4/jaehoon/HumanML3D/Std.npy'),device=DEVICE,dtype=torch.float32)
    amean=torch.as_tensor(np.load(ROOT/'third_party/ACMDM/checkpoints/t2m/AE_2D_Causal/AE_2D_Causal_Post_Mean.npy'),device=DEVICE,dtype=torch.float32).view(1,1,1,-1);astd=torch.as_tensor(np.load(ROOT/'third_party/ACMDM/checkpoints/t2m/AE_2D_Causal/AE_2D_Causal_Post_Std.npy'),device=DEVICE,dtype=torch.float32).view(1,1,1,-1)
    xyz_mean=torch.as_tensor(np.load(ROOT/'third_party/ACMDM/utils/22x3_mean_std/t2m/22x3_mean.npy'),device=DEVICE,dtype=torch.float32);xyz_std=torch.as_tensor(np.load(ROOT/'third_party/ACMDM/utils/22x3_mean_std/t2m/22x3_std.npy'),device=DEVICE,dtype=torch.float32)
    recorded=np.load(E3/'recorded_256.npz',allow_pickle=False);selected=[];per=[]
    # One deterministic representative per movement stratum, then two walking/running examples.
    wanted=['stationary','walking','running','jumping','dancing','deliberate_foot_lift','other'];counts={k:0 for k in wanted}
    for i,r in enumerate(PANEL):
        if counts[r['category']]<(2 if r['category'] in ('walking','running') else 1):selected.append(i);counts[r['category']]+=1
    for idx in selected:
        item=PANEL[idx];L=int(item['frames']);mid=item['motion_id'];segment=0
        for line in (DATA/'texts'/f'{mid}.txt').read_text().splitlines():
            f=line.strip().split('#')
            if f[0]==item['caption']:
                z=float(f[2]);segment=0 if not np.isfinite(z) else int(round(z*20));break
        start=segment+int(item.get('reference_crop_start',0));raw=np.load(DATA/'new_joints'/f'{mid}.npy',mmap_mode='r')[start:start+L].astype(np.float32)
        full=np.load(DATA/'new_joint_vecs'/f'{mid}.npy',mmap_mode='r')[start:start+L];contact=full[:,259:263]>.5;contact=contact[:,[0,2,1,3]]
        fixed_q=predict_contacts(raw,b6,geometry_samples=32,seed=95095)['state_probability']
        # ACMDM world XYZ path.
        agt=torch.as_tensor(raw,device=DEVICE);ax=((agt-xyz_mean)/xyz_std)[None]
        with torch.no_grad():azraw=aae.encode(ax);az=((azraw.permute(0,2,3,1)-amean)/astd).detach()
        dec_mean=amean.permute(0,3,1,2);dec_std=astd.permute(0,3,1,2)
        az=az.detach().requires_grad_(True);ay=aae.decode(az.permute(0,3,1,2)*dec_std+dec_mean);ay=ay[0,:L]*xyz_std+xyz_mean
        _,ag=grads(ay,agt,contact,az);acbase=metrics(ay.detach(),agt,contact)
        al=b6_expected_emission_nll(ay,fixed_q,b6);agy=torch.autograd.grad(al,ay,retain_graph=True)[0];agz=torch.autograd.grad(al,az)[0]
        ag['B6_fixed_reference_posterior_expected_emission_NLL']={'likelihood':float(al.detach()),'output_gradient_l2':float(agy.norm()),'output_gradient_rms':float(agy.square().mean().sqrt()),'latent_gradient_l2':float(agz.norm()),'latent_gradient_rms':float(agz.square().mean().sqrt()),'output_gradient_region_l2':{k:float(agy[:,v].norm()) for k,v in REGIONS.items()},'output_gradient_frame_rms':agy.square().sum((1,2)).sqrt().cpu().numpy().tolist()}
        acbase['B6_fixed_reference_posterior_expected_emission_NLL']=float(al.detach())
        # MARDM features are exact panel reconstruction inputs; canonical RIC reference is recovered from them.
        feat=torch.as_tensor(recorded['train_normalized_motions'][idx,:L],device=DEVICE)
        with torch.no_grad():mzraw=mae.encode(feat[None]);my0=mae.decode(mzraw)*train_std+train_mean;mgt=recover_from_ric(torch.as_tensor(recorded['normalized_motions'][idx:idx+1,:L],device=DEVICE)*torch.as_tensor(np.load(ROOT/'utils/eval_mean_std/t2m/eval_std.npy'),device=DEVICE)+torch.as_tensor(np.load(ROOT/'utils/eval_mean_std/t2m/eval_mean.npy'),device=DEVICE),22)[0]
        mz=mzraw.detach().requires_grad_(True);my=mae.decode(mz)*train_std+train_mean;my=recover_from_ric(my,22)[0]
        mcontact=torch.as_tensor(contact,device=DEVICE);_,mg=grads(my,mgt,mcontact,mz);mbase=metrics(my.detach(),mgt,mcontact)
        ml=b6_expected_emission_nll(my,fixed_q,b6);mgy=torch.autograd.grad(ml,my,retain_graph=True)[0];mgz=torch.autograd.grad(ml,mz)[0]
        mg['B6_fixed_reference_posterior_expected_emission_NLL']={'likelihood':float(ml.detach()),'output_gradient_l2':float(mgy.norm()),'output_gradient_rms':float(mgy.square().mean().sqrt()),'latent_gradient_l2':float(mgz.norm()),'latent_gradient_rms':float(mgz.square().mean().sqrt()),'output_gradient_region_l2':{k:float(mgy[:,v].norm()) for k,v in REGIONS.items()},'output_gradient_frame_rms':mgy.square().sum((1,2)).sqrt().cpu().numpy().tolist()};mbase['B6_fixed_reference_posterior_expected_emission_NLL']=float(ml.detach())
        models={'ACMDM':(aae,az,ay,agt,contact,ag,acbase),'MARDM':(mae,mz,my,mgt,mcontact,mg,mbase)}
        motion={'panel_index':idx,'motion_id':mid,'motion_key':item['motion_key'],'caption':item['caption'],'category':item['category'],'frames':L,'effective_source_start':start,'models':{}}
        # Matched fixed small steps, scaled to equal standardized latent RMS movement.
        for name,(net,z,y,target,cm,gradinfo,base) in models.items():
            row={'baseline':base,'gradients':gradinfo,'one_step':{}}
            if name=='ACMDM':
                def dec(zz):return net.decode(zz.permute(0,3,1,2)*dec_std+dec_mean)[0,:L]*xyz_std+xyz_mean
            else:
                def dec(zz):return recover_from_ric(net.decode(zz)*train_std+train_mean,22)[0]
            z0=z.detach();y0=dec(z0).detach()
            for obj in ['velocity','acceleration','sticking_velocity','B6_fixed_reference_posterior_expected_emission_NLL']:
                zz=z0.clone().requires_grad_(True);yy=dec(zz);loss=b6_expected_emission_nll(yy,fixed_q,b6) if obj.startswith('B6_') else motion_losses(yy,target,cm)[obj];g=torch.autograd.grad(loss,zz)[0]
                zrms=float(z0.square().mean().sqrt());grms=float(g.square().mean().sqrt())+1e-12
                for frac in [1e-4,1e-3,1e-2]:
                    with torch.no_grad():
                        yn=dec(z0-frac*zrms/grms*g)
                        post_obj=(b6_expected_emission_nll(yn,fixed_q,b6) if obj.startswith('B6_') else motion_losses(yn,target,cm)[obj])
                    row['one_step'][f'{obj}_latent_{frac:g}']={'metrics':metrics(yn,target,cm),'latent_rms_delta_fraction':frac,'objective_before':float(loss.detach()),'objective_after':float(post_obj)}
            motion['models'][name]=row
        per.append(motion);print(json.dumps({'motion':mid,'category':item['category'],'done':len(per),'total':len(selected)}),flush=True)
    out={'purpose':'deterministic frozen-decoder gradient locality and equal-relative-RMS latent one-step response','panel_count':len(per),'likelihoods':{'velocity_variance_m2_per_frame2':VVAR,'root_relative_acceleration_variance_m2_per_frame4':AVAR,'sticking_velocity':'same E2 velocity variance applied only to HumanML3D preprocessing contact-flagged foot transitions','B6':'negative expected emission log score under fixed source-motion B6 state marginals and fixed learned mean support geometry; edge marginal is approximated as the product of adjacent state marginals. B6 parameters, labels, geometry and posterior weights are frozen.'},'region_indices':REGIONS,'normalization':'MARDM latent gradients in raw AE latent units; ACMDM gradients in post-mean/std standardized AE latent units; do not compare raw latent gradient norms between these spaces. Output gradients are XYZ metres.','per_motion':per,'limitations':['Only 9 representative motions; exploratory, not population inference.','E2 reconstruction derivative likelihood gradients are not claims that the physical objective is probabilistically correct for ACMDM flow matching.','B6 transition posterior factorizes adjacent fixed marginals; likelihood is only the emission portion, not a complete normalized posterior NLL.','No denoiser noise-level gradient comparison is included in this finite frozen-decoder audit.'],'checkpoint_sha256':{'MARDM_AE':hashlib.sha256(mcp.read_bytes()).hexdigest(),'ACMDM_AE':hashlib.sha256(acp.read_bytes()).hexdigest(),'B6':hashlib.sha256((OUT/'artifacts/checkpoints/B6/humanml3d_best.pt').read_bytes()).hexdigest()}}
    p=OUT/'results/frozen_decoder_gradient_probe.json';p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n');print(json.dumps({'out':str(p),'motions':len(per)},indent=2))
if __name__=='__main__':main()
