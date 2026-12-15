#!/usr/bin/env python3
"""Fixed-posterior GT/corruption gradients for B6, P3, and Eq.51.

The same baseline geometry and P3 state posterior are frozen across each
corruption pair. This tests whether a measurement objective's local descent
direction returns toward a known synthetic corruption origin, separately from
posterior relabeling. No network/AE weights are updated.
"""
from __future__ import annotations
import argparse, csv, hashlib, importlib.util, json, random, sys, subprocess
from pathlib import Path

import numpy as np
import torch
import clip

ROOT=Path(__file__).resolve().parents[2]; sys.path.insert(0,str(ROOT))
from models.AE import AE_models
from models.PhysMARD import PhysMARD
from models.foot_contact.manuscript_posterior import (exact_edge_marginals, ffbs_sample,
    chain_log_partition_forward)
from models.foot_contact.p3_conditioner import P3PosteriorConditioner
from models.foot_contact.source.geometry import FOOT_JOINTS, load_support_geometry
from utils.datasets import Text2MotionDataset
from utils.motion_process import recover_from_ric

DATA=Path('/disk4/jaehoon/HumanML3D')
AE_CKPT=Path('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar')
P3_CKPT=Path('/disk3/jaehoon/physmard_scheme2_20261204/eq86_factorial_20261204/arms_remaining/P3/posterior_update_64.pt')
P3_CONFIG=ROOT/'configs/physmard_p3_scheme2_adaptation.json'
B6_PATH=Path('/disk4/jaehoon/MARDM/analysis/joint_contact_physics/checkpoints/best.pt')
SEED=20261215; FPS=20.0
CONDITIONS=('gt','root_drift_006mps','root_drift_015mps','root_jitter_5mm_3hz','heading_drift_020rad','root_raise_30mm')

def import_helper(path,name):
    spec=importlib.util.spec_from_file_location(name,path); mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod

def write_csv(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def objective_values(phys, geometry, states, gamma, xi, p3, b6, lengths, calibration, text):
    n=lengths.item(); j=recover_from_ric(phys[None],22)
    ankle=torch.stack((j[:,:,7],j[:,:,8]),1).reshape(2,196,3)
    toe=torch.stack((j[:,:,10],j[:,:,11]),1).reshape(2,196,3)
    l2=lengths.expand(2)
    pframe,pedge=p3.compatibility(ankle,toe,geometry,l2)
    bframe,bedge=b6.emission(ankle,toe,geometry,l2)
    fmask=(torch.arange(196,device=phys.device)[None,:]<n)[:,:,None]
    emask=(torch.arange(195,device=phys.device)[None,:]+1<n)[:,:,None,None]
    p3_frame=-(gamma*pframe*fmask).sum()
    p3_edge=-(xi*pedge*emask).sum()
    # Exact state-marginalized P3 measurement density at fixed baseline geometry.
    # State assignments may change under the motion perturbation.
    with torch.no_grad():
        sides=torch.tensor([0,1],device=phys.device)
        init,edge_prior=p3.contact_prior(text.expand(2,-1),geometry,sides,phys.shape[0])
    p3_marginal=-chain_log_partition_forward(init,pframe,edge_prior+pedge,l2).sum()
    b6_frame=-(gamma*bframe*fmask).sum()
    b6_edge=-(xi*bedge*emask).sum()
    eq=PhysMARD.contact_sticking_residual(j,geometry.reshape(1,12),states[None],lengths,
            contact_calibration=calibration,return_terms=True)
    out={
        'p3_measurement_nll':p3_frame+p3_edge,
        'p3_marginal_nll':p3_marginal,
        'p3_frame_nll':p3_frame,
        'p3_transition_nll':p3_edge,
        'b6_measurement_nll':b6_frame+b6_edge,
        'b6_frame_nll':b6_frame,
        'b6_transition_nll':b6_edge,
        'eq51_total':sum(eq.values()),
        'eq51_height':eq['height'].sum(),
        'eq51_pitch':eq['pitch'].sum(),
        'eq51_velocity':eq['velocity'].sum(),
    }
    return out,j

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--device',default='cuda:0'); ap.add_argument('--motions',type=int,default=32)
    ap.add_argument('--input-manifest',default='experiments/comprehensive_physical_failure_audit/results/posterior_corruption/manifest.json')
    ap.add_argument('--output',default='experiments/comprehensive_physical_failure_audit/results/gt_directional_landscape')
    args=ap.parse_args(); dev=torch.device(args.device)
    if dev.type!='cuda' or not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable; refusing CPU fallback')
    torch.cuda.set_device(dev); torch.set_num_threads(2)
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
    out=(ROOT/args.output).resolve(); out.mkdir(parents=True,exist_ok=True)
    diag=import_helper(ROOT/'experiments/comprehensive_physical_failure_audit/posterior_corruption_response.py','corruptions')
    field=import_helper(ROOT/'experiments/comprehensive_physical_failure_audit/contact_gradient_field.py','field_loader')
    panel=json.loads((ROOT/args.input_manifest).read_text())['panel'][:args.motions]
    m=np.load(DATA/'Mean.npy').astype(np.float32); sd=np.load(DATA/'Std.npy').astype(np.float32)
    mean=torch.as_tensor(m,device=dev); std=torch.as_tensor(sd,device=dev)
    dataset=Text2MotionDataset(m,sd,str(DATA/'val.txt'),'t2m',str(DATA/'new_joint_vecs'),str(DATA/'texts'),4,196,20,evaluation=False)
    by_key={k:i for i,k in enumerate(dataset.name_list)}
    clip_model,_=clip.load('ViT-B/32',device='cpu',jit=False); clip_model.to(dev).eval().requires_grad_(False)
    ae_saved=torch.load(AE_CKPT,map_location='cpu',weights_only=False); ae=AE_models['AE_Model'](input_width=67)
    ae.load_state_dict(ae_saved['ae'],strict=True); ae.to(dev).eval().requires_grad_(False)
    cond=P3PosteriorConditioner(P3_CKPT,P3_CONFIG,dev); p3=cond.posterior
    support=load_support_geometry(); b6=field.load_b6(dev,support)
    calibration=cond.calibration
    # Physical feature-group indices, in denormalized HumanML3D units.
    root=slice(0,4); left=torch.tensor([4+(j-1)*3+c for j in (7,10) for c in range(3)],device=dev)
    right=torch.tensor([4+(j-1)*3+c for j in (8,11) for c in range(3)],device=dev)
    feet=torch.cat((left,right)); nonfoot=torch.tensor([i for i in range(4,67) if i not in set(feet.tolist())],device=dev)
    metric_rows=[]
    for pi,item in enumerate(panel):
        if item['dataset_key'] not in by_key: raise RuntimeError(f"Panel key missing from validation loader: {item['dataset_key']}")
        random.seed(SEED+pi); caption,motion_np,length=dataset[by_key[item['dataset_key']]]
        if caption!=item['caption']: raise RuntimeError(f"Caption/crop mismatch for {item['dataset_key']}")
        n=int(length)//4*4
        if n!=int(item['length']): raise RuntimeError(f"Frame-length mismatch {item['dataset_key']}: {n} vs {item['length']}")
        x=torch.as_tensor(motion_np[None],device=dev,dtype=torch.float32); x[:,n:]=0
        with torch.no_grad():
            text=clip_model.encode_text(clip.tokenize([caption],truncate=True).to(dev)).float()
            z=ae.encode(x); decoded=ae.decode(z)
            if decoded.shape[1]==67: decoded=decoded.transpose(1,2)
            elif decoded.shape[-1]!=67: raise RuntimeError(f'Unexpected AE output {tuple(decoded.shape)}')
            decoded=decoded.float(); decoded[:,n:]=0
        for route,base in (('gt',x),('ae',decoded)):
            base_phys=(base*std[None,None]+mean[None,None])[0]
            j0=recover_from_ric(base_phys[None],22)
            ankle=torch.stack((j0[:,:,7],j0[:,:,8]),1).reshape(2,196,3)
            toe=torch.stack((j0[:,:,10],j0[:,:,11]),1).reshape(2,196,3)
            lens=torch.full((2,),n,device=dev,dtype=torch.long); sides=torch.tensor([0,1],device=dev)
            with torch.no_grad():
                qmu,qchol=p3.geometry_encoder(ankle,toe,lens,sides)
                geometry=qmu
                frame,edgeobs=p3.compatibility(ankle,toe,geometry,lens)
                init,edgeprior=p3.contact_prior(text.expand(2,-1),geometry,sides,196)
                gamma,xi=exact_edge_marginals(init,frame,edgeprior+edgeobs,lens)
                generator=torch.Generator(device=dev).manual_seed(SEED+pi)
                state=ffbs_sample(init,frame,edgeprior+edgeobs,lens,1,generator=generator)[0].reshape(1,2,196)
                geom12=geometry.reshape(1,12).detach()
                gamma=gamma.detach(); xi=xi.detach(); state=state.detach()
            xnorm=base
            for ci,condition in enumerate(CONDITIONS):
                xcondition=diag.apply_root_perturbation(xnorm,mean,std,condition,n)
                phys=(xcondition*std[None,None]+mean[None,None])[0].detach()
                delta=(phys-base_phys).detach()
                direction_norm=delta.norm().clamp_min(1e-12)
                results=[]; grad_map={}
                # Compute each fixed objective and its physical-feature gradient
                # at both the clean reference and the corrupted observation.
                for label,point in (('reference',base_phys),('corrupted',phys)):
                    leaf=point.detach().clone().requires_grad_(True)
                    values,jets=objective_values(leaf,geometry, state[0],gamma,xi,p3,b6,
                                                 torch.tensor([n],device=dev),calibration,text)
                    for name,value in values.items():
                        if name not in ('p3_measurement_nll','p3_marginal_nll','p3_frame_nll','p3_transition_nll',
                                        'b6_measurement_nll','b6_frame_nll','b6_transition_nll',
                                        'eq51_total','eq51_height','eq51_pitch','eq51_velocity'):
                            continue
                        grad=torch.autograd.grad(value,leaf,retain_graph=True)[0]
                        grad_map[(label,name)]=grad.detach()
                        directional=(grad*delta).sum()
                        norm=grad.norm().clamp_min(1e-12)
                        dotcos=directional/(norm*direction_norm)
                        groups={
                            'grad_root_heading_l2':grad[:n,0:1].norm(),
                            'grad_root_translation_l2':grad[:n,1:3].norm(),
                            'grad_root_height_l2':grad[:n,3:4].norm(),
                            'grad_contact_foot_features_l2':grad[:n].index_select(-1,feet).norm(),
                            'grad_noncontact_local_features_l2':grad[:n].index_select(-1,nonfoot).norm(),
                        }
                        result={'source_id':item['source_id'],'dataset_key':item['dataset_key'],'panel_index':pi,
                                'caption':caption,'length':n,'route':route,'condition':condition,'point':label,
                                'objective':name,'value':float(value.detach().cpu()),
                                'grad_l2':float(norm.cpu()),'directional_derivative_per_corruption_norm':float((directional/direction_norm).cpu()),
                                'grad_cosine_with_corruption':float(dotcos.cpu()),
                                'feature_corruption_l2':float(direction_norm.cpu()),
                                'feature_rmse_corruption':float((direction_norm/((n*67)**.5)).cpu())}
                        result.update({k:float(v.detach().cpu()) for k,v in groups.items()})
                        results.append(result)
                    del leaf
                ref={r['objective']:r for r in results if r['point']=='reference'}
                cor={r['objective']:r for r in results if r['point']=='corrupted'}
                # Exact finite objective difference and directional recovery sign.
                for name in values:
                    if name not in ('p3_measurement_nll','p3_marginal_nll','p3_frame_nll','p3_transition_nll',
                                    'b6_measurement_nll','b6_frame_nll','b6_transition_nll',
                                    'eq51_total','eq51_height','eq51_pitch','eq51_velocity'):
                        continue
                    row={
                        'source_id':item['source_id'],'dataset_key':item['dataset_key'],'panel_index':pi,
                        'caption':caption,'length':n,'route':route,'condition':condition,'objective':name,
                        'reference_value':ref[name]['value'],'corrupted_value':cor[name]['value'],
                        'finite_delta':cor[name]['value']-ref[name]['value'],
                        'dL_at_reference_along_corruption_per_norm':ref[name]['directional_derivative_per_corruption_norm'],
                        'negative_gradient_recovery_cosine_at_corruption':cor[name]['grad_cosine_with_corruption'],
                        'corrupted_gradient_directional_derivative_along_corruption_per_norm':cor[name]['directional_derivative_per_corruption_norm'],
                        'grad_l2_at_reference':ref[name]['grad_l2'],'grad_l2_at_corruption':cor[name]['grad_l2'],
                        'reference_root_heading_grad':ref[name]['grad_root_heading_l2'],
                        'corrupted_root_heading_grad':cor[name]['grad_root_heading_l2'],
                        'reference_root_translation_grad':ref[name]['grad_root_translation_l2'],
                        'corrupted_root_translation_grad':cor[name]['grad_root_translation_l2'],
                        'reference_contact_foot_grad':ref[name]['grad_contact_foot_features_l2'],
                        'corrupted_contact_foot_grad':cor[name]['grad_contact_foot_features_l2'],
                        'reference_noncontact_grad':ref[name]['grad_noncontact_local_features_l2'],
                        'corrupted_noncontact_grad':cor[name]['grad_noncontact_local_features_l2'],
                        'feature_corruption_l2':ref[name]['feature_corruption_l2'],
                        'feature_rmse_corruption':ref[name]['feature_rmse_corruption'],
                    }
                    if name in ('p3_measurement_nll','p3_marginal_nll','b6_measurement_nll','eq51_total','eq51_velocity'):
                        grad=grad_map[('corrupted',name)]
                        grad_norm=grad.norm().clamp_min(1e-12)
                        for fraction in (0.05,0.10):
                            candidate=phys-fraction*direction_norm*grad/grad_norm
                            with torch.no_grad():
                                candidate_values,_=objective_values(candidate,geometry,state[0],gamma,xi,p3,b6,
                                    torch.tensor([n],device=dev),calibration,text)
                            dnew=(candidate-base_phys).norm()
                            row[f'negative_gradient_{int(fraction*100)}pct_relative_distance'] = float((dnew/direction_norm).cpu())
                            row[f'negative_gradient_{int(fraction*100)}pct_origin_distance_reduction'] = float((1-(dnew/direction_norm)).cpu())
                            row[f'negative_gradient_{int(fraction*100)}pct_objective_delta_from_reference'] = float((candidate_values[name]-torch.tensor(ref[name]['value'],device=dev)).cpu())
                    metric_rows.append(row)
        print(f'{pi+1}/{len(panel)} {item["source_id"]}',flush=True)
    out.mkdir(parents=True,exist_ok=True); write_csv(out/'per_motion_directional_gradients.csv',metric_rows)
    manifest={'status':'complete','device':str(dev),'gpu':torch.cuda.get_device_name(dev),
        'n_sources':len(panel),'panel_source':'posterior_corruption manifest; HumanML3D validation only',
        'code_commit_at_run':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        'posterior':'P3 q_mu geometry with fixed baseline soft state marginals and one fixed FFBS path; held constant under corruption',
        'posterior_checkpoint':str(P3_CKPT),'posterior_checkpoint_sha256':cond.checkpoint_sha256,
        'ae_checkpoint':str(AE_CKPT),'ae_checkpoint_sha256':hashlib.sha256(AE_CKPT.read_bytes()).hexdigest(),
        'b6_checkpoint':str(B6_PATH),'b6_checkpoint_sha256':hashlib.sha256(B6_PATH.read_bytes()).hexdigest(),
        'normalization_mean_sha256':hashlib.sha256((DATA/'Mean.npy').read_bytes()).hexdigest(),
        'normalization_std_sha256':hashlib.sha256((DATA/'Std.npy').read_bytes()).hexdigest(),
        'objectives':['B6 fixed-posterior measurement NLL','P3 fixed-posterior expected measurement NLL','P3 exact state-marginalized measurement NLL at fixed baseline geometry','Eq51 total and height/pitch/velocity components'],
        'normalization':'all gradients are with respect to physical 67D motion features after exactly one denormalization; decode inputs/outputs use normalized AE space',
        'corruptions':CONDITIONS,'no_training':True,'test_partition_accessed':False,
        'limitations':['P3 q_mu geometry is a deterministic geometry representative, not a full posterior geometry integral.','B6 measurement NLL is evaluated under P3-derived geometry and posterior state marginals for matched geometry/path comparison, not B6-reinferred labels.','The path measures local alignment with a known rigid corruption direction; it is not a full generator objective or sampling intervention.','The P3 checkpoint inherits the documented source path-scoring bug ancestry.'],
        'finite_step_probe':'For P3/B6 full measurement NLL and Eq51 total/sticking-velocity components, apply a normalized negative-gradient step of 5% and 10% of corruption L2 norm, then measure distance to the known uncorrupted reference and objective change. This is an output-feature-space diagnostic, not latent/parameter training.'}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps({'status':'complete','n_rows':len(metric_rows),'output':str(out),'gpu':manifest['gpu']},indent=2))

if __name__=='__main__': main()
