#!/usr/bin/env python3
"""Small fixed-contact local derivative check on saved paired CFG branch tensors."""
from __future__ import annotations
import importlib.util, json, sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'experiments' / 'from_scratch' / 'diagnostics' / 'cfg_projected_guidance'
EVIDENCE = OUT / 'evidence'
AE_PATH = Path('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar')
B6_PATH = Path('/home/sogang/jaehoon/MARDM/models/foot_contact/checkpoints/humanml3d_best.pt')
UI_PATH = Path('/home/sogang/jaehoon/MARDM/private/physmard_source_review/unrestricted_support_height_inference.py')
FATCAT = '/disk4/jaehoon/physmard_recovery_closeout_20261203/fatcat_import/data/ssd0/jaehoon/physmard_b6_historical_replay_20261127/git_sources/afd61a4cd23ebefe4e0068048c6a0cdaeed8970f'
TEACHER = '/disk4/jaehoon/physmard_recovery_closeout_20261203/teacher_provenance'


def load_ui():
    spec = importlib.util.spec_from_file_location('cfg_projection_ui', UI_PATH)
    mod = importlib.util.module_from_spec(spec); sys.modules[spec.name] = mod; spec.loader.exec_module(mod)
    return mod


def main():
    torch.set_num_threads(4)
    if not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable in project environment')
    device = torch.device('cuda:0')
    sys.path.insert(0, str(ROOT)); sys.path.extend([FATCAT, TEACHER])
    from original_raw_B6_source.inference import load_model as load_b6_model
    from models.AE import AE_models
    from models.endpoint_reconstruction import (LEFT_ANKLE, LEFT_TOE, RIGHT_ANKLE, RIGHT_TOE,
        recover_from_ric_torch, support_point_positions_torch)
    from experiments.from_scratch.scripts.run_representation_diagnostic import recover_from_ric
    from experiments.from_scratch.scripts.run_phase8d_trajectory_analysis import infer_coherent_paths_and_points

    ui = load_ui(); cfg = ui.Config(name='cfg_projection_local', arm='unrestricted')
    b6 = load_b6_model('cuda:0', checkpoint=B6_PATH).eval(); b6.requires_grad_(False)
    ae = AE_models['AE_Model'](input_width=67)
    ae.load_state_dict(torch.load(AE_PATH, map_location='cpu', weights_only=False)['ae'])
    ae = ae.to(device).double().eval(); ae.requires_grad_(False)
    mean = torch.as_tensor(np.load('/disk4/jaehoon/HumanML3D/Mean.npy'), device=device, dtype=torch.float64)
    std = torch.as_tensor(np.load('/disk4/jaehoon/HumanML3D/Std.npy'), device=device, dtype=torch.float64)
    comp = np.load(EVIDENCE/'branch_latent_components.npz', allow_pickle=False)
    meta = json.loads(str(comp['metadata_json']))
    manifest = json.loads((EVIDENCE/'branch_decomposition_manifest.json').read_text())
    # C endpoint-velocity model, native generated context, last MAR pass, all
    # saved representative activities. This is deliberately a local preflight.
    idx = next(i for i,m in enumerate(meta) if m['model']=='C_VLB_physics' and
               m['context']=='generated_native_CFG4.5' and m['outer_pass']==18 and m['inner_reverse_index']==49)
    a,b = map(int, comp['offsets'][idx:idx+2])
    coords = comp['coords'][a:b].astype(np.int64)
    base = torch.as_tensor(comp['base_latents'][idx].astype(np.float32), device=device)
    mask = torch.as_tensor(comp['masks'][idx].astype(bool), device=device)
    zu = base.clone(); zc = base.clone()
    zu[coords[:,0],coords[:,1]] = torch.as_tensor(comp['x0_unconditional'][a:b].astype(np.float32), device=device)
    zc[coords[:,0],coords[:,1]] = torch.as_tensor(comp['x0_conditional'][a:b].astype(np.float32), device=device)
    d = zc-zu
    lengths = [int(r['frames']) for r in manifest['representative_rows']]
    rows=[]
    decomposition=[]
    for k, row in enumerate(manifest['representative_rows']):
        with torch.no_grad():
            clean = ae.decode(zc[k:k+1].double().permute(0,2,1))*std+mean
            joints = recover_from_ric(clean.detach().cpu().numpy()[0])
            st, lv, geom, _ = infer_coherent_paths_and_points(b6, ui, joints, cfg, seed=882000+k)
            pot = ui.foot_potentials(b6, joints, samples=1, seed=882000+k)
            levels = np.asarray(ui.candidate_levels(pot['mean_points'], cfg)[0], dtype=np.float32)
        # Preserve only coherent, same-level sticking support episodes. PAD is
        # active in states 1/3; toe-tip is active in state 5.
        height_specs=[]; tangent_specs=[]
        for side in range(2):
            for t in range(lengths[k]):
                s=int(st[side,t]); lm=1 if s in (1,3) else (2 if s==5 else None)
                if lm is not None: height_specs.append((side,lm,t,int(lv[side,t])))
            for t in range(lengths[k]-1):
                s0,s1=int(st[side,t]),int(st[side,t+1]); l0,l1=int(lv[side,t]),int(lv[side,t+1])
                lm0=1 if s0 in (1,3) else (2 if s0==5 else None)
                lm1=1 if s1 in (1,3) else (2 if s1==5 else None)
                if lm0 is not None and lm0==lm1 and l0==l1: tangent_specs.append((side,lm0,t))
        def residual_components(z):
            motion = ae.decode(z.permute(0,2,1)).float()*std+mean
            j = recover_from_ric_torch(motion)[0]
            gd=geom.to(device=device,dtype=j.dtype)
            pts=torch.stack([
                support_point_positions_torch(j[None,:,LEFT_ANKLE],j[None,:,LEFT_TOE],gd[0:1]).squeeze(0),
                support_point_positions_torch(j[None,:,RIGHT_ANKLE],j[None,:,RIGHT_TOE],gd[1:2]).squeeze(0)
            ],dim=1)
            h=torch.stack([pts[t,side,lm,1]-float(levels[level]) for side,lm,t,level in height_specs]) if height_specs else j.new_zeros((0,))
            v=torch.stack([torch.stack([pts[t+1,side,lm,0]-pts[t,side,lm,0],pts[t+1,side,lm,2]-pts[t,side,lm,2]]) for side,lm,t in tangent_specs]).reshape(-1) if tangent_specs else j.new_zeros((0,))
            # Both residual families use the same 2 cm scale. This is a local
            # diagnostic metric, not a calibrated likelihood or training loss.
            return h, v
        def residual(z):
            h,v=residual_components(z)
            return torch.cat([h/0.02, v/0.02])
        z0=zc[k:k+1].detach().double(); vec=d[k:k+1].detach().double()
        if residual(z0).numel()==0:
            rows.append({'motion_id':row['motion_id'],'activity':row['category'],'n_height':0,'n_tangent_pairs':0,'note':'no fixed sticking constraints'}); continue
        z0=z0.requires_grad_(True)
        r0=residual(z0); loss0=.5*torch.mean(r0*r0)
        grad,=torch.autograd.grad(loss0,z0,retain_graph=False)
        analytic_a=float((grad*vec).sum().detach().cpu())
        _,jv=torch.autograd.functional.jvp(residual,z0,vec,create_graph=False,strict=False)
        _,jv_forward=torch.func.jvp(residual,(z0,),(vec,))
        # Explicit small residual-by-latent Jacobian for a damped constraint
        # space decomposition. The residual dimension is at most a few dozen
        # for these short representative contact episodes.
        J=torch.autograd.functional.jacobian(residual,z0,create_graph=False,strict=False,vectorize=False).reshape(r0.numel(),-1)
        flat_d=vec.reshape(-1)
        jj=J@J.T
        damping=float((1e-4*torch.trace(jj)/max(1,jj.shape[0])).detach().cpu())
        rhs=J@flat_d
        u=torch.linalg.solve(jj+damping*torch.eye(jj.shape[0],device=device,dtype=jj.dtype),rhs)
        dnormal=J.T@u; dtangent=flat_d-dnormal
        residual_projected=J@dtangent
        coord_local=np.flatnonzero(coords[:,0]==k)
        xs=torch.as_tensor(comp['x0_conditional'][a:b][coord_local].astype(np.float64),device=device).reshape(-1)
        us=torch.as_tensor(comp['x0_unconditional'][a:b][coord_local].astype(np.float64),device=device).reshape(-1)
        dsel=xs-us
        apar=(torch.dot(dsel,xs)/(torch.dot(xs,xs)+1e-12))*xs
        aorth=dsel-apar
        apg_parallel=torch.zeros_like(flat_d);apg_orth=torch.zeros_like(flat_d)
        per_token=int(z0.shape[-1]);
        for ci,latent_coord in enumerate(coords[coord_local]):
            off=int(latent_coord[1])*per_token
            apg_parallel[off:off+per_token]=apar[ci*per_token:(ci+1)*per_token]
            apg_orth[off:off+per_token]=aorth[ci*per_token:(ci+1)*per_token]
        cosine=lambda x,y: float((torch.dot(x,y)/(torch.linalg.vector_norm(x)*torch.linalg.vector_norm(y)+1e-12)).detach().cpu())
        decomposition.append({'motion_id':row['motion_id'],'residual_dimension':int(J.shape[0]),'latent_dimension':int(J.shape[1]),'damping':damping,'linear_solve_relative_residual':float((torch.linalg.vector_norm((jj+damping*torch.eye(jj.shape[0],device=device,dtype=jj.dtype))@u-rhs)/(torch.linalg.vector_norm(rhs)+1e-12)).detach().cpu()),'normal_energy_fraction':float((torch.dot(dnormal,dnormal)/(torch.dot(flat_d,flat_d)+1e-12)).detach().cpu()),'tangent_energy_fraction':float((torch.dot(dtangent,dtangent)/(torch.dot(flat_d,flat_d)+1e-12)).detach().cpu()),'original_Jd_norm':float(torch.linalg.vector_norm(J@flat_d).detach().cpu()),'projected_Jd_norm':float(torch.linalg.vector_norm(residual_projected).detach().cpu()),'projected_to_original_Jd_ratio':float((torch.linalg.vector_norm(residual_projected)/(torch.linalg.vector_norm(J@flat_d)+1e-12)).detach().cpu()),'normal_vs_apg_parallel_cosine':cosine(dnormal,apg_parallel),'normal_vs_apg_orthogonal_cosine':cosine(dnormal,apg_orth),'apg_parallel_energy_fraction':float((torch.dot(apg_parallel,apg_parallel)/(torch.dot(flat_d,flat_d)+1e-12)).detach().cpu()),'apg_orthogonal_Jd_norm':float(torch.linalg.vector_norm(J@apg_orth).detach().cpu())})
        eps_rows=[]
        with torch.no_grad():
            for eps in (.005,.01,.02,.05):
                rp=residual(z0+eps*vec); rm=residual(z0-eps*vec)
                fd=(rp-rm)/(2*eps)
                lp=.5*torch.mean(rp*rp); lm=.5*torch.mean(rm*rm)
                af=float((lp-lm).cpu()/(2*eps)); bf=float((lp-2*loss0+lm).cpu()/(eps*eps))
                eps_rows.append({'epsilon_alpha':eps,'Jd_fd_norm':float(torch.linalg.vector_norm(fd).cpu()),'Jd_autograd_functional_norm':float(torch.linalg.vector_norm(jv).cpu()),'Jd_torch_func_norm':float(torch.linalg.vector_norm(jv_forward).cpu()),'Jd_fd_relative_error_vs_autograd_functional':float((torch.linalg.vector_norm(fd-jv)/(torch.linalg.vector_norm(jv)+1e-12)).cpu()),'Jd_fd_relative_error_vs_torch_func':float((torch.linalg.vector_norm(fd-jv_forward)/(torch.linalg.vector_norm(jv_forward)+1e-12)).cpu()),'JVP_implementations_relative_error':float((torch.linalg.vector_norm(jv-jv_forward)/(torch.linalg.vector_norm(jv_forward)+1e-12)).cpu()),'scalar_a_fd':af,'scalar_a_autodiff':analytic_a,'scalar_b_central_fd':bf,'loss_plus':float(lp.cpu()),'loss_minus':float(lm.cpu())})
            curve=[]
            for alpha in (-1.,-.5,-.1,-.01,0.,.01,.05,.1,.25,.5,1.,2.,3.5):
                hres,vres=residual_components(z0+alpha*vec)
                rr=torch.cat([hres/.02,vres/.02]); loss=.5*torch.mean(rr*rr)
                curve.append({'alpha':alpha,'loss':float(loss.cpu()),'residual_rms_scaled':float(torch.sqrt(torch.mean(rr*rr)).cpu()),'clearance_rms_m':float(torch.sqrt(torch.mean(hres*hres)).cpu()) if hres.numel() else None,'tangent_displacement_rms_m':float(torch.sqrt(torch.mean(vres*vres)).cpu()) if vres.numel() else None})
        curvature=float(eps_rows[-1]['scalar_b_central_fd'])
        rows.append({'motion_id':row['motion_id'],'activity':row['category'],'n_height':len(height_specs),'n_tangent_pairs':len(tangent_specs),'latent_direction_norm':float(torch.linalg.vector_norm(vec).cpu()),'base_residual_norm':float(torch.linalg.vector_norm(r0).detach().cpu()),'Jd_norm':float(torch.linalg.vector_norm(jv_forward).detach().cpu()),'directional_loss_derivative':analytic_a,'curvature_fd_alpha_0.05':curvature,'quadratic_prediction_alpha_3.5':float((loss0+3.5*analytic_a+.5*(3.5**2)*curvature).detach().cpu()),'actual_loss_curve':curve,'epsilon_sweep':eps_rows})
    result={'device':torch.cuda.get_device_name(0),'decoder_precision':'float64 evaluation of the frozen float32 AE weights to reduce finite-difference roundoff','checkpoint':'Arm C EMA 101k, sha256 f7588cb6ebe1879820527fd429b23c68e4f2435d52d421cd63435f5755eba706','context':'native generated context, MAR pass 18, inner reverse index 49 (timestep 0)','fixed_contact':'coherent B6 active sticking states from decoded conditional clean estimate; PAD states 1/3 and TOE_TIP state 5; same support levels and geometry held fixed for alpha perturbations','residual':'signed support clearance and sticking-point horizontal displacement; each divided by 0.02 m for exploratory local loss; this is not a calibrated likelihood','alpha_definition':'z(alpha)=z_c+alpha*(z_c-z_u); CFG scale w=1+alpha','finite_difference_alpha_steps':[.005,.01,.02,.05],'cases':rows,'damped_constraint_and_apg_decomposition':decomposition,'decomposition_method':'explicit Jacobian over active residual coordinates; damped normal solve (J J^T + lambda I) u = Jd; d_normal=J^T u; not exact nullspace projection','limitations':['four representative motions, one checkpoint, one late MAR/inner state','does not establish a population curvature distribution']}
    (OUT/'local_derivative_preflight.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'device':result['device'],'cases':len(rows),'Jd_norms':[r.get('Jd_norm') for r in rows]},indent=2))


if __name__=='__main__': main()
