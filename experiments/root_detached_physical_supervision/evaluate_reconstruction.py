#!/usr/bin/env python3
"""Paired held-out epsilon-prediction reconstruction evaluation at fixed masks/noise."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from models.AE import AE_models
from models.MARDM import MARDM_models
from experiments.root_detached_physical_supervision.objective import recover_from_ric_torch
from experiments.root_detached_physical_supervision.objective import sticking_velocity_nll
from models.foot_contact.inference import load_model as load_b6_model, sample_support_height_posterior


def load_inputs(config, panel_npz, device):
    data = np.load(panel_npz, allow_pickle=False)
    eval_mean = np.load("utils/eval_mean_std/t2m/eval_mean.npy").astype(np.float32)
    eval_std = np.load("utils/eval_mean_std/t2m/eval_std.npy").astype(np.float32)
    train_root = Path(config["dataset"]["root"]) / "HumanML3D"
    train_mean = np.load(train_root / "Mean.npy").astype(np.float32)
    train_std = np.load(train_root / "Std.npy").astype(np.float32)
    lengths = data["lengths"].astype(np.int64)
    physical = data["normalized_motions"].astype(np.float32) * eval_std + eval_mean
    train_norm = np.zeros_like(physical)
    for i, length in enumerate(lengths):
        train_norm[i, :length] = (physical[i, :length] - train_mean) / train_std
    return {
        "normalized": torch.as_tensor(train_norm, device=device),
        "physical": torch.as_tensor(physical, device=device),
        "lengths": lengths,
        "motion_ids": data["motion_ids"],
        "captions": data["captions"],
        "categories": data["categories"],
        "panel_indices": data["panel_indices"],
        "train_mean": torch.as_tensor(train_mean, device=device),
        "train_std": torch.as_tensor(train_std, device=device),
    }


def _yaw(features):
    r=features[:,0].detach().cpu().numpy(); a=np.zeros_like(r);a[1:]=r[:-1];return np.cumsum(a)

def _rotate_local(q, angle):
    """Apply the exact RIC local-to-world yaw rotation to [T,J,3] vectors."""
    c=np.cos(2*angle)[:,None];s=np.sin(2*angle)[:,None]
    out=(q.detach().cpu().numpy() if torch.is_tensor(q) else np.asarray(q)).copy()
    x,z=out[...,0].copy(),out[...,2].copy()
    out[...,0]=c*x-s*z;out[...,2]=s*x+c*z
    return out

def metrics_per_motion(pred, ref, length, eps_mse, supervision):
    pred = pred[:length]
    ref = ref[:length]
    jp = recover_from_ric_torch(pred).detach().cpu().numpy()
    jr = recover_from_ric_torch(ref).detach().cpu().numpy()
    d = jp - jr
    velp, velr = np.diff(jp, axis=0) * 20.0, np.diff(jr, axis=0) * 20.0
    accp, accr = np.diff(jp, n=2, axis=0) * 400.0, np.diff(jr, n=2, axis=0) * 400.0
    root_heading_pred = np.cumsum(np.r_[0.0, pred[:-1, 0].detach().cpu().numpy()])
    root_heading_ref = np.cumsum(np.r_[0.0, ref[:-1, 0].detach().cpu().numpy()])
    dh = np.arctan2(np.sin(root_heading_pred-root_heading_ref), np.cos(root_heading_pred-root_heading_ref))
    feet=np.asarray([7,8,10,11]); sides=np.asarray([0,1,0,1]); local_idx=feet-1
    qpred=pred[:,4:67].reshape(length,21,3)[:,local_idx].detach().cpu().numpy()
    qref=ref[:,4:67].reshape(length,21,3)[:,local_idx].detach().cpu().numpy()
    rp=_rotate_local(qpred,root_heading_pred); rr=_rotate_local(qref,root_heading_ref)
    limb_pos= _rotate_local(qpred-qref,root_heading_ref)
    head_pos=rp- _rotate_local(qref,root_heading_ref)
    interaction_pos= _rotate_local(qpred-qref,root_heading_pred)-limb_pos
    rel_world=jp[:,feet]-jp[:,0:1]-(jr[:,feet]-jr[:,0:1])
    root_err=jp[:,0]-jr[:,0]
    rel_vel= np.diff(jp[:,feet]-jp[:,0:1],axis=0)*20.0-np.diff(jr[:,feet]-jr[:,0:1],axis=0)*20.0
    root_vel=np.diff(jp[:,0],axis=0)*20.0-np.diff(jr[:,0],axis=0)*20.0
    # Exact discrete-time decomposition of relative world velocity error into
    # local-limb, heading, and interaction terms under the reference/ predicted yaw.
    dv_limb=np.diff(limb_pos,axis=0)*20.0
    dv_heading=np.diff(head_pos,axis=0)*20.0
    dv_inter=np.diff(interaction_pos,axis=0)*20.0
    world_foot_vel_err=velp[:,feet]-velr[:,feet]
    root_foot_cross_pos=float(np.mean(np.sum(root_err[:,None,:]*rel_world,axis=-1)))
    root_foot_cross_vel=float(np.mean(np.sum(root_vel[:,None,:]*rel_vel,axis=-1)))
    jpred_t=torch.as_tensor(jp,device=pred.device,dtype=pred.dtype)
    b6_nll,coverage=sticking_velocity_nll(jpred_t,supervision,length)
    states_value=supervision['contact_states']
    if torch.is_tensor(states_value):states_value=states_value.detach().cpu().numpy()
    sup_states=np.asarray(states_value)[:,:length]
    stick_mask=np.stack([np.isin(sup_states[s], [1,3,5]) for s in range(2)],axis=1) # [T,side]
    swing_mask=np.stack([sup_states[s]==0 for s in range(2)],axis=1)
    foot_side_pos=(jp[:,feet]-jr[:,feet])
    foot_side_vel=(velp[:,feet]-velr[:,feet])
    # Four foot joints -> [left ankle,right ankle,left toe,right toe]; state is side-shared.
    stick_joint_mask=np.tile(stick_mask,(1,2))
    swing_joint_mask=np.tile(swing_mask,(1,2))
    def rms(x):return float(np.sqrt(np.mean(np.square(x)))) if np.size(x) else float('nan')
    def energy(x):return float(np.mean(np.sum(np.square(x),axis=-1)))
    values={
        "native_epsilon_loss": float(eps_mse),
        "joint_position_rmse_m": float(np.sqrt(np.mean(d**2))),
        "root_position_rmse_m": float(np.sqrt(np.mean(d[:, 0]**2))),
        "foot_position_rmse_m": float(np.sqrt(np.mean(d[:, [7,8,10,11]]**2))),
        "upper_body_position_rmse_m": float(np.sqrt(np.mean(d[:, 12:22]**2))),
        "root_relative_foot_position_rmse_m": float(np.sqrt(np.mean(((jp[:, [7,8,10,11]]-jp[:,0:1])-(jr[:,[7,8,10,11]]-jr[:,0:1]))**2))),
        "joint_velocity_rmse_m_s": float(np.sqrt(np.mean((velp-velr)**2))),
        "joint_acceleration_rmse_m_s2": float(np.sqrt(np.mean((accp-accr)**2))),
        "root_velocity_rmse_m_s": float(np.sqrt(np.mean((velp[:,0]-velr[:,0])**2))),
        "foot_velocity_rmse_m_s": float(np.sqrt(np.mean((velp[:,[7,8,10,11]]-velr[:,[7,8,10,11]])**2))),
        "root_heading_mae_rad": float(np.mean(np.abs(dh))),
        "root_heading_velocity_rmse_rad_s":rms(np.diff(dh)*20.0),
        "b6_fixed_reference_sticking_nll_nats":float(b6_nll.detach().cpu()),
        "b6_fixed_reference_episodes":int(coverage['episodes']),
        "b6_fixed_reference_transitions":int(coverage['transitions']),
        "root_position_error_energy_m2":energy(root_err),
        "relative_world_foot_position_error_energy_m2":energy(rel_world),
        "world_foot_position_error_energy_m2":energy(jp[:,feet]-jr[:,feet]),
        "root_relative_position_cross_term_m2":float(energy(jp[:,feet]-jr[:,feet])-energy(root_err)-energy(rel_world)),
        "local_foot_position_error_energy_m2":energy(qpred-qref),
        "heading_component_position_error_energy_m2":energy(head_pos),
        "local_heading_interaction_position_energy_m2":energy(interaction_pos),
        "root_relative_local_foot_position_rmse_m":rms(qpred-qref),
        "limb_only_world_frame_foot_position_rmse_m":rms(limb_pos),
        "heading_only_foot_position_rmse_m":rms(head_pos),
        "position_limb_heading_cross_term_m2":float(energy(rel_world)-energy(limb_pos)-energy(head_pos)-energy(interaction_pos)),
        "root_velocity_error_energy_m2_s2":energy(root_vel),
        "relative_world_foot_velocity_error_energy_m2_s2":energy(rel_vel),
        "world_foot_velocity_error_energy_m2_s2":energy(world_foot_vel_err),
        "root_relative_velocity_cross_term_m2_s2":float(energy(world_foot_vel_err)-energy(root_vel)-energy(rel_vel)),
        "local_foot_velocity_error_energy_m2_s2":energy(np.diff(qpred-qref,axis=0)*20.0),
        "heading_component_velocity_error_energy_m2_s2":energy(dv_heading),
        "local_component_velocity_error_energy_m2_s2":energy(dv_limb),
        "interaction_velocity_error_energy_m2_s2":energy(dv_inter),
        "relative_velocity_limb_heading_cross_energy_m2_s2":float(energy(rel_vel)-energy(dv_limb)-energy(dv_heading)-energy(dv_inter)),
        "root_relative_local_foot_velocity_rmse_m_s":rms(np.diff(qpred-qref,axis=0)*20.0),
        "limb_only_world_frame_foot_velocity_rmse_m_s":rms(dv_limb),
        "heading_only_foot_velocity_rmse_m_s":rms(dv_heading),
        "position_sticking_foot_rmse_m":rms((jp[:,feet]-jr[:,feet])[stick_joint_mask]),
        "position_swinging_foot_rmse_m":rms((jp[:,feet]-jr[:,feet])[swing_joint_mask]),
        "velocity_sticking_foot_rmse_m_s":rms((velp[:,feet]-velr[:,feet])[stick_joint_mask[:-1]]),
        "velocity_swinging_foot_rmse_m_s":rms((velp[:,feet]-velr[:,feet])[swing_joint_mask[:-1]]),
        "root_relative_world_foot_position_cross_energy_m2":root_foot_cross_pos,
        "root_relative_world_foot_velocity_cross_energy_m2_s2":root_foot_cross_vel,
    }
    return values


@torch.no_grad()
def evaluate_one(model, ae, inputs, checkpoint, weight_key, timestep, mask_mode, batch_size, seed, supervision):
    model.load_state_dict(checkpoint[weight_key], strict=False)
    model.eval()
    rows = []
    total = len(inputs["lengths"])
    diffusion = model.DiffMLPs.train_diffusion
    for start in range(0, total, batch_size):
        end = min(start+batch_size, total)
        lengths_np = inputs["lengths"][start:end]
        lengths = torch.as_tensor(lengths_np // 4, device=inputs["normalized"].device, dtype=torch.long)
        target = ae.encode(inputs["normalized"][start:end]).permute(0,2,1)
        b, l, d = target.shape
        valid = torch.arange(l, device=target.device)[None] < lengths[:,None]
        case_seed = seed + start * 17 + timestep * 1009 + (0 if mask_mode == "partial" else 500_000)
        gen = torch.Generator(device=target.device).manual_seed(int(case_seed))
        if mask_mode == "all":
            mask = valid.clone()
        else:
            mask = torch.zeros_like(valid)
            for i, n in enumerate(lengths.tolist()):
                order = torch.randperm(n, generator=gen, device=target.device)
                mask[i, order[:max(1, n//2)]] = True
        model_input = torch.where(mask[...,None], model.mask_latent.view(1,1,-1), target)
        padding = ~valid
        cond = model.encode_text([str(x) for x in inputs["captions"][start:end]])
        token_cond = model(model_input, cond, padding, mask=mask)
        flat = mask.reshape(-1).nonzero(as_tuple=True)[0]
        selected_target = target.reshape(b*l,d).index_select(0, flat)
        condition_width = token_cond.shape[-1]
        selected_cond = token_cond.reshape(b*l,condition_width).index_select(0, flat)
        token_t = torch.full((len(flat),), int(timestep), device=target.device, dtype=torch.long)
        noise = torch.randn(selected_target.shape, generator=gen, device=target.device, dtype=target.dtype)
        result = diffusion.training_losses(model.DiffMLPs.net, selected_target, token_t,
                                           {"c": selected_cond}, noise=noise)
        pred_selected = result["pred_xstart"]
        raw_eps_loss = result["loss"]
        eps_loss = raw_eps_loss.mean(dim=-1) if raw_eps_loss.ndim > 1 else raw_eps_loss
        sequence_ids = torch.div(flat, l, rounding_mode="floor")
        loss_sum = torch.zeros((b,), device=target.device, dtype=eps_loss.dtype).index_add(0, sequence_ids, eps_loss)
        loss_count = torch.zeros((b,), device=target.device, dtype=eps_loss.dtype).index_add(
            0, sequence_ids, torch.ones_like(eps_loss)
        )
        eps_per_sequence = loss_sum / loss_count.clamp_min(1)
        predicted = target.reshape(b*l,d).clone()
        predicted.index_copy_(0, flat, pred_selected)
        predicted = predicted.reshape(b,l,d).permute(0,2,1)
        decoded = ae.decode(predicted)
        phys = decoded * inputs["train_std"] + inputs["train_mean"]
        for i in range(b):
            motion_index = start+i
            n = int(lengths_np[i])
            row = {
                "motion_index": motion_index,
                "motion_id": str(inputs["motion_ids"][motion_index]),
                "category": str(inputs["categories"][motion_index]),
                "length": n,
                "checkpoint": weight_key,
                "timestep": int(timestep),
                "mask_mode": mask_mode,
                "seed": int(seed),
            }
            row.update(metrics_per_motion(phys[i], inputs["physical"][motion_index], n,
                                          float(eps_per_sequence[i].item()),supervision[motion_index]))
            rows.append(row)
    return rows


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--config",type=Path,required=True)
    ap.add_argument("--checkpoint",type=Path,required=True)
    ap.add_argument("--reference",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--weight-keys",nargs="+",default=["ema_mardm"])
    ap.add_argument("--timesteps",nargs="+",type=int,default=[0,24])
    ap.add_argument("--mask-modes",nargs="+",default=["partial","all"])
    ap.add_argument("--seed",type=int,default=712046)
    ap.add_argument("--batch-size",type=int,default=8)
    ap.add_argument("--device",default="cuda:0")
    args=ap.parse_args()
    if not torch.cuda.is_available(): raise RuntimeError("CUDA unavailable; refusing silent CPU fallback")
    device=torch.device(args.device); torch.cuda.set_device(device)
    config=json.loads(args.config.read_text())
    inputs=load_inputs(config,args.reference,device)
    ckpt=torch.load(args.checkpoint,map_location="cpu",weights_only=False)
    ae_ckpt=torch.load(config["checkpoints"]["autoencoder"],map_location="cpu",weights_only=False)
    ae=AE_models["AE_Model"](input_width=67); ae.load_state_dict(ae_ckpt["ae"],strict=True); ae.to(device).eval().requires_grad_(False)
    b6_path=Path(config.get('checkpoints',{}).get('b6_contact','/home/sogang/jaehoon/MARDM/models/foot_contact/checkpoints/humanml3d_best.pt'))
    b6=load_b6_model(device,checkpoint=b6_path).eval()
    supervision=[]
    for i,n in enumerate(inputs['lengths']):
        ref_joints=recover_from_ric_torch(inputs['physical'][i:i+1,:int(n)]).squeeze(0).detach().cpu().numpy()
        with torch.random.fork_rng(devices=[device.index]):
            torch.manual_seed(int(args.seed)+i*7919)
            supervision.append(sample_support_height_posterior(ref_joints,b6))
    model=MARDM_models[config["model"]["name"]](ae_dim=ae.output_emb_width,cond_mode="text",use_kl=False,contact_conditioning=False).to(device)
    model.eval()
    args.output.mkdir(parents=True,exist_ok=True)
    manifest={"checkpoint":str(args.checkpoint),"reference":str(args.reference),"panel_count":len(inputs["lengths"]),"seed":args.seed,"timesteps":args.timesteps,"mask_modes":args.mask_modes,"results":[]}
    for wk in args.weight_keys:
        for t in args.timesteps:
            for mode in args.mask_modes:
                rows=evaluate_one(model,ae,inputs,ckpt,wk,t,mode,args.batch_size,args.seed,supervision)
                tag=f"{wk}_t{t}_{mode}"
                path=args.output/f"{tag}_per_motion.csv"
                with path.open("w",newline="") as f:
                    writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
                metrics=[k for k in rows[0] if k not in {"motion_index","motion_id","category","length","checkpoint","timestep","mask_mode","seed"}]
                manifest["results"].append({"tag":tag,"path":str(path),"means":{k:float(np.mean([r[k] for r in rows])) for k in metrics}})
                print(json.dumps(manifest["results"][-1]),flush=True)
    (args.output/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")


if __name__=="__main__": main()
