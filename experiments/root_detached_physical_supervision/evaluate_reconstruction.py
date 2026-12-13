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


def metrics_per_motion(pred, ref, length, eps_mse):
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
    return {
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
    }


@torch.no_grad()
def evaluate_one(model, ae, inputs, checkpoint, weight_key, timestep, mask_mode, batch_size, seed):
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
                                          float(eps_per_sequence[i].item())))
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
    model=MARDM_models[config["model"]["name"]](ae_dim=ae.output_emb_width,cond_mode="text",use_kl=False,contact_conditioning=False).to(device)
    model.eval()
    args.output.mkdir(parents=True,exist_ok=True)
    manifest={"checkpoint":str(args.checkpoint),"reference":str(args.reference),"panel_count":len(inputs["lengths"]),"seed":args.seed,"timesteps":args.timesteps,"mask_modes":args.mask_modes,"results":[]}
    for wk in args.weight_keys:
        for t in args.timesteps:
            for mode in args.mask_modes:
                rows=evaluate_one(model,ae,inputs,ckpt,wk,t,mode,args.batch_size,args.seed)
                tag=f"{wk}_t{t}_{mode}"
                path=args.output/f"{tag}_per_motion.csv"
                with path.open("w",newline="") as f:
                    writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
                metrics=[k for k in rows[0] if k not in {"motion_index","motion_id","category","length","checkpoint","timestep","mask_mode","seed"}]
                manifest["results"].append({"tag":tag,"path":str(path),"means":{k:float(np.mean([r[k] for r in rows])) for k in metrics}})
                print(json.dumps(manifest["results"][-1]),flush=True)
    (args.output/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")


if __name__=="__main__": main()
