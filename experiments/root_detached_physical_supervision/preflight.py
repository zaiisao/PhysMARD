#!/usr/bin/env python3
"""Small actual-checkpoint verification and reversible one-step preflight."""
from __future__ import annotations

import argparse
import copy
import json
import pickle
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data._utils.collate import default_collate

from experiments.root_detached_physical_supervision.objective import (
    SIGMA_VELOCITY_SQ,
    recover_from_ric_root_detached,
    recover_from_ric_torch,
    sticking_velocity_nll,
    root_detached_objective,
)
from experiments.root_detached_physical_supervision.train import (
    build_reference_supervision,
    load_assets,
    read_config,
    seed_everything,
)


def capture_rng():
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "cpu": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all()}


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["cpu"])
    torch.cuda.set_rng_state_all(state["cuda"])


def total_norm(grads):
    return float(sum(g.detach().double().square().sum().item() for g in grads if g is not None) ** 0.5)


def gradient_alignment(g_ref_cpu, g_other, names):
    dot = nr = no = 0.0
    by_group = {}
    for name, a, b in zip(names, g_ref_cpu, g_other):
        if a is None or b is None:
            continue
        bc = b.detach().cpu().double()
        ac = a.double()
        d = float((ac * bc).sum())
        ra = float(ac.square().sum())
        rb = float(bc.square().sum())
        dot += d
        nr += ra
        no += rb
        group = "DiffMLPs" if name.startswith("DiffMLPs.") else (
            "MARTransformer" if name.startswith("MARTransformer.") else "input_conditioning"
        )
        row = by_group.setdefault(group, [0.0, 0.0, 0.0])
        row[0] += d
        row[1] += ra
        row[2] += rb
    groups = {k: {"cosine": v[0] / max((v[1] * v[2]) ** 0.5, 1e-30),
                  "reference_norm": v[1] ** 0.5, "other_norm": v[2] ** 0.5}
               for k, v in by_group.items()}
    return {"cosine": dot / max((nr * no) ** 0.5, 1e-30),
            "reference_norm": nr ** 0.5, "other_norm": no ** 0.5,
            "groups": groups}


def batch_physical_nll(joints, supervision, frame_lengths):
    values, count, transitions = [], 0, 0
    for i, length in enumerate(frame_lengths.tolist()):
        nll, coverage = sticking_velocity_nll(joints[i], supervision[i], int(length))
        values.append(nll)
        count += coverage["episodes"]
        transitions += coverage["transitions"]
    return torch.stack(values).mean(), {"episodes": count, "transitions": transitions}


def motion_metrics(joints, reference, frame_lengths):
    out = {"joint_xyz_rmse_m": [], "root_xyz_rmse_m": [], "feet_xyz_rmse_m": [],
           "upper_body_xyz_rmse_m": [], "root_path_length_m": [], "root_horizontal_speed_m_per_frame": []}
    foot_ids = [7, 8, 10, 11]
    upper_ids = [12, 13, 14, 15, 16, 17, 18, 19, 20, 21]
    for i, length in enumerate(frame_lengths.tolist()):
        n = int(length)
        error = joints[i, :n] - reference[i, :n]
        root = joints[i, :n, 0]
        out["joint_xyz_rmse_m"].append(float(error.square().mean().sqrt().item()))
        out["root_xyz_rmse_m"].append(float(error[:, 0].square().mean().sqrt().item()))
        out["feet_xyz_rmse_m"].append(float(error[:, foot_ids].square().mean().sqrt().item()))
        out["upper_body_xyz_rmse_m"].append(float(error[:, upper_ids].square().mean().sqrt().item()))
        out["root_path_length_m"].append(float((root[1:, (0, 2)] - root[:-1, (0, 2)]).norm(dim=-1).sum().item()))
        out["root_horizontal_speed_m_per_frame"].append(float((root[1:, (0, 2)] - root[:-1, (0, 2)]).norm(dim=-1).mean().item()))
    return {k: {"mean": float(np.mean(v)), "per_motion": v} for k, v in out.items()}


def get_gradient(loss, params):
    return torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)


def assess_batch(model, ae, motion, captions, frame_lengths, latents, mean, std, supervision):
    token_lengths = frame_lengths // 4
    loss, metrics = root_detached_objective(
        model, ae, latents, captions, token_lengths, mean, std,
        frame_lengths, supervision, lambda_phys=1.0, return_decoded=True,
    )
    data_loss = metrics["diffusion_loss"]
    phys_loss = metrics["physical_nll"]
    decoded = metrics["decoded_physical"]
    joints_r = metrics["predicted_joints"]
    joints_u = recover_from_ric_torch(decoded)
    phys_u, coverage = batch_physical_nll(joints_u, supervision, frame_lengths)
    if not torch.allclose(phys_loss, phys_u, rtol=1e-6, atol=1e-6):
        raise AssertionError(f"Detached and unrestricted forward likelihoods differ: {phys_loss.item()} vs {phys_u.item()}")

    params_named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    names, params = zip(*params_named)
    gd = get_gradient(data_loss, params)
    gd_cpu = [None if g is None else g.detach().cpu().clone() for g in gd]
    norm_data = total_norm(gd)
    del gd

    gr = get_gradient(phys_loss, params)
    norm_restricted = total_norm(gr)
    align_restricted = gradient_alignment(gd_cpu, gr, names)
    del gr
    gu = get_gradient(phys_u, params)
    norm_unrestricted = total_norm(gu)
    align_unrestricted = gradient_alignment(gd_cpu, gu, names)
    del gu, gd_cpu

    feature_grad_r = torch.autograd.grad(phys_loss, decoded, retain_graph=True)[0]
    feature_grad_u = torch.autograd.grad(phys_u, decoded, retain_graph=True)[0]
    root_norm_r = float(feature_grad_r[..., :4].norm().item())
    root_norm_u = float(feature_grad_u[..., :4].norm().item())
    local_ids = [4 + 3 * (j - 1) + c for j in (7, 8, 10, 11) for c in range(3)]
    local_norm_r = float(feature_grad_r[..., local_ids].norm().item())
    local_norm_u = float(feature_grad_u[..., local_ids].norm().item())
    ref_features = motion * std + mean
    ref_joints = recover_from_ric_torch(ref_features).detach()
    del feature_grad_r, feature_grad_u

    result = {
        "batch_size": len(captions),
        "frame_lengths": frame_lengths.detach().cpu().tolist(),
        "contact_coverage": coverage,
        "diffusion_loss_native": float(data_loss.item()),
        "physical_nll_forward": float(phys_loss.item()),
        "diffusion_gradient_norm": norm_data,
        "unrestricted_physical_gradient_norm": norm_unrestricted,
        "restricted_physical_gradient_norm": norm_restricted,
        "unrestricted_physical_to_diffusion_gradient_ratio": norm_unrestricted / max(norm_data, 1e-30),
        "restricted_physical_to_diffusion_gradient_ratio": norm_restricted / max(norm_data, 1e-30),
        "unrestricted_data_physical_alignment": align_unrestricted,
        "restricted_data_physical_alignment": align_restricted,
        "decoded_root_feature_gradient_norm_restricted": root_norm_r,
        "decoded_root_feature_gradient_norm_unrestricted": root_norm_u,
        "decoded_local_foot_feature_gradient_norm_restricted": local_norm_r,
        "decoded_local_foot_feature_gradient_norm_unrestricted": local_norm_u,
        "endpoint_timestep": 0,
        "training_schedule_timesteps": int(model.DiffMLPs.train_diffusion.num_timesteps),
        "endpoint_sampling_probability": 1.0,
        "endpoint_monte_carlo_weight": 1.0,
        "motion_metrics_before_step": motion_metrics(joints_r.detach(), ref_joints, frame_lengths),
        "root_detached_vs_unrestricted_forward_max_abs": float((joints_r.detach() - joints_u.detach()).abs().max().item()),
    }
    return loss, metrics, result, ref_joints


def reversible_update(model, ae, optimizer, motion, captions, frame_lengths, latents, mean, std,
                      supervision, lambda_phys, reference_joints):
    snapshot = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    initial_rng = capture_rng()
    initial_optimizer_state = copy.deepcopy(optimizer.state_dict())
    before_rng = capture_rng()
    loss0, m0 = root_detached_objective(
        model, ae, latents, captions, frame_lengths // 4, mean, std, frame_lengths,
        supervision, lambda_phys=lambda_phys, return_decoded=True,
    )
    pre_phys = float(m0["physical_nll"].item())
    pre_diff = float(m0["diffusion_loss"].item())
    pre_joints = m0["predicted_joints"].detach()
    optimizer.zero_grad(set_to_none=True)
    loss0.backward()
    optimizer.step()
    param_delta_sq = init_sq = 0.0
    by_group = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        init = snapshot[name].to(device=p.device, dtype=p.dtype)
        delta = p.detach() - init
        param_delta_sq += float(delta.float().square().sum())
        init_sq += float(init.float().square().sum())
        group = "DiffMLPs" if name.startswith("DiffMLPs.") else (
            "MARTransformer" if name.startswith("MARTransformer.") else "input_conditioning"
        )
        by_group[group] = by_group.get(group, 0.0) + float(delta.float().square().sum())

    restore_rng(before_rng)
    loss1, m1 = root_detached_objective(
        model, ae, latents, captions, frame_lengths // 4, mean, std, frame_lengths,
        supervision, lambda_phys=lambda_phys, return_decoded=True,
    )
    post_phys = float(m1["physical_nll"].item())
    post_diff = float(m1["diffusion_loss"].item())
    post_joints = m1["predicted_joints"].detach()
    result = {
        "lambda_phys": lambda_phys,
        "diffusion_loss_before_after": [pre_diff, post_diff],
        "physical_nll_before_after": [pre_phys, post_phys],
        "parameter_update_relative_rms": (param_delta_sq / max(init_sq, 1e-30)) ** 0.5,
        "parameter_update_relative_rms_by_group": {k: (v / max(init_sq, 1e-30)) ** 0.5 for k, v in by_group.items()},
        "decoded_motion_before_step": motion_metrics(pre_joints, reference_joints, frame_lengths),
        "decoded_motion_after_step": motion_metrics(post_joints, reference_joints, frame_lengths),
        "root_world_change_rms_m": float((post_joints[:, :, 0] - pre_joints[:, :, 0]).square().mean().sqrt().item()),
        "local_foot_world_change_rms_m": float((post_joints[:, :, [7, 8, 10, 11]] - pre_joints[:, :, [7, 8, 10, 11]]).square().mean().sqrt().item()),
    }
    del loss0, loss1, m0, m1

    model.load_state_dict(snapshot, strict=False)
    optimizer.load_state_dict(initial_optimizer_state)
    params_equal = all(torch.equal(model.state_dict()[k].detach().cpu(), v) for k, v in snapshot.items())
    optimizer_equal = optimizer.state_dict()["state"] == initial_optimizer_state["state"]
    restore_rng(initial_rng)
    rng_equal = (
        random.getstate() == initial_rng["python"]
        and pickle.dumps(np.random.get_state()) == pickle.dumps(initial_rng["numpy"])
        and torch.equal(torch.get_rng_state(), initial_rng["cpu"])
        and all(torch.equal(a, b) for a, b in zip(torch.cuda.get_rng_state_all(), initial_rng["cuda"]))
    )
    result["restoration"] = {
        "all_model_parameters_and_buffers_exact": params_equal,
        "optimizer_state_exact": optimizer_equal,
        "rng_state_exact": rng_equal,
    }
    if not (params_equal and optimizer_equal and rng_equal):
        raise RuntimeError(f"Reversible update restoration failed: {result['restoration']}")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--batch-size", type=int, default=2)
    args = parser.parse_args()
    config = read_config(args.config)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available in the authorized preflight environment")
    device = torch.device(config["device"])
    torch.cuda.set_device(device)
    seed_everything(config["seed"])
    dataset, ae, model, _ema, b6, mean, std = load_assets(config, device)
    model.train()
    optimizer_cfg = config["optimization"]
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=optimizer_cfg["learning_rate"], betas=tuple(optimizer_cfg["betas"]),
        eps=optimizer_cfg["epsilon"], weight_decay=optimizer_cfg["weight_decay"],
    )

    assess_rows = []
    trial_payload = None
    # Two short, deterministic batches keep this a small implementation check.
    for batch_no in range(2):
        items = [dataset[batch_no * args.batch_size + i] for i in range(args.batch_size)]
        captions, motion, frame_lengths = default_collate(items)
        motion = motion.to(device=device, dtype=torch.float32)
        frame_lengths = frame_lengths.to(device=device, dtype=torch.long)
        captions = list(captions)
        with torch.no_grad():
            latents = ae.encode(motion)
        supervision = build_reference_supervision(
            motion, frame_lengths, mean, std, b6, device, seed_base=99121 + batch_no * 1009,
        )

        # lambda=0 must reproduce native loss and gradients under the same RNG.
        rng = capture_rng()
        model.zero_grad(set_to_none=True)
        native = model.forward_loss(latents, captions, frame_lengths // 4)
        native.backward()
        native_grads = [None if p.grad is None else p.grad.detach().cpu().clone()
                        for p in model.parameters() if p.requires_grad]
        native_value = float(native.detach().item())
        model.zero_grad(set_to_none=True)
        restore_rng(rng)
        wrapped, zero_metrics = root_detached_objective(
            model, ae, latents, captions, frame_lengths // 4, mean, std,
            frame_lengths, supervision, lambda_phys=0.0,
        )
        wrapped.backward()
        wrapped_grads = [p.grad for p in model.parameters() if p.requires_grad]
        gradient_max_diff = max(
            (float((a - b.detach().cpu()).abs().max().item())
             for a, b in zip(native_grads, wrapped_grads) if a is not None and b is not None),
            default=0.0,
        )
        if native_value != float(wrapped.detach().item()) or gradient_max_diff != 0.0:
            raise AssertionError(f"lambda=0 mismatch: loss {native_value} vs {wrapped.item()}, grad max {gradient_max_diff}")
        model.zero_grad(set_to_none=True)
        del native, wrapped, native_grads, wrapped_grads, zero_metrics

        # Same decoded forward map; only its Jacobian differs by root detachment.
        loss, metrics, row, reference_joints = assess_batch(
            model, ae, motion, captions, frame_lengths, latents, mean, std, supervision,
        )
        if row["decoded_root_feature_gradient_norm_restricted"] != 0.0:
            raise AssertionError("Root feature gradient is not exactly zero")
        if row["decoded_local_foot_feature_gradient_norm_restricted"] <= 0.0:
            raise AssertionError("Restricted foot-feature gradient is zero")
        if row["root_detached_vs_unrestricted_forward_max_abs"] > 1e-6:
            raise AssertionError("Restricted and unrestricted forward joints differ")
        assess_rows.append(row)
        if batch_no == 0:
            trial_payload = (motion.detach(), captions, frame_lengths.detach(), latents.detach(), supervision, reference_joints)
        del loss, metrics
        model.zero_grad(set_to_none=True)

    ratios = [r["restricted_physical_to_diffusion_gradient_ratio"] for r in assess_rows
              if r["restricted_physical_to_diffusion_gradient_ratio"] > 0]
    if not ratios:
        raise RuntimeError("No nonzero restricted physical gradient in representative batches")
    target_ratio = 0.05
    raw_ratio_median = float(np.median(ratios))
    selected_lambda = target_ratio / raw_ratio_median
    motion, captions, lengths, latents, supervision, refj = trial_payload
    trial = reversible_update(
        model, ae, optimizer, motion, captions, lengths, latents, mean, std,
        supervision, selected_lambda, refj,
    )

    result = {
        "status": "passed",
        "device": torch.cuda.get_device_name(device),
        "torch_version": torch.__version__,
        "batch_size": args.batch_size,
        "endpoint_sigma_velocity_sq_m2_per_frame2": SIGMA_VELOCITY_SQ,
        "lambda_zero_exact_loss_and_gradient_match": True,
        "representative_batches": assess_rows,
        "lambda_selection": {
            "criterion": "median weighted restricted physical parameter-gradient norm equals 5% of native diffusion gradient norm",
            "target_ratio": target_ratio,
            "measured_unweighted_ratio_median": raw_ratio_median,
            "selected_lambda_phys": selected_lambda,
        },
        "reversible_actual_model_optimizer_update": trial,
    }
    output = Path(config["output_root"]) / "preflight.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"status": result["status"], "selected_lambda_phys": selected_lambda,
                      "restoration": trial["restoration"], "output": str(output)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
