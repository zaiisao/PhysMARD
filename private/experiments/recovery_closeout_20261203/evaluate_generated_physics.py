#!/usr/bin/env python3
"""Matched development-panel physical diagnostics for captured EMA generations.

This is an inference-only analysis. The four ankle/toe joint centers are retained as
historical proxies; B6 inferred heel/pad/tip points are reported separately and are
not claimed to be mesh surfaces.
"""
import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import torch

from models.foot_contact.inference import load_model
from models.foot_contact.source.geometry import FOOT_JOINTS
from models.foot_contact.source.model import (
    GEOMETRY_DIM, FootState, SUPPORT_POINT_BY_STATE, chain_marginals,
    foot_frame, flat_ankle_to_toe_angle, support_point_positions,
)
from utils.motion_process import recover_from_ric

FPS = 20.0
ARMS = ["xstart_48k_ema", "z0u_A_control", "z0u_B_r0.1", "z0u_C_r0.3", "z0u_D_r1.0"]
ARMS = ARMS + ["recorded_validation_reference"]
STATE_NAMES = [s.name.lower() for s in FootState]
STICK_STATES = {int(FootState.FLAT_STICKING), int(FootState.FOREFOOT_STICKING), int(FootState.TOE_TIP_STICKING)}
STATE_POINT = torch.tensor([int(SUPPORT_POINT_BY_STATE[s]) for s in FootState], dtype=torch.long)


def category(caption):
    s = caption.lower()
    if re.search(r"\b(danc\w*|waltz|salsa|ballet)\b", s): return "dancing"
    if re.search(r"\b(run\w*|jog\w*|sprint\w*)\b", s): return "running"
    if re.search(r"\b(jump\w*|leap\w*|hop\w*|skip\w*)\b", s): return "jumping"
    if re.search(r"\b(walk\w*|stroll\w*|march\w*)\b", s): return "walking"
    if re.search(r"\b(kick\w*|climb\w*|stairs?|crawl\w*|cartwheel|somersault|limp\w*|lift\w+ (?:his|her|their|one|a) foot)\b", s): return "deliberate_foot_lift"
    if re.search(r"\b(stand\w*|sit\w*|kneel\w*|remain\w* still|stay\w* still|stationary|wait\w*)\b", s): return "stationary"
    return "other"


def batch_contact(model, joints, lengths, seed, samples=32):
    """Batched equivalent of packaged B6 posterior geometry marginalization."""
    device = next(model.parameters()).device
    b, t = joints.shape[:2]
    ankles, toes, sides, foot_lengths = [], [], [], []
    for side_i, (_, (ankle_i, toe_i)) in enumerate(FOOT_JOINTS.items()):
        ankles.append(joints[:, :, ankle_i])
        toes.append(joints[:, :, toe_i])
        sides.extend([side_i] * b)
        foot_lengths.extend(lengths.tolist())
    ankle = torch.cat(ankles, dim=0).to(device)
    toe = torch.cat(toes, dim=0).to(device)
    lengths_t = torch.tensor(foot_lengths, dtype=torch.long, device=device)
    sides_t = torch.tensor(sides, dtype=torch.long, device=device)
    enc = model.encode(ankle, toe, lengths_t)
    generator = torch.Generator(device=device).manual_seed(int(seed))
    noise = torch.randn((samples, 2 * b, GEOMETRY_DIM), generator=generator,
                        device=device, dtype=ankle.dtype)
    geoms, _ = model.geometry_posterior.sample_and_kl(
        enc, model.geometry_mean[sides_t], model.geometry_cov[sides_t], noise)
    init, edge_prior = model.state_prior_log_potentials(lengths_t, t)
    aa = ankle.unsqueeze(0).expand(samples, -1, -1, -1).reshape(samples * 2 * b, t, 3)
    tt = toe.unsqueeze(0).expand(samples, -1, -1, -1).reshape(samples * 2 * b, t, 3)
    ll = lengths_t.unsqueeze(0).expand(samples, -1).reshape(-1)
    frame, emission_edge = model.foot_contact_emission(aa, tt, geoms.reshape(-1, GEOMETRY_DIM), ll)
    probs, _ = chain_marginals(
        init.unsqueeze(0).expand(samples, -1, -1).reshape(samples * 2 * b, -1),
        frame,
        edge_prior.unsqueeze(0).expand(samples, -1, -1, -1, -1).reshape(samples * 2 * b, t - 1, 7, 7) + emission_edge,
        ll,
    )
    probs = probs.reshape(samples, 2 * b, t, 7).mean(0)
    mean_geom = geoms.mean(0)
    points = support_point_positions(ankle, toe, mean_geom)
    _, _, _, angle = foot_frame(ankle, toe)
    flat_target = flat_ankle_to_toe_angle(mean_geom).reshape(-1, 1)
    return probs, points, angle.squeeze(-1), flat_target.squeeze(-1)


def contiguous_persistent_stick(states, valid, min_frames=4):
    out = np.zeros_like(valid, dtype=bool)
    for i in range(len(states)):
        row = states[i]
        n = int(valid[i].sum())
        start = 0
        while start < n:
            s = int(row[start]); end = start + 1
            if s in STICK_STATES:
                while end < n and int(row[end]) == s:
                    end += 1
                if end - start >= min_frames:
                    out[i, start:end] = True
            start = end
    return out


def true_run_lengths(mask):
    x=np.asarray(mask,dtype=bool); out=[]; i=0
    while i<len(x):
        if not x[i]: i+=1; continue
        j=i+1
        while j<len(x) and x[j]: j+=1
        out.append(j-i); i=j
    return out


def summarize_array(x):
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    if not len(x): return {"n": 0}
    return {"n": int(len(x)), "mean": float(x.mean()), "median": float(np.median(x)),
            "p95": float(np.percentile(x, 95)), "max": float(x.max())}


def load_generated(npz_path, eval_mean, eval_std, device):
    z = np.load(npz_path, allow_pickle=True)
    norm = z["normalized_motions"].astype(np.float32)
    lengths = z["lengths"].astype(np.int32)
    captions = [str(x) for x in z["captions"].tolist()]
    categories = [str(x) for x in z["categories"].tolist()] if "categories" in z else [category(c) for c in captions]
    motion = norm * eval_std[None, None, :] + eval_mean[None, None, :]
    joints = recover_from_ric(torch.from_numpy(motion).to(device), 22).cpu().numpy()
    return joints, lengths, captions, categories


def run_arm(arm, array_root, eval_mean, eval_std, teacher, device, batch_size, panel_size):
    array_path=(array_root/f'validation_reference_panel_{panel_size}.npz' if arm=='recorded_validation_reference'
                else array_root/arm/f'generated_dev_panel_{panel_size}.npz')
    joints, lengths, captions, categories = load_generated(array_path, eval_mean, eval_std, device)
    n, t = joints.shape[:2]
    if not (len(lengths) == len(captions) == n): raise ValueError(f"unaligned arrays in {arm}")
    # Preserve exact pairing across methods.
    ids = np.arange(n)
    batch_results = []
    b6_seconds = 0.0
    physical_metric_seconds = 0.0
    if torch.cuda.is_available(): torch.cuda.reset_peak_memory_stats(device)
    for st in range(0, n, batch_size):
        ix = ids[st:st + batch_size]
        J = torch.from_numpy(joints[ix]).to(device=device, dtype=torch.float32)
        L = lengths[ix]
        valid = torch.arange(t, device=device)[None, :] < torch.as_tensor(L, device=device)[:, None]
        if device.type == 'cuda': torch.cuda.synchronize(device)
        t_b6 = time.perf_counter()
        states_p, points, angles, flat_target = batch_contact(teacher, J, L, seed=95095 + st, samples=32)
        if device.type == 'cuda': torch.cuda.synchronize(device)
        b6_seconds += time.perf_counter() - t_b6
        t_phys = time.perf_counter()
        b = len(ix)
        # Original four joint-center penetration definition: HumanML3D joints 7,10,8,11 vs Y=0.
        ji = J[..., [7, 10, 8, 11], 1]
        mask4 = valid[..., None].expand_as(ji)
        h4 = ji[mask4]
        depth4 = torch.relu(-h4)
        # Two feet (left/right) × [heel,pad,tip] posterior geometry proxies.
        pts = points.reshape(2, b, t, 3, 3).permute(1, 0, 2, 3, 4)
        pr = states_p.reshape(2, b, t, 7).permute(1, 0, 2, 3)
        st_map = pr.argmax(-1)
        idx_state_point = STATE_POINT.to(device)[st_map]
        selected = pts.gather(3, idx_state_point[..., None, None].expand(-1, -1, -1, 1, 3)).squeeze(3)
        vmask = valid[:, None, :].expand(-1, 2, -1)
        contact = (st_map != 0) & vmask
        selected_h = pts[..., 1].gather(3, idx_state_point[..., None]).squeeze(-1)
        all_h = pts[..., 1]
        selected_depth = torch.relu(-selected_h)
        active_depth = selected_depth[contact]
        all_valid_h = all_h[vmask[..., None].expand_as(all_h)]
        all_depth = torch.relu(-all_valid_h)
        inactive_mask = vmask[..., None].expand_as(all_h).clone()
        inactive_mask.scatter_(3, idx_state_point[..., None], False)
        inactive_h = all_h[inactive_mask]
        # Contact probability (posterior mean), support height and pitch residuals.
        pcontact = 1.0 - pr[..., 0]
        per_state_heights = pts[..., 1].gather(3, STATE_POINT.to(device)[None, None, None, :].expand(b, 2, t, -1))
        abs_height_by_state = per_state_heights.abs()
        contact_pr = pr * vmask[..., None]
        contact_pr[..., 0] = 0
        contact_height_num = (abs_height_by_state * contact_pr).sum()
        contact_height_den = pcontact.sum()
        flat_prob = pr[..., 1] + pr[..., 2]
        nonflat_prob = pr[..., 3:].sum(dim=-1)
        pitch_err = torch.where(
            flat_prob > nonflat_prob,
            (angles.reshape(2, b, t).permute(1,0,2) - flat_target.reshape(2,b).permute(1,0)[:,:,None]).abs(),
            (angles.reshape(2, b, t).permute(1,0,2) - teacher.foot_contact_emission.pitch_mean).abs(),
        )
        pitch_weight = (1.0 - pr[..., 0]) * vmask
        # World-horizontal support-point speed. Persistent sticking is a run of the same MAP state >=4 frames.
        states_np = st_map.detach().cpu().numpy()
        valid_np = vmask.detach().cpu().numpy()
        pers = np.concatenate([contiguous_persistent_stick(states_np[:, side], valid_np[:, side])[:, None, :]
                               for side in range(2)], axis=1)
        vel = torch.zeros_like(selected)
        vel[:, :, 1:] = (selected[:, :, 1:] - selected[:, :, :-1]) * FPS
        speed = torch.linalg.vector_norm(vel[..., (0, 2)], dim=-1)
        same_state_prev = torch.zeros_like(contact)
        same_state_prev[:, :, 1:] = (st_map[:, :, 1:] == st_map[:, :, :-1])
        stick = torch.as_tensor(pers, device=device) & same_state_prev & vmask
        # Motion-wide root and four joint-center velocities and heights.
        root = J[..., 0, :]
        root_speed = torch.linalg.vector_norm((root[:, 1:, (0,2)] - root[:, :-1, (0,2)]) * FPS, dim=-1)
        root_vertical_speed = torch.abs(root[:, 1:, 1] - root[:, :-1, 1]) * FPS
        joint_speed = torch.linalg.vector_norm((J[:, 1:] - J[:, :-1]) * FPS, dim=-1)
        foot_pts = J[..., [7, 10, 8, 11], :]
        foot_speed = torch.linalg.vector_norm((foot_pts[:, 1:] - foot_pts[:, :-1]) * FPS, dim=-1)
        foot_h = foot_pts[..., 1]
        min_support_h = all_h.min(dim=-1).values
        near_floor = (min_support_h.abs() <= 0.05) & vmask
        clearance02 = (min_support_h > 0.02) & vmask
        clearance05 = (min_support_h > 0.05) & vmask
        # Store compact CPU observations for aggregation and caption-stratified stats.
        batch_results.append({
            "indices": ix, "lengths": L, "captions": [captions[k] for k in ix],
            "h4": h4.detach().cpu().numpy(), "depth4": depth4.detach().cpu().numpy(),
            "selected_h": selected_h[contact].detach().cpu().numpy(),
            "active_depth": active_depth.detach().cpu().numpy(),
            "inactive_h": inactive_h.detach().cpu().numpy(),
            "p_air": pr[...,0][vmask].detach().cpu().numpy(),
            "map_air": ((st_map == 0) & vmask)[vmask].detach().cpu().numpy(),
            "contact_height_num": contact_height_num.item(), "contact_height_den": contact_height_den.item(),
            "pitch_values": pitch_err[pitch_weight > 0].detach().cpu().numpy(),
            "pitch_weights": pitch_weight[pitch_weight > 0].detach().cpu().numpy(),
            "stick_speed": speed[stick].detach().cpu().numpy(),
            "stick_speed_all": speed[contact & same_state_prev].detach().cpu().numpy(),
            "root_speed": root_speed[(valid[:, 1:] & valid[:, :-1])].detach().cpu().numpy().reshape(-1),
            "root_vertical_speed": root_vertical_speed[(valid[:, 1:] & valid[:, :-1])].detach().cpu().numpy().reshape(-1),
            "joint_speed": joint_speed[(valid[:, 1:] & valid[:, :-1])[..., None].expand_as(joint_speed)].detach().cpu().numpy().reshape(-1),
            "foot_speed": foot_speed[(valid[:, 1:] & valid[:, :-1])[..., None].expand_as(foot_speed)].detach().cpu().numpy().reshape(-1),
            "foot_h": foot_h[valid[...,None].expand_as(foot_h)].detach().cpu().numpy(),
            "near_floor": near_floor[vmask].detach().cpu().numpy(),
            "clearance02": clearance02[vmask].detach().cpu().numpy(),
            "clearance05": clearance05[vmask].detach().cpu().numpy(),
            "state_hist": pr[vmask].detach().cpu().numpy(),
            "sequence_metrics": [
                {
                    "index": int(ix[k]),
                    "caption": captions[ix[k]],
                    "category": categories[ix[k]],
                    "length": int(L[k]),
                    "joint_pen_rate": float((ji[k, :int(L[k])] < -0.001).float().mean().item()),
                    "joint_pen_mean_mm": float(1000 * torch.relu(-ji[k, :int(L[k])]).mean().item()),
                    "airborne_posterior": float(pr[k, :, :int(L[k]), 0].mean().item()),
                    "airborne_map": float((st_map[k, :, :int(L[k])] == 0).float().mean().item()),
                    "airborne_interval_seconds_by_foot": [[v/FPS for v in true_run_lengths((st_map[k,side,:int(L[k])]==0).detach().cpu().numpy())] for side in range(2)],
                    "airborne_interval_mean_seconds": float(np.mean([v/FPS for side in range(2) for v in true_run_lengths((st_map[k,side,:int(L[k])]==0).detach().cpu().numpy())])) if any((st_map[k,side,:int(L[k])]==0).any().item() for side in range(2)) else 0.0,
                    "root_speed_ms": float(root_speed[k, :max(int(L[k])-1, 0)].mean().item()) if int(L[k]) > 1 else 0.0,
                    "root_path_length_m": float(root_speed[k, :max(int(L[k])-1, 0)].sum().item() / FPS) if int(L[k]) > 1 else 0.0,
                    "root_displacement_m": float(torch.linalg.vector_norm(root[k, int(L[k])-1, (0,2)] - root[k, 0, (0,2)]).item()) if int(L[k]) > 1 else 0.0,
                    "joint_displacement_rms_m": float(torch.linalg.vector_norm(J[k, :int(L[k])] - J[k, 0], dim=-1).mean().item()),
                    "foot_speed_ms": float(foot_speed[k, :max(int(L[k])-1, 0)].mean().item()) if int(L[k]) > 1 else 0.0,
                    "foot_height_p95_m": float(torch.quantile(foot_h[k, :int(L[k])].reshape(-1), .95).item()),
                    "foot_height_p99_m": float(torch.quantile(foot_h[k, :int(L[k])].reshape(-1), .99).item()),
                    "foot_height_max_m": float(foot_h[k, :int(L[k])].max().item()),
                    "root_vertical_displacement_m": float((root[k, :int(L[k]), 1].max()-root[k, :int(L[k]), 1].min()).item()),
                    "root_vertical_endpoint_displacement_m": float((root[k, int(L[k])-1, 1]-root[k, 0, 1]).item()),
                    "both_feet_airborne_fraction": float(((st_map[k,0,:int(L[k])]==0)&(st_map[k,1,:int(L[k])]==0)).float().mean().item()),
                    "both_feet_airborne_interval_seconds": [v/FPS for v in true_run_lengths(((st_map[k,0,:int(L[k])]==0)&(st_map[k,1,:int(L[k])]==0)).detach().cpu().numpy())],
                    "mean_contact_interval_seconds": float(np.mean([v/FPS for side in range(2) for v in true_run_lengths((st_map[k,side,:int(L[k])]!=0).detach().cpu().numpy())])) if any((st_map[k,side,:int(L[k])]!=0).any().item() for side in range(2)) else 0.0,
                    "near_floor": float(near_floor[k, :, :int(L[k])].float().mean().item()),
                    "clearance_20mm": float(clearance02[k, :, :int(L[k])].float().mean().item()),
                    "clearance_50mm": float(clearance05[k, :, :int(L[k])].float().mean().item()),
                } for k in range(b)
            ],
        })
        if device.type == 'cuda': torch.cuda.synchronize(device)
        physical_metric_seconds += time.perf_counter() - t_phys
    result=aggregate(arm, batch_results)
    result['profile']={"b6_inference_seconds_total":b6_seconds,"physical_metric_seconds_total":physical_metric_seconds,
        "b6_seconds_per_batch":b6_seconds/max(len(batch_results),1),"physical_metric_seconds_per_batch":physical_metric_seconds/max(len(batch_results),1),
        "gpu_peak_allocated_bytes":torch.cuda.max_memory_allocated(device) if device.type=='cuda' else None,
        "gpu_peak_reserved_bytes":torch.cuda.max_memory_reserved(device) if device.type=='cuda' else None}
    return result


def aggregate(arm, batches):
    captions=[]; all4=[]; all_depth4=[]; selected_h=[]; active_d=[]; inactive_h=[]; p_air=[]; map_air=[]
    pitch=[]; pitch_w=[]; stick=[]; stick_all=[]; root_s=[]; root_vs=[]; joint_s=[]; foot_s=[]; foot_h=[]; near=[]; c02=[]; c05=[]; state_hist=[]; lens=[]; seq_metrics=[]; ch_num=[]; ch_den=[]
    for b in batches:
        captions.extend(b['captions']); lens.extend(b['lengths'].tolist()); seq_metrics.extend(b['sequence_metrics']); ch_num.append(b['contact_height_num']); ch_den.append(b['contact_height_den'])
        all4.append(b['h4']); all_depth4.append(b['depth4']); selected_h.append(b['selected_h']); active_d.append(b['active_depth']); inactive_h.append(b['inactive_h']); p_air.append(b['p_air']); map_air.append(b['map_air']); pitch.append(b['pitch_values']); pitch_w.append(b['pitch_weights']); stick.append(b['stick_speed']); stick_all.append(b['stick_speed_all']); root_s.append(b['root_speed']); root_vs.append(b['root_vertical_speed']); joint_s.append(b['joint_speed']); foot_s.append(b['foot_speed']); foot_h.append(b['foot_h']); near.append(b['near_floor']); c02.append(b['clearance02']); c05.append(b['clearance05']); state_hist.append(b['state_hist'])
    cat=np.array([r['category'] for r in seq_metrics])
    h4=np.concatenate(all4); d4=np.concatenate(all_depth4); ah=np.concatenate(active_d); ih=np.concatenate(inactive_h); ph=np.concatenate(p_air); ma=np.concatenate(map_air); hv=np.concatenate(selected_h); rv=np.concatenate(root_s); fs=np.concatenate(foot_s); fh=np.concatenate(foot_h); nh=np.concatenate(near); c2=np.concatenate(c02); c5=np.concatenate(c05); sh=np.concatenate(state_hist)
    # Joint-center penetration depth uses valid 4 landmarks and floor Y=0.
    p_rate=float(np.mean(h4 < -0.001)); p_depth=np.maximum(-h4,0)
    # Match caption lengths and test panel against every arm.
    per_class={}
    for cname in sorted(set(cat)):
        rows=[r for r in seq_metrics if r['category']==cname]
        per_class[cname]={"n_sequences":len(rows), "mean_length_frames":float(np.mean([r['length'] for r in rows])),
          "joint_penetration_rate_over_1mm_mean_per_sequence":float(np.mean([r['joint_pen_rate'] for r in rows])),
          "joint_penetration_mean_depth_mm_mean_per_sequence":float(np.mean([r['joint_pen_mean_mm'] for r in rows])),
          "airborne_posterior_fraction_mean":float(np.mean([r['airborne_posterior'] for r in rows])),
          "airborne_map_fraction_mean":float(np.mean([r['airborne_map'] for r in rows])),
          "root_horizontal_speed_ms_mean_per_sequence":float(np.mean([r['root_speed_ms'] for r in rows])),
          "root_path_length_m_mean_per_sequence":float(np.mean([r['root_path_length_m'] for r in rows])),
          "root_displacement_m_mean_per_sequence":float(np.mean([r['root_displacement_m'] for r in rows])),
          "joint_displacement_rms_m_mean_per_sequence":float(np.mean([r['joint_displacement_rms_m'] for r in rows])),
          "foot_joint_speed_ms_mean_per_sequence":float(np.mean([r['foot_speed_ms'] for r in rows])),
          "foot_height_p95_m_mean_per_sequence":float(np.mean([r['foot_height_p95_m'] for r in rows])),
          "foot_height_p99_m_mean_per_sequence":float(np.mean([r['foot_height_p99_m'] for r in rows])),
          "foot_height_max_m_mean_per_sequence":float(np.mean([r['foot_height_max_m'] for r in rows])),
          "both_feet_airborne_fraction_mean":float(np.mean([r['both_feet_airborne_fraction'] for r in rows])),
          "mean_airborne_interval_seconds":float(np.mean([r['airborne_interval_mean_seconds'] for r in rows])),
          "mean_both_feet_airborne_interval_seconds":float(np.mean([np.mean(r['both_feet_airborne_interval_seconds']) if r['both_feet_airborne_interval_seconds'] else 0 for r in rows])),
          "mean_contact_interval_seconds":float(np.mean([r['mean_contact_interval_seconds'] for r in rows])),
          "root_vertical_displacement_m_mean":float(np.mean([r['root_vertical_displacement_m'] for r in rows])),
          "near_floor_fraction_mean":float(np.mean([r['near_floor'] for r in rows])),
          "support_clearance_over_20mm_fraction_mean":float(np.mean([r['clearance_20mm'] for r in rows])),
          "support_clearance_over_50mm_fraction_mean":float(np.mean([r['clearance_50mm'] for r in rows]))}
    result={"arm":arm,"n_sequences":len(captions),"n_frames":int(sum(lens)),"fps":FPS,
      "historical_joint_center_penetration":{"threshold_mm":1,"rate":p_rate,"mean_depth_mm":float(1000*p_depth.mean()),"max_depth_mm":float(1000*p_depth.max()),"rate_over_5mm":float(np.mean(h4 < -0.005)),"rate_over_10mm":float(np.mean(h4 < -0.010)),"rate_over_20mm":float(np.mean(h4 < -0.020))},
      "B6_inferred_plantar_proxy_not_mesh":{"active_landmark_penetration_rate_over_1mm":float(np.mean(ah < -0.001)) if len(ah) else None,"active_mean_depth_mm":float(1000*np.maximum(-ah,0).mean()) if len(ah) else None,"active_max_depth_mm":float(1000*np.maximum(-ah,0).max()) if len(ah) else None,"inactive_proxy_penetration_rate_over_1mm":float(np.mean(ih < -0.001)) if len(ih) else None,"active_support_height_abs_mean_mm":float(1000*np.mean(np.abs(hv))) if len(hv) else None,"near_floor_fraction_within_50mm":float(nh.mean()),"support_clearance_over_20mm_fraction":float(c2.mean()),"support_clearance_over_50mm_fraction":float(c5.mean())},
      "stance_and_air":{"airborne_posterior_mean":float(ph.mean()),"airborne_map_fraction":float(ma.mean()),"contact_height_abs_mm_teacher_weighted":float(1000*sum(ch_num)/max(sum(ch_den),1e-9)),"pitch_residual_rad_teacher_weighted_batch_mean":float(np.average(np.concatenate(pitch),weights=np.concatenate(pitch_w))) if sum(map(len,pitch_w)) else None,"persistent_stick_speed_mean_ms":float(np.mean(np.concatenate(stick))) if sum(map(len,stick)) else None,"persistent_stick_speed_p95_ms":float(np.percentile(np.concatenate(stick),95)) if sum(map(len,stick)) else None,"contact_support_speed_mean_ms":float(np.mean(np.concatenate(stick_all))) if sum(map(len,stick_all)) else None,"contact_support_speed_p95_ms":float(np.percentile(np.concatenate(stick_all),95)) if sum(map(len,stick_all)) else None,"contact_support_speed_over_0_15_ratio":float(np.mean(np.concatenate(stick_all) > 0.15)) if sum(map(len,stick_all)) else None,"state_fraction":{"airborne":float(sh[:,0].mean()),"contact":float(sh[:,1:].sum(axis=1).mean()),"flat_sticking":float(sh[:,1].mean()),"forefoot_sticking":float(sh[:,3].mean()),"toe_tip_sticking":float(sh[:,5].mean())}},
      "motion_distribution":{"root_horizontal_speed_ms":summarize_array(rv),"root_vertical_speed_ms":summarize_array(np.concatenate(root_vs)),"all_joint_speed_ms":summarize_array(np.concatenate(joint_s)),"foot_joint_speed_ms":summarize_array(fs),"ankle_toe_height_m":summarize_array(fh),
        "root_path_length_m_per_sequence":summarize_array([r['root_path_length_m'] for r in seq_metrics]),
        "root_displacement_m_per_sequence":summarize_array([r['root_displacement_m'] for r in seq_metrics]),
        "joint_displacement_rms_m_per_sequence":summarize_array([r['joint_displacement_rms_m'] for r in seq_metrics])},
      "caption_strata":per_class,
      "caption_category_counts":{k:int(np.sum(cat==k)) for k in sorted(set(cat))},
      "per_sequence":seq_metrics,
      "joint_center_penetration_depth_mm_distribution":{"mean":float(1000*p_depth.mean()),"median":float(1000*np.median(p_depth)),"p95":float(1000*np.percentile(p_depth,95)),"max":float(1000*p_depth.max())},
      "definitions":{"joint_foot_indices":[7,10,8,11],"floor_y_m":0,"active_state":"B6 packaged teacher MAP non-airborne state selects PAD or TOE_TIP proxy","proxy_warning":"Inferred landmarks from ankle/toe geometry; these are not anatomically verified surfaces or mesh collisions."}}
    return result


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--array-root',default='/disk3/jaehoon/physmard_recovery_closeout_20261203/evaluation_assets/dev_generated')
    ap.add_argument('--output',default=None)
    ap.add_argument('--device',default='cuda:0')
    ap.add_argument('--batch-size',type=int,default=16)
    ap.add_argument('--panel-size',type=int,default=256)
    ap.add_argument('--arms',nargs='*',default=ARMS)
    args=ap.parse_args()
    if args.output is None:
        args.output=f'/disk3/jaehoon/physmard_recovery_closeout_20261203/evaluation_assets/dev_physical_results_{args.panel_size}.json'
    device=torch.device(args.device)
    if device.type=='cuda' and not torch.cuda.is_available(): raise RuntimeError('Requested CUDA device is unavailable in this Python environment')
    import os
    os.environ['PYTHONPATH']='/tmp/physmard_validation_source_20261203'
    eval_mean=np.load('/tmp/physmard_validation_source_20261203/utils/eval_mean_std/t2m/eval_mean.npy').astype(np.float32)
    eval_std=np.load('/tmp/physmard_validation_source_20261203/utils/eval_mean_std/t2m/eval_std.npy').astype(np.float32)
    teacher=load_model(device,checkpoint='/home/sogang/jaehoon/MARDM/models/foot_contact/checkpoints/humanml3d_best.pt').eval()
    out=Path(args.output)
    prior_results={}
    if out.is_file():
        try: prior_results={r['arm']:r for r in json.loads(out.read_text()).get('results',[])}
        except Exception: prior_results={}
    results=[]
    reference=None
    for arm in args.arms:
        p=(Path(args.array_root)/f'validation_reference_panel_{args.panel_size}.npz'
           if arm=='recorded_validation_reference'
           else Path(args.array_root)/arm/f'generated_dev_panel_{args.panel_size}.npz')
        if not p.is_file(): print('PENDING',arm,p); continue
        z=np.load(p,allow_pickle=True)
        pair=(z['lengths'].astype(np.int32),z['captions'].astype(str))
        if reference is None: reference=pair
        elif not (np.array_equal(reference[0],pair[0]) and np.array_equal(reference[1],pair[1])):
            raise ValueError(f"prompt/length mismatch for {arm}; matched physical comparison is invalid")
        results.append(run_arm(arm,Path(args.array_root),eval_mean,eval_std,teacher,device,args.batch_size,args.panel_size))
        print('DONE',arm,results[-1]['n_sequences'])
    if results:
        merged={**prior_results,**{r['arm']:r for r in results}}
        out.parent.mkdir(parents=True,exist_ok=True); out.write_text(json.dumps({"teacher_sha256":"0a6b22e659561d07f07b567411ed4d7c8f5b5838a79bec23df3928c7e4ced16f","geometry_samples":32,"results":[merged[k] for k in ARMS if k in merged]},indent=2)+'\n')

if __name__=='__main__': main()
