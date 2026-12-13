#!/usr/bin/env python3
"""Score saved native generations with B6 and B6-independent trajectory metrics."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from experiments.root_detached_physical_supervision.objective import recover_from_ric_torch
from models.foot_contact.inference import load_model as load_b6_model, predict_contacts

FPS = 20.0


def smooth5(q):
    if len(q) < 5:
        return q.copy()
    half = 2
    left = np.stack([q[0] - (half-i) * (q[1]-q[0]) for i in range(half)])
    right = np.stack([q[-1] + (i+1) * (q[-1]-q[-2]) for i in range(half)])
    p = np.concatenate([left, q, right], axis=0)
    cs = np.concatenate([np.zeros((1, q.shape[1])), np.cumsum(p, axis=0)], axis=0)
    return (cs[5:] - cs[:-5]) / 5.0


def norm_stats(x):
    x = np.asarray(x, dtype=np.float64)
    return {"mean": float(np.mean(x)), "median": float(np.median(x)),
            "p90": float(np.quantile(x, .90)), "p99": float(np.quantile(x, .99))}


def motion_metrics(features, length, motion_id, b6):
    joints = recover_from_ric_torch(torch.from_numpy(features[:length])).detach().cpu().numpy()
    root = joints[:, 0]
    feet = joints[:, [7, 8, 10, 11]]
    root_v = np.diff(root[:, (0, 2)], axis=0) * FPS
    joint_v = np.diff(joints, axis=0) * FPS
    joint_a = np.diff(joints, n=2, axis=0) * FPS**2
    foot_v = np.diff(feet, axis=0) * FPS
    near = np.minimum(feet[:-1, :, 1], feet[1:, :, 1]) <= .05
    foot_speed = np.linalg.norm(foot_v[..., (0, 2)], axis=-1)
    q = feet[..., (0, 2)].reshape(length, 8)
    hf = q - smooth5(q)
    out = {
        "root_travel_m": float(np.linalg.norm(np.diff(root[:, (0, 2)], axis=0), axis=-1).sum()),
        "root_speed_m_s_mean": float(np.linalg.norm(root_v, axis=-1).mean()),
        "root_speed_m_s_p90": float(np.quantile(np.linalg.norm(root_v, axis=-1), .9)),
        "foot_joint_speed_m_s_mean": float(np.linalg.norm(foot_v, axis=-1).mean()),
        "foot_joint_speed_m_s_p90": float(np.quantile(np.linalg.norm(foot_v, axis=-1), .9)),
        "near_floor_foot_speed_m_s": float(foot_speed[near].mean()) if near.any() else None,
        "near_floor_foot_frame_fraction": float((feet[..., 1] <= .05).mean()),
        "foot_joint_penetration_below_5mm_fraction": float((feet[..., 1] < -.005).mean()),
        "high_frequency_foot_jitter_rms_m": float(np.sqrt(np.mean(np.sum(hf**2, axis=-1)))),
        "joint_speed_m_s_mean": float(np.linalg.norm(joint_v, axis=-1).mean()),
        "joint_speed_m_s_p90": float(np.quantile(np.linalg.norm(joint_v, axis=-1), .9)),
        "joint_acceleration_m_s2_mean": float(np.linalg.norm(joint_a, axis=-1).mean()),
        "joint_acceleration_m_s2_p90": float(np.quantile(np.linalg.norm(joint_a, axis=-1), .9)),
        "pose_amplitude_root_relative_rms_m": float(np.sqrt(np.mean((joints[:, 1:] - root[:, None])**2))),
    }
    key_seed = int(hashlib.sha256(motion_id.encode()).hexdigest()[:8], 16)
    pred = predict_contacts(joints, b6, geometry_samples=16, seed=key_seed)
    p = pred["state_probability"]  # [side,T,state], posterior-marginalized B6 probabilities
    stick_pad = p[:, :, 1] + p[:, :, 3]
    slide_pad = p[:, :, 2] + p[:, :, 4]
    stick_tip = p[:, :, 5]
    slide_tip = p[:, :, 6]
    grounded = p[:, :, 1:].sum(axis=-1)
    support_stick = np.stack([stick_pad, stick_tip], axis=-1)  # [side,T,support]
    support_slide = np.stack([slide_pad, slide_tip], axis=-1)
    # Proxy trajectories: ankle for pad/forefoot and toe joint for toe-tip.
    support_xyz = np.stack([joints[:, [7, 8]], joints[:, [10, 11]]], axis=2)  # [T,side,support,xyz]
    support_v = np.diff(support_xyz[..., (0, 2)], axis=0) * FPS
    speed = np.linalg.norm(support_v, axis=-1)
    weights = support_stick[:, :-1].transpose(1, 0, 2) * support_stick[:, 1:].transpose(1, 0, 2)
    out["b6_sticking_probability_mean"] = float(support_stick.mean())
    out["b6_sliding_probability_mean"] = float(support_slide.mean())
    out["b6_grounded_probability_mean"] = float(grounded.mean())
    out["b6_sticking_weighted_ankle_toe_proxy_speed_m_s"] = float((speed * weights).sum() / max(weights.sum(), 1e-12))
    # Report global root/relative cancellation over the B6 sticking posterior.
    vroot = np.diff(root[:, (0, 2)], axis=0) * FPS
    rel = support_xyz[:, :, :, (0, 2)] - root[:, None, None, (0, 2)]
    vrel = np.diff(rel, axis=0) * FPS
    vworld = support_v
    denom = np.linalg.norm(vroot[:, None, None], axis=-1) + np.linalg.norm(vrel, axis=-1) + 1e-8
    efficiency = (denom - np.linalg.norm(vworld, axis=-1)) / denom
    out["b6_sticking_weighted_root_foot_cancellation_efficiency"] = float((efficiency * weights).sum() / max(weights.sum(), 1e-12))
    out["b6_sticking_root_relative_velocity_cosine"] = float((np.sum(vroot[:, None, None] * vrel, axis=-1) * weights).sum() / max((np.linalg.norm(vroot[:, None, None], axis=-1) * np.linalg.norm(vrel, axis=-1) * weights).sum(), 1e-12))
    return out


def paired_bootstrap(rows_a, rows_b, metric, n_boot=4000, seed=801):
    values = [(a["motion_id"], float(a[metric]) - float(b[metric]))
              for a, b in zip(rows_a, rows_b)
              if a.get(metric) is not None and b.get(metric) is not None
              and np.isfinite(a[metric]) and np.isfinite(b[metric])]
    if not values:
        return None
    clusters = sorted({m for m, _ in values})
    by_id = {m: [d for mid, d in values if mid == m] for m in clusters}
    rng = np.random.default_rng(seed)
    boots = [np.mean([d for m in rng.choice(clusters, len(clusters), replace=True) for d in by_id[m]])
             for _ in range(n_boot)]
    ds = np.asarray([d for _, d in values])
    return {"mean_a_minus_b": float(ds.mean()), "median_a_minus_b": float(np.median(ds)),
            "ci95_cluster_bootstrap": np.percentile(boots, [2.5, 97.5]).tolist(),
            "n_motions": len(values), "n_clusters": len(clusters)}


def load_and_score(path, b6):
    z = np.load(path, allow_pickle=False)
    features, lengths = z["recorded_physical"], z["lengths"]
    rows = []
    for i, length in enumerate(lengths):
        row = {"panel_index": int(z["panel_indices"][i]), "motion_id": str(z["motion_ids"][i]),
               "motion_key": str(z["motion_keys"][i]), "category": str(z["categories"][i]),
               "length": int(length), "seed": int(z["generation_seed"])}
        row.update(motion_metrics(features[i], int(length), row["motion_id"], b6))
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("archives", nargs="+", type=Path)
    ap.add_argument("--b6-checkpoint", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    b6 = load_b6_model(args.device, checkpoint=args.b6_checkpoint).eval().requires_grad_(False)
    scored = {p.stem: load_and_score(p, b6) for p in args.archives}
    meta = {"panel_index", "motion_id", "motion_key", "category", "length", "seed"}
    keys = sorted(set.intersection(*(set(r) for rows in scored.values() for r in rows)) - meta)
    summary = {"archives": {}, "paired_contrasts": {}}
    for name, rows in scored.items():
        summary["archives"][name] = {k: norm_stats([r[k] for r in rows if r.get(k) is not None]) for k in keys}
    names = list(scored)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            # Pair only arrays with identical seed and panel size/order.
            def seed_of(n):
                for part in n.split("_"):
                    if part.startswith("seed"):
                        return part
                return None
            if seed_of(a) != seed_of(b):
                continue
            key = f"{a}_minus_{b}"
            summary["paired_contrasts"][key] = {}
            for metric in keys:
                summary["paired_contrasts"][key][metric] = paired_bootstrap(scored[a], scored[b], metric)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, rows in scored.items():
        out_csv = args.output / f"{name}_per_motion.csv"
        cols = sorted({k for r in rows for k in r})
        with out_csv.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=cols)
            writer.writeheader(); writer.writerows(rows)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
