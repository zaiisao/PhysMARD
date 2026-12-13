#!/usr/bin/env python3
"""Create paired, motion-cluster bootstrap summaries for the final RD evaluation."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def clustered_delta(a, b, keys, metrics, cluster_col="motion_id", seed=20261214, reps=10000):
    """Return mean(A-B) and percentile CI, resampling motion IDs with both seeds."""
    merge_keys = list(dict.fromkeys(keys + [cluster_col]))
    x = a[merge_keys + metrics].merge(b[merge_keys + metrics], on=merge_keys,
                                      suffixes=("_a", "_b"), validate="one_to_one")
    if len(x) == 0:
        raise ValueError("No paired rows")
    # Average repeated generation seeds within each source-motion cluster.
    if cluster_col not in x:
        raise ValueError(f"Missing bootstrap cluster column {cluster_col}")
    for m in metrics:
        x[f"delta_{m}"] = x[f"{m}_a"] - x[f"{m}_b"]
    per_cluster = x.groupby(cluster_col, sort=True)[[f"delta_{m}" for m in metrics]].mean().to_numpy()
    ids = list(x.groupby(cluster_col, sort=True).groups)
    rng = np.random.default_rng(seed)
    boot = np.empty((reps, len(metrics)), dtype=np.float64)
    for j in range(reps):
        ix = rng.integers(0, len(ids), size=len(ids))
        boot[j] = np.nanmean(per_cluster[ix], axis=0)
    means = np.nanmean(per_cluster, axis=0)
    lo, hi = np.nanquantile(boot, [0.025, 0.975], axis=0)
    return {m: {"mean_a_minus_b": float(v), "ci95_low": float(l), "ci95_high": float(h),
                "n_source_motion_clusters": len(ids), "n_paired_rows": len(x)}
            for m, v, l, h in zip(metrics, means, lo, hi)}


def load_panel(path):
    df = pd.read_csv(path)
    if "motion_id" not in df:
        raise ValueError(f"Expected motion_id column: {path}")
    return df


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--server-root", default="/disk4/jaehoon/MARDM/root_detached_physical_supervision")
    p.add_argument("--output", required=True)
    args = p.parse_args()
    root = Path(args.server_root)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    tags = {
        "init_ema": "step000000_ema_mardm",
        "final_raw": "step010000_mardm",
        "final_ema": "step010000_ema_mardm",
    }
    phys = {k: pd.concat([load_panel(root / "validation_10000" / f"{v}_seed{s}_n256_per_motion.csv")
                          for s in (712046, 712047)], ignore_index=True)
            for k, v in tags.items()}
    qual = {k: pd.concat([load_panel(root / "validation_10000_quality" / f"{v}_seed{s}_n256_quality_per_motion.csv")
                          .assign(seed=s) for s in (712046, 712047)], ignore_index=True)
            for k, v in tags.items()}
    rec = {}
    for checkpoint, stepdir in (("init_ema", "step000000"), ("final_raw", "step010000"), ("final_ema", "step010000")):
        prefix = "ema_mardm" if checkpoint != "final_raw" else "mardm"
        rec[checkpoint] = {}
        for condition in ("t0_partial", "t0_all", "t24_partial", "t24_all"):
            rec[checkpoint][condition] = pd.read_csv(root / "reconstruction_10000" / stepdir /
                                                     f"{prefix}_{condition}_per_motion.csv")
            if checkpoint == "final_ema" or checkpoint == "init_ema":
                rec[checkpoint][condition] = rec[checkpoint][condition].rename(columns={"motion_id": "motion_id"})

    phys_metrics = ["b6_sticking_weighted_ankle_toe_proxy_speed_m_s",
                    "b6_sticking_weighted_root_foot_cancellation_efficiency",
                    "high_frequency_foot_jitter_rms_m", "root_travel_m", "root_speed_m_s_mean",
                    "near_floor_foot_speed_m_s", "foot_joint_penetration_below_5mm_fraction",
                    "pose_amplitude_root_relative_rms_m", "joint_acceleration_m_s2_mean",
                    "b6_sticking_probability_mean"]
    quality_metrics = ["r_precision_top1", "r_precision_top2", "r_precision_top3",
                       "matching_distance", "clip_alignment"]
    rec_metrics = ["native_epsilon_loss", "joint_position_rmse_m", "root_position_rmse_m",
                   "foot_position_rmse_m", "upper_body_position_rmse_m",
                   "root_relative_foot_position_rmse_m", "joint_velocity_rmse_m_s",
                   "joint_acceleration_rmse_m_s2", "root_velocity_rmse_m_s",
                   "foot_velocity_rmse_m_s", "root_heading_mae_rad"]
    comparisons = {}
    for arm in ("final_raw", "final_ema"):
        comparisons[f"{arm}_minus_init_physical"] = clustered_delta(phys[arm], phys["init_ema"], ["panel_index", "seed"], phys_metrics)
        comparisons[f"{arm}_minus_init_quality"] = clustered_delta(qual[arm], qual["init_ema"], ["panel_index", "seed"], quality_metrics)
        for cond in ("t0_partial", "t0_all", "t24_partial", "t24_all"):
            comparisons[f"{arm}_minus_init_reconstruction_{cond}"] = clustered_delta(
                rec[arm][cond], rec["init_ema"][cond], ["motion_index"], rec_metrics)
    comparisons["final_raw_minus_final_ema_physical"] = clustered_delta(phys["final_raw"], phys["final_ema"], ["panel_index", "seed"], phys_metrics)
    comparisons["final_raw_minus_final_ema_quality"] = clustered_delta(qual["final_raw"], qual["final_ema"], ["panel_index", "seed"], quality_metrics)

    # Preserve every per-motion paired row used in the comparison.
    for name, frame in {**{f"physical_{k}": v for k, v in phys.items()},
                        **{f"quality_{k}": v for k, v in qual.items()},
                        **{f"reconstruction_{k}_{c}": v for k, d in rec.items() for c, v in d.items()}}.items():
        frame.to_csv(out / f"{name}_per_motion.csv", index=False)

    summary = {"panel": {"motions": 256, "seeds": [712046, 712047],
                          "bootstrap_unit": "motion_id, retaining both matched seeds within each cluster",
                          "bootstrap_replicates": 10000},
               "comparisons": comparisons,
               "quality_global_by_seed": json.loads((root / "validation_10000_quality" / "quality_summary.json").read_text()),
               "physical_global": json.loads((root / "validation_10000" / "summary.json").read_text()),
               "reconstruction_manifests": {
                   step: json.loads((root / "reconstruction_10000" / step / "manifest.json").read_text())
                   for step in ("step000000", "step010000")}}
    (out / "paired_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Wrote paired summaries and per-motion CSVs to {out}")


if __name__ == "__main__":
    main()
