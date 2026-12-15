#!/usr/bin/env python3
"""Evaluate a fixed-intent accept-or-fallback rule on saved latent-correction metrics.

No motions are regenerated. For each saved P0 output, retain the already decoded
trust-region correction only if it satisfies the recorded output constraints and
reduces fixed-plan support speed by at least five percent. Otherwise use baseline.
The five-percent threshold is a provisional engineering guard, not a learned
parameter. Because acceptance uses the supervised support-speed measure, that
measure is operational/in-sample; other metrics are independent guardrails.
"""
import argparse, csv, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "experiments/comprehensive_physical_failure_audit/results/oracle_support_ik/latent_trust_region_panel320"
THRESHOLD = 0.05
SEED = 2026121617
NBOOT = 10000


def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def clustered(values, rows, metric, plan="all"):
    chosen = [i for i, r in enumerate(rows) if plan == "all" or r["plan"] == plan]
    ids = sorted({rows[i]["motion_id"] for i in chosen})
    grouped = {m: [values[i] for i in chosen if rows[i]["motion_id"] == m] for m in ids}
    source_values = np.asarray([
        np.mean(x[np.isfinite(x)]) if np.isfinite(x).any() else np.nan
        for x in (np.asarray(grouped[m], dtype=float) for m in ids)
    ], dtype=float)
    source_values = source_values[np.isfinite(source_values)]
    if not len(source_values):
        return {"metric": metric, "plan": plan, "n_source_clusters": 0,
                "mean": float("nan"), "ci95_low": float("nan"), "ci95_high": float("nan")}
    rng = np.random.default_rng(SEED)
    draws = rng.integers(0, len(source_values), size=(NBOOT, len(source_values)))
    boot = np.mean(source_values[draws], axis=1)
    return {
        "metric": metric,
        "plan": plan,
        "n_source_clusters": len(source_values),
        "mean": float(np.nanmean(source_values)),
        "ci95_low": float(np.nanquantile(boot, .025)),
        "ci95_high": float(np.nanquantile(boot, .975)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=RESULTS)
    parser.add_argument("--output", type=Path, default=RESULTS)
    args = parser.parse_args()
    rows = read_csv(args.input / "per_motion_metrics.csv")
    alpha = np.asarray([float(r["alpha"]) for r in rows])
    reduction = np.asarray([float(r["support_speed_reduction_fraction"]) for r in rows])
    feasible = np.asarray([r["feasible"].lower() == "true" for r in rows])
    accepted = feasible & (alpha > 0) & (reduction >= THRESHOLD)
    delta_pairs = {
        "support_speed_delta_mps": ("support_speed_after_mps", "support_speed_before_mps"),
        "free_support_speed_delta_mps": ("free_support_speed_after_mps", "free_support_speed_before_mps"),
        "root_travel_delta_m": ("root_travel_after_m", "root_travel_before_m"),
        "swing_speed_delta_mps": ("swing_speed_after_mps", "swing_speed_before_mps"),
        "pose_amplitude_delta_m": ("pose_amplitude_after_m", "pose_amplitude_before_m"),
        "penetration_depth_delta_m": ("penetration_depth_after_m", "penetration_depth_before_m"),
        "penetration_frequency_delta": ("penetration_frequency_after", "penetration_frequency_before"),
        "sticking_height_abs_delta_m": ("sticking_height_abs_after_m", "sticking_height_abs_before_m"),
        "support_accel_rms_delta_mps2": ("support_accel_rms_after_mps2", "support_accel_rms_before_mps2"),
        "clip_delta": ("clip_after", "clip_before"),
        "matching_distance_delta": ("matching_distance_after", "matching_distance_before"),
        "root_rmse_m": ("root_rmse_m", None),
        "noncontact_rmse_m": ("noncontact_rmse_m", None),
    }
    per_motion = []
    for i, r in enumerate(rows):
        out = {
            "archive_index": r["archive_index"], "motion_id": r["motion_id"],
            "plan": r["plan"], "seed": r["seed"], "alpha_original": float(r["alpha"]),
            "original_reduction_fraction": reduction[i], "accepted": bool(accepted[i]),
            "accepted_rule": f"feasible AND alpha>0 AND fixed-path support-speed reduction >= {THRESHOLD:.0%}",
        }
        for metric, (after, before) in delta_pairs.items():
            delta = float(r[after]) if before is None else float(r[after]) - float(r[before])
            out[metric] = delta if accepted[i] else 0.0
        out["policy_support_reduction_fraction"] = reduction[i] if accepted[i] else 0.0
        # Distortion is zero on fallback and equals the selected correction otherwise.
        out["root_rmse_m"] = float(r["root_rmse_m"]) if accepted[i] else 0.0
        out["noncontact_rmse_m"] = float(r["noncontact_rmse_m"]) if accepted[i] else 0.0
        out["max_bone_change_m"] = float(r["max_bone_change_m"]) if accepted[i] else 0.0
        per_motion.append(out)
    metrics = [k for k in per_motion[0] if k.endswith("_delta_mps") or k.endswith("_delta_m") or k.endswith("_delta") or k in ("policy_support_reduction_fraction", "support_accel_rms_delta_mps2", "max_bone_change_m", "root_rmse_m", "noncontact_rmse_m")]
    stats = [clustered([float(r[k]) for r in per_motion], per_motion, k, plan)
             for plan in ("all", "natural", "shifted", "stick", "slide", "air")
             for k in metrics]
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "guarded_per_motion.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(per_motion[0]))
        writer.writeheader(); writer.writerows(per_motion)
    with (args.output / "guarded_source_bootstrap.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(stats[0]))
        writer.writeheader(); writer.writerows(stats)
    summary = {
        "status": "complete",
        "n_outputs": len(rows), "n_source_motions": len({r["motion_id"] for r in rows}),
        "n_plan_seed_cases": len(rows), "acceptance_threshold": THRESHOLD,
        "input": str(args.input / "per_motion_metrics.csv"),
        "threshold_provenance": "5% was already reported as a practical improvement count in the existing saved-panel report; this is a post-hoc accept-or-fallback replay, not an independently chosen threshold.",
        "accepted_count": int(accepted.sum()), "fallback_count": int((~accepted).sum()),
        "accepted_fraction": float(accepted.mean()),
        "accepted_by_plan": {p: int(sum(accepted[i] and r["plan"] == p for i, r in enumerate(rows))) for p in sorted({r["plan"] for r in rows})},
        "interpretation": "Support-speed gain is the operational selection measure and is not an independent validation metric. Other listed changes are paired guardrails. This is a saved-panel policy replay, not a second-panel confirmation.",
        "bootstrap": {"unit": "source motion ID", "paired": "all plans and both seeds stay together within source", "replicates": NBOOT, "seed": SEED},
    }
    (args.output / "guarded_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=True) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
