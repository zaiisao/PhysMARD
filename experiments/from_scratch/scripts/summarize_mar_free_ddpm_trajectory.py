#!/usr/bin/env python3
"""Aggregate saved per-motion MAR-free reverse-DDPM diagnostic traces."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "experiments/from_scratch/diagnostics/mar_free_physical_supervision/ddpm_trajectory"


def main():
    files = sorted(OUT.glob("motion_*.json"))
    records = [json.loads(p.read_text()) for p in files]
    if not records:
        raise SystemExit(f"No motion traces under {OUT}")
    grid = [0, 10, 20, 30, 40, 49]
    measures = {
        "mean_terminal_mask_grounded_speed_mps": "Grounded speed (m/s)",
        "low_frequency_speed_mps": "Low frequency drift (m/s)",
        "high_frequency_jitter_cm": "High frequency jitter (cm)",
        "joint_acceleration_mps2": "Joint acceleration (m/s²)",
    }
    summary = {
        "n_motions": len(records),
        "motion_ids": [r["motion_id"] for r in records],
        "categories": [r.get("category") for r in records],
        "device": sorted(set(r["device"] for r in records)),
        "trace_indices": grid,
        "trace_index_convention": "0 is timestep 49 (highest noise); 49 is timestep 0 (clean)",
        "fixed_contact_path_warning": "Terminal generated B6 state and region are held fixed over the reverse trajectory; this is exploratory and does not establish contact labels at intermediate estimates.",
        "metrics": {},
    }
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
    xx = np.arange(50)
    for ax, (key, label) in zip(axes.flat, measures.items()):
        matrix = np.asarray([[row[key] if row[key] is not None else np.nan for row in r["step_results"]] for r in records], dtype=float)
        mean = np.nanmean(matrix, axis=0)
        sd = np.nanstd(matrix, axis=0, ddof=1) if len(records) > 1 else np.zeros_like(mean)
        ax.plot(xx, mean, color="tab:blue", label="4 motion mean")
        ax.fill_between(xx, mean - sd, mean + sd, color="tab:blue", alpha=.18, label="±1 SD")
        for r, vals in zip(records, matrix):
            ax.plot(xx, vals, alpha=.5, linewidth=.8, label=r["motion_id"])
        ax.set_xlabel("DDPM call index (0: highest noise → 49: clean)")
        ax.set_ylabel(label)
        ax.grid(alpha=.25)
        ax.legend(fontsize=7, ncol=2)
        summary["metrics"][key] = {
            "mean_at_trace_indices": [float(np.nanmean(matrix[:, i])) for i in grid],
            "per_motion_at_trace_indices": {r["motion_id"]: [None if not np.isfinite(matrix[j, i]) else float(matrix[j, i]) for i in grid] for j, r in enumerate(records)},
        }
    fig.suptitle("Frozen Arm C EMA: MAR=1, CFG=1 reverse DDPM trajectory (n=4 exploratory)")
    fig.savefig(OUT / "progression_summary.png", dpi=180)
    (OUT / "progression_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
