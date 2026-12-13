#!/usr/bin/env python3
"""Summarize the compact supplied local Gauss–Newton archive.

This is an audit of already exported numbers, not a parity reproduction.
Bootstrap resampling keeps all repeated observations from a motion together.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "diagnostics" / "cfg_jacobian_guidance"
SOURCE = ROOT / "source_archive" / "cfg_gn_results.json"
OUT = ROOT / "archive_reanalysis.json"


def summarize(rows, method, reference, metric, subset=None):
    chosen = [r for r in rows if subset is None or subset(r)]
    grouped = {}
    for r in chosen:
        grouped.setdefault(r["id"], []).append(
            float(r["methods"][method][metric]) - float(r["methods"][reference][metric])
        )
    values = np.asarray([np.mean(v) for v in grouped.values()], dtype=float)
    # Cluster bootstrap over the four source motions; inference is necessarily coarse.
    rng = np.random.default_rng(713)
    draws = rng.choice(values, (10000, len(values)), replace=True).mean(axis=1)
    return {"n_observations": len(chosen), "n_source_motions": len(values),
            "mean_delta": float(values.mean()),
            "source_motion_cluster_bootstrap_95": np.percentile(draws, [2.5, 97.5]).tolist(),
            "unit": "mm" if metric in ("stick", "near") else "archive_native_unit"}


def main():
    rows = json.loads(SOURCE.read_text())["rows"]
    result = {"source": str(SOURCE), "observations": len(rows),
              "reanalysis_note": "Descriptive reaggregation of supplied rows; no raw model/assets or independent parity run.",
              "comparisons": {}}
    for stage in (8, 24, 41):
        result["comparisons"][str(stage)] = {}
        subset = lambda r, stage=stage: r["reverse"] == stage
        for method in ("first_equal", "gn_0.1_equal", "gn_1_equal", "gn_10_equal", "gn_1_scale"):
            result["comparisons"][str(stage)][method] = {
                metric: summarize(rows, method, "native", metric, subset)
                for metric in ("stick", "near", "root_response", "relative_response", "joint_change", "acc_change")
            }
    OUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(OUT)


if __name__ == "__main__":
    main()
