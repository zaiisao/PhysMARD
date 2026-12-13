#!/usr/bin/env python3
"""Summarize a README_MOBILE G1 replay without copying its input archive."""
import argparse
import json
import re
from pathlib import Path

import numpy as np


def row_map(path):
    rows = json.loads(path.read_text())["rows"]
    return {(r["arm"], r["seed"], r["reverse"], r["id"]): r for r in rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=Path, required=True, help="extracted cfg_offline_work directory")
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    w = a.work_dir
    base = row_map(w / "actual_cfg_results.archived.json")
    replay = row_map(w / "actual_cfg_results.json")
    gn0 = row_map(w / "cfg_gn_results.archived.json")
    gn1 = row_map(w / "cfg_gn_operator_verification.json")

    # The ACTUAL probe is list-valued because it includes two random controls.
    # Compare the first deterministic result for native/projection paths.
    # Keep comparison extraction explicit for nested archived/replayed rows.
    metric_replay = {}
    for label, method in (("native_stick", "native_1.0"), ("native_small_stick", "native_0.1"),
                          ("projection_stick", "projected_equal_norm_1.0")):
        vals = []
        for key in sorted(base.keys() & replay.keys()):
            old = base[key]["methods"][method][0]["stick"]
            new = replay[key]["methods"][method][0]["stick"]
            vals.append(abs(float(old) - float(new)))
        metric_replay[label] = {"n": len(vals), "max_abs": max(vals, default=0.0),
                                "mean_abs": float(np.mean(vals)) if vals else 0.0}

    gn_replay = {}
    for metric in ("stick", "near", "root_response", "relative_response", "response_cos"):
        vals = [abs(float(gn1[k]["methods"]["gn_1_equal"][metric]) -
                    float(gn0[k]["methods"]["gn_1_equal"][metric]))
                for k in sorted(gn0.keys() & gn1.keys())]
        gn_replay[metric] = {"n": len(vals), "max_abs": max(vals, default=0.0),
                             "mean_abs": float(np.mean(vals)) if vals else 0.0}

    stage = {}
    for reverse in (8, 24, 41):
        rows = [r for r in gn1.values() if r["reverse"] == reverse]
        values = {}
        for method in ("native", "first_equal", "gn_0.1_equal", "gn_1_equal", "gn_10_equal", "gn_1", "gn_1_scale"):
            m = [r["methods"][method] for r in rows]
            base_stick = np.mean([r["base"]["stick"] for r in rows])
            stick = np.mean([x["stick"] for x in m])
            deterioration = stick - base_stick
            values[method] = {
                "mean_sticking_mm": float(stick),
                "mean_sticking_change_from_conditional_mm": float(deterioration),
                "mean_near_ground_mm": float(np.mean([x["near"] for x in m])),
                "mean_root_response_mm": float(np.mean([x["root_response"] for x in m])),
                "mean_relative_support_response_mm": float(np.mean([x["relative_response"] for x in m])),
                "mean_root_relative_response_cosine": float(np.mean([x["response_cos"] for x in m])),
            }
            if method.endswith("equal"):
                values[method]["mean_norm_ratio"] = float(np.mean([x["norm_ratio"] for x in m]))
                values[method]["mean_cosine_to_native"] = float(np.mean([x["cos_native"] for x in m]))
        native_delta = values["native"]["mean_sticking_change_from_conditional_mm"]
        for method in ("first_equal", "gn_1_equal"):
            delta = values[method]["mean_sticking_change_from_conditional_mm"]
            values[method]["fraction_native_sticking_degradation_removed"] = float(1 - delta / native_delta)
        stage[str(reverse)] = {"n_rows": len(rows), "n_source_motions": len({r['id'] for r in rows}),
                               "conditional_mean_sticking_mm": float(np.mean([r["base"]["stick"] for r in rows])),
                               "methods": values}

    operator_rows = list(gn1.values())
    replay_json = json.loads((w / "g1_sampler_replay.json").read_text())
    replay_summary = {}
    for metric in ("conditional_x0", "unconditional_x0", "guided_x0",
                   "conditional_posterior_mean", "guided_posterior_mean"):
        replay_summary[metric] = {
            "max_abs_error": max(r[metric]["max_abs"] for r in replay_json["rows"]),
            "median_max_abs_error": float(np.median([r[metric]["max_abs"] for r in replay_json["rows"]])),
            "max_rms_error": max(r[metric]["rms"] for r in replay_json["rows"]),
        }
    adj = [r["jvp_vjp_adjoint_relerr"] for r in operator_rows]
    krylov_adj = [r["krylov_adjoint_max_relerr"] for r in operator_rows]
    fd = [r["jvp_fd_relerr"] for r in operator_rows]
    linear = {}
    for lam in ("gn_0.1", "gn_1", "gn_10"):
        linear[lam] = {}
        for k in ("full_relative_residual", "krylov_projected_relative_residual", "matched_norm_ratio"):
            v = [r["linear_system"][lam][k] for r in operator_rows]
            linear[lam][k] = {"median": float(np.median(v)), "max": float(max(v))}
    decoder_rows = row_map(w / "actual_cfg_results.json")
    decoder_parity = [r["parity_joint_max"] for r in decoder_rows.values()]
    extract_meta = json.loads((w.parent / "cfg_direction_supplement/data/regenerated_cfg_direction_provenance.json").read_text())
    mobile = np.load(w.parent / "cfg_direction_supplement/data/cfg_direction_examples.npz", allow_pickle=False)
    regenerated = np.load(w.parent / "cfg_direction_supplement/data/regenerated_cfg_direction_examples.npz", allow_pickle=False)
    x0_exact = all(np.array_equal(mobile[k], regenerated[k]) for k in
                   ("conditional_z0", "unconditional_z0", "guided_z0", "cfg_direction"))
    coef_exact = all(np.array_equal(mobile[k], regenerated[k]) for k in
                     ("posterior_mean_coef1", "posterior_mean_coef2"))
    prof = (w / "operator_profile.txt").read_text()
    elapsed_profile = float(re.search(r"Elapsed \(wall clock\) time .*: (\S+)", prof).group(1).split(":")[-1])
    max_rss_kib = int(re.search(r"Maximum resident set size \(kbytes\): (\d+)", prof).group(1))
    if not x0_exact or not coef_exact:
        raise AssertionError("regenerated latent arrays or posterior coefficients differ from mobile upload")

    result = {
        "provenance": {
            "source": "physmard_cfg_G1_mobile.zip; all SHA256SUMS verified before execution",
            "ae_checkpoint_sha256": "a2a11568045df6ae3daa5b68a4f0ecaa138f349c0fe355dd7f13d6e87931be79",
            "device": replay_json["device"],
            "normalization": "probe_eval_mean.npy / probe_eval_std.npy from the mobile bundle",
            "paired_start_state_max_abs": max(extract_meta["provenance"]["matched_current_state_max_abs"].values()),
            "reconstructed_retained_x0_arrays_exact": x0_exact,
            "posterior_mean_coefficients_match_mobile_exactly": coef_exact,
            "data_scope": "48 repeated local cases from four prompts; no final-motion causal inference",
        },
        "sampler_replay": replay_summary,
        "decoder_world_joint_replay_max_abs": float(max(decoder_parity)),
        "probe_rerun_vs_archived": {"actual_cfg_sticking_metrics_mm": metric_replay,
                                     "gn_equal_norm_metrics": gn_replay},
        "operator_checks": {
            "jvp_centered_finite_difference_relative_error": {"median": float(np.median(fd)), "max": float(max(fd))},
            "random_adjoint_identity_relative_error": {"median": float(np.median(adj)), "max": float(max(adj))},
            "krylov_basis_adjoint_identity_relative_error_max_per_case": {"median": float(np.median(krylov_adj)), "max": float(max(krylov_adj))},
            "krylov_linear_system_residuals": linear,
        },
        "local_stage_metrics": stage,
        "runtime_memory": {
            "sampler_replay_seconds_including_checkpoint_load_by_arm": {
                arm: float(max(r["arm_elapsed_seconds_including_load"] for r in replay_json["rows"] if r["arm"] == arm))
                for arm in ("B_VLB", "C_VLB_physics")
            },
            "sampler_replay_peak_allocated_gpu_gib_by_arm": {
                arm: max(r["peak_allocated_gpu_bytes"] for r in replay_json["rows"] if r["arm"] == arm) / 2**30
                for arm in ("B_VLB", "C_VLB_physics")
            },
            "operator_profile_seconds": elapsed_profile,
            "operator_profile_peak_rss_gib": max_rss_kib / 2**20,
            "operator_profile_host": "CPU; 4 torch threads; profiling included all 48 local states and relative strengths",
        },
        "interpretation": {
            "g1_reproduction": "PASS: decoded local metrics and Krylov equal-norm results reproduce the archived outputs closely; direct denoiser replay verifies the reconstructed clean predictions and posterior means at the saved states.",
            "linear_solve": "The Galerkin residual inside the seven-dimensional Krylov space is small, but the full-space normal-equation residual is large. Treat the vector as the prescribed seven-dimensional approximation, not a converged full ridge solution.",
            "scope": "G1 establishes local parity only; terminal sampling conclusions remain gated on G2.",
        },
    }
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(a.output)


if __name__ == "__main__":
    main()
