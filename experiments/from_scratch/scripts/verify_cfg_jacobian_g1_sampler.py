#!/usr/bin/env python3
"""Replay the exact saved G1 denoiser states and verify x0/posterior means.

Inference only. Reads the mobile G1 tensors regenerated from the historical
matched-state archives and writes a compact JSON report outside the repo.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--device", default="cuda:2")
    args = ap.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; sampler parity replay must not fall back to CPU")
    device = torch.device(args.device)
    torch.set_num_threads(4)

    from experiments.from_scratch.scripts.run_cfg_scheduling_screen import load_model

    d = np.load(args.data, allow_pickle=False)
    captions = d["captions"].tolist()
    lengths = torch.as_tensor(d["lengths"].astype(np.int64) // 4, device=device)
    mask_np = d["selected_token_mask"].astype(bool)
    valid_np = d["valid_token_mask"].astype(bool)
    if not np.array_equal(mask_np, valid_np):
        raise AssertionError("G1 MAR=1 mask must select every valid token")
    mask = torch.as_tensor(mask_np, device=device)
    padding = ~torch.as_tensor(valid_np, device=device)
    reports = []
    arms = ("B_VLB", "C_VLB_physics")
    seeds = d["seeds"].tolist()
    reverses = d["reverse_indices"].tolist()

    for arm_index, arm in enumerate(arms):
        t0 = time.perf_counter()
        torch.cuda.reset_peak_memory_stats(device)
        model, checkpoint = load_model(arm, device)
        model.eval()
        context = torch.as_tensor(d["full_motion_latent_context"][arm_index], device=device)
        with torch.inference_mode():
            cond_vector = model.encode_text(captions)
            cond_full = model.forward(context, cond_vector, padding, mask=mask)
            uncond_full = model.forward(context, cond_vector, padding, force_mask=True, mask=mask)
            cond = cond_full[mask]
            uncond = uncond_full[mask]
            for si, seed in enumerate(seeds):
                for ri, reverse in enumerate(reverses):
                    xfull = torch.as_tensor(d["current_noisy_z_t"][arm_index, si, ri], device=device)
                    x = xfull[mask]
                    ti = 49 - int(reverse)
                    t = torch.full((x.shape[0],), ti, device=device, dtype=torch.long)
                    x0_cond = model.DiffMLPs.net(x, t, cond)
                    x0_uncond = model.DiffMLPs.net(x, t, uncond)
                    x2 = torch.cat((x, x), dim=0)
                    t2 = torch.cat((t, t), dim=0)
                    c2 = torch.cat((cond, uncond), dim=0)
                    x0_cfg2p75 = model.DiffMLPs.net.forward_with_cfg(
                        x2, t2, c2, cfg_scale=2.75, mar_index=0,
                        reverse_index=int(reverse), ddpm_steps=50,
                    )[: x.shape[0]]
                    a1 = float(model.DiffMLPs.gen_diffusion.posterior_mean_coef1[ti])
                    a2 = float(model.DiffMLPs.gen_diffusion.posterior_mean_coef2[ti])
                    mean_cond = a1 * x0_cond + a2 * x
                    mean_cfg = a1 * x0_cfg2p75 + a2 * x
                    ref_cond = torch.as_tensor(d["conditional_z0"][arm_index, si, ri], device=device)[mask]
                    ref_uncond = torch.as_tensor(d["unconditional_z0"][arm_index, si, ri], device=device)[mask]
                    ref_cfg = torch.as_tensor(d["guided_z0"][arm_index, si, ri], device=device)[mask]
                    ref_mean_cond = torch.as_tensor(d["posterior_mean_conditional"][arm_index, si, ri], device=device)[mask]
                    ref_mean_cfg = torch.as_tensor(d["posterior_mean_guided"][arm_index, si, ri], device=device)[mask]

                    def errs(pred, ref):
                        diff = (pred.float() - ref.float()).abs()
                        return {"max_abs": float(diff.max()), "rms": float(diff.square().mean().sqrt())}

                    reports.append({
                        "arm": arm, "seed": int(seed), "reverse_index": int(reverse),
                        "timestep": ti, "selected_tokens": int(x.shape[0]),
                        "posterior_mean_coef1": a1, "posterior_mean_coef2": a2,
                        "conditional_x0": errs(x0_cond, ref_cond),
                        "unconditional_x0": errs(x0_uncond, ref_uncond),
                        "guided_x0": errs(x0_cfg2p75, ref_cfg),
                        "conditional_posterior_mean": errs(mean_cond, ref_mean_cond),
                        "guided_posterior_mean": errs(mean_cfg, ref_mean_cfg),
                    })
        elapsed = time.perf_counter() - t0
        for row in reports:
            if row["arm"] == arm:
                row["arm_elapsed_seconds_including_load"] = elapsed
                row["peak_allocated_gpu_bytes"] = int(torch.cuda.max_memory_allocated(device))
        del model
        torch.cuda.empty_cache()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({
        "device": torch.cuda.get_device_name(device),
        "torch_version": torch.__version__,
        "input": str(args.data),
        "method": "Re-evaluate conditional/unconditional MAR logits and direct-z0 DDPM predictions at each captured noisy latent; compare x0 and posterior means.",
        "rows": reports,
    }, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"output": str(args.output), "n_rows": len(reports), "device": torch.cuda.get_device_name(device)}, indent=2))


if __name__ == "__main__":
    main()
