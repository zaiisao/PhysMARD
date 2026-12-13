#!/usr/bin/env python3
"""Generate and preserve paired native MARDM motions for a fixed dev panel."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from models.AE import AE_models
from models.MARDM import MARDM_models


def load_models(config, device):
    ae_ckpt = torch.load(config["checkpoints"]["autoencoder"], map_location="cpu", weights_only=False)
    ae = AE_models["AE_Model"](input_width=67)
    ae.load_state_dict(ae_ckpt["ae"], strict=True)
    ae.to(device).eval().requires_grad_(False)
    model = MARDM_models[config["model"]["name"]](
        ae_dim=ae.output_emb_width, cond_mode="text", use_kl=False,
        contact_conditioning=False,
    ).to(device)
    return ae, model


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--panel", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--weight-key", choices=["mardm", "ema_mardm"], default="ema_mardm")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--limit", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--cfg", type=float, default=4.5)
    parser.add_argument("--mar-iterations", type=int, default=18)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; this native generation script will not silently switch to CPU")
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    config = json.loads(args.config.read_text())
    panel_path = args.panel or Path(config["evaluation"]["panel_source"])
    panel = json.loads(panel_path.read_text())["items"][:args.limit]
    ae, model = load_models(config, device)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt[args.weight_key], strict=False)
    missing = [k for k in model.state_dict() if k not in ckpt[args.weight_key] and not k.startswith("clip_model.")]
    if missing:
        raise RuntimeError(f"Checkpoint missing non-CLIP keys: {missing[:8]}")
    model.eval()
    mean = torch.as_tensor(np.load(Path(config["dataset"]["root"]) / "HumanML3D" / "Mean.npy"), device=device)
    std = torch.as_tensor(np.load(Path(config["dataset"]["root"]) / "HumanML3D" / "Std.npy"), device=device)
    outputs = np.zeros((len(panel), 196, 67), dtype=np.float32)
    lengths = np.asarray([int(row["frames"]) for row in panel], dtype=np.int32)
    # One RNG stream per complete panel/seed, matching the established panel
    # evaluation convention; keep batch boundaries identical across arms.
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    for start in range(0, len(panel), args.batch_size):
        rows = panel[start:start + args.batch_size]
        caps = [r["caption"] for r in rows]
        frames = [int(r["frames"]) for r in rows]
        token_lengths = torch.tensor([f // 4 for f in frames], dtype=torch.long, device=device)
        with torch.no_grad():
            latent = model.generate(
                caps, token_lengths, timesteps=args.mar_iterations,
                cond_scale=args.cfg, temperature=1.0, hard_pseudo_reorder=False,
            )
            decoded = ae.decode(latent)
            physical = decoded * std + mean
        array = physical.float().cpu().numpy()
        for j, length in enumerate(frames):
            outputs[start + j, :length] = array[j, :length]
        print(json.dumps({"done": min(start + len(rows), len(panel)), "total": len(panel),
                          "panel_seed": args.seed}), flush=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    digest = sha256_file(args.checkpoint)
    out = args.output_dir / f"{args.checkpoint.stem}_{args.weight_key}_seed{args.seed}_n{len(panel)}.npz"
    np.savez_compressed(
        out,
        recorded_physical=outputs,
        lengths=lengths,
        captions=np.asarray([r["caption"] for r in panel]),
        motion_keys=np.asarray([r["motion_key"] for r in panel]),
        motion_ids=np.asarray([r["motion_id"] for r in panel]),
        panel_indices=np.asarray([r["panel_index"] for r in panel], dtype=np.int32),
        categories=np.asarray([r["category"] for r in panel]),
        generation_seed=np.asarray(args.seed, dtype=np.int64),
        checkpoint_sha256=np.asarray(digest),
        checkpoint_path=np.asarray(str(args.checkpoint)),
        weight_key=np.asarray(args.weight_key),
        cfg=np.asarray(args.cfg, dtype=np.float32),
        mar_iterations=np.asarray(args.mar_iterations, dtype=np.int32),
        fps=np.asarray(20, dtype=np.int32),
        normalization=np.asarray("AE output denormalized by HumanML3D train Mean.npy and Std.npy"),
    )
    print(json.dumps({"output": str(out), "sha256": sha256_file(out),
                      "shape": list(outputs.shape), "checkpoint_sha256": digest}, indent=2))


if __name__ == "__main__":
    main()
