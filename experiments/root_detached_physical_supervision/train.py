#!/usr/bin/env python3
"""Train the single root-detached B6 arm from the original MARDM EMA."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data._utils.collate import default_collate

from models.AE import AE_models
from models.MARDM import MARDM_models
from models.foot_contact.inference import load_model as load_b6_model, sample_support_height_posterior
from utils.datasets import Text2MotionDataset
from utils.train_utils import update_ema
from experiments.root_detached_physical_supervision.objective import (
    recover_from_ric_torch,
    root_detached_objective,
)


def read_config(path: Path) -> dict:
    return json.loads(path.read_text())


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


class StatefulBatcher:
    """Deterministic shuffled, drop-last batches with resumable cursor/order."""
    def __init__(self, dataset, batch_size: int, seed: int):
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.generator = torch.Generator(device="cpu").manual_seed(int(seed))
        self.epoch = 0
        self.order = torch.randperm(len(dataset), generator=self.generator).tolist()
        self.cursor = 0

    def next(self):
        if self.cursor + self.batch_size > len(self.order):
            self.epoch += 1
            self.order = torch.randperm(len(self.dataset), generator=self.generator).tolist()
            self.cursor = 0
        ids = self.order[self.cursor:self.cursor + self.batch_size]
        self.cursor += self.batch_size
        return default_collate([self.dataset[i] for i in ids])

    def state_dict(self):
        return {"epoch": self.epoch, "order": self.order, "cursor": self.cursor,
                "generator_state": self.generator.get_state(), "batch_size": self.batch_size,
                "dataset_size": len(self.dataset)}

    def load_state_dict(self, state):
        if state["batch_size"] != self.batch_size or state["dataset_size"] != len(self.dataset):
            raise ValueError("Saved sampler is incompatible with current data configuration")
        self.epoch = int(state["epoch"])
        self.order = list(state["order"])
        self.cursor = int(state["cursor"])
        self.generator.set_state(state["generator_state"])


class StreamHasher:
    """Resumable chained SHA-256 over the actual sampled caption/motion batches."""
    def __init__(self, state="0" * 64):
        self.state = state

    def update(self, payload: bytes):
        item = hashlib.sha256(payload).digest()
        self.state = hashlib.sha256(bytes.fromhex(self.state) + item).hexdigest()


def rng_state():
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch_cpu": torch.get_rng_state(), "torch_cuda": torch.cuda.get_rng_state_all()}


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    torch.cuda.set_rng_state_all(state["torch_cuda"])


def cpu_state_dict(module):
    return {k: v.detach().cpu() for k, v in module.state_dict().items()
            if not k.startswith("clip_model.")}


def build_reference_supervision(motion, frame_lengths, motion_mean, motion_std, b6, device, seed_base):
    physical = motion * motion_std + motion_mean
    with torch.no_grad():
        reference_joints = recover_from_ric_torch(physical)
    supervision = []
    for i, length in enumerate(frame_lengths.tolist()):
        clip_joints = reference_joints[i, :int(length)].detach().float().cpu().numpy()
        seed = int(seed_base + i * 1009)
        # The coherent posterior draw is fixed within this loss and does not
        # consume the MARDM/data RNG streams used for exact continuation.
        with torch.random.fork_rng(devices=[device.index]):
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            sample = sample_support_height_posterior(clip_joints, b6)
        supervision.append({k: v.detach() if torch.is_tensor(v) else v for k, v in sample.items()})
    return supervision


def parameter_diagnostics(model, ema, initial_state, optimizer):
    delta_sq = initial_sq = ema_delta_sq = ema_sq = 0.0
    group_sq = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        init = initial_state[name].to(device=p.device, dtype=p.dtype)
        dp = p.detach() - init
        delta_sq += float(dp.float().square().sum())
        initial_sq += float(init.float().square().sum())
        group = name.split(".", 1)[0]
        group_sq[group] = group_sq.get(group, 0.0) + float(dp.float().square().sum())
    with torch.no_grad():
        for p, ep in zip(model.parameters(), ema.parameters()):
            if p.requires_grad:
                ema_delta_sq += float((p.detach() - ep.detach()).float().square().sum())
                ema_sq += float(ep.detach().float().square().sum())
    first_sq = second_sq = 0.0
    moment_count = 0
    for state in optimizer.state.values():
        if "exp_avg" in state:
            first_sq += float(state["exp_avg"].detach().float().square().sum())
            second_sq += float(state["exp_avg_sq"].detach().float().sum())
            moment_count += state["exp_avg"].numel()
    return {
        "raw_displacement_rms_relative": (delta_sq / max(initial_sq, 1e-30)) ** 0.5,
        "raw_ema_parameter_rms_relative": (ema_delta_sq / max(ema_sq, 1e-30)) ** 0.5,
        "raw_displacement_by_module_rms": {k: (v / max(initial_sq, 1e-30)) ** 0.5 for k, v in group_sq.items()},
        "adam_exp_avg_l2": first_sq ** 0.5,
        "adam_exp_avg_sq_rms": (second_sq / max(moment_count, 1)) ** 0.5,
    }


def save_checkpoint(path: Path, model, ema, optimizer, batcher, step, config, stream_hash):
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {
        "mardm": cpu_state_dict(model),
        "ema_mardm": cpu_state_dict(ema),
        "opt_mardm": optimizer.state_dict(),
        "scheduler": {"type": "constant", "step": int(step), "lr": config["optimization"]["learning_rate"]},
        "total_it": int(step),
        "sampler": batcher.state_dict(),
        "rng_state": rng_state(),
        "stream_sha256": stream_hash.state,
        "config": config,
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_assets(config, device):
    droot = Path(config["dataset"]["root"]) / config["dataset"]["subdirectory"]
    mean = np.load(droot / "Mean.npy").astype(np.float32)
    std = np.load(droot / "Std.npy").astype(np.float32)
    dataset = Text2MotionDataset(
        mean, std, str(droot / "train.txt"), config["dataset"]["name"],
        str(droot / "new_joint_vecs"), str(droot / "texts"),
        config["dataset"]["unit_length"], config["dataset"]["max_motion_length"],
        20, evaluation=False,
    )

    ae_ckpt = torch.load(config["checkpoints"]["autoencoder"], map_location="cpu", weights_only=False)
    ae = AE_models["AE_Model"](input_width=67)
    ae.load_state_dict(ae_ckpt["ae"], strict=True)
    ae.to(device).eval().requires_grad_(False)

    model = MARDM_models[config["model"]["name"]](
        ae_dim=ae.output_emb_width, cond_mode="text", use_kl=False,
        contact_conditioning=False,
    ).to(device)
    original = torch.load(config["checkpoints"]["mardm"], map_location="cpu", weights_only=False)
    if "ema_mardm" not in original or "mardm" not in original:
        raise KeyError("Original checkpoint must contain raw and EMA MARDM weights")
    missing, unexpected = model.load_state_dict(original["ema_mardm"], strict=False)
    if unexpected or any(not k.startswith("clip_model.") for k in missing):
        raise RuntimeError(f"Checkpoint mismatch: missing={missing}, unexpected={unexpected}")
    del original, ae_ckpt
    ema = copy.deepcopy(model).eval()
    ema.requires_grad_(False)
    b6 = load_b6_model(device, checkpoint=config["checkpoints"]["b6_contact"])
    b6.eval().requires_grad_(False)
    mean_t = torch.as_tensor(mean, device=device)
    std_t = torch.as_tensor(std, device=device)
    return dataset, ae, model, ema, b6, mean_t, std_t


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--stop-at", type=int, help="Run through this update, then save and exit")
    args = parser.parse_args()
    config = read_config(args.config)
    if config["optimization"]["lambda_phys"] is None:
        preflight = Path(config["output_root"]) / "preflight.json"
        if not preflight.exists():
            raise RuntimeError("Run preflight first; lambda_phys is selected from its measured gradients")
        config["optimization"]["lambda_phys"] = json.loads(preflight.read_text())["selected_lambda_phys"]

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not visible to this process; refusing implicit CPU training")
    device = torch.device(config["device"])
    torch.cuda.set_device(device)
    seed_everything(config["seed"])
    dataset, ae, model, ema, b6, mean, std = load_assets(config, device)
    opt_cfg = config["optimization"]
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        params, lr=opt_cfg["learning_rate"], betas=tuple(opt_cfg["betas"]),
        eps=opt_cfg["epsilon"], weight_decay=opt_cfg["weight_decay"],
    )
    batcher = StatefulBatcher(dataset, opt_cfg["batch_size_per_microbatch"], config["seed"] + 19)
    step = 0
    initial_state = {name: p.detach().cpu().clone() for name, p in model.named_parameters()
                     if p.requires_grad}
    stream_hash = StreamHasher()
    run_root = Path(config["output_root"])
    ckpt_dir = run_root / "checkpoints"
    results_dir = run_root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    log_path = results_dir / "training.jsonl"
    if args.resume:
        saved = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(saved["mardm"], strict=False)
        ema.load_state_dict(saved["ema_mardm"], strict=False)
        optimizer.load_state_dict(saved["opt_mardm"])
        batcher.load_state_dict(saved["sampler"])
        restore_rng(saved["rng_state"])
        step = int(saved["total_it"])
        stream_hash = StreamHasher(saved.get("stream_sha256", "0" * 64))
        del saved
        # Keep displacement summaries anchored to the common update-zero
        # initialization, including after an interrupted run is resumed.
        initial_path = ckpt_dir / "step000000.tar"
        initial_saved = torch.load(initial_path, map_location="cpu", weights_only=False)
        trainable_names = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
        initial_state = {
            name: value for name, value in initial_saved["mardm"].items()
            if name in trainable_names
        }
        del initial_saved
    else:
        init_path = ckpt_dir / "step000000.tar"
        digest = save_checkpoint(init_path, model, ema, optimizer, batcher, 0, config, stream_hash)
        (results_dir / "checkpoint_hashes.json").write_text(json.dumps({"step000000.tar": digest}, indent=2) + "\n")

    model.train()
    ema.eval()
    total_updates = int(opt_cfg["updates"])
    accum = int(opt_cfg["gradient_accumulation_steps"])
    lambda_phys = float(opt_cfg["lambda_phys"])
    save_steps = set(map(int, opt_cfg["checkpoints"]))
    started = time.time()
    pending = []
    while step < total_updates:
        optimizer.zero_grad(set_to_none=True)
        data_losses, phys_losses, contact_counts = [], [], []
        for micro in range(accum):
            captions, motion, frame_lengths = batcher.next()
            motion = motion.to(device=device, dtype=torch.float32)
            frame_lengths = frame_lengths.to(device=device, dtype=torch.long)
            captions = list(captions)
            h = hashlib.sha256()
            for caption in captions:
                h.update(caption.encode("utf-8"))
                h.update(b"\0")
            h.update(motion.detach().cpu().numpy().tobytes())
            h.update(frame_lengths.detach().cpu().numpy().tobytes())
            stream_hash.update(h.digest())
            with torch.no_grad():
                latents = ae.encode(motion)
            token_lengths = frame_lengths // 4
            supervision = build_reference_supervision(
                motion, frame_lengths, mean, std, b6, device,
                seed_base=config["seed"] + step * 100_003 + micro * 1009,
            )
            loss, metrics = root_detached_objective(
                model, ae, latents, captions, token_lengths, mean, std, frame_lengths,
                supervision, lambda_phys,
            )
            (loss / accum).backward()
            data_losses.append(float(metrics["diffusion_loss"].item()))
            phys_losses.append(float(metrics["physical_nll"].item()))
            contact_counts.append((int(metrics["contact_episodes"]), int(metrics["contact_transitions"])))
            del latents, supervision, loss, metrics, motion

        grads = [p.grad for p in params if p.grad is not None]
        grad_norm = torch.linalg.vector_norm(torch.stack([g.detach().float().norm() for g in grads])).item()
        optimizer.step()
        step += 1
        update_ema(model, ema, opt_cfg["ema_decay"])
        record = {
            "step": step,
            "epoch": batcher.epoch,
            "data_loss_native": float(np.mean(data_losses)),
            "physical_nll_unweighted": float(np.mean(phys_losses)),
            "physical_nll_weighted": float(lambda_phys * np.mean(phys_losses)),
            "lambda_phys": lambda_phys,
            "global_grad_norm_combined": grad_norm,
            "contact_episode_count": int(sum(x[0] for x in contact_counts)),
            "contact_transition_count": int(sum(x[1] for x in contact_counts)),
            "root_feature_gradient_norm_structural": 0.0,
            "lr": optimizer.param_groups[0]["lr"],
            "elapsed_s": time.time() - started,
        }
        with log_path.open("a") as handle:
            handle.write(json.dumps(record, allow_nan=False) + "\n")
        if step % 25 == 0:
            print(json.dumps(record), flush=True)

        if step in save_steps:
            name = f"step{step:06d}.tar"
            diagnostics = parameter_diagnostics(model, ema, initial_state, optimizer)
            digest = save_checkpoint(ckpt_dir / name, model, ema, optimizer, batcher, step, config,
                                     stream_hash)
            hashes_path = results_dir / "checkpoint_hashes.json"
            hashes = json.loads(hashes_path.read_text()) if hashes_path.exists() else {}
            hashes[name] = digest
            hashes_path.write_text(json.dumps(hashes, indent=2) + "\n")
            (results_dir / f"step{step:06d}_optimizer_summary.json").write_text(
                json.dumps({"step": step, "stream_sha256": stream_hash.state, **diagnostics}, indent=2) + "\n"
            )
            print(f"checkpoint_saved step={step} sha256={digest} diagnostics={json.dumps(diagnostics)}", flush=True)
        if args.stop_at is not None and step >= args.stop_at:
            break

    print(f"training_exit step={step} elapsed_s={time.time()-started:.1f}", flush=True)


if __name__ == "__main__":
    main()
