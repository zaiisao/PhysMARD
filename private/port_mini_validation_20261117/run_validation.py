"""Isolated 16-motion smoke-training validation of the integrated B6 path."""
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from models.AE import AE_models
from models.PhysMARD import physmard_ddpm_xl
from models.contact_cvae import TextContactPrior, hybrid_b6_batch_loss
from models.foot_contact_vae.inference import DEFAULT_CHECKPOINT, load_model
from utils.datasets import Text2MotionDataset
from utils.motion_process import recover_from_ric
from utils.physics_calibration import calibrate_foot_height_error_seeded


PRIVATE = ROOT / "private"
RUN = PRIVATE / "port_mini_validation_20261117"
ARCHIVE = ROOT / "analysis/contact_cvae_sandbox/experiments/contact_cvae/runs/joint16_seed20261028"
CONFIG = json.loads((ARCHIVE / "configuration.json").read_text())
DEVICE = torch.device("cuda:0")
SEED = int(CONFIG["seed"])
TRAIN_IDS = CONFIG["training_motion_ids"]
TRAIN_CAPTIONS = CONFIG["training_captions"]
VAL_IDS = CONFIG["validation_motion_ids"]
VAL_CAPTIONS = CONFIG["validation_captions"]


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def read_example(motion_id, caption, ae, mean, std):
    data_root = ROOT / "datasets/HumanML3D"
    raw = np.load(data_root / "new_joint_vecs" / f"{motion_id}.npy").astype(np.float32)
    frames = min(len(raw), 160) // 4 * 4
    raw = raw[:frames, :len(mean)]
    normalized = (raw - mean) / np.maximum(std, 1e-8)
    motion = torch.from_numpy(normalized[None]).to(DEVICE)
    with torch.no_grad():
        latents = ae.encode(motion)
    joints = recover_from_ric(torch.from_numpy(raw[None]).to(DEVICE), 22)[0]
    return {
        "motion_id": motion_id,
        "caption": caption,
        "frames": frames,
        "motion": motion,
        "latents": latents.detach(),
        "joints": joints.detach(),
        "motion_lengths": torch.tensor([frames], device=DEVICE),
        "latent_lengths": torch.tensor([latents.shape[-1]], device=DEVICE),
    }


def evaluate(model, foot, prior, examples, alpha, seed_base, decoder_args):
    rows = []
    model.eval()
    foot.eval()
    prior.eval()
    with torch.no_grad():
        for i, example in enumerate(examples):
            seed = seed_base + i
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            loss, metrics = hybrid_b6_batch_loss(
                model, foot, prior, example["latents"], [example["caption"]],
                example["joints"][None], example["motion_lengths"],
                example["latent_lengths"], alpha,
                generator=torch.Generator(device=DEVICE).manual_seed(seed),
                order_generator=torch.Generator(device=DEVICE).manual_seed(seed + 1),
                copies=4, **decoder_args,
            )
            rows.append({
                "motion_id": example["motion_id"],
                "loss": float(loss),
                **{key: float(value) for key, value in metrics.items()},
            })
    return rows


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("This validation requires the project's visible CUDA device.")
    RUN.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    seed_all(SEED)

    data_root = ROOT / "datasets/HumanML3D"
    mean_np = np.load(data_root / "Mean.npy").astype(np.float32)
    std_np = np.load(data_root / "Std.npy").astype(np.float32)
    mean = torch.as_tensor(mean_np, device=DEVICE)
    std = torch.as_tensor(std_np, device=DEVICE)

    ae = AE_models["AE_Model"](input_width=67)
    ae_ckpt_path = ROOT / "checkpoints/t2m/AE/model/latest.tar"
    ae_ckpt = torch.load(ae_ckpt_path, map_location="cpu", weights_only=False)
    ae.load_state_dict(ae_ckpt["ae"], strict=True)
    del ae_ckpt
    ae.to(DEVICE).eval().requires_grad_(False)

    clip_path = ROOT / "analysis/contact_cvae_sandbox/cache/clip/ViT-B-32.pt"
    model = physmard_ddpm_xl(
        ae_dim=512, cond_mode="text", use_kl=True,
        clip_version=str(clip_path), contact_conditioning=True,
    ).to(DEVICE)
    init_path = ARCHIVE / "shared_initial.pt"
    initial = torch.load(str(init_path), map_location="cpu", weights_only=False, mmap=True)
    missing, unexpected = model.load_state_dict(initial["mardm"], strict=False)
    allowed_missing = {key for key in missing if key.startswith("clip_model.")}
    if unexpected or len(allowed_missing) != len(missing):
        raise RuntimeError(f"Initial MARDM state mismatch: missing={missing}, unexpected={unexpected}")
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(not name.startswith("clip_model."))

    foot = load_model(DEVICE, DEFAULT_CHECKPOINT)
    foot.load_state_dict(initial["foot"], strict=True)
    foot.requires_grad_(True)
    prior = TextContactPrior(text_dim=512, hidden_dim=256).to(DEVICE)
    prior.load_state_dict(initial["text_prior"], strict=True)
    del initial

    calibration_dataset = Text2MotionDataset(
        mean_np, std_np, str(data_root / "train.txt"), "t2m",
        str(data_root / "new_joint_vecs"), str(data_root / "texts"),
        4, 196, 20, evaluation=False,
    )
    calibration_generator = torch.Generator().manual_seed(SEED)
    calibration_count = min(512, len(calibration_dataset))
    calibration_ids = torch.randperm(
        len(calibration_dataset), generator=calibration_generator,
    )[:calibration_count].tolist()
    calibration_loader = DataLoader(
        Subset(calibration_dataset, calibration_ids), batch_size=16, shuffle=False,
        num_workers=4, generator=calibration_generator,
    )
    foot_bias, foot_sigma = calibrate_foot_height_error_seeded(
        ae, calibration_loader, mean, std, seed=SEED,
    )
    decoder_args = {
        "decoder": ae.decode,
        "motion_mean": mean,
        "motion_std": std,
        "foot_height_bias": foot_bias,
        "foot_height_sigma": foot_sigma,
    }

    train_examples = [
        read_example(mid, caption, ae, mean_np, std_np)
        for mid, caption in zip(TRAIN_IDS, TRAIN_CAPTIONS)
    ]
    val_examples = [
        read_example(mid, caption, ae, mean_np, std_np)
        for mid, caption in zip(VAL_IDS, VAL_CAPTIONS)
    ]
    schedule = json.loads((ARCHIVE / "alpha_1p0/training_order.json").read_text())

    # Restore the archived common initialization before each alpha arm.
    initial = torch.load(str(init_path), map_location="cpu", weights_only=False, mmap=True)
    results = {"metadata": {
        "seed": SEED,
        "gpu": torch.cuda.get_device_name(DEVICE),
        "training_motion_ids": TRAIN_IDS,
        "validation_motion_ids": VAL_IDS,
        "updates_per_alpha": 32,
        "alphas": [1.0, 0.5, 0.0],
        "optimizer": "AdamW(lr=1e-6, betas=(0.9,0.99), weight_decay=1e-5), global grad norm clip 1",
        "physical_height_bias": foot_bias,
        "physical_height_sigma": foot_sigma,
        "mardm_checkpoint": str(ROOT / "checkpoints/t2m/DDPM_KL/model/latest.tar"),
        "ae_checkpoint": str(ae_ckpt_path),
        "foot_checkpoint": str(DEFAULT_CHECKPOINT),
        "shared_initial": str(init_path),
        "note": "B6 and canonical-floor physics differ from the archived fixed-floor, no-physics objective; archived values are context, not exact parity targets.",
    }, "arms": {}}
    run_started = time.time()

    for alpha in (1.0, 0.5, 0.0):
        model.load_state_dict(initial["mardm"], strict=False)
        foot.load_state_dict(initial["foot"], strict=True)
        prior.load_state_dict(initial["text_prior"], strict=True)
        model.train()
        foot.train()
        prior.train()
        parameters = [p for module in (model, foot, prior) for p in module.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(
            parameters, lr=1e-6, betas=(0.9, 0.99), weight_decay=1e-5,
        )
        arm = {"alpha": alpha, "initial_validation": evaluate(
            model, foot, prior, val_examples, alpha, SEED + 20000, decoder_args,
        ), "steps": []}
        model.train()
        foot.train()
        prior.train()
        for epoch, motion_ids in enumerate(schedule):
            id_to_index = {mid: index for index, mid in enumerate(TRAIN_IDS)}
            for position, motion_id in enumerate(motion_ids):
                index = id_to_index[motion_id]
                example = train_examples[index]
                seed = SEED + 100000 + epoch * 1000 + index
                torch.manual_seed(seed)
                torch.cuda.manual_seed_all(seed)
                optimizer.zero_grad(set_to_none=True)
                loss, metrics = hybrid_b6_batch_loss(
                    model, foot, prior, example["latents"], [example["caption"]],
                    example["joints"][None], example["motion_lengths"],
                    example["latent_lengths"], alpha,
                    generator=torch.Generator(device=DEVICE).manual_seed(seed + 1),
                    order_generator=torch.Generator(device=DEVICE).manual_seed(seed + 2),
                    copies=4, **decoder_args,
                )
                if not torch.isfinite(loss):
                    raise RuntimeError(f"nonfinite objective at alpha={alpha}, step={epoch * 16 + position + 1}")
                loss.backward()
                preclip_norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0)
                optimizer.step()
                step = epoch * len(TRAIN_IDS) + position + 1
                row = {
                    "step": step,
                    "motion_id": motion_id,
                    "loss": float(loss.detach()),
                    "global_preclip_gradient_norm": float(preclip_norm),
                    **{key: float(value) for key, value in metrics.items()},
                }
                arm["steps"].append(row)
                print(
                    f"alpha={alpha:g} {step}/32 {motion_id} loss={row['loss']:.4g} "
                    f"q={row['cvae_nll_bound']:.4g} p={row['gsnn_nll_bound']:.4g}",
                    flush=True,
                )
        arm["final_validation"] = evaluate(
            model, foot, prior, val_examples, alpha, SEED + 20000, decoder_args,
        )
        arm["state_sha256"] = {
            "mardm": state_hash(model),
            "foot": state_hash(foot),
            "text_prior": state_hash(prior),
        }
        results["arms"][str(alpha)] = arm
        (RUN / "results_inprogress.json").write_text(json.dumps(results, indent=2))
        del optimizer
        torch.cuda.empty_cache()

    results["metadata"]["elapsed_seconds"] = time.time() - run_started
    results["metadata"]["peak_gpu_allocated_gib"] = torch.cuda.max_memory_allocated(DEVICE) / 1024**3
    (RUN / "results.json").write_text(json.dumps(results, indent=2))
    (RUN / "results_inprogress.json").unlink(missing_ok=True)
    print(json.dumps(results["metadata"], indent=2))


def state_hash(module):
    digest = hashlib.sha256()
    for name, tensor in sorted(module.state_dict().items()):
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


if __name__ == "__main__":
    main()
