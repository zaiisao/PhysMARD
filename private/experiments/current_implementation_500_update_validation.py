"""Small GPU trial of the current contact-conditioned training path."""
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from models.AE import AE_models
from models.PhysMARD import physmard_ddpm_xl
from models.contact_cvae import TextContactPrior, hybrid_b6_batch_loss
from models.foot_contact_vae.inference import (
    load_model as load_foot_model,
    sample_support_height_posterior,
)
from utils.motion_process import recover_from_ric
from utils.physics_calibration import calibrate_foot_height_error_seeded


DATA = Path("/disk4/jaehoon/HumanML3D")
RUN = Path(__file__).resolve().parent / "current_implementation_500_update_validation"
DEVICE = torch.device("cuda:0")
SEED = 20261117
TRAIN_IDS = (
    "000003", "000005", "000034", "000002", "000036", "001257", "000011", "000017",
    "000527", "000015", "000671", "000596", "000047", "000023", "000009", "000007",
)
VAL_IDS = ("000382", "000211", "000133", "000550", "001742", "001583")


def caption_for(motion_id):
    rows = (DATA / "texts" / f"{motion_id}.txt").read_text(errors="ignore").splitlines()
    captions = []
    for row in rows:
        fields = row.split("#")
        if len(fields) >= 4 and fields[0].strip():
            try:
                if float(fields[2]) == 0 and float(fields[3]) == 0:
                    captions.append(fields[0].strip())
            except ValueError:
                pass
    return captions[0]


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("The MARDM GPU environment is required for this trial.")
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    RUN.mkdir(parents=True, exist_ok=True)

    mean_np = np.load(DATA / "Mean.npy").astype(np.float32)
    std_np = np.load(DATA / "Std.npy").astype(np.float32)
    mean = torch.as_tensor(mean_np, device=DEVICE)
    std = torch.as_tensor(std_np, device=DEVICE)

    examples = {}
    calibration_motions = []
    calibration_lengths = []
    for motion_id in (*TRAIN_IDS, *VAL_IDS):
        raw = np.load(DATA / "new_joint_vecs" / f"{motion_id}.npy").astype(np.float32)
        frames = min(64, len(raw) // 4 * 4)
        raw = raw[:frames, :67]
        normalized = (raw - mean_np) / np.maximum(std_np, 1e-8)
        motion = torch.from_numpy(normalized[None]).to(DEVICE)
        with torch.no_grad():
            joints = recover_from_ric(torch.from_numpy(raw[None]).to(DEVICE), 22)
        examples[motion_id] = {
            "caption": caption_for(motion_id),
            "motion": motion,
            "joints": joints,
            "motion_lengths": torch.tensor([frames], device=DEVICE),
            "latent_lengths": torch.tensor([frames // 4], device=DEVICE),
        }
        if motion_id in TRAIN_IDS:
            padded = torch.zeros(64, 67)
            padded[:frames] = motion.cpu()[0]
            calibration_motions.append(padded)
            calibration_lengths.append(frames)

    ae_blob = torch.load(ROOT / "checkpoints/t2m/AE/model/latest.tar", map_location="cpu")
    ae = AE_models["AE_Model"](input_width=67)
    ae.load_state_dict(ae_blob["ae"], strict=True)
    del ae_blob
    ae.to(DEVICE).eval().requires_grad_(False)
    with torch.no_grad():
        for example in examples.values():
            example["latents"] = ae.encode(example["motion"])

    calibration_loader = DataLoader(
        TensorDataset(torch.zeros(len(calibration_motions)), torch.stack(calibration_motions),
                      torch.tensor(calibration_lengths)),
        batch_size=4,
        shuffle=False,
    )
    floor_bias, floor_sigma = calibrate_foot_height_error_seeded(
        ae, calibration_loader, mean, std, seed=SEED,
    )

    foot = load_foot_model(DEVICE).requires_grad_(True)
    prior = TextContactPrior(text_dim=512, hidden_dim=256).to(DEVICE)
    model = physmard_ddpm_xl(
        ae_dim=ae.output_emb_width, cond_mode="text", contact_conditioning=True, use_kl=True,
    ).to(DEVICE)
    base = torch.load(ROOT / "checkpoints/t2m/DDPM_KL/model/latest.tar", map_location="cpu")
    missing, unexpected = model.load_state_dict(base["mardm"], strict=False)
    del base
    allowed_missing = {"contact_condition.weight", "contact_condition.bias"}
    if unexpected or any(
        not (key.startswith("clip_model.") or key in allowed_missing) for key in missing
    ):
        raise RuntimeError(f"Base checkpoint mismatch: missing={missing}, unexpected={unexpected}")
    model.requires_grad_(True)
    for name, parameter in model.named_parameters():
        if name.startswith("clip_model."):
            parameter.requires_grad_(False)

    optimizer = torch.optim.AdamW(
        [p for module in (model, foot, prior) for p in module.parameters() if p.requires_grad],
        lr=1e-6,
    )
    def evaluate():
        model.eval()
        foot.eval()
        prior.eval()
        rows = []
        with torch.no_grad():
            for index, motion_id in enumerate(VAL_IDS):
                torch.manual_seed(SEED + 1000 + index)
                torch.cuda.manual_seed_all(SEED + 1000 + index)
                example = examples[motion_id]
                loss, metrics = hybrid_b6_batch_loss(
                    model, foot, prior, example["latents"], [example["caption"]],
                    example["joints"], example["motion_lengths"], example["latent_lengths"],
                    0.5, copies=1, decoder=ae.decode, motion_mean=mean, motion_std=std,
                    foot_height_bias=floor_bias, foot_height_sigma=floor_sigma,
                )
                rows.append({"motion_id": motion_id, "loss": float(loss.cpu()),
                             **{k: float(v.cpu()) for k, v in metrics.items()}})
        return rows

    results = {
        "seed": SEED,
        "device": torch.cuda.get_device_name(DEVICE),
        "base_checkpoint": str(ROOT / "checkpoints/t2m/DDPM_KL/model/latest.tar"),
        "train_motion_ids": TRAIN_IDS,
        "validation_motion_ids": VAL_IDS,
        "clip_frames": 64,
        "alpha": 0.5,
        "updates": 500,
        "base_load_missing_keys": missing,
        "initial_validation": evaluate(),
        "training": [],
    }

    def generated_joints(motion_id, stage, branch, condition=None):
        example = examples[motion_id]
        model.eval()
        with torch.no_grad():
            seed = SEED + 5000 + (0 if stage == "initial" else 100) + int(motion_id)
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            if branch == "remasking":
                latent = model.generate(
                    [example["caption"]], example["latent_lengths"],
                    timesteps=18, cond_scale=4.5, temperature=1.0,
                )
            else:
                latent = model.generate_autoregressive(
                    [example["caption"]], example["latent_lengths"],
                    geometry=condition["geometry"],
                    contact_states=condition["contact_states"],
                    temperature=1.0, cond_scale=4.5,
                )
            prediction = ae.decode(latent).float()
            if prediction.shape[-1] != 67 and prediction.shape[1] == 67:
                prediction = prediction.transpose(1, 2)
            physical = prediction * std[None, None] + mean[None, None]
            return recover_from_ric(physical, 22)[0].cpu().numpy()

    video_ids = ("000211", "000133")
    fixed_conditions = {}
    generated = {}
    for motion_id in video_ids:
        example = examples[motion_id]
        fixed_conditions[motion_id] = sample_support_height_posterior(
            example["joints"][0], foot,
            generator=torch.Generator(device=DEVICE).manual_seed(SEED + 4000 + int(motion_id)),
        )
        generated[(motion_id, "initial", "remasking")] = generated_joints(
            motion_id, "initial", "remasking"
        )
        generated[(motion_id, "initial", "conditioned_shared")] = generated_joints(
            motion_id, "initial", "conditioned_shared", fixed_conditions[motion_id]
        )
    model.train()
    foot.train()
    prior.train()
    for step in range(500):
        motion_id = TRAIN_IDS[step % len(TRAIN_IDS)]
        example = examples[motion_id]
        torch.manual_seed(SEED + 2000 + step)
        torch.cuda.manual_seed_all(SEED + 2000 + step)
        optimizer.zero_grad(set_to_none=True)
        loss, metrics = hybrid_b6_batch_loss(
            model, foot, prior, example["latents"], [example["caption"]], example["joints"],
            example["motion_lengths"], example["latent_lengths"], 0.5, copies=1,
            decoder=ae.decode, motion_mean=mean, motion_std=std,
            foot_height_bias=floor_bias, foot_height_sigma=floor_sigma,
        )
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(
            [p for module in (model, foot, prior) for p in module.parameters() if p.requires_grad], 1.0,
        )
        optimizer.step()
        results["training"].append({
            "step": step + 1,
            "motion_id": motion_id,
            "loss": float(loss.detach().cpu()),
            "gradient_norm_before_clip": float(grad_norm.detach().cpu()),
            **{k: float(v.cpu()) for k, v in metrics.items()},
        })
        print(f"step {step + 1}/500 motion={motion_id} loss={loss.item():.3f}", flush=True)

    results["final_validation"] = evaluate()
    for motion_id in video_ids:
        generated[(motion_id, "final", "remasking")] = generated_joints(
            motion_id, "final", "remasking"
        )
        generated[(motion_id, "final", "conditioned_shared")] = generated_joints(
            motion_id, "final", "conditioned_shared", fixed_conditions[motion_id]
        )
        example = examples[motion_id]
        updated_condition = sample_support_height_posterior(
            example["joints"][0], foot,
            generator=torch.Generator(device=DEVICE).manual_seed(SEED + 6000 + int(motion_id)),
        )
        generated[(motion_id, "final", "conditioned_updated")] = generated_joints(
            motion_id, "final", "conditioned_updated", updated_condition
        )
    generated_arrays = {
        "__".join(key): value for key, value in generated.items()
    }
    np.savez_compressed(RUN / "generated_comparison.npz", **generated_arrays)
    (RUN / "generated_comparison.json").write_text(json.dumps({
        "motion_ids": video_ids,
        "captions": {motion_id: examples[motion_id]["caption"] for motion_id in video_ids},
        "fps": 20,
        "initial_final_shared_conditions": True,
        "conditioned_updated_conditions": "posterior resampled after training",
        "paths": list(generated_arrays),
    }, indent=2))
    results["floor_height_bias"] = floor_bias
    results["floor_height_sigma"] = floor_sigma
    results["peak_gpu_gib"] = torch.cuda.max_memory_allocated(DEVICE) / 1024**3
    (RUN / "results.json").write_text(json.dumps(results, indent=2))
    print(json.dumps({
        "results": str(RUN / "results.json"),
        "device": results["device"],
        "updates": 500,
        "peak_gpu_gib": results["peak_gpu_gib"],
    }, indent=2))


if __name__ == "__main__":
    main()
