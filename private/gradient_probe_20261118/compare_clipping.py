import json
import math
import os
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "private/port_mini_validation_20261117"))

import run_validation as reference
from models.AE import AE_models
from models.PhysMARD import physmard_ddpm_xl
from models.contact_cvae import TextContactPrior, hybrid_b6_batch_loss
from models.foot_contact_vae.inference import DEFAULT_CHECKPOINT, load_model

DEVICE = torch.device("cuda:0")
ARCHIVE = ROOT / "analysis/contact_cvae_sandbox/experiments/contact_cvae/runs/joint16_seed20261028"
LEARNING_RATE = float(os.environ.get("PHYSMARD_PROBE_LR", "1e-6"))
LR_TAG = f"{LEARNING_RATE:.0e}".replace("+", "")
OUT = ROOT / f"private/gradient_probe_20261118/clip_comparison_lr{LR_TAG}.json"


def global_norm(parameters):
    squared = sum(parameter.grad.detach().float().square().sum() for parameter in parameters
                  if parameter.grad is not None)
    return squared.sqrt().item()


def train_arm(model, foot, prior, initial, examples, schedule, decoder_args, clip_norm):
    model.load_state_dict(initial["mardm"], strict=False)
    foot.load_state_dict(initial["foot"], strict=True)
    prior.load_state_dict(initial["text_prior"], strict=True)
    model.train(); foot.train(); prior.train()
    parameters = [p for module in (model, foot, prior) for p in module.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=LEARNING_RATE, betas=(0.9, 0.99), weight_decay=1e-5)
    rows = []
    id_to_index = {motion_id: index for index, motion_id in enumerate(reference.TRAIN_IDS)}
    for epoch, motion_ids in enumerate(schedule):
        for position, motion_id in enumerate(motion_ids):
            example = examples[id_to_index[motion_id]]
            seed = reference.SEED + 100000 + epoch * 1000 + id_to_index[motion_id]
            torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
            optimizer.zero_grad(set_to_none=True)
            loss, metrics = hybrid_b6_batch_loss(
                model, foot, prior, example["latents"], [example["caption"]],
                example["joints"][None], example["motion_lengths"], example["latent_lengths"],
                0.5,
                generator=torch.Generator(device=DEVICE).manual_seed(seed + 1),
                order_generator=torch.Generator(device=DEVICE).manual_seed(seed + 2),
                copies=4, **decoder_args,
            )
            loss.backward()
            preclip = global_norm(parameters)
            if clip_norm is not None:
                torch.nn.utils.clip_grad_norm_(parameters, clip_norm)
            before = [parameter.detach().clone() for parameter in parameters]
            optimizer.step()
            update_sq = sum((parameter.detach() - old).double().square().sum()
                            for parameter, old in zip(parameters, before)).item()
            gradient_flags = [torch.isfinite(parameter.grad).all() for parameter in parameters
                              if parameter.grad is not None]
            optimizer_flags = {}
            for state in optimizer.state.values():
                for value in state.values():
                    if torch.is_tensor(value):
                        optimizer_flags.setdefault(value.device, []).append(torch.isfinite(value).all())
            finite_gradients = torch.stack(gradient_flags).all().item()
            finite_optimizer = all(torch.stack(flags).all().item() for flags in optimizer_flags.values())
            rows.append({
                "step": len(rows) + 1,
                "motion_id": motion_id,
                "loss": float(loss.detach()),
                "preclip_global_norm": preclip,
                "postclip_global_norm": min(preclip, clip_norm) if clip_norm is not None else preclip,
                "parameter_update_norm": math.sqrt(update_sq),
                "finite_gradients": finite_gradients,
                "finite_optimizer_state": finite_optimizer,
                **{key: float(value) for key, value in metrics.items()},
            })
    return rows


def main():
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    if not torch.cuda.is_available():
        raise RuntimeError("GPU access is required for this comparison")
    started = time.time()
    initial = torch.load(str(ARCHIVE / "shared_initial.pt"), map_location="cpu", weights_only=False, mmap=True)
    data_root = ROOT / "datasets/HumanML3D"
    mean_np = __import__("numpy").load(data_root / "Mean.npy").astype("float32")
    std_np = __import__("numpy").load(data_root / "Std.npy").astype("float32")
    ae = AE_models["AE_Model"](input_width=67)
    ae_state = torch.load(ROOT / "checkpoints/t2m/AE/model/latest.tar", map_location="cpu", weights_only=False)
    ae.load_state_dict(ae_state["ae"], strict=True)
    ae.to(DEVICE).eval().requires_grad_(False)
    clip_path = ROOT / "analysis/contact_cvae_sandbox/cache/clip/ViT-B-32.pt"
    model = physmard_ddpm_xl(
        ae_dim=512, cond_mode="text", use_kl=True,
        clip_version=str(clip_path), contact_conditioning=True,
    ).to(DEVICE)
    model.load_state_dict(initial["mardm"], strict=False)
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(not name.startswith("clip_model."))
    foot = load_model(DEVICE, DEFAULT_CHECKPOINT)
    foot.load_state_dict(initial["foot"], strict=True)
    foot.requires_grad_(True)
    prior = TextContactPrior(text_dim=512, hidden_dim=256).to(DEVICE)
    prior.load_state_dict(initial["text_prior"], strict=True)

    examples = [
        reference.read_example(motion_id, caption, ae, mean_np, std_np)
        for motion_id, caption in zip(reference.TRAIN_IDS, reference.TRAIN_CAPTIONS)
    ]
    metadata = json.loads((reference.RUN / "results.json").read_text())["metadata"]
    mean = torch.as_tensor(mean_np, dtype=torch.float32, device=DEVICE)
    std = torch.as_tensor(std_np, dtype=torch.float32, device=DEVICE)
    decoder_args = {
        "decoder": ae.decode, "motion_mean": mean, "motion_std": std,
        "foot_height_bias": metadata["physical_height_bias"],
        "foot_height_sigma": metadata["physical_height_sigma"],
    }
    schedule = json.loads((ARCHIVE / "alpha_1p0/training_order.json").read_text())[:2]

    output = {
        "environment": {"torch": torch.__version__, "gpu": torch.cuda.get_device_name(DEVICE)},
        "objective": "same alpha=0.5 B6 hybrid objective, 32 matched updates per arm",
        "optimizer": f"AdamW(lr={LEARNING_RATE:g}, betas=(0.9,0.99), weight_decay=1e-5)",
        "initialization": str(ARCHIVE / "shared_initial.pt"),
        "arms": {},
    }
    for clip_norm in (1.0, None):
        name = "clip_1" if clip_norm == 1.0 else "no_clip"
        rows = train_arm(model, foot, prior, initial, examples, schedule, decoder_args, clip_norm)
        output["arms"][name] = rows
        (OUT.parent / f"{name}_lr{LR_TAG}_inprogress.json").write_text(json.dumps(output, indent=2))
        print(f"{name}: {len(rows)} steps; finite gradients={all(r['finite_gradients'] for r in rows)}; "
              f"max preclip norm={max(r['preclip_global_norm'] for r in rows):.4g}", flush=True)
    output["elapsed_seconds"] = time.time() - started
    OUT.write_text(json.dumps(output, indent=2))
    (OUT.parent / f"clip_1_lr{LR_TAG}_inprogress.json").unlink(missing_ok=True)
    (OUT.parent / f"no_clip_lr{LR_TAG}_inprogress.json").unlink(missing_ok=True)
    print(f"saved {OUT}", flush=True)


if __name__ == "__main__":
    main()
