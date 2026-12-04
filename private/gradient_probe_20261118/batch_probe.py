import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "private/port_mini_validation_20261117"))

import run_validation as reference
from models.AE import AE_models
from models.MARDM import MARDM
from models.PhysMARD import physmard_ddpm_xl
from models.contact_cvae import TextContactPrior, sample_geometry_prior, score_function_loss
from models.foot_contact_vae.inference import DEFAULT_CHECKPOINT, load_model, sample_support_height_posterior

DEVICE = torch.device("cuda:0")
ARCHIVE = ROOT / "analysis/contact_cvae_sandbox/experiments/contact_cvae/runs/joint16_seed20261028"
OUT = ROOT / "private/gradient_probe_20261118/batch16_gradients.json"


def total_norm(parameters):
    return torch.sqrt(sum(p.grad.detach().float().square().sum() for p in parameters
                          if p.grad is not None)).item()


def gradients(loss, groups):
    named = [(group, name, p) for group, items in groups.items() for name, p in items if p.requires_grad]
    grads = torch.autograd.grad(loss, [p for _, _, p in named], retain_graph=True, allow_unused=True)
    result = {group: 0.0 for group in groups}
    by_tensor = []
    squares = {group: 0.0 for group in groups}
    for (group, name, _), grad in zip(named, grads):
        if grad is None:
            continue
        norm = float(grad.detach().double().norm())
        squares[group] += norm * norm
        by_tensor.append((f"{group}.{name}", norm))
    for group in groups:
        result[group] = squares[group] ** 0.5
    by_tensor.sort(key=lambda item: item[1], reverse=True)
    return {"global": sum(squares.values()) ** 0.5, **result,
            "largest_tensors": [{"name": name, "norm": norm} for name, norm in by_tensor[:10]]}


def main():
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    if not torch.cuda.is_available():
        raise RuntimeError("GPU access is required")
    seed = reference.SEED + 100000
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)

    results = json.loads((reference.RUN / "results.json").read_text())
    data_root = ROOT / "datasets/HumanML3D"
    mean_np = np.load(data_root / "Mean.npy").astype(np.float32)
    std_np = np.load(data_root / "Std.npy").astype(np.float32)
    ae = AE_models["AE_Model"](input_width=67)
    ae_state = torch.load(ROOT / "checkpoints/t2m/AE/model/latest.tar", map_location="cpu", weights_only=False)
    ae.load_state_dict(ae_state["ae"], strict=True)
    ae.to(DEVICE).eval().requires_grad_(False)
    examples = [reference.read_example(mid, cap, ae, mean_np, std_np)
                for mid, cap in zip(reference.TRAIN_IDS, reference.TRAIN_CAPTIONS)]
    batch_size = len(examples)
    motion_lengths = torch.cat([item["motion_lengths"] for item in examples])
    latent_lengths = torch.cat([item["latent_lengths"] for item in examples])
    max_frames = int(motion_lengths.max())
    max_tokens = int(latent_lengths.max())
    joints = torch.stack([
        F.pad(item["joints"], (0, 0, 0, 0, 0, max_frames - item["joints"].shape[0]))
        for item in examples
    ])
    latents = torch.cat([
        F.pad(item["latents"], (0, max_tokens - item["latents"].shape[-1]))
        for item in examples
    ])
    captions = [item["caption"] for item in examples]

    clip_path = ROOT / "analysis/contact_cvae_sandbox/cache/clip/ViT-B-32.pt"
    model = physmard_ddpm_xl(
        ae_dim=512, cond_mode="text", use_kl=True,
        clip_version=str(clip_path), contact_conditioning=True,
    ).to(DEVICE)
    initial = torch.load(str(ARCHIVE / "shared_initial.pt"), map_location="cpu", weights_only=False, mmap=True)
    model.load_state_dict(initial["mardm"], strict=False)
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(not name.startswith("clip_model."))
    foot = load_model(DEVICE, DEFAULT_CHECKPOINT)
    foot.load_state_dict(initial["foot"], strict=True)
    foot.requires_grad_(True)
    prior = TextContactPrior(text_dim=512, hidden_dim=256).to(DEVICE)
    prior.load_state_dict(initial["text_prior"], strict=True)
    model.train(); foot.train(); prior.train()

    generator = torch.Generator(device=DEVICE).manual_seed(seed + 1)
    order_generator = torch.Generator(device=DEVICE).manual_seed(seed + 2)
    text = model.encode_text(captions)
    posterior = [
        sample_support_height_posterior(joints[i, :int(motion_lengths[i])], foot, generator=generator)
        for i in range(batch_size)
    ]
    geometry_q = torch.cat([row["geometry"] for row in posterior])
    geometry_kl = torch.cat([row["geometry_kl"] for row in posterior])
    log_q = torch.cat([row["log_q_contact_path"] for row in posterior])
    states_q = torch.zeros(batch_size, 2, max_frames, dtype=torch.long, device=DEVICE)
    for i, row in enumerate(posterior):
        n = row["contact_states"].shape[-1]
        states_q[i, :, :n] = row["contact_states"][0]
    sides = torch.arange(2, device=DEVICE)[None].expand(batch_size, -1).reshape(-1)
    geometry_p = sample_geometry_prior(foot.geometry_mean[sides], foot.geometry_cov[sides], generator).reshape(batch_size, 12)
    states_p = prior.sample(text, motion_lengths, generator=generator)
    log_p = prior.log_prob(states_p, text, motion_lengths)
    if states_p.shape[-1] < max_frames:
        states_p = F.pad(states_p, (0, max_frames - states_p.shape[-1]))
    order = model._sample_ar_order(latent_lengths, max_tokens, DEVICE, order_generator)

    metadata = results["metadata"]
    mean = torch.as_tensor(mean_np, device=DEVICE)
    std = torch.as_tensor(std_np, device=DEVICE)
    shared = {
        "decoder": ae.decode, "motion_mean": mean, "motion_std": std,
        "frame_lengths": motion_lengths,
        "foot_height_bias": metadata["physical_height_bias"],
        "foot_height_sigma": metadata["physical_height_sigma"],
    }
    q_result = model.forward_autoregressive_nll(
        latents, captions, latent_lengths, geometry=geometry_q,
        contact_states=states_q, order=order, condition=text, copies=4, **shared,
    )
    p_result = model.forward_autoregressive_nll(
        latents, captions, latent_lengths, geometry=geometry_p,
        contact_states=states_p, order=order, condition=text, copies=4, **shared,
    )
    q_nll = q_result["per_example_nll_bound"]
    p_nll = p_result["per_example_nll_bound"]
    contact_kl = log_q - log_p
    q_cost = q_nll + contact_kl
    q_score = score_function_loss(-q_cost, log_q, torch.zeros_like(log_q))
    p_score = score_function_loss(-p_nll, log_p, torch.zeros_like(log_p))
    q_loo_baseline = (q_cost.detach().sum() - q_cost.detach()) / (batch_size - 1)
    p_loo_baseline = (p_nll.detach().sum() - p_nll.detach()) / (batch_size - 1)
    q_score_loo = score_function_loss(-q_cost, log_q, -q_loo_baseline)
    p_score_loo = score_function_loss(-p_nll, log_p, -p_loo_baseline)
    q_direct = (q_nll + geometry_kl + contact_kl).mean()
    p_direct = p_nll.mean()
    loss = 0.5 * (q_direct + q_score + p_direct + p_score)
    loss_loo = 0.5 * (q_direct + q_score_loo + p_direct + p_score_loo)

    groups = {
        "mardm": list(model.named_parameters()),
        "foot": list(foot.named_parameters()),
        "text_prior": list(prior.named_parameters()),
    }
    components = {
        "q_score_function": q_score,
        "p_score_function": p_score,
        "q_score_leave_one_out": q_score_loo,
        "p_score_leave_one_out": p_score_loo,
        "q_direct_terms": q_direct,
        "p_direct_terms": p_direct,
        "total_alpha_0p5": loss,
        "total_alpha_0p5_leave_one_out": loss_loo,
    }
    details = {}
    for name, value in components.items():
        details[name] = {"value": float(value.detach()), "gradients": gradients(value, groups)}
    details["per_example"] = [{
        "motion_id": reference.TRAIN_IDS[i],
        "frames": int(motion_lengths[i]),
        "q_nll": float(q_nll[i].detach()),
        "p_nll": float(p_nll[i].detach()),
        "log_q": float(log_q[i].detach()),
        "log_p": float(log_p[i].detach()),
    } for i in range(batch_size)]
    output = {
        "torch": torch.__version__, "gpu": torch.cuda.get_device_name(DEVICE),
        "batch_size": batch_size, "seed": seed, "alpha": 0.5,
        "loss": float(loss.detach()),
        "loss_leave_one_out": float(loss_loo.detach()),
        "global_preclip_norm": details["total_alpha_0p5"]["gradients"]["global"],
        "components": details,
    }
    OUT.write_text(json.dumps(output, indent=2))
    print(json.dumps({
        "batch_size": batch_size, "loss": output["loss"],
        "global_preclip_norm": output["global_preclip_norm"],
        "component_grad_norms": {key: value["gradients"]["global"]
                                 for key, value in details.items() if "gradients" in value},
        "output": str(OUT),
    }, indent=2))


if __name__ == "__main__":
    main()
