import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from models.AE import AE_models
from models.MARDM import MARDM
from models.PhysMARD import physmard_ddpm_xl
from models.contact_cvae import TextContactPrior, sample_geometry_prior, score_function_loss
from models.foot_contact_vae.inference import (
    DEFAULT_CHECKPOINT, _augmented_support_potentials, _log_state_path_probability,
    _support_hypotheses, _support_log_prior, chain_log_partition, load_model,
    make_batch, sample_support_height_posterior,
)
from utils.motion_process import recover_from_ric

DEVICE = torch.device("cuda:0")
RUN = ROOT / "private/port_mini_validation_20261117"
ARCHIVE = ROOT / "analysis/contact_cvae_sandbox/experiments/contact_cvae/runs/joint16_seed20261028"
OUT = ROOT / "private/gradient_probe_20261118/gradient_terms.json"


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def grad_summary(loss, named_groups):
    if not loss.requires_grad:
        return {
            **{group: {"norm": 0.0, "max_abs": 0.0} for group in named_groups},
            "global": {"norm": 0.0, "max_abs": 0.0},
            "largest_tensors": [],
        }
    names, params = [], []
    for group, group_params in named_groups.items():
        for name, parameter in group_params:
            if parameter.requires_grad:
                names.append((group, name))
                params.append(parameter)
    grads = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
    result = {group: {"norm": 0.0, "max_abs": 0.0} for group in named_groups}
    per_tensor = []
    squares = {group: 0.0 for group in named_groups}
    for (group, name), grad in zip(names, grads):
        if grad is None:
            continue
        g = grad.detach().double()
        norm = float(g.norm())
        squares[group] += norm * norm
        result[group]["max_abs"] = max(result[group]["max_abs"], float(g.abs().max()))
        per_tensor.append({"name": f"{group}.{name}", "norm": norm, "max_abs": float(g.abs().max())})
    for group in named_groups:
        result[group]["norm"] = math.sqrt(squares[group])
    per_tensor.sort(key=lambda row: row["norm"], reverse=True)
    result["global"] = {
        "norm": math.sqrt(sum(squares.values())),
        "max_abs": max((row["max_abs"] for row in per_tensor), default=0.0),
    }
    result["largest_tensors"] = per_tensor[:12]
    return result


def physmard_nll_with_parts(model, latents, captions, lengths, *, geometry,
                            contact_states, decoder=None, motion_mean=None,
                            motion_std=None, frame_lengths=None,
                            foot_height_bias=0.0, foot_height_sigma=0.02,
                            **kwargs):
    result = MARDM.forward_autoregressive_nll(
        model, latents, captions, lengths,
        geometry=geometry, contact_states=contact_states, **kwargs,
    )
    result["diffusion_only_nll"] = result["per_example_nll_bound"]
    if decoder is None:
        result["contact_physics_tensor"] = torch.zeros_like(result["per_example_nll_bound"])
        result["floor_physics_tensor"] = torch.zeros_like(result["per_example_nll_bound"])
        return result

    predicted_latents = result["predicted_tokens"].transpose(1, 2)
    predicted_motion = decoder(predicted_latents)
    if predicted_motion.shape[-1] != 67 and predicted_motion.shape[1] == 67:
        predicted_motion = predicted_motion.transpose(1, 2)
    motion = predicted_motion.float() * motion_std[None, None] + motion_mean[None, None]
    joints = recover_from_ric(motion, 22)
    frame_lengths = torch.as_tensor(frame_lengths, device=motion.device, dtype=torch.long)
    residual = model.contact_sticking_residual(
        joints, geometry.reshape(-1, 2, 6), contact_states, frame_lengths,
        ground_height=foot_height_bias,
    )
    timestep = torch.randint(
        model.DiffMLPs.train_diffusion.num_timesteps,
        (len(frame_lengths),), device=motion.device,
    )
    sigma_t = torch.as_tensor(
        model.DiffMLPs.train_diffusion.posterior_variance,
        device=motion.device, dtype=torch.float64,
    )[timestep.clamp_min(1)]
    contact = (0.0003890523122530724 * residual.double() / (2.0 * sigma_t)).to(
        result["per_example_nll_bound"].dtype
    )
    valid_frames = torch.arange(joints.shape[1], device=motion.device)[None] < frame_lengths[:, None]
    floor = model.ground_penetration_nll(
        joints, valid_frames, foot_height_bias, foot_height_sigma, timestep,
        return_per_example=True,
    ).to(result["per_example_nll_bound"].dtype)
    result["contact_physics_tensor"] = contact
    result["floor_physics_tensor"] = floor
    result["per_example_nll_bound"] = result["per_example_nll_bound"] + contact + floor
    return result


def posterior_path_log_prob(model, joints, states, geometry, levels):
    batch = make_batch(joints, geometry.device)
    ankle, toe, lengths = batch["ankle"], batch["toe"], batch["lengths"]
    hypotheses = _support_hypotheses(levels)
    prior = torch.stack([_support_log_prior(levels, subset) for subset in hypotheses])
    prior = prior - torch.logsumexp(prior, dim=0)
    log_weights, partitions = [], []
    for index, subset in enumerate(hypotheses):
        init, frame, edge = _augmented_support_potentials(
            model, ankle, toe, lengths, geometry, levels, subset
        )
        log_z = chain_log_partition(init, frame, edge, lengths)
        partitions.append(log_z)
        log_weights.append(prior[index] + log_z.sum())
    log_q_h = torch.log_softmax(torch.stack(log_weights), dim=0)
    path_scores = []
    for index, subset in enumerate(hypotheses):
        init, frame, edge = _augmented_support_potentials(
            model, ankle, toe, lengths, geometry, levels, subset
        )
        conditional = sum(
            _log_state_path_probability(
                init[foot], frame[foot], edge[foot], states[foot], len(subset)
            ) - partitions[index][foot]
            for foot in range(2)
        )
        path_scores.append(log_q_h[index] + conditional)
    return torch.logsumexp(torch.stack(path_scores), dim=0)


def main():
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    if not torch.cuda.is_available():
        raise RuntimeError("GPU access is required for this investigation")

    results = json.loads((RUN / "results.json").read_text())
    config = json.loads((ARCHIVE / "configuration.json").read_text())
    seed = int(config["seed"])
    rows = [row for arm in results["arms"].values() for row in arm["steps"]]
    worst = max(rows, key=lambda row: row["global_preclip_gradient_norm"])
    step = int(worst["step"])
    epoch = (step - 1) // len(config["training_motion_ids"])
    motion_id = worst["motion_id"]
    example_index = config["training_motion_ids"].index(motion_id)
    step_seed = seed + 100000 + epoch * 1000 + example_index

    ae = AE_models["AE_Model"](input_width=67)
    ae_ckpt = torch.load(ROOT / "checkpoints/t2m/AE/model/latest.tar", map_location="cpu", weights_only=False)
    ae.load_state_dict(ae_ckpt["ae"], strict=True)
    ae.to(DEVICE).eval().requires_grad_(False)

    data_root = ROOT / "datasets/HumanML3D"
    mean_np = np.load(data_root / "Mean.npy").astype(np.float32)
    std_np = np.load(data_root / "Std.npy").astype(np.float32)
    mean = torch.as_tensor(mean_np, device=DEVICE)
    std = torch.as_tensor(std_np, device=DEVICE)
    raw = np.load(data_root / "new_joint_vecs" / f"{motion_id}.npy").astype(np.float32)
    frames = min(len(raw), 160) // 4 * 4
    raw = raw[:frames, :len(mean_np)]
    normalized = (raw - mean_np) / np.maximum(std_np, 1e-8)
    motion = torch.from_numpy(normalized[None]).to(DEVICE)
    with torch.no_grad():
        latents = ae.encode(motion)
    joints = recover_from_ric(torch.from_numpy(raw[None]).to(DEVICE), 22)[0]
    motion_lengths = torch.tensor([frames], device=DEVICE)
    latent_lengths = torch.tensor([latents.shape[-1]], device=DEVICE)
    caption = config["training_captions"][example_index]

    clip_path = ROOT / "analysis/contact_cvae_sandbox/cache/clip/ViT-B-32.pt"
    model = physmard_ddpm_xl(
        ae_dim=512, cond_mode="text", use_kl=True,
        clip_version=str(clip_path), contact_conditioning=True,
    ).to(DEVICE)
    initial_path = ARCHIVE / "shared_initial.pt"
    initial = torch.load(str(initial_path), map_location="cpu", weights_only=False, mmap=True)
    model.load_state_dict(initial["mardm"], strict=False)
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(not name.startswith("clip_model."))
    foot = load_model(DEVICE, DEFAULT_CHECKPOINT)
    foot.load_state_dict(initial["foot"], strict=True)
    foot.requires_grad_(True)
    prior = TextContactPrior(text_dim=512, hidden_dim=256).to(DEVICE)
    prior.load_state_dict(initial["text_prior"], strict=True)
    model.train(); foot.train(); prior.train()

    bias = results["metadata"]["physical_height_bias"]
    sigma = results["metadata"]["physical_height_sigma"]
    decoder_args = {
        "decoder": ae.decode, "motion_mean": mean, "motion_std": std,
        "frame_lengths": motion_lengths,
        "foot_height_bias": bias, "foot_height_sigma": sigma,
    }
    named_groups = {
        "mardm": list(model.named_parameters()),
        "foot": list(foot.named_parameters()),
        "text_prior": list(prior.named_parameters()),
    }

    all_outputs = {}
    for include_physics in (False, True):
        seed_all(step_seed)
        text = model.encode_text([caption])
        generator = torch.Generator(device=DEVICE).manual_seed(step_seed + 1)
        post = sample_support_height_posterior(
            joints, foot, generator=generator,
        )
        geometry_q = post["geometry"]
        states_q = torch.zeros(1, 2, latents.shape[-1] * 4, dtype=torch.long, device=DEVICE)
        states_q[:, :, :frames] = post["contact_states"][0]
        geometry_kl = post["geometry_kl"]
        log_q = post["log_q_contact_path"]
        if not include_physics:
            logq_attribution = {}
            variants = {
                "full": (geometry_q[0], post["support_levels"]),
                "detach_sampled_geometry": (geometry_q[0].detach(), post["support_levels"]),
                "detach_candidate_heights": (geometry_q[0], post["support_levels"].detach()),
                "detach_both_geometry_paths": (geometry_q[0].detach(), post["support_levels"].detach()),
            }
            for label, (geometry_arg, levels_arg) in variants.items():
                logq_value = posterior_path_log_prob(
                    foot, joints, post["contact_states"][0], geometry_arg, levels_arg,
                )
                logq_attribution[label] = {
                    "value": float(logq_value.detach()),
                    "gradients": grad_summary(logq_value, {
                        "foot": list(foot.named_parameters()),
                    }),
                }

        sides = torch.arange(2, device=DEVICE)[None].expand(1, -1).reshape(-1)
        geometry_p = sample_geometry_prior(
            foot.geometry_mean[sides], foot.geometry_cov[sides], generator,
        ).reshape(1, 12)
        states_p = prior.sample(
            text, motion_lengths, generator=generator,
        )
        log_p = prior.log_prob(states_p, text, motion_lengths)
        if states_p.shape[-1] < states_q.shape[-1]:
            states_p = torch.nn.functional.pad(states_p, (0, states_q.shape[-1] - states_p.shape[-1]))
        order = model._sample_ar_order(
            latent_lengths, latents.shape[-1], DEVICE,
            torch.Generator(device=DEVICE).manual_seed(step_seed + 2),
        )
        common = {"order": order, "condition": text, "copies": 4}
        physical = decoder_args if include_physics else {}
        q_result = physmard_nll_with_parts(
            model, latents, [caption], latent_lengths,
            geometry=geometry_q, contact_states=states_q, **common, **physical,
        )
        p_result = physmard_nll_with_parts(
            model, latents, [caption], latent_lengths,
            geometry=geometry_p, contact_states=states_p, **common, **physical,
        )
        q_nll = q_result["per_example_nll_bound"]
        p_nll = p_result["per_example_nll_bound"]
        contact_kl = log_q - log_p
        q_path_cost = q_nll + contact_kl
        q_score = score_function_loss(-q_path_cost, log_q, torch.zeros_like(log_q))
        p_score = score_function_loss(-p_nll, log_p, torch.zeros_like(log_p))
        q_terms = q_nll.mean() + geometry_kl.mean() + contact_kl.mean()
        p_terms = p_nll.mean()
        components = {
            "q_diffusion_likelihood": q_result["diffusion_only_nll"].mean(),
            "q_contact_physics_likelihood": q_result["contact_physics_tensor"].mean(),
            "q_floor_physics_likelihood": q_result["floor_physics_tensor"].mean(),
            "q_geometry_kl": geometry_kl.mean(),
            "q_contact_kl": contact_kl.mean(),
            "q_score_function": q_score,
            "p_diffusion_likelihood": p_result["diffusion_only_nll"].mean(),
            "p_contact_physics_likelihood": p_result["contact_physics_tensor"].mean(),
            "p_floor_physics_likelihood": p_result["floor_physics_tensor"].mean(),
            "p_score_function": p_score,
        }
        components["q_direct_terms"] = q_terms
        components["p_direct_terms"] = p_terms
        components["total_alpha_1"] = q_terms + q_score
        components["total_alpha_0p5"] = 0.5 * (q_terms + q_score) + 0.5 * (p_terms + p_score)
        components["total_alpha_0"] = p_terms + p_score

        rows = {}
        for name, value in components.items():
            rows[name] = {"value": float(value.detach()), "gradients": grad_summary(value, named_groups)}
        all_outputs["with_physics" if include_physics else "without_physics"] = {
            "motion_id": motion_id,
            "step": step,
            "seed": step_seed,
            "recorded_preclip_norm": worst["global_preclip_gradient_norm"],
            "components": rows,
            "log_q": float(log_q.detach()),
            "log_p": float(log_p.detach()),
            "q_nll": float(q_nll.detach().mean()),
            "p_nll": float(p_nll.detach().mean()),
            "contact_states_unique": torch.unique(post["contact_states"]).tolist(),
            "support_levels": post["support_levels"].detach().cpu().tolist(),
        }
        if not include_physics:
            all_outputs["posterior_log_q_attribution"] = logq_attribution
        del q_result, p_result, components
        torch.cuda.empty_cache()

    output = {
        "environment": {"torch": torch.__version__, "gpu": torch.cuda.get_device_name(DEVICE)},
        "reference": str(RUN / "results.json"),
        "checkpoint": str(initial_path),
        "investigation": "isolated gradient-component probe; no optimizer updates",
        "result": all_outputs,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(output, indent=2))
    print(json.dumps({
        "motion_id": motion_id,
        "step": step,
        "recorded_preclip_norm": worst["global_preclip_gradient_norm"],
        "output": str(OUT),
        "terms_with_physics": {
            key: value["value"] for key, value in all_outputs["with_physics"]["components"].items()
        },
    }, indent=2))


if __name__ == "__main__":
    main()
