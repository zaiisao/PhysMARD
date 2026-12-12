"""Tiny integration/replay checks against the repository Gaussian sampler.
Run with CUDA_VISIBLE_DEVICES=<free GPU> and the project MARDM environment.
"""
import torch
from diffusions.diffusion import create_diffusion
from experiments.from_scratch.scripts.cfg_schedule import guidance_scale

assert torch.cuda.is_available(), "CUDA is required for the repository sampler"
device = torch.device("cuda")
diffusion = create_diffusion(timestep_respacing="4", noise_schedule="cosine", diffusion_steps=8)


class PairedToy:
    def __call__(self, x, t, c, cfg_scale=1.0, cfg_schedule=None,
                 mar_index=0, mar_steps=18, reverse_index=None, ddpm_steps=None):
        half = x[:x.shape[0] // 2]
        paired_x = torch.cat((half, half), dim=0)
        # Same conditional and unconditional branch inputs, as the real wrapper.
        eps_c = paired_x[:half.shape[0]] * .03 + .2
        eps_u = paired_x[half.shape[0]:] * .03 - .1
        if cfg_schedule is not None:
            cfg_scale = guidance_scale(cfg_schedule, mar_index, mar_steps,
                                       reverse_index, ddpm_steps)
        guided = eps_u + cfg_scale * (eps_c - eps_u)
        return torch.cat((guided, guided), dim=0)


def sample(schedule=None, scale=4.5, mar_index=0):
    torch.manual_seed(217)
    noise = torch.randn(4, 3, device=device)
    model = PairedToy()
    kwargs = dict(c=torch.zeros(4, 1, device=device), cfg_scale=scale)
    if schedule is not None:
        kwargs.update(cfg_schedule=schedule, mar_index=mar_index, mar_steps=18)
    return diffusion.p_sample_loop(
        model, noise.shape, noise, clip_denoised=False, model_kwargs=kwargs,
        device=device, temperature=.8,
        **({"cfg_schedule": schedule, "mar_index": mar_index, "mar_steps": 18}
           if schedule is not None else {}),
    )


baseline = sample()
constant = sample("constant")
assert torch.equal(baseline, constant), (baseline - constant).abs().max().item()
for name in ("ddpm_increasing", "ddpm_limited", "mar_increasing", "joint_increasing",
             "ddpm_decreasing", "mar_decreasing", "early_suppression"):
    for k in (0, 8, 17):
        result = sample(name, mar_index=k)
        assert result.shape == (4, 3) and torch.isfinite(result).all()
print("CUDA paired-branch constant parity: exact")
print("CUDA scheduled stage smoke: 7 schedules x 3 MAR passes, finite outputs")
print("device:", torch.cuda.get_device_name(device))
