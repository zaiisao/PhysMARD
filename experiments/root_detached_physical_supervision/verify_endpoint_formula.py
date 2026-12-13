#!/usr/bin/env python3
"""Check the native epsilon-to-clean formula against the repository DDPM path."""
import json
from pathlib import Path

import torch
from torch import nn

from diffusions.diffusion import create_diffusion


class FixedEpsilon(nn.Module):
    def __init__(self, epsilon):
        super().__init__()
        self.epsilon = epsilon

    def forward(self, x, t, c=None):
        return self.epsilon


def main():
    torch.manual_seed(71)
    diffusion = create_diffusion(timestep_respacing="", noise_schedule="cosine", use_kl=False)
    x0 = torch.randn(64, 512)
    epsilon = torch.randn_like(x0)
    t = torch.zeros(64, dtype=torch.long)
    xt = diffusion.q_sample(x0, t, noise=epsilon)
    alpha_bar0 = torch.as_tensor(diffusion.alphas_cumprod[0], dtype=xt.dtype)
    formula = (xt - (1.0 - alpha_bar0).sqrt() * epsilon) / alpha_bar0.sqrt()
    native = diffusion.training_losses(FixedEpsilon(epsilon), x0, t, {}, noise=epsilon)["pred_xstart"]
    error = float((formula - native).abs().max().item())
    reconstruction_error = float((formula - x0).abs().max().item())
    if not torch.isfinite(formula).all() or error > 3e-6 or reconstruction_error > 3e-6:
        raise RuntimeError(f"Endpoint epsilon recovery unstable: native={error} vs clean={reconstruction_error}")
    result = {
        "status": "passed",
        "prediction_parameterization": "epsilon",
        "num_timesteps": int(diffusion.num_timesteps),
        "alpha_bar_0": float(diffusion.alphas_cumprod[0]),
        "formula_vs_native_pred_xstart_max_abs": error,
        "formula_vs_known_clean_latent_max_abs": reconstruction_error,
        "finite": True,
    }
    out = Path(__file__).parent / "results" / "endpoint_formula_check.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
