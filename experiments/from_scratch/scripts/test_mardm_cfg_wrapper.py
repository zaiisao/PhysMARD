"""CPU regression for selected-token pairing at CFG=1 and scheduled CFG."""
import torch
from models.MARDM import MARDM


class FakeDiff:
    def __init__(self): self.seen = []
    def sample(self, z, temperature, cfg, **kwargs):
        self.seen.append((z.shape[0], cfg, kwargs.get("cfg_schedule")))
        n = z.shape[0] // 2 if kwargs.get("cfg_schedule") is not None or cfg != 1 else z.shape[0]
        out = z[:n, :2].contiguous()
        return torch.cat((out, out), dim=0) if n != z.shape[0] else out


class Harness:
    ae_dim = 2
    DiffMLPs = FakeDiff()
    def forward(self, latents, cond_vector, padding_mask, force_mask=False, mask=None, contact=None):
        base = torch.ones((*latents.shape[:2], 3)) * (0.0 if force_mask else 1.0)
        return base


h = Harness()
latents = torch.zeros(2, 4, 2)
cond = torch.zeros(2, 2)
padding = torch.zeros(2, 4, dtype=torch.bool)
mask = torch.tensor([[1, 0, 1, 0], [0, 1, 0, 0]], dtype=torch.bool)

for cfg, schedule in ((1, None), (1, "ddpm_increasing"), (4.5, None), (4.5, "joint_increasing")):
    out = MARDM.forward_with_CFG(h, latents.clone(), cond, padding, cfg=cfg,
                                 mask=mask, cfg_schedule=schedule,
                                 mar_index=0, mar_steps=18)
    assert out.shape == latents.shape and torch.isfinite(out).all()
    assert torch.equal(out[~mask], latents[~mask])
print("MARDM selected-token wrapper: CFG1, CFG4.5 and scheduled pairing passed")
print("calls:", h.DiffMLPs.seen)
