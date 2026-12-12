"""Deterministic stage schedules for nested MAR/DDPM classifier-free guidance.

p tracks outer MAR sampling progress. q tracks inner reverse sampling progress,
not numeric training timestep, sigma, or log-SNR.
"""
import math

SCHEDULES = ("constant", "ddpm_increasing", "ddpm_limited", "mar_increasing",
             "joint_increasing", "ddpm_decreasing", "mar_decreasing",
             "early_suppression")


def normalized_progress(mar_index, mar_steps, reverse_index, ddpm_steps):
    if mar_steps < 1 or ddpm_steps < 1:
        raise ValueError("step counts must be positive")
    if not 0 <= mar_index < mar_steps or not 0 <= reverse_index < ddpm_steps:
        raise IndexError("sampler index outside configured steps")
    p = mar_index / (mar_steps - 1) if mar_steps > 1 else 1.0
    q = reverse_index / (ddpm_steps - 1) if ddpm_steps > 1 else 1.0
    return p, q


def schedule_fraction(name, p, q):
    if not (math.isfinite(p) and math.isfinite(q) and 0 <= p <= 1 and 0 <= q <= 1):
        raise ValueError("p and q must be finite values in [0,1]")
    values = {
        "constant": 1.0,
        "ddpm_increasing": q,
        "ddpm_limited": float(0.25 <= q <= 0.75),
        "mar_increasing": p,
        "joint_increasing": p * q,
        "ddpm_decreasing": 1.0 - q,
        "mar_decreasing": 1.0 - p,
        "early_suppression": float(not (p < 0.4 and q < 0.4)),
    }
    try:
        return values[name]
    except KeyError as exc:
        raise KeyError("unknown CFG schedule: " + str(name)) from exc


def guidance_scale(name, mar_index, mar_steps, reverse_index, ddpm_steps, amplitude=3.5):
    if not math.isfinite(amplitude) or amplitude < 0:
        raise ValueError("amplitude must be finite and nonnegative")
    p, q = normalized_progress(mar_index, mar_steps, reverse_index, ddpm_steps)
    return 1.0 + amplitude * schedule_fraction(name, p, q)


def nominal_budget(name, mar_steps=18, ddpm_steps=50, amplitude=3.5):
    """Mean additional CFG scale over all sampler stage pairs."""
    return sum(guidance_scale(name, k, mar_steps, r, ddpm_steps, amplitude) - 1
               for k in range(mar_steps) for r in range(ddpm_steps)) / (mar_steps * ddpm_steps)


def budget_matched_constant_scale(name, mar_steps=18, ddpm_steps=50, amplitude=3.5):
    """Constant w with the same mean additional scale as a discrete schedule."""
    return 1.0 + nominal_budget(name, mar_steps, ddpm_steps, amplitude)


class GuidanceBudgetRecorder:
    """Accumulate realized CFG displacement over selected tokens, without grads."""
    def __init__(self):
        self._stages = {}

    def __call__(self, *, mar_index, reverse_index, scale, direction, token_groups=None):
        if reverse_index is None:
            raise ValueError("reverse index is required for realized-budget accounting")
        key = (int(mar_index), int(reverse_index))
        norms = direction.float().norm(dim=-1)
        group_sums = {}
        if token_groups is not None:
            groups = token_groups.detach().reshape(-1).to(device=norms.device)
            if groups.numel() != norms.numel():
                raise ValueError("token_groups must contain one id per guided token")
            for group in groups.unique(sorted=True):
                group_sums[int(group)] = norms[groups == group].sum()
        if key not in self._stages:
            self._stages[key] = {"scale": float(scale), "sum_direction_norm": norms.sum(),
                                 "selected_tokens": int(norms.numel()), "group_sums": group_sums}
        else:
            entry = self._stages[key]
            if entry["scale"] != float(scale):
                raise ValueError("scale changed within a MAR/DDPM stage")
            entry["sum_direction_norm"] = entry["sum_direction_norm"] + norms.sum()
            entry["selected_tokens"] += int(norms.numel())
            for group, value in group_sums.items():
                entry["group_sums"][group] = entry["group_sums"].get(group, 0) + value

    def summary(self):
        stages = []
        realized = 0.0
        for (mar_index, reverse_index), entry in sorted(self._stages.items()):
            direction_norm = float(entry["sum_direction_norm"].detach().cpu())
            added = (entry["scale"] - 1.0) * direction_norm
            realized += added
            per_group = {str(group): float((entry["scale"] - 1.0) * value.detach().cpu())
                         for group, value in sorted(entry["group_sums"].items())}
            stages.append({"mar_index": mar_index, "reverse_index": reverse_index,
                           "scale": entry["scale"], "selected_tokens": entry["selected_tokens"],
                           "sum_direction_l2_per_token": direction_norm,
                           "additional_cfg_displacement_sum": added,
                           "per_group_additional_cfg_displacement_sum": per_group})
        return {"norm_definition": "sum of L2 direction norms over valid selected-token vectors at each stage",
                "realized_additional_cfg_displacement_sum": realized, "stages": stages}
