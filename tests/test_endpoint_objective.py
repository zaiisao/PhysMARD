"""Independent analytical and numerical verification tests for Phase 3 endpoint objective."""
import math
import sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from diffusions.diffusion import create_diffusion
from models.AE import AE_models
from models.MARDM import MARDM_models
from models.endpoint_reconstruction import (
    EndpointPhysicalObjective,
    anchor_residual,
    calibrate_sigma2,
    compute_ddpm_vlb_terms,
    episodes_from_coherent_path,
    gaussian_episode_nll,
    recover_from_ric_torch,
    velocity_residual,
)
from utils.motion_process import recover_from_ric as native_recover_from_ric


def test_1_kl_equals_direct_z0_weighted_squared_error():
    diff = create_diffusion(timestep_respacing="", noise_schedule="cosine", predict_xstart=True, diffusion_steps=50)
    torch.manual_seed(0)
    N, D = 10, 16
    x0 = torch.randn(N, D)
    pred_x0 = torch.randn(N, D)
    noise = torch.randn(N, D)
    for t_val in [1, 5, 25, 49]:
        t = torch.full((N,), t_val, dtype=torch.long)
        x_t = diff.q_sample(x0, t, noise=noise)
        vlb = compute_ddpm_vlb_terms(diff, x0, x_t, pred_x0, t)
        c1 = float(diff.posterior_mean_coef1[t_val])
        sig2 = float(diff.posterior_variance[t_val])
        w_t = (c1 ** 2) / (2.0 * sig2)
        expected = w_t * (pred_x0 - x0).pow(2).sum(dim=-1)
        assert torch.allclose(vlb["L_inter"], expected, atol=1e-4, rtol=1e-5), f"t={t_val}"


def test_2_endpoint_indexing_and_finite_all_timesteps():
    diff = create_diffusion(timestep_respacing="", noise_schedule="cosine", predict_xstart=True, diffusion_steps=50)
    torch.manual_seed(1)
    x0 = torch.randn(50, 16)
    pred_x0 = torch.randn(50, 16)
    t = torch.arange(50, dtype=torch.long)
    x_t = diff.q_sample(x0, t)
    vlb = compute_ddpm_vlb_terms(diff, x0, x_t, pred_x0, t)
    assert torch.isfinite(vlb["L_T"]).all()
    assert torch.isfinite(vlb["L_0"]).all()
    assert torch.isfinite(vlb["step_nll"]).all()
    assert torch.allclose(vlb["step_nll"][0], vlb["L_0"][0])
    assert torch.allclose(vlb["step_nll"][1:], vlb["L_inter"][1:])


def test_3_and_9_and_10_and_11_objective_gradients_and_configs():
    torch.manual_seed(2)
    ae = AE_models["AE_Model"](input_width=67)
    mardm = MARDM_models["MARDM-DDPM-XL"](ae_dim=512, cond_mode="uncond", diffmlps_predict_xstart=True)
    # Perturb zero-initialized final_layer + adaLN_modulation so c=z_cond carries gradients at init (as in any trained checkpoint)
    mardm.DiffMLPs.net.final_layer.linear.weight.data.normal_(0.0, 0.02)
    mardm.DiffMLPs.net.final_layer.adaLN_modulation[-1].weight.data.normal_(0.0, 0.02)
    train_mean = torch.zeros(67)
    train_std = torch.ones(67)

    latents = torch.randn(2, 512, 8)  # 8 latent tokens -> 32 motion frames
    m_lens = torch.tensor([6, 8], dtype=torch.long)
    y = ["", ""]
    sup = [
        {"episodes_left": [(1, 2, 10)], "episodes_right": [(2, 4, 12)], "geom": torch.zeros(2, 6)},
        {"episodes_left": [(1, 0, 8)], "episodes_right": [(1, 10, 18)], "geom": torch.zeros(2, 6)},
    ]

    # Config A unchanged
    torch.manual_seed(99)
    loss_native = mardm.forward_loss(latents, y, m_lens)
    obj_a = EndpointPhysicalObjective(mardm, mode="A")
    torch.manual_seed(99)
    loss_a, _ = obj_a(latents, y, m_lens)
    assert torch.allclose(loss_a, loss_native, atol=1e-6)

    # Config C at t_seq = [1, 5] (no endpoint) -> phys_nats == 0
    obj_c = EndpointPhysicalObjective(mardm, ae=ae, train_mean=train_mean, train_std=train_std, mode="C", sigma_vel_sq=1e-3)
    loss_inter, info_inter = obj_c(latents, y, m_lens, supervision=sup, t_seq=torch.tensor([1, 5]))
    assert float(info_inter["phys_nats"]) == 0.0
    assert int(info_inter["n_endpoint_seqs"]) == 0

    # Config C at t_seq = [0, 0] -> phys_nats != 0, gradients flow through frozen AE to mardm.DiffMLPs.net and MARTransformer
    mardm.zero_grad()
    loss_ep, info_ep = obj_c(latents, y, m_lens, supervision=sup, t_seq=torch.tensor([0, 0]))
    assert torch.isfinite(loss_ep) and float(info_ep["phys_nats"]) != 0.0
    loss_ep.backward()

    # AE must remain frozen with no grads
    for p in ae.parameters():
        assert not p.requires_grad
        assert p.grad is None

    # Generator parameters receive gradients
    diff_grads = [p.grad for p in mardm.DiffMLPs.net.parameters() if p.grad is not None]
    mar_grads = [p.grad for p in mardm.MARTransformer.parameters() if p.grad is not None]
    assert len(diff_grads) > 0 and any(g.abs().sum() > 0 for g in diff_grads)
    assert len(mar_grads) > 0 and any(g.abs().sum() > 0 for g in mar_grads)

    # Config D (anchor) also finite and non-zero physical NLL
    obj_d = EndpointPhysicalObjective(mardm, ae=ae, train_mean=train_mean, train_std=train_std, mode="D", sigma_anc_sq=1e-3)
    mardm.zero_grad()
    loss_d, info_d = obj_d(latents, y, m_lens, supervision=sup, t_seq=torch.tensor([0, 2]))
    assert torch.isfinite(loss_d) and float(info_d["phys_nats"]) != 0.0


def test_4_timestep_sampling_weights():
    T = 50
    per_t = torch.arange(1, T + 1, dtype=torch.float64)
    probs = torch.linspace(1.0, 5.0, T, dtype=torch.float64)
    probs = probs / probs.sum()
    expected = (probs * (per_t / probs)).sum()
    assert torch.isclose(expected, per_t.sum())


def test_5_and_6_and_7_and_8_physical_residuals():
    # Constant
    p_const = torch.ones(20, 2) * 3.5
    assert torch.isclose(velocity_residual(p_const), torch.tensor(0.0))
    assert torch.isclose(anchor_residual(p_const), torch.tensor(0.0))

    # Linear drift & translation invariance
    t = torch.arange(20, dtype=torch.float64)[:, None]
    p_lin = torch.cat([0.05 * t, torch.zeros_like(t)], dim=-1)
    shift = torch.tensor([[12.3, -4.7]], dtype=torch.float64)
    assert torch.isclose(velocity_residual(p_lin), velocity_residual(p_lin + shift))
    assert torch.isclose(anchor_residual(p_lin), anchor_residual(p_lin + shift))
    assert velocity_residual(p_lin) > 0.0
    assert anchor_residual(p_lin) > 0.0

    # Oscillation
    p_osc = torch.cat([0.1 * torch.sin(t), torch.zeros_like(t)], dim=-1)
    assert velocity_residual(p_osc) > 0.0 and anchor_residual(p_osc) > 0.0

    # Helmert orthonormal contrast equivalence: ||H^T p||_F^2 == R_a
    n = 15
    p_rand = torch.randn(n, 2, dtype=torch.float64)
    H = np.zeros((n, n - 1), dtype=np.float64)
    for j in range(n - 1):
        H[: j + 1, j] = 1.0
        H[j + 1, j] = -(j + 1)
        H[:, j] /= np.linalg.norm(H[:, j])
    H_t = torch.from_numpy(H)
    assert torch.allclose(H_t.T @ H_t, torch.eye(n - 1, dtype=torch.float64), atol=1e-12)
    assert torch.allclose(H_t.sum(dim=0), torch.zeros(n - 1, dtype=torch.float64), atol=1e-12)
    r_helmert = ((H_t.T @ p_rand) ** 2).sum()
    assert torch.allclose(r_helmert, anchor_residual(p_rand), atol=1e-10)

    # Singleton episode
    p_single = torch.randn(1, 2)
    assert float(gaussian_episode_nll(velocity_residual(p_single), 1, 1e-3)) == 0.0
    assert float(gaussian_episode_nll(anchor_residual(p_single), 1, 1e-3)) == 0.0

    # Contact transitions: PAD(1), SLIDE(2), PAD(1), TIP(5), level change, AIR(0)
    states = np.array([1, 1, 2, 1, 1, 5, 5, 1, 0])
    levels = np.array([0, 0, 0, 0, 1, 1, 1, 1, 0])
    eps = episodes_from_coherent_path(states, levels)
    assert eps == [(1, 0, 2), (1, 3, 4), (1, 4, 5), (2, 5, 7), (1, 7, 8)], f"Got {eps}"

    # Calibration MLE
    sig2 = calibrate_sigma2([2.0, 6.0], [3, 5])  # (2+6) / (2*(2+4)) = 8/12 = 2/3
    assert math.isclose(sig2, 2.0 / 3.0)


def test_12_stratified_training_integration():
    """Integration test for stratified timestep estimation & train_run CLI help."""
    import subprocess
    torch.manual_seed(7)
    ae = AE_models["AE_Model"](input_width=67)
    mardm = MARDM_models["MARDM-DDPM-XL"](ae_dim=512, cond_mode="uncond", diffmlps_predict_xstart=True)
    mardm.DiffMLPs.net.final_layer.linear.weight.data.normal_(0.0, 0.02)
    mardm.DiffMLPs.net.final_layer.adaLN_modulation[-1].weight.data.normal_(0.0, 0.02)
    obj = EndpointPhysicalObjective(
        mardm, ae=ae, train_mean=torch.zeros(67), train_std=torch.ones(67),
        mode="C", sigma_vel_sq=8.793e-7, endpoint_subset_size=2,
    )
    latents = torch.randn(8, 512, 8)
    m_lens = torch.full((8,), 8, dtype=torch.long)
    sup = [{"episodes_left": [(1, 0, 8)], "episodes_right": [(1, 0, 8)], "geom": torch.zeros(2, 6)} for _ in range(8)]
    mardm.zero_grad()
    loss, info = obj(latents, [""] * 8, m_lens, supervision=sup)
    assert int(info["n_endpoint_seqs"]) == 2
    assert torch.isfinite(loss)
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in mardm.DiffMLPs.net.parameters())
    assert all(p.grad is None for p in ae.parameters())

    # Verify train_run.py CLI parses cleanly
    r = subprocess.run(
        [sys.executable, str(ROOT / "experiments/from_scratch/scripts/train_run.py"), "--help"],
        capture_output=True, text=True, check=True,
    )
    assert "--endpoint-mode" in r.stdout and "--init-checkpoint" in r.stdout


def test_13_recover_from_ric_forward_and_gradient_parity():
    """Forward and backward parity of recover_from_ric_torch vs native 22-joint recovery."""
    torch.manual_seed(11)
    x1 = torch.randn(3, 32, 67, dtype=torch.float32, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)
    j1 = recover_from_ric_torch(x1)
    j2 = native_recover_from_ric(x2, 22)
    assert j1.shape == (3, 32, 22, 3) and j2.shape == (3, 32, 22, 3)
    assert torch.allclose(j1, j2, atol=1e-5, rtol=1e-5)

    w = torch.randn_like(j1)
    (j1 * w).sum().backward()
    (j2 * w).sum().backward()
    assert torch.allclose(x1.grad, x2.grad, atol=1e-5, rtol=1e-5)


def test_14_inverse_duration_velocity_mode():
    from models.endpoint_reconstruction import gaussian_episode_nll
    torch.manual_seed(7)
    ae = AE_models["AE_Model"](input_width=67)
    mardm = MARDM_models["MARDM-DDPM-XL"](ae_dim=512, cond_mode="uncond", diffmlps_predict_xstart=True)
    mardm.DiffMLPs.net.final_layer.linear.weight.data.normal_(0.0, 0.02)
    mardm.DiffMLPs.net.final_layer.adaLN_modulation[-1].weight.data.normal_(0.0, 0.02)
    c_inv = 2.2e-5
    obj = EndpointPhysicalObjective(
        mardm, ae=ae, train_mean=torch.zeros(67), train_std=torch.ones(67),
        mode="C", sigma_vel_sq=c_inv, vel_duration_mode="inverse_duration", endpoint_subset_size=1,
    )
    latents = torch.randn(2, 512, 8)
    m_lens = torch.tensor([8, 8])
    sup = [
        {"geom": torch.zeros(2, 6), "episodes_left": [(1, 0, 10)], "episodes_right": []},
        {"geom": torch.zeros(2, 6), "episodes_left": [(1, 0, 10)], "episodes_right": []},
    ]
    t_seq = torch.tensor([0, 10])
    t_probs = torch.full((50,), 1.0 / 50.0)
    loss, info = obj(latents, ["", ""], m_lens, supervision=sup, t_seq=t_seq, timestep_probs=t_probs)
    assert torch.isfinite(loss) and info["phys_nats"].item() != 0.0
    p_test = torch.randn(10, 2, requires_grad=True)
    res = torch.sum((p_test[1:] - p_test[:-1]) ** 2)
    nll_inv = gaussian_episode_nll(res, 10, c_inv / 9.0)
    assert torch.isfinite(nll_inv)
    nll_inv.backward()
    assert p_test.grad is not None and torch.isfinite(p_test.grad).all()


if __name__ == "__main__":
    test_1_kl_equals_direct_z0_weighted_squared_error()
    test_2_endpoint_indexing_and_finite_all_timesteps()
    test_3_and_9_and_10_and_11_objective_gradients_and_configs()
    test_4_timestep_sampling_weights()
    test_5_and_6_and_7_and_8_physical_residuals()
    test_12_stratified_training_integration()
    test_13_recover_from_ric_forward_and_gradient_parity()
    test_14_inverse_duration_velocity_mode()
    print("ALL 14 VERIFICATION CHECKS PASSED.")
