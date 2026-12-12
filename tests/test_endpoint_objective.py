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


def test_15_vertical_shift_counterexample_and_height_residual():
    """Verify velocity_residual vertical-shift nullspace and explicit support_height_residual / nonpenetration."""
    from models.endpoint_reconstruction import (
        nonpenetration_diagnostics,
        support_height_residual,
        support_point_positions_torch,
        velocity_residual,
    )
    dtype = torch.float64
    n = 30
    ankle = torch.tensor([0.0, 0.05, 0.0], dtype=dtype).repeat(1, n, 1)
    toe = ankle + torch.tensor([0.20, 0.0, 0.0], dtype=dtype)
    geom = torch.tensor([[0.0, -0.25, 0.5, -0.25, 1.0, -0.25]], dtype=dtype)
    p0 = support_point_positions_torch(ankle, toe, geom)[0, :, 1]
    torch.testing.assert_close(p0[..., 1], torch.zeros_like(p0[..., 1]))

    for height in [0.0, 0.18, 0.36]:
        h = torch.full((1, n), height, dtype=dtype, requires_grad=True)
        shift = torch.stack([torch.zeros_like(h), h, torch.zeros_like(h)], dim=-1)
        p = support_point_positions_torch(ankle + shift, toe + shift, geom)[0, :, 1]
        loss = velocity_residual(p[:, [0, 2]]) / (2.0 * 9.26723980366322e-7)
        (grad,) = torch.autograd.grad(loss, h)
        assert abs(loss.item()) < 1e-15 and grad.abs().max().item() < 1e-15
        h_res = support_height_residual(p, target_height=0.0)
        assert math.isclose(h_res.item(), n * (height ** 2), rel_tol=1e-12, abs_tol=1e-12)

    # Time-varying vertical shift is also invisible to horizontal velocity, but detected by support_height_residual
    h_ramp = torch.linspace(0.0, 0.36, n, dtype=dtype)[None].requires_grad_(True)
    shift_r = torch.stack([torch.zeros_like(h_ramp), h_ramp, torch.zeros_like(h_ramp)], dim=-1)
    p_r = support_point_positions_torch(ankle + shift_r, toe + shift_r, geom)[0, :, 1]
    (g_v,) = torch.autograd.grad(velocity_residual(p_r[:, [0, 2]]), h_ramp, retain_graph=True)
    torch.testing.assert_close(g_v, torch.zeros_like(g_v))
    h_res_r = support_height_residual(p_r, target_height=0.0)
    (g_h,) = torch.autograd.grad(h_res_r, h_ramp)
    assert g_h.abs().max().item() > 0.5

    # Nonpenetration diagnostics below floor (-0.02 m)
    p_pen = p0.clone()
    p_pen[:, 1] = -0.02
    diag = nonpenetration_diagnostics(p_pen, floor_height=0.0)
    assert math.isclose(diag["support_pen_mean_mm"], 20.0, rel_tol=1e-6)
    assert math.isclose(diag["support_pen_gt5mm"], 1.0, rel_tol=1e-6)


def test_16_temporal_degeneracy_and_schedule_thresholds():
    """Verify directional vs alternating temporal degeneracy and actual DDPM50 schedule parameters."""
    from models.endpoint_reconstruction import gaussian_episode_nll, velocity_residual
    sigma_p = 9.26723980366322e-7
    c_q = 2.1993878435933332e-5
    m = 100
    d1 = torch.zeros((m, 2), dtype=torch.float64)
    d1[:, 0] = 0.001
    d2 = torch.zeros((m, 2), dtype=torch.float64)
    d2[:, 0] = 0.001 * ((-1.0) ** torch.arange(m, dtype=torch.float64))
    p1 = torch.cat([torch.zeros(1, 2, dtype=torch.float64), torch.cumsum(d1, dim=0)], dim=0)
    p2 = torch.cat([torch.zeros(1, 2, dtype=torch.float64), torch.cumsum(d2, dim=0)], dim=0)
    r1 = velocity_residual(p1)
    r2 = velocity_residual(p2)
    assert math.isclose(r1.item(), r2.item(), rel_tol=1e-12)
    assert math.isclose(gaussian_episode_nll(r1, m + 1, sigma_p).item(), gaussian_episode_nll(r2, m + 1, sigma_p).item(), rel_tol=1e-12)
    assert math.isclose(gaussian_episode_nll(r1, m + 1, c_q / m).item(), gaussian_episode_nll(r2, m + 1, c_q / m).item(), rel_tol=1e-12)

    mardm = MARDM_models["MARDM-DDPM-XL"](ae_dim=512, cond_mode="uncond", diffmlps_predict_xstart=True)
    diff = mardm.DiffMLPs.train_diffusion
    n_t = 50
    f = lambda t: np.cos((t + 0.008) / 1.008 * np.pi / 2.0) ** 2
    b = np.array([min(1.0 - f((i + 1) / n_t) / f(i / n_t), 0.999) for i in range(n_t)])
    ab = np.cumprod(1.0 - b)
    prev = np.r_[1.0, ab[:-1]]
    post = b * (1.0 - prev) / (1.0 - ab)
    assert math.isclose(float(diff.posterior_variance[1]), float(post[1]), rel_tol=1e-6)
    assert math.isclose(float(diff.alphas_cumprod[0]), float(ab[0]), rel_tol=1e-6)


def test_17_anchor_hessian_and_exact_newton_step():
    """Verify analytical anchor Hessian & exact translation-only Newton step against recover_from_ric_torch + support_point_positions_torch."""
    from models.endpoint_reconstruction import anchor_residual, recover_from_ric_torch, support_point_positions_torch, velocity_residual
    dtype = torch.float64
    for n in [10, 30]:
        rng = np.random.default_rng(n)
        D = np.diff(np.eye(n), axis=0)
        C = np.tril(np.ones((n, n - 1)), k=-1)
        A = C - C.mean(axis=0)
        H_ana = A.T @ A
        exact_inv = D @ D.T
        np.testing.assert_allclose(H_ana @ exact_inv, np.eye(n - 1), atol=1e-11)
        np.testing.assert_allclose(np.linalg.cond(H_ana), 1.0 / (np.tan(np.pi / (2.0 * n)) ** 2), rtol=1e-9)

        data = torch.zeros(1, n, 67, dtype=dtype)
        # Fixed non-zero local ankle/toe pose; zero root yaw (data[..., 0]=0) so data[..., 1:3] are root (dx, dz) increments
        data[0, :, 4 + 6 * 3 : 4 + 6 * 3 + 3] = torch.tensor([0.1, 0.05, 0.0], dtype=dtype)   # joint 7 (left ankle)
        data[0, :, 4 + 9 * 3 : 4 + 9 * 3 + 3] = torch.tensor([0.1, 0.05, 0.2], dtype=dtype)   # joint 10 (left toe)
        u_init = torch.from_numpy(rng.normal(scale=0.01, size=(n - 1, 2))).to(dtype)
        geom = torch.tensor([[0.0, -0.25, 0.5, -0.25, 1.0, -0.25]], dtype=dtype)

        def loss_from_u(u_var):
            d_var = data.clone()
            d_var[0, :-1, 1:3] = u_var
            j = recover_from_ric_torch(d_var)
            pts = support_point_positions_torch(j[:, :, 7], j[:, :, 10], geom)
            return 0.5 * anchor_residual(pts[0, :, 1, [0, 2]])

        u_x = u_init[:, 0].clone().requires_grad_(True)
        def loss_ux(ux):
            return loss_from_u(torch.stack([ux, u_init[:, 1]], dim=-1))

        H_auto = torch.autograd.functional.hessian(loss_ux, u_x).detach().numpy()
        np.testing.assert_allclose(H_auto, H_ana, atol=1e-11, rtol=1e-9)

        # Exact single Newton step on full 2D translation u reduces both anchor_residual and velocity_residual to ~0
        u_var = u_init.clone().requires_grad_(True)
        val = loss_from_u(u_var)
        (g_u,) = torch.autograd.grad(val, u_var)
        delta_u = torch.from_numpy(-exact_inv @ g_u.detach().numpy()).to(dtype)
        with torch.no_grad():
            d_corr = data.clone()
            d_corr[0, :-1, 1:3] = u_init + delta_u
            j_corr = recover_from_ric_torch(d_corr)
            p_corr = support_point_positions_torch(j_corr[:, :, 7], j_corr[:, :, 10], geom)[0, :, 1, [0, 2]]
            assert anchor_residual(p_corr).item() < 1e-18
            assert velocity_residual(p_corr).item() < 1e-18


def test_18_cfg1_and_cfg_gt1_generate():
    """Verify MARDM.generate works with cond_scale=1 and preserves cond_scale>1."""
    torch.manual_seed(3)
    if torch.cuda.is_available():
        torch.cuda.set_device(2)
        dev = torch.device("cuda:2")
    else:
        dev = torch.device("cpu")
    mardm = MARDM_models["MARDM-DDPM-XL"](ae_dim=512, cond_mode="uncond", diffmlps_predict_xstart=True).to(dev)
    mardm.eval()
    m_lens = torch.tensor([6, 4], dtype=torch.long, device=dev)
    out1 = mardm.generate(["", ""], m_lens, timesteps=2, cond_scale=1)
    assert out1.shape == (2, 512, 6) and torch.isfinite(out1).all()
    out3 = mardm.generate(["", ""], m_lens, timesteps=2, cond_scale=3)
    assert out3.shape == (2, 512, 6) and torch.isfinite(out3).all()


def test_19_endpoint_validation_separation():
    """Verify evaluate_endpoint_validation separately reports latent, physical, and decoded motion metrics."""
    from models.endpoint_reconstruction import evaluate_endpoint_validation
    torch.manual_seed(5)
    ae = AE_models["AE_Model"](input_width=67)
    mardm = MARDM_models["MARDM-DDPM-XL"](ae_dim=512, cond_mode="uncond", diffmlps_predict_xstart=True)
    obj = EndpointPhysicalObjective(
        mardm, ae=ae, train_mean=torch.zeros(67), train_std=torch.ones(67),
        mode="C", sigma_vel_sq=9.267e-7, endpoint_subset_size=2,
    )
    latents = torch.randn(2, 512, 4)
    m_lens = torch.tensor([4, 4], dtype=torch.long)
    mask = torch.tensor([[True, False, True, False], [False, True, False, True]])
    noise_seq = torch.randn(2, 4, 512)
    sup = [
        {"geom": torch.zeros(2, 6), "episodes_left": [(1, 0, 12)], "episodes_right": []},
        {"geom": torch.zeros(2, 6), "episodes_left": [(1, 0, 10)], "episodes_right": []},
    ]
    res1 = evaluate_endpoint_validation(obj, latents, ["", ""], m_lens, sup, mask, noise_seq, floor_height=0.0)
    res2 = evaluate_endpoint_validation(obj, latents, ["", ""], m_lens, sup, mask, noise_seq, floor_height=0.0)
    for k in [
        "latent_masked_mse", "endpoint_vlb_nats", "decoded_feat_mse",
        "decoded_joint_mpjpe_mm", "decoded_root_pos_err_mm",
        "vel_residual_m2", "vel_nll_nats", "support_height_rss_m2", "support_pen_mean_mm",
    ]:
        assert k in res1 and np.isfinite(res1[k])
        assert math.isclose(res1[k], res2[k], rel_tol=1e-6, abs_tol=1e-6)


def test_20_padding_exclusion_and_per_trans_stratification():
    """Verify padded frames are excluded from joint penetration and per-episode/per-transition + duration strata work."""
    from models.endpoint_reconstruction import _summarize_physical_episodes
    joints = torch.zeros(2, 40, 22, 3, dtype=torch.float32)
    # Put severe negative penetration (-5.0 m) in padded frames (bi=0 after 16, bi=1 after 32)
    joints[0, 16:, :, 1] = -5.0
    joints[1, 32:, :, 1] = -5.0
    sup = [
        {"geom": torch.zeros(2, 6), "episodes_left": [(1, 0, 6)], "episodes_right": []},
        {"geom": torch.zeros(2, 6), "episodes_left": [(1, 0, 30)], "episodes_right": []},
    ]
    res = _summarize_physical_episodes(joints, [16, 32], sup, sigma_vel_sq=1e-6, vel_duration_mode="pooled", floor_height=0.0)
    assert res["joint_all_pen_gt1mm"] == 0.0 and res["joint_foot_pen_gt1mm"] == 0.0 and res["joint_foot_pen_mean_mm"] == 0.0
    assert res["n_sticking_episodes"] == 2 and res["n_sticking_transitions"] == (5 + 29)
    assert res["by_duration"]["short_lt_0.5s"]["n_episodes"] == 1 and res["by_duration"]["short_lt_0.5s"]["n_transitions"] == 5
    assert res["by_duration"]["long_ge_1.5s"]["n_episodes"] == 1 and res["by_duration"]["long_ge_1.5s"]["n_transitions"] == 29


def test_21_validation_determinism_rng_preservation_and_sha256():
    """Verify RNG preservation, cross-seed & repeated-load determinism, SHA-256 sensitivity, and reference eval."""
    import random
    from models.endpoint_reconstruction import (
        compute_validation_panel_sha256,
        evaluate_endpoint_validation,
        evaluate_reference_physical_validation,
    )
    torch.manual_seed(17)
    ae = AE_models["AE_Model"](input_width=67)
    mardm = MARDM_models["MARDM-DDPM-XL"](ae_dim=512, cond_mode="uncond", diffmlps_predict_xstart=True)
    sd = mardm.state_dict()
    latents = torch.randn(2, 512, 4)
    motions = torch.randn(2, 16, 67)
    m_lens = torch.tensor([4, 4], dtype=torch.long)
    mask = torch.tensor([[True, False, True, False], [False, True, False, True]])
    noise_seq = torch.randn(2, 4, 512)
    sup = [
        {"geom": torch.zeros(2, 6), "episodes_left": [(1, 0, 12)], "episodes_right": []},
        {"geom": torch.zeros(2, 6), "episodes_left": [(1, 0, 10)], "episodes_right": []},
    ]
    sha1 = compute_validation_panel_sha256(["a", "b"], motions, m_lens * 4, sup, mask, noise_seq)
    sha2 = compute_validation_panel_sha256(["a", "c"], motions, m_lens * 4, sup, mask, noise_seq)
    assert sha1 != sha2

    # Run 1 under global RNG seed 111
    random.seed(111); np.random.seed(111); torch.manual_seed(111)
    rng_before = (random.getstate(), np.random.get_state()[1].copy(), torch.get_rng_state().clone())
    obj1 = EndpointPhysicalObjective(mardm, ae=ae, train_mean=torch.zeros(67), train_std=torch.ones(67), mode="C", sigma_vel_sq=9.267e-7)
    out1 = evaluate_endpoint_validation(obj1, latents, ["a", "b"], m_lens, sup, mask, noise_seq, panel_sha256=sha1)
    assert random.getstate() == rng_before[0]
    assert np.array_equal(np.random.get_state()[1], rng_before[1])
    assert torch.equal(torch.get_rng_state(), rng_before[2])

    # Run 2 under different global RNG seed 99999 and fresh reloaded model
    random.seed(99999); np.random.seed(99999); torch.manual_seed(99999)
    mardm2 = MARDM_models["MARDM-DDPM-XL"](ae_dim=512, cond_mode="uncond", diffmlps_predict_xstart=True)
    mardm2.load_state_dict(sd)
    obj2 = EndpointPhysicalObjective(mardm2, ae=ae, train_mean=torch.zeros(67), train_std=torch.ones(67), mode="C", sigma_vel_sq=9.267e-7)
    out2 = evaluate_endpoint_validation(obj2, latents, ["a", "b"], m_lens, sup, mask, noise_seq, panel_sha256=sha1)
    assert out1["panel_sha256"] == sha1
    for k in ["latent_masked_mse", "endpoint_vlb_nats", "decoded_feat_mse", "vel_residual_m2", "vel_residual_per_trans_m2", "joint_foot_pen_mean_mm"]:
        assert out1[k] == out2[k]

    ref = evaluate_reference_physical_validation(ae, torch.zeros(67), torch.ones(67), motions, latents, m_lens, sup, sigma_vel_sq=9.267e-7)
    assert "Recorded" in ref and "AE_reconstructed" in ref and "ae_vs_rec_joint_mpjpe_mm" in ref["AE_reconstructed"]


def test_22_flatten_ik_and_hml67_roundtrip():
    """Verify flatten_ik synthetic guarantees, support_points parity, infeasible failure, and 67-dim round-trip."""
    from models.flatten_ik import GEOM, STAIRS, flatten, joints_to_hml67_from_reference, support_points, synthetic_stairs
    from models.endpoint_reconstruction import recover_from_ric_torch, support_point_positions_torch

    for name, levels, down in [("ascent", STAIRS, False), ("descent", STAIRS, True), ("flat", np.zeros(5), False), ("raised_flat", np.full(5, 0.18), False)]:
        X, S, H = synthetic_stairs(levels, down)
        Y, info, _ = flatten(X, S, GEOM, H)
        assert info["contact_lowest_max_abs_mm"] < 1e-4
        assert info["all_sole_max_pen_mm"] < 1e-4
        assert info["bone_length_max_change_mm"] < 1e-4
        assert info["foot_xz_max_change_mm"] < 1e-4
        if name == "flat":
            assert np.max(np.abs(Y - X)) < 1e-6
        if name == "raised_flat":
            assert np.max(np.abs(Y - X + np.array([0.0, 0.18, 0.0]))) < 1e-6

        # Parity with support_point_positions_torch
        pts_np = support_points(Y, GEOM)
        jt = torch.from_numpy(Y).float()
        pts_th = support_point_positions_torch(
            jt[:, [7, 8]].permute(1, 0, 2), jt[:, [10, 11]].permute(1, 0, 2), torch.from_numpy(GEOM).float()
        ).permute(1, 0, 2, 3).numpy()
        np.testing.assert_allclose(pts_np, pts_th, atol=1e-5)

    # 67-dim round-trip with non-zero yaw and knee rotation
    torch.manual_seed(23)
    T = 40
    orig_67 = torch.randn(1, T, 67) * 0.02
    orig_67[0, :, 0] = 0.03
    orig_67[0, :, 3] = 0.85
    joints_orig = recover_from_ric_torch(orig_67).squeeze(0).numpy()
    joints_mod = joints_orig.copy()
    joints_mod[:, 4, 0] += 0.02  # knee X shift
    joints_mod[:, :, 1] -= 0.05  # vertical shift
    back_67 = joints_to_hml67_from_reference(orig_67.squeeze(0).numpy(), joints_mod)
    joints_rec = recover_from_ric_torch(torch.from_numpy(back_67)[None]).squeeze(0).numpy()
    np.testing.assert_allclose(joints_rec, joints_mod, atol=1e-5)

    # Explicit infeasible horizontal reach check
    X_bad, S_bad, _ = synthetic_stairs(np.zeros(5), False)
    X_bad[5, 7, 0] += 2.0  # stretch ankle 2m away from hip
    try:
        flatten(X_bad, S_bad, GEOM)
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError for infeasible horizontal reach")


if __name__ == "__main__":
    test_1_kl_equals_direct_z0_weighted_squared_error()
    test_2_endpoint_indexing_and_finite_all_timesteps()
    test_3_and_9_and_10_and_11_objective_gradients_and_configs()
    test_4_timestep_sampling_weights()
    test_5_and_6_and_7_and_8_physical_residuals()
    test_12_stratified_training_integration()
    test_13_recover_from_ric_forward_and_gradient_parity()
    test_14_inverse_duration_velocity_mode()
    test_15_vertical_shift_counterexample_and_height_residual()
    test_16_temporal_degeneracy_and_schedule_thresholds()
    test_17_anchor_hessian_and_exact_newton_step()
    test_18_cfg1_and_cfg_gt1_generate()
    test_19_endpoint_validation_separation()
    test_20_padding_exclusion_and_per_trans_stratification()
    test_21_validation_determinism_rng_preservation_and_sha256()
    test_22_flatten_ik_and_hml67_roundtrip()
    print("ALL 22 VERIFICATION CHECKS PASSED.")
