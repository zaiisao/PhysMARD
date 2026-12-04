"""Added by JA: epsilon vs. direct clean-latent (xstart) prediction for the DDPM DiffMLP."""

import unittest

import torch

from diffusions.diffusion.gaussian_diffusion import ModelMeanType
from models.DiffMLPs import DiffMLPs_DDPM


def make_denoiser(prediction):
    torch.manual_seed(0)
    model = DiffMLPs_DDPM(target_channels=3, z_channels=4, depth=2, width=16,
                          num_sampling_steps="50", prediction=prediction)
    # The output layer is zero-initialized; randomize it so outputs depend on x, t and c.
    for parameter in model.net.parameters():
        torch.nn.init.normal_(parameter, std=0.3)
    return model


def extract(array, t):
    return torch.as_tensor(array, dtype=torch.float32)[t][:, None]


class XstartPredictionTests(unittest.TestCase):
    def setUp(self):
        generator = torch.Generator().manual_seed(1)
        self.target = torch.randn(6, 3, generator=generator, dtype=torch.float32)
        self.z = torch.randn(6, 4, generator=generator, dtype=torch.float32)
        self.t = torch.tensor([0, 1, 5, 20, 48, 49])
        self.models = {p: make_denoiser(p) for p in ('epsilon', 'xstart')}

    def test_mean_type_follows_prediction(self):
        for prediction, mean_type in (('epsilon', ModelMeanType.EPSILON), ('xstart', ModelMeanType.START_X)):
            model = self.models[prediction]
            self.assertEqual(model.train_diffusion.model_mean_type, mean_type)
            self.assertEqual(model.gen_diffusion.model_mean_type, mean_type)

    def test_training_target_and_clean_output(self):
        for prediction, model in self.models.items():
            torch.manual_seed(7)
            loss, pred_xstart, noisy = model(target=self.target, z=self.z, t=self.t)
            torch.manual_seed(7)
            noise = torch.randn_like(self.target)
            expected_noisy = (extract(model.train_diffusion.sqrt_alphas_cumprod, self.t) * self.target
                              + extract(model.train_diffusion.sqrt_one_minus_alphas_cumprod, self.t) * noise)
            self.assertTrue(torch.allclose(noisy, expected_noisy, rtol=1e-4, atol=1e-5))
            output = model.net(noisy, self.t, self.z)
            target = self.target if prediction == 'xstart' else noise
            self.assertTrue(torch.allclose(loss, (output - target).square().mean(), rtol=1e-4, atol=1e-5))
            if prediction == 'xstart':
                self.assertTrue(torch.equal(pred_xstart, output))
            else:
                converted = (extract(model.train_diffusion.sqrt_recip_alphas_cumprod, self.t) * noisy
                             - extract(model.train_diffusion.sqrt_recipm1_alphas_cumprod, self.t) * output)
                self.assertTrue(torch.allclose(pred_xstart, converted, rtol=1e-4, atol=1e-5))

    def test_reverse_step_uses_direct_prediction(self):
        model = self.models['xstart']
        diffusion = model.gen_diffusion
        calls = []
        forward = model.net.forward
        model.net.forward = lambda x, t, c: (calls.append(t.tolist()), forward(x, t, c))[1]
        out = diffusion.p_mean_variance(model.net, self.target, self.t, clip_denoised=False,
                                        model_kwargs=dict(c=self.z))
        model.net.forward = forward
        self.assertEqual(calls, [self.t.tolist()])  # respacing "50" keeps the training indices
        direct = model.net(self.target, self.t, self.z)
        self.assertTrue(torch.equal(out['pred_xstart'], direct))
        mean = (extract(diffusion.posterior_mean_coef1, self.t) * direct
                + extract(diffusion.posterior_mean_coef2, self.t) * self.target)
        self.assertTrue(torch.allclose(out['mean'], mean, rtol=1e-4, atol=1e-5))

    def test_ddim_x0_matches_native_ddim_chain(self):
        for prediction, model in self.models.items():
            for t in (1, 10, 49):
                ts = torch.full((6,), t)
                pidm = model.ddim_x0(self.target, ts, self.z, reduced_steps=t - 1)
                x = self.target
                for s in range(t, -1, -1):
                    x = model.gen_diffusion.ddim_sample(model.net, x, torch.full((6,), s), clip_denoised=False,
                                                        model_kwargs=dict(c=self.z))['sample']
                self.assertTrue(torch.allclose(pidm, x, rtol=1e-4, atol=1e-4 * float(x.abs().max())), (prediction, t))

    def test_ddim_x0_at_zero_is_direct_output(self):
        model = self.models['xstart']
        ts = torch.zeros(6, dtype=torch.long)
        estimate = model.ddim_x0(self.target, ts, self.z)
        self.assertTrue(torch.allclose(estimate, model.net(self.target, ts, self.z), rtol=1e-4, atol=1e-5))

    def test_finite_gradients(self):
        for model in self.models.values():
            model.zero_grad()
            loss, pred_xstart, _ = model(target=self.target, z=self.z, t=self.t)
            (loss + model.ddim_x0(self.target, self.t, self.z).square().sum()).backward()
            grads = [p.grad for p in model.parameters() if p.grad is not None]
            self.assertTrue(grads and all(torch.isfinite(g).all() for g in grads))

    def test_epsilon_state_loads_into_xstart_and_head_resets(self):
        state = self.models['epsilon'].state_dict()
        model = make_denoiser('xstart')
        model.load_state_dict(state, strict=True)
        model.reset_prediction_head()
        self.assertFalse(model.net.final_layer.linear.weight.any())
        self.assertFalse(model.net.final_layer.linear.bias.any())
        self.assertTrue(torch.equal(model.net.res_blocks[0].mlp[0].weight, state['net.res_blocks.0.mlp.0.weight']))
        self.assertFalse(model.net(self.target, self.t, self.z).any())


if __name__ == '__main__':
    unittest.main()
