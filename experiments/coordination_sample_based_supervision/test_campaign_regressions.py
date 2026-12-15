#!/usr/bin/env python3
"""Minimal regression tests for physical scaling and truncated DDPM gradients."""
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
import campaign as C
from models.foot_contact.source.model import support_point_positions
from utils.motion_process import recover_from_ric


class ToyDiffusion:
    num_timesteps = 7

    def __init__(self):
        self.grad_enabled = []

    def p_sample(self, net, x, t, clip_denoised=False, model_kwargs=None):
        self.grad_enabled.append(torch.is_grad_enabled())
        h = model_kwargs['c']
        return {'sample': .9 * x + net.weight * h + .001 * (t[:, None].float() + 1)}

    def p_sample_loop(self, net, shape, noise, clip_denoised=False, model_kwargs=None):
        x = noise.clone()
        for step in range(self.num_timesteps - 1, -1, -1):
            t = torch.full((len(x),), step, device=x.device, dtype=torch.long)
            x = self.p_sample(net, x, t, clip_denoised=clip_denoised, model_kwargs=model_kwargs)['sample']
        return x


class ToyNet(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(.25))


class CampaignRegressions(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(177)
        self.device = torch.device('cpu')
        self.B, self.T = 2, 12
        self.mean = torch.linspace(-.4, .5, 67)
        self.std = torch.linspace(.3, 1.7, 67)
        self.norm = torch.randn(self.B, self.T, 67) * .2
        self.physical = self.norm * self.std[None, None] + self.mean[None, None]
        self.geom = torch.tensor([[.09, .11, .04, .10, .12, .05] * 2] * self.B)
        self.states = torch.ones((self.B, 2, self.T), dtype=torch.long)
        self.lengths = torch.tensor([self.T, self.T - 2])

    def test_physical_coordinate_parity_with_existing_evaluator(self):
        joints, u, v, w, st = C.physical_parts(self.physical, self.geom, self.states, self.lengths)
        # Match the established evaluate_trained_generation.py recovery path.
        expected_joints = recover_from_ric(self.physical.float(), 22)
        expected_u = torch.diff(expected_joints[:, :, 0, (0, 2)], dim=1)[:, None].expand_as(w) * C.FPS
        expected_supports = []
        for b in range(self.B):
            world = expected_joints[b]
            points = support_point_positions(
                world[:, [7, 8]].transpose(0, 1), world[:, [10, 11]].transpose(0, 1),
                self.geom[b].reshape(2, 6))
            expected_supports.append(points)
        expected_supports = torch.stack(expected_supports)
        states = self.states
        point_idx = torch.where(states[:, :, 1:] >= 5, 2, 1)
        ix = point_idx[..., None, None].expand(-1, -1, -1, 1, 3)
        p1 = expected_supports[:, :, 1:].gather(3, ix).squeeze(3)
        p0 = expected_supports[:, :, :-1].gather(3, ix).squeeze(3)
        expected_w = (p1[..., (0, 2)] - p0[..., (0, 2)]) * C.FPS
        expected_v = expected_w - expected_u
        for got, expected in ((joints, expected_joints), (u, expected_u), (v, expected_v), (w, expected_w)):
            torch.testing.assert_close(got, expected, rtol=0, atol=0)
        self.assertTrue(torch.equal(st, C.valid_contact_mask(self.states, self.lengths, self.device)))

    def test_identical_prediction_and_reference_have_identical_components(self):
        pred = self.norm * self.std[None, None] + self.mean[None, None]
        expected = C.physical_parts(pred, self.geom, self.states, self.lengths)
        actual = C.coord_stats(pred, self.norm, self.geom, self.states, self.lengths,
                               self.mean, self.std)
        loss, _ = actual
        self.assertIsNotNone(loss)
        ref_physical = self.norm * self.std[None, None] + self.mean[None, None]
        reference = C.physical_parts(ref_physical, self.geom, self.states, self.lengths)
        for a, b in zip(expected, reference):
            if torch.is_tensor(a):
                torch.testing.assert_close(a, b, rtol=0, atol=0)
        self.assertTrue(torch.isfinite(loss))

    def test_exactly_k_reverse_steps_retain_gradients_and_graphs_differ(self):
        graphs = {}
        for k in (3, 5):
            diff, net = ToyDiffusion(), ToyNet()
            x = torch.ones((2, 4)); h = torch.ones((2, 4))
            out = C.reverse_chain(diff, net, x, h, total_k=k, checkpoint_tail=True)
            self.assertEqual(sum(diff.grad_enabled), k)
            self.assertEqual(len(diff.grad_enabled), diff.num_timesteps)
            self.assertEqual(diff.grad_enabled, [False] * (diff.num_timesteps-k) + [True] * k)
            out.sum().backward()
            self.assertIsNotNone(net.weight.grad)
            graphs[k] = (tuple(diff.grad_enabled), net.weight.grad.detach().clone())
        self.assertNotEqual(graphs[3][0], graphs[5][0])
        self.assertFalse(torch.equal(graphs[3][1], graphs[5][1]))

    def test_sampler_forward_parity_unchanged(self):
        diff, net = ToyDiffusion(), ToyNet()
        noise = torch.randn(3, 5); context = torch.randn(3, 5)
        with torch.no_grad():
            expected = diff.p_sample_loop(net, noise.shape, noise, model_kwargs={'c': context})
            actual = C.reverse_chain(diff, net, noise, context, total_k=diff.num_timesteps,
                                     checkpoint_tail=False)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
