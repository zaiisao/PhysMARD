"""Added by JA: uniform vs. legacy inverse-variance PIDM weighting, and the loader-worker teacher."""

import types
import unittest

import numpy as np
import torch

from models.foot_contact.inference import DEFAULT_CHECKPOINT
from models.PhysMARD import PhysMARD
from utils.contact_teacher import ContactTeacher, TeacherLabeledDataset
from utils.motion_process import recover_from_ric

ROOT = 'datasets/HumanML3D/'
MEAN = np.load(ROOT + 'Mean.npy')
STD = np.load(ROOT + 'Std.npy')


def recorded_motion(name='000021', frames=96):
    raw = np.load(ROOT + f'new_joint_vecs/{name}.npy')[:frames, :MEAN.shape[0]]
    return torch.as_tensor((raw - MEAN) / STD, dtype=torch.float32)


class PhysicsWeightingTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        motion = torch.stack([recorded_motion('000021'), recorded_motion('000032')])
        self.motion = motion + 0.05 * torch.randn_like(motion)  # residuals well above zero
        self.lengths = torch.tensor([96, 80])
        teacher = ContactTeacher(torch.device('cpu'), str(DEFAULT_CHECKPOINT))
        self.calibration = teacher.physical_calibration()
        torch.manual_seed(1)
        self.geometry, self.states, self.heights = teacher(
            recorded_motion('000021').expand(2, -1, -1), self.lengths, torch.tensor(MEAN).float(),
            torch.tensor(STD).float())
        self.sequence_t = torch.tensor([0, 49])
        self.variance = np.linspace(0.0, 1.0, 50)

    def nll(self, weighting, c=0.5):
        stub = types.SimpleNamespace(
            use_penetration=False, c_pidm=c, physics_weighting=weighting, nonflat_pitch='none',
            floor_threshold=0.03, contact_sticking_residual=PhysMARD.contact_sticking_residual,
            DiffMLPs=types.SimpleNamespace(train_diffusion=types.SimpleNamespace(posterior_variance=self.variance)),
        )
        value, metrics = PhysMARD.physics_nll(
            stub, self.motion, None, self.lengths, torch.tensor(MEAN).float(), torch.tensor(STD).float(),
            foot_height_bias=0.0, sequence_t=self.sequence_t, geometry=self.geometry,
            contact_states=self.states, contact_calibration=self.calibration)
        return value, metrics

    def residual(self):
        joints = recover_from_ric(self.motion * torch.tensor(STD).float() + torch.tensor(MEAN).float(), 22)
        return PhysMARD.contact_sticking_residual(
            joints, self.geometry.reshape(2, 2, -1), self.states, self.lengths,
            contact_calibration=self.calibration, ground_height=0.0).double()

    def test_uniform_is_coefficient_times_mean_residual(self):
        value, _ = self.nll('uniform')
        expected = (0.5 * self.residual()).mean().float()
        self.assertTrue(torch.allclose(value, expected, rtol=1e-6))
        self.assertGreater(float(value), 0.0)

    def test_inverse_variance_keeps_legacy_formula(self):
        value, _ = self.nll('inverse_variance')
        sigma = torch.as_tensor(self.variance, dtype=torch.float64)[self.sequence_t.clamp_min(1)]
        expected = (0.5 * self.residual() / (2.0 * sigma)).mean().float()
        self.assertTrue(torch.allclose(value, expected, rtol=1e-6))

    def test_unknown_weighting_is_rejected(self):
        with self.assertRaises(ValueError):
            PhysMARD.__init__(types.SimpleNamespace(), physics_weighting='snr')


class TeacherLabeledDatasetTests(unittest.TestCase):
    def test_matches_contact_teacher_under_the_same_seed(self):
        motion = np.zeros((196, MEAN.shape[0]), dtype=np.float32)
        motion[:96] = recorded_motion('000021').numpy()
        dataset = TeacherLabeledDataset([('a caption', motion, 96)], str(DEFAULT_CHECKPOINT), MEAN, STD)
        dataset[0]  # builds the worker's teacher, which consumes RNG while initializing
        torch.manual_seed(3)
        caption, _, length, geometry, states, heights = dataset[0]
        teacher = dataset.teacher
        torch.manual_seed(3)
        g, s, h = teacher(torch.as_tensor(motion)[None], torch.tensor([96]), torch.tensor(MEAN).float(),
                          torch.tensor(STD).float())
        self.assertEqual((caption, length), ('a caption', 96))
        self.assertTrue(torch.equal(geometry, g[0]) and torch.equal(states, s[0]) and torch.equal(heights, h[0]))
        self.assertFalse(states[:, 96:].any())


if __name__ == '__main__':
    unittest.main()
