import unittest
import torch
from experiments.separated_velocity_supervision.velocity_components import components
from experiments.root_detached_physical_supervision.objective import recover_from_ric_torch


class VelocityComponentTest(unittest.TestCase):
    def test_world_equals_root_plus_heading_rotated_relative(self):
        torch.manual_seed(7)
        features = torch.randn(3, 40, 67)
        joints = recover_from_ric_torch(features)
        lengths = torch.tensor([40, 31, 18])
        root, relative, world, mask = components(joints, lengths)
        error = world - (root[:, :, None] + relative)
        self.assertLess(error[mask].abs().max().item(), 2e-5)
        self.assertEqual(mask.sum(1).tolist(), [39, 30, 17])


if __name__ == '__main__':
    unittest.main()
