"""Added by JA: the forward-recursion partition used for teacher sampling matches the parallel prefix scan."""

import unittest
from unittest import mock

import numpy as np
import torch

import models.foot_contact.inference as inference
from models.foot_contact.inference import DEFAULT_CHECKPOINT
from models.foot_contact.source.model import chain_log_partition, chain_log_partition_forward
from utils.contact_teacher import ContactTeacher

ROOT = 'datasets/HumanML3D/'


class ForwardPartitionTests(unittest.TestCase):
    def test_matches_prefix_scan_on_random_chains(self):
        generator = torch.Generator().manual_seed(0)
        for k, per_step in ((7, False), (14, True), (42, True)):
            init = torch.randn(3, k, generator=generator, dtype=torch.float64)
            frame = torch.randn(3, 37, k, generator=generator, dtype=torch.float64)
            shape = (3, 36, k, k) if per_step else (k, k)
            edge = torch.randn(*shape, generator=generator, dtype=torch.float64)
            lengths = torch.tensor([37, 20, 1])  # full, padded, single frame
            expected = chain_log_partition(init, frame, edge, lengths)
            torch.testing.assert_close(chain_log_partition_forward(init, frame, edge, lengths), expected,
                                       rtol=1e-10, atol=1e-10)

    def test_teacher_samples_unchanged(self):
        mean = np.load(ROOT + 'Mean.npy')
        std = np.load(ROOT + 'Std.npy')
        teacher = ContactTeacher(torch.device('cpu'), str(DEFAULT_CHECKPOINT))
        for name in ('012698', '008646', '002797'):  # two typical sequences and a slow, many-level one
            raw = np.load(ROOT + f'new_joint_vecs/{name}.npy')[:196, :mean.shape[0]]
            frames = len(raw) // 4 * 4
            motion = torch.tensor((raw[:frames] - mean) / std).float()[None]
            arguments = (motion, torch.tensor([frames]), torch.tensor(mean).float(), torch.tensor(std).float())
            torch.manual_seed(5)
            new = teacher(*arguments)
            with mock.patch.object(inference, 'chain_log_partition_forward', chain_log_partition):
                torch.manual_seed(5)
                old = teacher(*arguments)
            for a, b in zip(new, old):
                self.assertTrue(torch.equal(a, b), name)


if __name__ == '__main__':
    unittest.main()
