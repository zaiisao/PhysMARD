import unittest
import numpy as np

from experiments.token_dependency_intervention.token_dependency_interventions import (
    apply, intervene, selftest, shuffle_assignment,
)


class TokenDependencyInterventionTests(unittest.TestCase):
    def test_supplied_selftest(self):
        selftest()

    def test_full_vector_multiset_is_conserved_at_every_position(self):
        rng = np.random.default_rng(42)
        z = rng.normal(size=(32, 17, 512)).astype(np.float32)
        for block in (1, 2, 4, 8, 17):
            a = shuffle_assignment(32, 17, rng, block)
            y = apply(z, a)
            self.assertTrue(np.array_equal(np.sort(a, axis=0),
                                           np.broadcast_to(np.arange(32)[:, None], a.shape)))
            for t in range(z.shape[1]):
                self.assertTrue(np.array_equal(y[:, t], z[a[:, t], t]))
            self.assertTrue(np.array_equal(y[np.argsort(a, axis=0), np.arange(17)[None]], z))

    def test_positive_and_negative_restore_are_token_marginal_preserving(self):
        rng = np.random.default_rng(7)
        x = rng.normal(size=(32, 13, 512)).astype(np.float32)
        y = rng.normal(size=x.shape).astype(np.float32)
        ref = rng.normal(size=x.shape).astype(np.float32)
        out = intervene(x, y, ref, seed=917, blocks=(1, 2, 4, 8))
        for name in ('mar1_restore', 'mar1_restore_shuffled_template'):
            a = out[name + '__assignment']
            rebuilt = apply(x, a)
            self.assertTrue(np.array_equal(rebuilt, out[name]))


if __name__ == '__main__':
    unittest.main()
