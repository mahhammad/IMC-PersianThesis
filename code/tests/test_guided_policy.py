"""Verify direct probability mixing after masking, including exact zeros."""
import unittest

import numpy as np

from imc.policy import GuidedMixturePolicy, SharedPolicy


class GuidedPolicyTests(unittest.TestCase):
    def setUp(self):
        self.mask = np.array([[True, True, True, True, True],
                              [True, False, True, True, False]])
        self.features = [0, 1, 3]

    def test_masked_mixture(self):
        uniform = SharedPolicy.uniform(5).start(self.mask)
        guided = np.array([[1/3, 1/3, 0, 1/3, 0], [1/2, 0, 0, 1/2, 0]])
        for weight in (0., .25, .5, .75, 1.):
            policy = GuidedMixturePolicy(5, self.features, weight)
            p = policy.start(self.mask)
            np.testing.assert_allclose(p, (1-weight)*uniform + weight*guided, atol=1e-15)
            np.testing.assert_allclose(p.sum(axis=1), 1, atol=1e-15)
            self.assertTrue(np.all(p[~self.mask] == 0))
            np.testing.assert_array_equal(policy.intermediate(self.mask),
                                          np.broadcast_to(p[:, None, :], (2, 5, 5)))
        self.assertTrue(np.all(policy.start(self.mask)[:, [2, 4]] == 0))

    def test_no_guided_support_is_explicit(self):
        noise_only = np.array([[False, False, True, False, True]])
        p = GuidedMixturePolicy(5, self.features, 0).start(noise_only)
        np.testing.assert_array_equal(p, [[0, 0, .5, 0, .5]])
        with self.assertRaises(ValueError):
            GuidedMixturePolicy(5, self.features, .25).start(noise_only)

    def test_invalid_inputs(self):
        for features, weight in (([], 1), ([0, 0], 1), ([5], 1),
                                 ([1], -0.1), ([1], float("nan")), ([1], 1.1)):
            with self.subTest(features=features, weight=weight), self.assertRaises(ValueError):
                GuidedMixturePolicy(5, features, weight)
        policy = GuidedMixturePolicy(5, self.features, .5)
        with self.assertRaises(ValueError):
            policy.start(np.zeros((1, 5), dtype=bool))


if __name__ == "__main__":
    unittest.main()
