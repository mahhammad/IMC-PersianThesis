"""Generate nested independent noise without altering original Gaussian draws."""
import unittest
from pathlib import Path

import numpy as np

from imc.data import append_independent_noise, bayes_posterior, load_config, sample_named_splits


class NoiseAugmentationTests(unittest.TestCase):
    def test_prefix_and_exact_bayes_invariance(self):
        path = Path(__file__).resolve().parents[1] / "experiments/e00_synthetic_data/config.json"
        spec = load_config(path)
        base = sample_named_splits(spec, ("train", "validation"))
        large, high = append_independent_noise(spec, base, 16)
        small, low = append_independent_noise(spec, base, 2)
        d = spec.n_features
        self.assertEqual(large.n_features, d + 16)
        self.assertEqual(small.n_features, d + 2)
        np.testing.assert_array_equal(large.correlation[:d,d:], 0.)
        np.testing.assert_array_equal(large.correlation[d:,d:], np.eye(16))
        np.testing.assert_array_equal(large.means[:,d:], 0.)
        np.testing.assert_array_equal(large.stds[:,d:], 1.)
        np.testing.assert_array_equal(large.missing_rates[d:], 0.)
        for split in base:
            x, mask, y = high[split]
            np.testing.assert_array_equal(x[:,:d], base[split][0])
            np.testing.assert_array_equal(mask[:,:d], base[split][1])
            np.testing.assert_array_equal(y, base[split][2])
            np.testing.assert_array_equal(x[:,:d+2], low[split][0])
            self.assertTrue(mask[:,d:].all())
            np.testing.assert_allclose(bayes_posterior(large,x),
                                       bayes_posterior(spec,base[split][0]),atol=1e-12,rtol=0)
        self.assertFalse(np.array_equal(high["train"][0][:90,d:], high["validation"][0][:,d:]))
        self.assertEqual(append_independent_noise(spec,base,0)[0].n_features,d)
        with self.assertRaises(ValueError):
            append_independent_noise(spec,base,-1)
