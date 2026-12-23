"""Numerical tests for probability metrics and strict transition-row coverage."""
import unittest

import numpy as np

from imc.evaluation import transition_error_summary, validate_probability_rows
from imc.metrics import jensen_shannon, sqrt_jensen_shannon, total_variation


class MetricTests(unittest.TestCase):
    def test_identical_disjoint_and_known_js(self):
        p = np.array([1., 0.])
        q = np.array([0., 1.])
        self.assertEqual(total_variation(p, p), 0)
        self.assertEqual(jensen_shannon(p, p), 0)
        self.assertEqual(total_variation(p, q), 1)
        self.assertAlmostEqual(jensen_shannon(p, q), np.log(2))
        self.assertAlmostEqual(sqrt_jensen_shannon(p, q), np.sqrt(np.log(2)))
        self.assertAlmostEqual(jensen_shannon(p, [.5, .5]), .75 * np.log(4/3))

    def test_vectorized_symmetry_and_range(self):
        p = np.array([[.2, .8], [.5, .5], [0., 1.]])
        q = np.array([[.4, .6], [.5, .5], [1., 0.]])
        js = jensen_shannon(p, q)
        np.testing.assert_allclose(js, jensen_shannon(q, p))
        np.testing.assert_allclose(sqrt_jensen_shannon(p, q) ** 2, js)
        self.assertTrue(np.all((js >= 0) & (js <= np.log(2) + 1e-14)))
        np.testing.assert_allclose(total_variation(p, q), [.2, 0., 1.])

    def test_reject_invalid_probabilities(self):
        for bad in ([.3, .3], [-.1, 1.1], [float("nan"), 1.]):
            with self.assertRaises(ValueError):
                total_variation(bad, [.5, .5])
            with self.assertRaises(ValueError):
                jensen_shannon(bad, [.5, .5])
        with self.assertRaises(ValueError):
            jensen_shannon([.5, .5], [1., 0., 0.])

    def test_mask_and_feature_aggregation(self):
        mask = np.array([[True, True, False], [True, False, False]])
        p = np.full((2, 3, 2), np.nan)
        q = p.copy()
        p[mask] = [[1., 0.], [.5, .5], [.5, .5]]
        q[mask] = [[0., 1.], [.5, .5], [1., 0.]]
        s = transition_error_summary(p, q, mask)
        self.assertEqual(s["n_observed_feature_queries"], 3)
        self.assertEqual(s["feature_query_counts"], [2, 1, 0])
        self.assertAlmostEqual(s["mean_TV"], .5)
        self.assertEqual(s["mean_TV_per_feature"], [.75, 0., None])
        self.assertAlmostEqual(s["mean_sqrt_JSD"], sqrt_jensen_shannon(p[mask], q[mask]).mean())
        self.assertAlmostEqual(s["mean_L1"], 1.)
        p[0, 0] = np.nan
        with self.assertRaises(ValueError):
            transition_error_summary(p, q, mask)

    def test_undefined_rows_cannot_contain_fabricated_values(self):
        p = np.array([[[.5, .5], [.5, .5]]])
        with self.assertRaises(ValueError):
            validate_probability_rows(p, np.array([[True, False]]), 2)


if __name__ == "__main__":
    unittest.main()
