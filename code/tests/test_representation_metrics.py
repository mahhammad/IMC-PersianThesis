"""Independent geometry and classification checks, including zero support."""
import itertools
import unittest

import numpy as np

from imc.evaluation import evaluate_representations, js_distances, predict_nearest
from imc.metrics import class_centers, compactness, center_separation, entropy, kl_divergence


class RepresentationMetricsTests(unittest.TestCase):
    def test_entropy_and_kl_at_zero(self):
        self.assertEqual(entropy([1., 0.]), 0.)
        self.assertAlmostEqual(entropy([.5, .5]), np.log(2))
        self.assertEqual(kl_divergence([1., 0.], [1., 0.]), 0.)
        self.assertTrue(np.isinf(kl_divergence([1., 0.], [0., 1.])))
        self.assertAlmostEqual(kl_divergence([1., 0.], [.5, .5]), np.log(2))

    def test_geometry_and_information_identity(self):
        p = np.array([[.7, .3], [.9, .1], [.2, .8]])
        y = np.array([0, 0, 1])
        c = class_centers(p, y)
        np.testing.assert_allclose(c, [[.8, .2], [.2, .8]])
        r = compactness(p, y, c)
        expected = (entropy(c) - np.array([entropy(p[:2]).mean(), entropy(p[2])])).mean()
        self.assertAlmostEqual(r["R_KL"], expected)
        self.assertAlmostEqual(center_separation(c)["I"], entropy(c.mean(0)) - entropy(c).mean())
        self.assertGreater(r["R_JS"], 0)
        self.assertGreater(r["R_sqrt_JS"], r["R_JS"])

    def test_assignment_independent_of_diagonal_and_brute_force(self):
        c = np.array([[.1,.7,.2], [.5,.2,.3], [.4,.4,.2]])
        w = np.array([.2,.3,.5])
        result = center_separation(c, w)
        perm = list(itertools.permutations(range(3)))
        self.assertAlmostEqual(result["BT"], max(w @ c[np.arange(3), s] for s in perm))
        self.assertAlmostEqual(result["BTNL"], min(-w @ np.log(c[np.arange(3), s]) for s in perm))
        self.assertGreaterEqual(result["BT"], result["T"])
        self.assertLessEqual(result["BTNL"], result["TNL"])
        identity = center_separation(np.eye(3))
        self.assertAlmostEqual(identity["I"], np.log(3))
        self.assertEqual(identity["BT"], 1.)
        self.assertEqual(identity["BTNL"], 0.)
        degenerate = center_separation([[1., 0.], [1., 0.]])
        self.assertTrue(np.isinf(degenerate["BTNL"]))

    def test_classification_ties_margins_and_fixed_centers(self):
        centers = np.array([[.8, .2], [.2, .8]])
        p = np.array([[.5, .5], [.9, .1], [.1, .9]])
        y = np.array([1, 0, 1])
        distances = js_distances(p, centers)
        pred = predict_nearest(distances)
        np.testing.assert_array_equal(pred, [0, 0, 1])
        result = evaluate_representations(p, y, centers)
        self.assertEqual(result["ties"], 1)
        self.assertAlmostEqual(result["accuracy"], 2/3)
        self.assertAlmostEqual(result["balanced_accuracy"], .75)
        self.assertEqual(result["recall"], [1., .5])
        self.assertEqual(result["precision"], [.5, 1.])
        self.assertAlmostEqual(result["js_margins"][0], 0.)
        self.assertGreater(result["js_margins"][1], 0.)
        np.testing.assert_allclose(result["similarity_margins"],
                                   np.asarray(result["js_margins"]) / np.log(2))


if __name__ == "__main__":
    unittest.main()
