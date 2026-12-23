"""Independent tiny-graph oracles for the exact walk and capped length law."""
import unittest

import numpy as np

from imc.graph import FeatureGraph, finite_one_step
from imc.policy import SharedPolicy
from imc.walk import ExactWalk, WalkParameters


def enumerate_paths(ref, y, gamma, z, horizon, origin=None, query=None):
    """Explicit scalar recursion over every path; independent of batched engine."""
    k = len(np.unique(y))
    d = ref.shape[1]
    result = np.zeros((horizon, k))

    def visit(current, previous, mass, depth):
        values = query if current is None else ref[current]
        features = np.flatnonzero(np.isfinite(values))
        logits = z[previous, features]
        probabilities = np.exp(logits - max(logits))
        probabilities /= probabilities.sum()
        for a, p in zip(features, probabilities):
            destinations = [j for j in range(len(ref))
                            if j != origin and j != current and np.isfinite(ref[j, a])]
            weights = -gamma[a] * (values[a] - ref[destinations, a]) ** 2
            weights = np.exp(weights - max(weights))
            weights /= weights.sum()
            for j, q in zip(destinations, weights):
                branch = mass * p * q
                result[depth, y[j]] += branch
                if depth + 1 < horizon:
                    visit(j, a, branch, depth + 1)

    visit(origin, d, 1., 0)
    return result


class ExactWalkTests(unittest.TestCase):
    def setUp(self):
        self.x = np.array([[0., 1.], [1., np.nan], [2., 2.], [3., 0.]])
        self.y = np.array([0, 0, 1, 1])
        self.gamma = np.array([.8, 1.2])
        self.z = np.array([[.4, -.1], [-.3, .7], [.8, -.2]])
        self.graph = FeatureGraph(self.x, self.gamma)
        self.walk = ExactWalk(self.graph, self.y, 2)
        self.policy = SharedPolicy(self.z)

    def test_graph_masks_and_row_mass(self):
        for a, w in enumerate(self.graph.base):
            np.testing.assert_array_equal(w.diagonal(), np.zeros(len(self.x)))
            np.testing.assert_allclose(w.sum(axis=1), self.graph.available[:, a])
            self.assertTrue(np.all(w[:, ~self.graph.available[:, a]] == 0))

    def test_training_nonuniform_against_path_enumeration(self):
        expected = np.stack([
            enumerate_paths(self.x, self.y, self.gamma, self.z, 3, origin=i)
            for i in range(len(self.x))
        ], axis=1)
        for size in (1, 3, 10):
            actual = self.walk.training_steps(self.policy, 3, batch_size=size)
            np.testing.assert_allclose(actual, expected, atol=1e-14, rtol=0)
        np.testing.assert_allclose(
            self.walk.training_steps(self.policy, 3, origins=[3, 0]), expected[:, [3, 0]],
            atol=1e-14, rtol=0)

    def test_heldout_nonuniform_against_path_enumeration(self):
        queries = np.array([[1., 0.], [np.nan, 2.], self.x[0]])
        expected = np.stack([
            enumerate_paths(self.x, self.y, self.gamma, self.z, 3, query=q)
            for q in queries
        ], axis=1)
        for size in (1, 2, 10):
            actual = self.walk.query_steps(queries, self.policy, 3, batch_size=size)
            np.testing.assert_allclose(actual, expected, atol=1e-14, rtol=0)

    def test_one_step_is_existing_q_law(self):
        uniform = SharedPolicy.uniform(self.graph.d)
        q = finite_one_step(self.x, self.x, self.y, gamma=self.gamma, n_classes=2,
                            current_indices=np.arange(len(self.x)))
        np.testing.assert_allclose(self.walk.training_steps(uniform, 1)[0],
                                   np.nanmean(q, axis=1), atol=1e-14, rtol=0)

    def test_origin_exclusion_when_other_weights_underflow(self):
        # Excluding the dominant source-to-origin edge must restore a valid
        # conditional distribution on remaining destinations, not lose mass.
        x = np.array([[0.], [1.], [100.], [101.]])
        y = np.array([0, 0, 1, 1])
        walker = ExactWalk(FeatureGraph(x, 1.), y, 2)
        actual = walker.training_steps(SharedPolicy.uniform(1), 3, origins=[0])
        expected = enumerate_paths(x, y, np.array([1.]), np.zeros((2, 1)), 3, origin=0)
        np.testing.assert_allclose(actual[:, 0], expected, atol=1e-14, rtol=0)
        np.testing.assert_allclose(actual[:, 0], [[1, 0], [0, 1], [0, 1]], atol=1e-14)

    def test_three_nodes_never_return_to_origin(self):
        # Origin is the sole member of its class; its mass must remain zero.
        x = np.zeros((3, 1))
        walk = ExactWalk(FeatureGraph(x, 1.), np.array([0, 1, 1]), 2)
        actual = walk.training_steps(SharedPolicy.uniform(1), 5, origins=[0])
        np.testing.assert_array_equal(actual[:, 0], np.tile([0., 1.], (5, 1)))

    def test_bad_graph_policy_and_query(self):
        with self.assertRaises(ValueError):
            FeatureGraph(np.array([[0., np.nan], [1., 1.], [2., 2.]]), 1)
        with self.assertRaises(ValueError):
            FeatureGraph(np.array([[0., np.nan]] * 3 + [[np.nan, 0.]] * 3), 1)
        with self.assertRaises(ValueError):
            self.walk.query_steps([[np.nan, np.nan]], self.policy, 2)
        with self.assertRaises(ValueError):
            self.walk.training_steps(self.policy, 0)
        with self.assertRaises(ValueError):
            self.walk.training_steps(self.policy, 2, origins=[-1])
        with self.assertRaises(ValueError):
            SharedPolicy([[0., 1.]])


class WalkWeightTests(unittest.TestCase):
    def test_explicit_mixture_of_normalized_walks(self):
        for beta in (.01, .4, 1.):
            for lam in (.1, .8, 1.):
                for horizon in (1, 3, 12):
                    params = WalkParameters(beta, lam, horizon)
                    expected = np.zeros(horizon)
                    for length in range(1, horizon + 1):
                        p = (1-beta)**(length-1) * (beta if length < horizon else 1)
                        weights = lam ** np.arange(length)
                        expected[:length] += p * weights / weights.sum()
                    np.testing.assert_allclose(params.coefficients, expected, atol=1e-14)
                    self.assertAlmostEqual(params.coefficients.sum(), 1)
                    self.assertAlmostEqual(params.length_probabilities.sum(), 1)
                    self.assertAlmostEqual(params.expected_length, (1-(1-beta)**horizon)/beta)
                    self.assertLessEqual(params.effective_depth, params.expected_length + 1e-12)

    def test_cap_combination_not_truncated_longer_coefficients(self):
        p = WalkParameters(.4, .8, 2)
        long = WalkParameters(.4, .8, 12)
        self.assertFalse(np.allclose(p.coefficients, long.coefficients[:2] / long.coefficients[:2].sum()))
        steps = np.array([[[1., 0.]], [[0., 1.]], [[.5, .5]]])
        np.testing.assert_allclose(p.combine(steps), p.coefficients[None, :])
        with self.assertRaises(ValueError):
            long.combine(steps)

    def test_invalid_parameters(self):
        for args in ((0., .8, 2), (.4, 0., 2), (.4, 1.1, 2), (.4, .8, 0)):
            with self.assertRaises(ValueError):
                WalkParameters(*args)


if __name__ == "__main__":
    unittest.main()
