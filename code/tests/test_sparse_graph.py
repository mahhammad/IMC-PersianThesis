"""Structural and numerical verification of sparse exact walks."""
import unittest

import numpy as np
from scipy.sparse.csgraph import connected_components

from imc.graph import FeatureGraph, SparseFeatureGraph
from imc.graph.kernels import gaussian_edge_logits
from imc.numerics import softmax
from imc.policy import SharedPolicy
from imc.walk import ExactWalk


class SparseGraphTests(unittest.TestCase):
    def setUp(self):
        self.x = np.array([[0., .1], [1., 1.1], [2., np.nan], [3., 3.1],
                           [4., 4.1], [5., 5.1], [6., 6.1], [7., 7.1]])
        self.y = np.array([0, 0, 0, 1, 1, 1, 0, 1])
        self.gamma = np.array([.4, .3])
        self.policy = SharedPolicy.uniform(2)

    def test_degree_symmetry_connectivity_and_nesting(self):
        small = SparseFeatureGraph(self.x, self.gamma, 4)
        large = SparseFeatureGraph(self.x, self.gamma, 6)
        for a, (w, big) in enumerate(zip(small.base, large.base)):
            observed = small.available[:, a]
            support = w.copy()
            support.data[:] = 1
            bigger = big.copy()
            bigger.data[:] = 1
            degree = np.diff(w.indptr)
            self.assertTrue(np.all((degree[observed] >= 2) & (degree[observed] <= 4)))
            self.assertTrue(np.all(degree[~observed] == 0))
            self.assertEqual((support != support.T).nnz, 0)
            self.assertEqual((support - support.multiply(bigger)).nnz, 0)
            self.assertEqual(connected_components(support[observed][:, observed],
                                                 directed=False)[0], 1)
            np.testing.assert_allclose(np.asarray(w.sum(axis=1)).ravel(), observed)
            self.assertTrue(np.all(w.diagonal() == 0))

    def test_unrestricted_sparse_matches_dense(self):
        dense = ExactWalk(FeatureGraph(self.x, self.gamma), self.y, 2)
        sparse = ExactWalk(SparseFeatureGraph(self.x, self.gamma, 20), self.y, 2)
        q = np.array([[.25, 1.], [5., np.nan]])
        np.testing.assert_allclose(sparse.training_steps(self.policy, 4, batch_size=3),
                                   dense.training_steps(self.policy, 4, batch_size=3), atol=1e-13)
        np.testing.assert_allclose(sparse.query_steps(q, self.policy, 4, batch_size=1),
                                   dense.query_steps(q, self.policy, 4, batch_size=1), atol=1e-13)

    def test_sparse_origin_exclusion_against_direct_rows(self):
        graph = SparseFeatureGraph(self.x, self.gamma, 4)
        rng = np.random.default_rng(42)
        origins = np.array([0, 4])
        selected = rng.random((len(origins), graph.n, graph.d)) * graph.available
        selected[np.arange(len(origins)), origins] = 0
        actual = graph.advance(selected, origins, graph.origin_normalizers(origins))
        expected = np.zeros_like(selected)
        for r, origin in enumerate(origins):
            for a, w in enumerate(graph.base):
                for i in np.flatnonzero(selected[r, :, a] > 0):
                    js = w.indices[w.indptr[i]:w.indptr[i+1]]
                    js = js[js != origin]
                    probs = softmax(gaussian_edge_logits(self.x[i, a], self.x[js, a], self.gamma[a]))
                    expected[r, js, a] += selected[r, i, a] * probs
        np.testing.assert_allclose(actual, expected, atol=1e-13)
        self.assertTrue(np.all(actual[np.arange(len(origins)), origins] == 0))

    def test_underflow_and_query_ties(self):
        x = np.arange(8, dtype=float)[:, None]
        graph = SparseFeatureGraph(x, 1000., 4)
        selected = np.zeros((1, 8, 1))
        selected[0, 0, 0] = 1.
        origin = np.array([1])
        actual = graph.advance(selected, origin, graph.origin_normalizers(origin))
        self.assertAlmostEqual(float(actual.sum()), 1.)
        self.assertEqual(actual[0, 1, 0], 0.)
        self.assertEqual(actual[0, 2, 0], 1.)
        q = SparseFeatureGraph(x, .1, 4).query_weights(np.array([[3.]]))
        np.testing.assert_array_equal(np.flatnonzero(q[0, :, 0]), [1, 2, 3, 4])


if __name__ == "__main__":
    unittest.main()
