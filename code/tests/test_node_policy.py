"""Nonparametric shared-start policy: masked gradients and external queries."""
import unittest

import numpy as np

from imc.graph import FeatureGraph
from imc.policy import NodePolicy, SharedPolicy
from imc.training import js_objective, train_matrix
from imc.training.shared import compute_training_step
from imc.walk import ExactWalk, WalkParameters


class NodePolicyTests(unittest.TestCase):
    def setUp(self):
        self.x = np.array([[-1., .3], [-.6, np.nan], [0., -.5], [.2, .7],
                           [.8, -.2], [1.4, .4]])
        self.y = np.array([0, 0, 1, 1, 2, 2])
        self.walk = ExactWalk(FeatureGraph(self.x, [.8, 1.2]), self.y, 3)
        self.params = WalkParameters(.4, .8, 3)
        self.z = np.random.default_rng(42).normal(size=(13, 2)) * .2

    def test_node_vjp_all_coordinates_both_objectives(self):
        for name in ("sigmoid", "softplus"):
            _, vg = js_objective(name)
            obj = lambda p: vg(p, self.y, .005)

            def f(z):
                p = self.params.combine(self.walk.training_steps(NodePolicy(z), self.params.horizon))
                return obj(p)[0]

            state = compute_training_step(self.walk, self.params, obj, NodePolicy(self.z), 0,
                                          batch_size=2)
            parallel = compute_training_step(self.walk, self.params, obj, NodePolicy(self.z), 0,
                                             batch_size=2, workers=2)
            np.testing.assert_allclose(state.gradient, parallel.gradient, atol=1e-14)
            numeric = np.empty_like(self.z)
            for i in np.ndindex(self.z.shape):
                dz = np.zeros_like(self.z)
                dz[i] = 1e-5
                numeric[i] = (f(self.z + dz) - f(self.z - dz)) / 2e-5
            np.testing.assert_allclose(state.gradient, numeric, atol=1e-7, rtol=2e-5)
            np.testing.assert_allclose(state.gradient.sum(axis=-1), 0, atol=1e-14)
            # Node 1 has only feature 0; its intermediate choices are fixed.
            np.testing.assert_array_equal(state.gradient[2:4], 0.)

    def test_tied_node_equivalence_and_shared_start_gradient(self):
        _, vg = js_objective("softplus")
        obj = lambda p: vg(p, self.y, .005)
        z = np.array([[.4, -.1], [-.3, .7], [.8, -.2]])
        node = NodePolicy(np.vstack((np.tile(z[:-1], (len(self.y), 1)), z[-1])))
        shared = SharedPolicy(z)
        a = compute_training_step(self.walk, self.params, obj, node, 0)
        b = compute_training_step(self.walk, self.params, obj, shared, 0)
        np.testing.assert_allclose(a.train_steps, b.train_steps, atol=1e-14)
        np.testing.assert_allclose(a.gradient[:-1].reshape(6, 2, 2).sum(axis=0),
                                   b.gradient[:-1], atol=1e-14)
        np.testing.assert_allclose(a.gradient[-1], b.gradient[-1], atol=1e-14)
        q = np.array([[1., np.nan], [.1, -.4], [-.5, .2]])
        np.testing.assert_allclose(self.walk.query_steps(q, node, 3),
                                   self.walk.query_steps(q, shared, 3), atol=1e-14)
        independent = NodePolicy(self.z)
        np.testing.assert_allclose(independent.start(np.isfinite(q)),
                                   SharedPolicy(np.vstack((z[:-1], self.z[-1]))).start(np.isfinite(q)))
        self.assertEqual(independent.intermediate(np.isfinite(self.x)).shape, (6, 2, 2))
        with self.assertRaises(ValueError):
            independent.intermediate(np.isfinite(q))

    def test_fixed_budget_no_per_origin_start_parameters(self):
        _, vg = js_objective("sigmoid")
        states = list(train_matrix(self.walk, self.params, lambda p: vg(p, self.y, .005),
                                   updates=2, learning_rate=.05, family="node"))
        self.assertEqual([s.index for s in states], [0, 1, 2])
        self.assertEqual(states[-1].gradient.shape, (6*2+1, 2))
        np.testing.assert_array_equal(states[0].policy.logits, 0)
        self.assertLess(states[-1].loss, states[0].loss)
