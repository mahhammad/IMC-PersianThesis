"""Independent finite differences and adjoint checks for exact policy learning."""
import unittest

import numpy as np

from imc.evaluation.feature_selection import feature_selection_summary
from imc.graph import FeatureGraph
from imc.metrics import class_centers
from imc.policy import SharedPolicy
from imc.training import (sigmoid_js_loss, sigmoid_js_value_grad,
                          softplus_js_loss, softplus_js_value_grad, train_shared)
from imc.training.objectives import _sigmoid_terms
from imc.training.optimizer import Adam
from imc.walk import ExactWalk, WalkParameters
from imc.walk.gradient import training_vjp


class GradientTests(unittest.TestCase):
    def setUp(self):
        self.x = np.array([[-1., .3], [-.6, np.nan], [0., -.5],
                           [.2, .7], [.8, -.2], [1.4, .4]])
        self.y = np.array([0, 0, 1, 1, 2, 2])
        self.z = np.array([[.4, -.1], [-.3, .7], [.8, -.2]])
        self.walk = ExactWalk(FeatureGraph(self.x, [.8, 1.2]), self.y, 3)
        self.rng = np.random.default_rng(42)

    def test_vertical_adjoint_including_underflow(self):
        # Excluding an origin can remove the only numerically significant edge.
        x = np.array([[0., .1], [1., np.nan], [100., .2], [101., .3]])
        g = FeatureGraph(x, 1.)
        origins = np.array([0, 2])
        mass = self.rng.uniform(size=(2, 4, 2)) * g.available[None, :, :]
        cotangent = self.rng.normal(size=mass.shape)
        normalizers = g.origin_normalizers(origins)
        lhs = np.sum(g.advance(mass, origins, normalizers) * cotangent)
        rhs = np.sum(mass * g.advance_adjoint(cotangent, origins, normalizers))
        np.testing.assert_allclose(lhs, rhs, atol=1e-12, rtol=0)

    def test_walk_vjp_full_coordinates(self):
        for h in (1, 3):
            params = WalkParameters(.4, .8, h)
            upstream = self.rng.normal(size=(len(self.y), 3))
            actual = training_vjp(self.walk, SharedPolicy(self.z), params, upstream, batch_size=2)

            def f(z):
                p = params.combine(self.walk.training_steps(SharedPolicy(z), h))
                return np.sum(p * upstream)

            expected = np.zeros_like(self.z)
            for i, j in np.ndindex(self.z.shape):
                dz = np.zeros_like(self.z)
                dz[i, j] = 1e-5
                expected[i, j] = (f(self.z + dz) - f(self.z - dz)) / (2e-5)
            np.testing.assert_allclose(actual, expected, atol=2e-9, rtol=1e-6)
            np.testing.assert_allclose(actual.sum(axis=1), 0, atol=1e-14)
            np.testing.assert_allclose(actual, training_vjp(
                self.walk, SharedPolicy(self.z), params, upstream, batch_size=5), atol=1e-13)
            if h == 1:
                np.testing.assert_array_equal(actual[:-1], 0.)

    def test_loss_derivative_along_simplex_including_centers(self):
        p = self.rng.dirichlet(np.ones(3) * 3, size=len(self.y))
        direction = self.rng.normal(size=p.shape)
        direction -= direction.mean(axis=1, keepdims=True)
        loss, grad = softplus_js_value_grad(p, self.y, .005)

        def f(q):
            return softplus_js_loss(q, self.y, class_centers(q, self.y), .005)

        self.assertAlmostEqual(loss, f(p), places=14)
        expected = (f(p + 1e-6*direction) - f(p - 1e-6*direction)) / (2e-6)
        np.testing.assert_allclose(np.sum(grad * direction), expected, atol=1e-8, rtol=1e-6)

    def test_end_to_end_gradient(self):
        params = WalkParameters(.4, .8, 4)

        def forward(z):
            return params.combine(self.walk.training_steps(SharedPolicy(z), params.horizon))

        p = forward(self.z)
        _, upstream = softplus_js_value_grad(p, self.y, .005)
        actual = training_vjp(self.walk, SharedPolicy(self.z), params, upstream, batch_size=3)
        expected = np.zeros_like(self.z)
        for i, j in np.ndindex(self.z.shape):
            dz = np.zeros_like(self.z)
            dz[i, j] = 1e-5
            values = [softplus_js_value_grad(forward(q), self.y, .005)[0]
                      for q in (self.z + dz, self.z - dz)]
            expected[i, j] = (values[0] - values[1]) / 2e-5
        np.testing.assert_allclose(actual, expected, atol=1e-9, rtol=1e-5)

    def test_sigmoid_loss_derivative_along_simplex(self):
        p = self.rng.dirichlet(np.ones(3) * 3, size=len(self.y))
        direction = self.rng.normal(size=p.shape)
        direction -= direction.mean(axis=1, keepdims=True)
        loss, grad = sigmoid_js_value_grad(p, self.y, .005)

        def f(q):
            return sigmoid_js_loss(q, self.y, class_centers(q, self.y), .005)

        self.assertAlmostEqual(loss, f(p), places=14)
        expected = (f(p + 1e-6*direction) - f(p - 1e-6*direction)) / (2e-6)
        np.testing.assert_allclose(np.sum(grad * direction), expected, atol=1e-7, rtol=1e-6)

    def test_sigmoid_rival_tie_and_zero_sum(self):
        distances = np.array([[.2, .2, .1], [.2, .1, .2]])
        y = np.array([2, 1])
        loss, gradient = _sigmoid_terms(distances, y, np.array([.5,.5]), .1)
        self.assertAlmostEqual(loss, 1/(1+np.e))
        # Both rivals are tied; the smallest rival index is selected.
        self.assertTrue(np.all(gradient[:, 0] < 0))
        self.assertEqual(gradient[0, 1], 0)
        self.assertEqual(gradient[1, 2], 0)
        np.testing.assert_allclose(gradient.sum(axis=1), 0, atol=1e-15)

    def test_sigmoid_end_to_end_gradient(self):
        params = WalkParameters(.4, .8, 4)
        def f(z):
            p = params.combine(self.walk.training_steps(SharedPolicy(z), params.horizon))
            return sigmoid_js_value_grad(p, self.y, .005)
        _, upstream = f(self.z)
        actual = training_vjp(self.walk, SharedPolicy(self.z), params, upstream, batch_size=3)
        expected = np.zeros_like(self.z)
        for i,j in np.ndindex(self.z.shape):
            dz = np.zeros_like(self.z)
            dz[i,j] = 1e-5
            expected[i,j] = (f(self.z+dz)[0]-f(self.z-dz)[0])/2e-5
        np.testing.assert_allclose(actual, expected, atol=1e-7, rtol=1e-5)

    def test_shared_trainer_fixed_budget_and_no_query(self):
        params = WalkParameters(.4, .8, 3)
        calls = list(train_shared(self.walk, params,
                     lambda p: softplus_js_value_grad(p, self.y, .005),
                     updates=3, learning_rate=.05, batch_size=2))
        self.assertEqual([s.index for s in calls], [0, 1, 2, 3])
        np.testing.assert_array_equal(calls[0].policy.logits, 0.)
        self.assertLess(calls[-1].loss, calls[0].loss)
        self.assertEqual(calls[-1].gradient.shape, self.z.shape)

    def test_feature_marginals_agree_with_explicit_capped_share(self):
        params = WalkParameters(.4, .8, 3)
        policy = SharedPolicy(self.z)
        labels, features = self.walk.training_steps(
            policy, params.horizon, return_features=True,
        )
        np.testing.assert_array_equal(labels, self.walk.training_steps(policy, params.horizon))
        np.testing.assert_allclose(features.sum(axis=2), 1, atol=1e-14)
        np.testing.assert_allclose(features[0], policy.start(self.walk.graph.available), atol=1e-14)
        q = np.stack([np.stack([t[self.y == c].mean(axis=0) for c in range(3)]).mean(axis=0)
                      for t in features])
        expected = sum(prob * q[:length].mean(axis=0)
                       for length, prob in enumerate(params.length_probabilities, 1))
        metrics = feature_selection_summary(features, self.y, params, 3)
        np.testing.assert_allclose(metrics["expected_share"], expected, atol=1e-14)
        np.testing.assert_allclose(metrics["observation_share"], params.coefficients @ q, atol=1e-14)

    def test_adam_against_first_step_formula(self):
        parameters = np.array([1., 2.])
        gradient = np.array([.5, -.8])
        expected = parameters - .12 * gradient / (np.abs(gradient) + 1e-8)
        np.testing.assert_allclose(Adam(parameters.shape, .12).update(parameters, gradient), expected)

    def test_boundary_gradient_raises(self):
        p = np.eye(3)[self.y]
        with self.assertRaises(ValueError):
            softplus_js_value_grad(p, self.y, .005)


if __name__ == "__main__":
    unittest.main()
