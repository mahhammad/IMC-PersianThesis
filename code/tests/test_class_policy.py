"""Finite differences, caching and label-blind inference for matrix families."""
import unittest

import numpy as np

from imc.evaluation.hypotheses import (hypothesis_scores, query_hypotheses,
                                       training_hypotheses)
from imc.evaluation.training import TrainingEvaluator
from imc.graph import FeatureGraph
from imc.metrics import class_centers
from imc.policy import ClassPolicy, SharedPolicy
from imc.training import js_objective, train_matrix
from imc.training.shared import compute_training_step
from imc.walk import ExactWalk, WalkParameters


class ClassPolicyTests(unittest.TestCase):
    def setUp(self):
        self.x = np.array([[-1., .3], [-.6, np.nan], [0., -.5], [.2, .7],
                           [.8, -.2], [1.4, .4]])
        self.y = np.array([0, 0, 1, 1, 2, 2])
        self.walk = ExactWalk(FeatureGraph(self.x, [.8, 1.2]), self.y, 3)
        self.params = WalkParameters(.4, .8, 3)
        self.z = np.random.default_rng(42).normal(size=(3, 3, 2)) * .2

    def test_global_loss_gradient_for_both_objectives(self):
        for name in ("sigmoid", "softplus"):
            _, value_grad = js_objective(name)
            objective = lambda p: value_grad(p, self.y, .005)

            def f(z):
                # Independent per-member forwarding, scatter only afterward.
                p = np.stack([self.params.combine(self.walk.training_steps(
                    SharedPolicy(member), self.params.horizon)) for member in z], axis=1)
                return objective(p[np.arange(len(self.y)), self.y])[0]

            state = compute_training_step(self.walk, self.params, objective,
                                          ClassPolicy(self.z), 0, batch_size=2)
            self.assertAlmostEqual(state.loss, f(self.z), places=13)
            parallel = compute_training_step(self.walk, self.params, objective,
                                              ClassPolicy(self.z), 0, batch_size=2, workers=2)
            np.testing.assert_allclose(state.gradient, parallel.gradient, atol=1e-14)
            numeric = np.empty_like(self.z)
            for i in np.ndindex(self.z.shape):
                dz = np.zeros_like(self.z)
                dz[i] = 1e-5
                numeric[i] = (f(self.z + dz) - f(self.z - dz)) / 2e-5
            np.testing.assert_allclose(state.gradient, numeric, atol=1e-7, rtol=2e-5)
            np.testing.assert_allclose(state.gradient.sum(axis=-1), 0, atol=1e-14)

    def test_uniform_baseline_and_cache(self):
        _, vg = js_objective("softplus")
        obj = lambda p: vg(p, self.y, .005)
        family = ClassPolicy(np.zeros_like(self.z))
        a = compute_training_step(self.walk, self.params, obj, family, 0)
        b = compute_training_step(self.walk, self.params, obj, SharedPolicy.uniform(2), 0)
        np.testing.assert_allclose(a.train_steps, b.train_steps, atol=1e-14)
        np.testing.assert_allclose(a.gradient.sum(axis=0), b.gradient, atol=1e-14)

        family = ClassPolicy(self.z)
        a = compute_training_step(self.walk, self.params, obj, family, 0)
        p, f = training_hypotheses(self.walk, family, self.params.horizon,
                                  a.train_steps, a.train_feature_steps)
        for c, member in enumerate(family.members):
            pc, fc = self.walk.training_steps(member, self.params.horizon, return_features=True)
            np.testing.assert_allclose(p[:, :, c], pc, atol=1e-14)
            np.testing.assert_allclose(f[:, :, c], fc, atol=1e-14)
        q, _ = query_hypotheses(self.walk, family, self.params.horizon, self.x)
        for c, member in enumerate(family.members):
            np.testing.assert_allclose(q[:, :, c], self.walk.query_steps(self.x, member, self.params.horizon))

    def test_rule_difference_and_uniform_equivalence(self):
        centers = np.array([[.9,.1], [.6,.4]])
        # Candidate 0 is closer to its own center, but candidate 1 has a larger margin.
        p = np.array([[[.9,.1], [.45,.55]]])
        scores = hypothesis_scores(p, centers)
        self.assertEqual(scores["min_self_distance"].argmax(axis=1)[0], 0)
        self.assertEqual(scores["max_margin"].argmax(axis=1)[0], 1)
        repeated = np.repeat(p[:, :1], 2, axis=1)
        scores = hypothesis_scores(repeated, centers)
        np.testing.assert_array_equal(scores["max_margin"].argmax(axis=1),
                                      scores["min_self_distance"].argmax(axis=1))

    def test_evaluator_predictions_do_not_depend_on_validation_labels(self):
        family = ClassPolicy(self.z)
        loss, vg = js_objective("softplus")
        state = compute_training_step(self.walk, self.params, lambda p: vg(p, self.y, .005), family, 0)
        first = TrainingEvaluator(self.walk, self.y, self.x, self.y, self.params, [1], 2)
        second = TrainingEvaluator(self.walk, self.y, self.x, (self.y + 1) % 3, self.params, [1], 2)
        args = ("test", 0, family, state.train_steps, state.train_feature_steps)
        a, pa = first.record(*args, loss_function=loss, temperature=.005)
        b, pb = second.record(*args, loss_function=loss, temperature=.005)
        np.testing.assert_array_equal(pa["validation"], pb["validation"])
        np.testing.assert_array_equal(pa["centers"], pb["centers"])
        self.assertEqual(a["validation"]["predictions"], b["validation"]["predictions"])
        self.assertEqual(a["inference"]["validation"]["min_self_distance"]["predictions"],
                         b["inference"]["validation"]["min_self_distance"]["predictions"])
        np.testing.assert_allclose(pa["centers"], class_centers(pa["train_conditional"], self.y))
        scores = hypothesis_scores(pa["validation_hypotheses"], pa["centers"])
        np.testing.assert_array_equal(a["validation"]["predictions"], scores["max_margin"].argmax(axis=1))
        self.assertIn("decision_score_margins", a["validation"])

    def test_fixed_budget_family(self):
        _, vg = js_objective("sigmoid")
        states = list(train_matrix(self.walk, self.params, lambda p: vg(p, self.y, .005),
                                   updates=2, learning_rate=.05, family="class"))
        self.assertEqual([s.index for s in states], [0, 1, 2])
        self.assertEqual(states[-1].gradient.shape, self.z.shape)
        np.testing.assert_array_equal(states[0].policy.logits, 0)
