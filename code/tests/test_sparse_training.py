"""Verify packed propagation, sparse reverse mode and exact full-batch reduction."""
import unittest

import numpy as np

from imc.graph import FeatureGraph, SparseFeatureGraph
from imc.policy import SharedPolicy
from imc.training import js_objective
from imc.training.shared import compute_training_step
from imc.walk import ExactWalk, WalkParameters


class SparseTrainingTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(42)
        self.x = self.rng.normal(size=(15, 3))
        self.x[1, 1] = self.x[3, 2] = np.nan
        self.y = np.arange(15) % 3
        self.params = WalkParameters(.4, .8, 4)
        self.policy = SharedPolicy(self.rng.normal(size=(4, 3)) / 4)

    def test_packed_matches_csr_and_adjoint(self):
        origins = np.array([0, 3, 7, 14])
        mass = self.rng.random((len(origins), 15, 3)) * np.isfinite(self.x)
        cotangent = self.rng.normal(size=mass.shape)
        for gamma in (.8, 1000.):
            for delta in (4, 10, 20):
                csr = SparseFeatureGraph(self.x, gamma, delta)
                for block in (1, 4, 16):
                    packed = SparseFeatureGraph(self.x, gamma, delta, block_size=block)
                    norms = packed.origin_normalizers(origins)
                    actual = packed.advance(mass, origins, norms)
                    expected = csr.advance(mass, origins, norms)
                    np.testing.assert_allclose(actual, expected, atol=1e-12)
                    adj = packed.advance_adjoint(cotangent, origins, norms)
                    np.testing.assert_allclose(adj, csr.advance_adjoint(cotangent, origins, norms),
                                               atol=1e-12)
                    np.testing.assert_allclose(np.sum(actual * cotangent), np.sum(mass * adj),
                                               atol=1e-11)

    def test_sparse_vjp_and_full_batch_reduction(self):
        for delta in (6, 20):
            graph = SparseFeatureGraph(self.x, .8, delta, block_size=4)
            walk = ExactWalk(graph, self.y, 3)
            for name in ("sigmoid", "softplus"):
                _, value_grad = js_objective(name)
                def objective(p):
                    return value_grad(p, self.y, .005)

                p = self.policy
                serial = compute_training_step(walk, self.params, objective, p, 0, batch_size=4)
                parallel = compute_training_step(walk, self.params, objective, p, 0,
                                                 batch_size=4, workers=2)
                for f in ("train_steps", "train_feature_steps", "loss", "gradient"):
                    np.testing.assert_allclose(getattr(serial, f), getattr(parallel, f), atol=1e-12)
                direction = self.rng.normal(size=p.logits.shape)
                def loss(z):
                    steps = walk.training_steps(SharedPolicy(z), self.params.horizon)
                    return objective(self.params.combine(steps))[0]
                z = p.logits
                fd = (loss(z + 1e-5*direction) - loss(z - 1e-5*direction)) / 2e-5
                np.testing.assert_allclose(np.sum(serial.gradient * direction), fd,
                                           atol=1e-8, rtol=1e-5)
                if delta == 20:
                    dense = ExactWalk(FeatureGraph(self.x, .8), self.y, 3)
                    state = compute_training_step(dense, self.params, objective, p, 0, batch_size=4)
                    np.testing.assert_allclose(serial.train_steps, state.train_steps, atol=1e-12)
                    np.testing.assert_allclose(serial.gradient, state.gradient, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
