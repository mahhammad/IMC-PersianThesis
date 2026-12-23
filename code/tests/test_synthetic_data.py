"""Regression and analytic checks for the synthetic Gaussian data model."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from imc.data import bayes_posterior, generate, load_config, population_one_step, validate_config
from imc.evaluation import classification_scores

BASE = Path(__file__).resolve().parents[1] / "experiments/e00_synthetic_data/config.json"


class GeneratorTests(unittest.TestCase):
    def setUp(self):
        self.spec = load_config(BASE)

    def test_marginal_rank_and_noise(self):
        self.assertEqual(self.spec.marginal_noise, (2, 4))
        self.assertEqual(np.argsort(-self.spec.marginal_importance).tolist()[:3], [0, 3, 1])
        np.testing.assert_array_equal(self.spec.marginal_importance[[2, 4]], 0)

    def test_covariances(self):
        self.assertAlmostEqual(self.spec.correlation[0, 1], 0.35)
        self.assertTrue(all(np.linalg.eigvalsh(c).min() > 0 for c in self.spec.covariances))
        for c, s in enumerate(self.spec.stds):
            np.testing.assert_allclose(
                self.spec.covariances[c], np.diag(s) @ self.spec.correlation @ np.diag(s)
            )

    def test_posterior_normalization_and_missing(self):
        x = np.array([[np.nan] * 5, [0., 1., np.nan, 0., np.nan]])
        p = bayes_posterior(self.spec, x)
        np.testing.assert_allclose(p[0], self.spec.priors, atol=1e-14, rtol=0)
        np.testing.assert_allclose(p.sum(axis=1), 1, atol=1e-14, rtol=0)

    def test_posterior_matches_direct_gaussian_density(self):
        x = np.array([[1., .5, np.nan, np.nan, np.nan]])
        idx = [0, 1]
        weights = []
        for c, prior in enumerate(self.spec.priors):
            cov = self.spec.covariances[c][np.ix_(idx, idx)]
            delta = x[0, idx] - self.spec.means[c, idx]
            weights.append(prior * np.exp(-0.5 * delta @ np.linalg.inv(cov) @ delta)
                           / np.sqrt(np.linalg.det(cov)))
        np.testing.assert_allclose(
            bayes_posterior(self.spec, x)[0], np.array(weights) / sum(weights), atol=1e-14
        )
        cfg = json.loads(BASE.read_text())
        cfg["correlation"] = np.eye(5).tolist()
        independent = validate_config(cfg)
        self.assertGreater(
            np.max(np.abs(bayes_posterior(self.spec, x) - bayes_posterior(independent, x))), 1e-3
        )

    def test_population_noise_prior_and_missing(self):
        x = np.array([[.25, -1., 0., .4, .6], [np.nan, 0., 1., 0., 0.]])
        q = population_one_step(self.spec, x)
        for a in self.spec.marginal_noise:
            np.testing.assert_allclose(q[:, a, :], np.broadcast_to(self.spec.priors, (2, 3)))
        self.assertTrue(np.isnan(q[1, 0]).all())
        np.testing.assert_allclose(q[0].sum(axis=-1), 1, atol=1e-14)

    def test_population_q_matches_numerical_integration(self):
        # Independent numerical quadrature of the kernel-weighted marginal density.
        a = 0
        x = np.array([[0.7, np.nan, np.nan, np.nan, np.nan]])
        values = np.linspace(-12, 12, 30001)
        weights = []
        for c, prior in enumerate(self.spec.priors):
            sd = self.spec.stds[c, a]
            density = np.exp(-0.5 * ((values - self.spec.means[c, a]) / sd) ** 2)
            density /= sd * np.sqrt(2 * np.pi)
            integrand = np.exp(-self.spec.gamma[a] * (x[0, a] - values) ** 2) * density
            weights.append(prior * (values[1] - values[0]) * integrand.sum())
        np.testing.assert_allclose(
            population_one_step(self.spec, x)[0, a], np.array(weights) / sum(weights),
            rtol=1e-11, atol=1e-12
        )

    def test_reproducibility_and_data_oracle_separation(self):
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            da, db = generate(self.spec, a), generate(self.spec, b)
            for split in da:
                for x, y in zip(da[split], db[split]):
                    np.testing.assert_array_equal(x, y)
                x, mask, _ = da[split]
                np.testing.assert_array_equal(np.isnan(x), ~mask)
                for prefix in ("oracle_", "finite_q_"):
                    with (
                        np.load(Path(a) / f"{prefix}{split}.npz") as aa,
                        np.load(Path(b) / f"{prefix}{split}.npz") as bb,
                    ):
                        for key in aa.files:
                            np.testing.assert_array_equal(aa[key], bb[key])
                with np.load(Path(a) / f"{split}.npz") as data:
                    self.assertEqual(sorted(data.files), ["mask", "x", "y"])
            meta = json.loads((Path(a) / "spec.json").read_text())
            self.assertEqual(meta["marginal_noise_features_zero_based"], [2, 4])
            generate(self.spec, a, finite_q=False)
            self.assertFalse(list(Path(a).glob("finite_q_*.npz")))

    def test_historical_train_validation_class_counts(self):
        with tempfile.TemporaryDirectory() as out:
            splits = generate(self.spec, out, finite_q=False)
            for name, counts in (("train", [72, 147, 81]), ("validation", [13, 49, 28])):
                x, _, y = splits[name]
                np.testing.assert_array_equal(np.bincount(y), counts)
                np.testing.assert_allclose(
                    bayes_posterior(self.spec, x).sum(axis=1), 1, atol=1e-14
                )

    def test_invalid_config(self):
        cfg = json.loads(BASE.read_text())
        cfg["correlation"][0][1] = .99
        with self.assertRaisesRegex(ValueError, "symmetric"):
            validate_config(cfg)
        cfg["correlation"] = np.ones((5, 5)).tolist()
        with self.assertRaisesRegex(ValueError, "positive definite"):
            validate_config(cfg)
        cfg = json.loads(BASE.read_text())
        cfg["class_priors"][0] += 1e-6
        with self.assertRaisesRegex(ValueError, "sum to one"):
            validate_config(cfg)

    def test_per_feature_missing_rates(self):
        cfg = json.loads(BASE.read_text())
        cfg["missing_percent"] = [0, 100, 0, 100, 0]
        with tempfile.TemporaryDirectory() as out:
            x, mask, _ = generate(validate_config(cfg), out, finite_q=False)["train"]
        self.assertTrue(mask[:, [0, 2, 4]].all())
        self.assertFalse(mask[:, [1, 3]].any())
        self.assertTrue(np.isnan(x[:, [1, 3]]).all())

    def test_classification_metrics(self):
        y = np.array([0, 0, 0, 1])
        pred = np.array([0, 0, 0, 0])
        scores = classification_scores(y, pred, 2)
        self.assertEqual(scores["accuracy"], .75)
        self.assertEqual(scores["balanced_accuracy"], .5)
        self.assertIsNone(classification_scores(y, pred, 3)["balanced_accuracy"])


if __name__ == "__main__":
    unittest.main()
