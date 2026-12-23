"""Reproduce the accepted exact five-policy study and verify the E02 control."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from imc.data import load_config
from imc.evaluation.fixed_policy import prepare_reference
from imc.policy import SharedPolicy

from run import BASE_CONFIG, HERE, analyze, load_protocol, save, summary_rows


class ProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spec = load_config(BASE_CONFIG)
        cls.params, cls.informative, cls.weights, cls.batch = load_protocol(
            HERE / "config.json", cls.spec.n_features,
        )
        cls.result, cls.snapshots = analyze(cls.spec, cls.params, cls.informative,
                                           cls.weights, cls.batch)

    def test_control_equals_uniform_on_full_representations(self):
        walk, _, val_x, _, _ = prepare_reference(self.spec)
        policy = SharedPolicy.uniform(walk.graph.d)
        train = self.params.combine(walk.training_steps(
            policy, self.params.horizon, batch_size=self.batch))
        val = self.params.combine(walk.query_steps(
            val_x, policy, self.params.horizon, batch_size=self.batch))
        np.testing.assert_allclose(self.snapshots["guided_00"]["train"], train, atol=1e-12, rtol=0)
        np.testing.assert_allclose(self.snapshots["guided_00"]["validation"], val, atol=1e-12, rtol=0)

    def test_archived_results_and_paired_predictions(self):
        self.assertEqual(self.weights, [0, .25, .5, .75, 1])
        self.assertEqual(set(self.informative), set(range(self.spec.n_features)) - set(self.spec.marginal_noise))
        self.assertEqual(self.result["class_counts_train"], [72,147,81])
        self.assertEqual(self.result["class_counts_validation"], [13,49,28])
        self.assertFalse(self.result["historical_test_accessed"])
        self.assertFalse(self.result["training_performed"])
        rows = summary_rows(self.result)
        np.testing.assert_allclose([r["I"] for r in rows],
                                   [.01688, .02311, .03056, .03936, .04965], atol=5e-6, rtol=0)
        np.testing.assert_allclose([r["train_R_JS"] for r in rows],
                                   [.00201, .00267, .00352, .00460, .00597], atol=5e-6, rtol=0)
        np.testing.assert_allclose([r["train_balanced_accuracy"] for r in rows],
                                   [.8365, .8433, .8414, .8391, .8391], atol=5e-5, rtol=0)
        self.assertAlmostEqual(rows[0]["validation_balanced_accuracy"], .9676870748299321, places=12)
        self.assertEqual([r["validation_prediction_changes_from_baseline"] for r in rows],
                         [0, 1, 1, 1, 1])
        for r in rows[1:]:
            self.assertAlmostEqual(r["validation_balanced_accuracy"],
                                   rows[0]["validation_balanced_accuracy"] - 1/(3*49), places=12)
        predictions = [r["validation"]["predictions"] for r in self.result["runs"]]
        self.assertTrue(all(p == predictions[1] for p in predictions[2:]))
        matrices = np.array([r["center_distances_sqrt_JS"] for r in self.result["runs"]])
        upper = np.triu_indices(3, 1)
        self.assertTrue(np.all(np.diff(matrices[:, upper[0], upper[1]], axis=0) > 0))

    def test_output_contract(self):
        with tempfile.TemporaryDirectory() as output:
            save(self.result, self.snapshots, Path(output))
            for filename in ("summary.csv", "metrics.json", "per_class.csv", "representations.npz",
                             "mixture_rows.tex"):
                self.assertTrue((Path(output) / filename).is_file())
            with np.load(Path(output) / "representations.npz") as arrays:
                self.assertEqual(len(arrays.files), 15)
                for run in self.result["runs"]:
                    for split, shape in (("train", (300, 3)), ("validation", (90, 3)),
                                         ("centers", (3, 3))):
                        values = arrays[f"{run['run_id']}_{split}"]
                        self.assertEqual(values.shape, shape)
                        self.assertTrue(np.all(values >= 0))
                        np.testing.assert_allclose(values.sum(axis=1), 1, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
