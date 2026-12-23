"""Short end-to-end reproduction of the shared-training protocol."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from imc.data import load_config
from imc.evaluation.fixed_policy import prepare_reference
from imc.policy import SharedPolicy
from imc.training import softplus_js_value_grad

from run import BASE_CONFIG, HERE, analyze, load_protocol, save, summary_rows


class ProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spec = load_config(BASE_CONFIG)
        cls.params, cls.settings, cls.batch = load_protocol(HERE / "config.json")
        # A two-update test checks the entire pipeline without duplicating E04.
        cls.result, cls.snapshots = analyze(cls.spec, cls.params,
            {**cls.settings, "updates": 2}, cls.batch)

    def test_default_and_short_protocol(self):
        self.assertEqual(self.settings, {"updates":25, "learning_rate":.12, "temperature":.005})
        self.assertEqual(self.result["selected_step"], 2)
        self.assertEqual(self.result["selection_rule"], "fixed_budget_no_validation_selection")
        self.assertEqual(self.result["noise_features_zero_based"], [2,4])
        self.assertFalse(self.result["historical_test_accessed"])
        rows = summary_rows(self.result)
        self.assertEqual([r["step"] for r in rows], [0,1,2,None])
        self.assertAlmostEqual(rows[0]["validation_balanced_accuracy"], .9676870748299321, places=12)
        self.assertAlmostEqual(rows[-1]["validation_balanced_accuracy"], .9608843537414966, places=12)
        self.assertEqual(rows[-1]["train_noise_share"], 0)
        self.assertLess(rows[2]["train_loss"], rows[0]["train_loss"])

    def test_base_data_objective_directional_gradient(self):
        walk, train_y, _, _, _ = prepare_reference(self.spec)
        z = np.zeros((walk.graph.d+1, walk.graph.d))
        direction = np.random.default_rng(42).normal(size=z.shape)
        direction /= np.linalg.norm(direction)
        actual = np.sum(direction*np.asarray(self.result["runs"][0]["gradient"]))
        values = []
        for sign in (-1, 1):
            p = self.params.combine(walk.training_steps(
                SharedPolicy(z+sign*1e-4*direction), self.params.horizon,
                batch_size=self.batch))
            values.append(softplus_js_value_grad(p, train_y, self.settings["temperature"])[0])
        expected = (values[1]-values[0])/2e-4
        np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=1e-9)

    def test_artifacts(self):
        with tempfile.TemporaryDirectory() as output:
            save(self.result, self.snapshots, Path(output))
            for filename in ("metrics.json", "summary.csv", "per_class.csv", "representations.npz",
                             "endpoints_rows.tex", "learning_curves.tex", "behavior_curves.tex"):
                self.assertTrue((Path(output)/filename).is_file())
            data = json.loads((Path(output)/"metrics.json").read_text())
            self.assertEqual(len(data["runs"]), 4)
            self.assertIsNone(data["runs"][-1]["gradient_norm"])
            for run in data["runs"]:
                for split in ("train", "validation"):
                    shares = run[split]["feature_selection"]["expected_share"]
                    self.assertAlmostEqual(sum(shares), 1., places=12)


if __name__ == "__main__":
    unittest.main()
