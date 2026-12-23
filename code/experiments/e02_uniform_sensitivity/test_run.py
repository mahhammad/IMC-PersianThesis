"""Protocol and numerical regression against the accepted historical study."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from imc.data import load_config
from imc.walk import ExactWalk
from run import BASE_CONFIG, HERE, analyze, load_protocol, save, summary_rows


class ProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spec = load_config(BASE_CONFIG)
        cls.settings, cls.batch_size = load_protocol(HERE / "config.json")
        cls.result, cls.snapshots = analyze(cls.spec, cls.settings, cls.batch_size)

    def test_nine_settings_and_archived_baseline(self):
        self.assertEqual(len(self.settings), 9)
        self.assertEqual(len(set(self.settings)), 9)
        self.assertEqual(self.result["class_counts_train"], [72,147,81])
        self.assertEqual(self.result["class_counts_validation"], [13,49,28])
        base = summary_rows(self.result)[0]
        self.assertAlmostEqual(base["expected_length"], 2.49455804416, places=12)
        self.assertAlmostEqual(base["effective_depth"], 1.5883600890562777, places=12)
        self.assertAlmostEqual(base["I"], .016882854979976214, places=12)
        self.assertAlmostEqual(base["train_R_JS"], .0020138300631207043, places=12)
        self.assertAlmostEqual(base["train_balanced_accuracy"], .836461745191904, places=12)
        self.assertAlmostEqual(base["validation_balanced_accuracy"], .9676870748299321, places=12)
        self.assertFalse(self.result["historical_test_accessed"])
        self.assertFalse(self.result["training_performed"])
        rows = summary_rows(self.result)
        for row in rows:
            self.assertAlmostEqual(row["validation_balanced_accuracy"], .9676870748299321, places=12)
            self.assertEqual(row["validation_prediction_changes_from_baseline"], 0)
        self.assertEqual([r["train_prediction_changes_from_baseline"] for r in rows],
                         [0, 1, 0, 0, 0, 0, 0, 0, 0])

    def test_calls_single_trajectory_per_split(self):
        with (patch.object(ExactWalk, "training_steps", autospec=True,
                           side_effect=ExactWalk.training_steps) as train,
              patch.object(ExactWalk, "query_steps", autospec=True,
                           side_effect=ExactWalk.query_steps) as validation):
            analyze(self.spec, self.settings, self.batch_size)
            self.assertEqual(train.call_count, 1)
            self.assertEqual(validation.call_count, 1)
            self.assertEqual(train.call_args.args[2], 12)
            self.assertEqual(validation.call_args.args[3], 12)

    def test_output_contract(self):
        with tempfile.TemporaryDirectory() as output:
            save(self.result, self.snapshots, Path(output))
            for filename in ("summary.csv", "metrics.json", "per_class.csv", "representations.npz",
                             "geometry_rows.tex", "performance_rows.tex", "geometry_depth.tex"):
                self.assertTrue((Path(output) / filename).is_file())
            with np.load(Path(output) / "representations.npz") as arrays:
                self.assertEqual(len(arrays.files), 27)
                self.assertEqual(arrays["uniform_00_train"].shape, (300, 3))
                self.assertEqual(arrays["uniform_00_validation"].shape, (90, 3))
                self.assertEqual(arrays["uniform_00_centers"].shape, (3, 3))


if __name__ == "__main__":
    unittest.main()
