"""Small end-to-end E06 protocol, paired comparisons and Bayes outputs."""
import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from imc.data import load_config
from run import BASE_CONFIG, HERE, analyze, load_protocol, save


class ProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spec = load_config(BASE_CONFIG)
        cls.cfg = load_protocol(HERE / "config.json")
        cls.result, cls.snapshots, cls.inputs = analyze(cls.spec, {
            **cls.cfg, "reference_sizes": [30, 60], "deltas": [4, 6],
            "seeds": cls.cfg["seeds"][:1], "dense_max_n": 30,
            "origin_budget": 20, "validation_size": 30,
            "walk": {**cls.cfg["walk"], "horizon": 3},
        })

    def test_dataset_and_comparison_contract(self):
        self.assertEqual(len(self.result["datasets"]), 2)
        self.assertEqual(len(self.result["runs"]), 5)
        self.assertFalse(self.result["historical_test_accessed"])
        for ds in self.result["datasets"]:
            self.assertEqual(ds["panel_indices"], list(range(20)))
            self.assertEqual(sum(ds["bayes"]["reference_all"]["map"]["class_counts"]), ds["n_reference"])
            self.assertEqual(sum(ds["bayes"]["train_panel"]["map"]["class_counts"]), 20)
        a, b = self.result["datasets"]
        for split in ("train_panel", "validation"):
            self.assertEqual(a["bayes"][split], b["bayes"][split])
        for r in self.result["runs"]:
            self.assertEqual(r["comparison_kind"], "complete" if r["n_reference"] == 30 else "largest_delta")
            self.assertLessEqual(r["max_degree"], r["delta"] or r["n_reference"] - 1)
            self.assertGreaterEqual(r["min_degree"], 2)
            if r["run_id"] == r["comparison_run"]:
                self.assertEqual(r["train_mean_TV_from_baseline"], 0.)
            np.testing.assert_allclose(self.snapshots[r["run_id"]]["train"].sum(axis=1), 1.)

    def test_outputs_and_bayes(self):
        with tempfile.TemporaryDirectory() as output:
            path = Path(output)
            save(self.result, self.snapshots, self.inputs, path)
            for filename in ("metrics.json", "summary.csv", "per_class.csv", "representations.npz",
                             "datasets.npz", "bayes.csv", "bayes_rows.tex", "performance_rows.tex",
                             "geometry_rows.tex", "runtime_rows.tex", "storage_curve.tex"):
                self.assertTrue((path / filename).is_file())
            with (path / "bayes.csv").open(newline="") as stream:
                rows = list(csv.DictReader(stream, delimiter=";"))
            self.assertEqual(len(rows), 6)
            self.assertEqual({r["split"] for r in rows}, {"reference_all", "train_panel", "validation"})
            for row in rows:
                self.assertGreaterEqual(float(row["map_accuracy"]), 0.)
                self.assertLessEqual(float(row["bayes_expected_accuracy_estimate"]), 1.)


if __name__ == "__main__":
    unittest.main()
