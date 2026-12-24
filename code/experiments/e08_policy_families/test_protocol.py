"""Small-budget reproduction test; the manual workflow uses all 100 updates."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from imc.data import load_config
from imc.training.config import load_seeded_protocol

from run import BASE_CONFIG, HERE, analyze, inference_rows, paired_rows, save, summary_rows


class ProtocolTests(unittest.TestCase):
    def test_paired_protocol_and_artifacts(self):
        params, settings, seeds, batch = load_seeded_protocol(HERE / "config.json")
        self.assertEqual(settings["updates"], 100)
        self.assertEqual(seeds, [20261102, 20261103, 20261104])
        # Exact E05 data and protocol, only one update in this integration test.
        spec = load_config(BASE_CONFIG)
        result, snaps = analyze(spec, params, {**settings, "updates": 1}, seeds[:2], batch, workers=2)
        self.assertEqual(len(result["runs"]), 16)
        self.assertFalse(result["historical_test_accessed"])
        for d in result["datasets"]:
            self.assertEqual(set(d["bayes"]), {"train", "validation"})
        rows = summary_rows(result)
        pairs = paired_rows(result, rows)
        self.assertEqual(len(pairs), 4)
        for p in pairs:
            self.assertAlmostEqual(p["delta_validation_balanced_accuracy"],
                                   p["class_validation_balanced_accuracy"] -
                                   p["shared_validation_balanced_accuracy"])
        for r in inference_rows(result):
            if r["family"] == "shared" or r["step"] == 0:
                self.assertEqual(r["changes_from_max_margin"], 0)
        first = result["runs"][0]
        self.assertEqual(first["parameter_count"], 30)
        c = next(r for r in result["runs"] if r["family"] == "class")
        self.assertEqual(c["parameter_count"], 90)
        np.testing.assert_allclose(snaps[c["run_id"]]["train"], snaps[first["run_id"]]["train"])
        with tempfile.TemporaryDirectory() as output:
            save(result, snaps, Path(output))
            for filename in ("metrics.json", "summary.csv", "per_class.csv", "representations.npz",
                             "paired.csv", "aggregate.csv", "inference.csv", "bayes.csv",
                             "sigmoid_accuracy.tex", "softplus_optimization.tex", "sigmoid_feature_selection.tex"):
                self.assertTrue((Path(output) / filename).is_file())
