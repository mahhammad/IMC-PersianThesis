"""Small-budget reproduction test; the manual workflow uses all 100 updates."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from imc.data import load_config
from imc.training.config import load_seeded_protocol

from run import (BASE_CONFIG, CLASS_FAMILIES, COMPARISONS, HERE, aggregate_rows, analyze,
                 inference_rows, paired_rows, save, summary_rows)


class ProtocolTests(unittest.TestCase):
    def test_paired_protocol_and_artifacts(self):
        params, settings, seeds, batch = load_seeded_protocol(HERE / "config.json")
        self.assertEqual(settings["updates"], 100)
        self.assertEqual(seeds, [20261102, 20261103, 20261104])
        # Exact E05 data and protocol, only one update in this integration test.
        spec = load_config(BASE_CONFIG)
        result, snaps = analyze(spec, params, {**settings, "updates": 1}, seeds[:2], batch, workers=2)
        self.assertEqual(len(result["runs"]), 32)
        self.assertFalse(result["historical_test_accessed"])
        for d in result["datasets"]:
            self.assertEqual(set(d["bayes"]), {"train", "validation"})
        rows = summary_rows(result)
        pairs = paired_rows(result, rows)
        self.assertEqual(len(pairs), 20)
        for p in pairs:
            self.assertAlmostEqual(p["delta_validation_balanced_accuracy"],
                                   p["comparison_validation_balanced_accuracy"] -
                                   p["reference_validation_balanced_accuracy"])
        self.assertEqual({(p["reference_family"], p["comparison_family"]) for p in pairs}, set(COMPARISONS))
        self.assertTrue(all(r["n_seeds"] == 2 for r in aggregate_rows(pairs)))
        for r in rows:
            self.assertAlmostEqual(r["balanced_accuracy_gap"],
                                   r["train_balanced_accuracy"] - r["validation_balanced_accuracy"])
            self.assertAlmostEqual(r["loss_gap"], r["validation_loss"] - r["train_loss"])
        for r in inference_rows(result):
            if r["family"] not in CLASS_FAMILIES or r["step"] == 0:
                self.assertEqual(r["changes_from_max_margin"], 0)
        first = result["runs"][0]
        self.assertEqual(first["parameter_count"], 30)
        c = next(r for r in result["runs"] if r["family"] == "class")
        self.assertEqual(c["parameter_count"], 90)
        np.testing.assert_allclose(snaps[c["run_id"]]["train"], snaps[first["run_id"]]["train"])
        node = next(r for r in result["runs"] if r["family"] == "node")
        self.assertEqual(node["parameter_count"], 7505)
        for key in ("train", "validation", "centers"):
            np.testing.assert_allclose(snaps[node["run_id"]][key], snaps[first["run_id"]][key])
        self.assertEqual(snaps[node["run_id"]]["logits"].shape, (1501, 5))
        nc = next(r for r in result["runs"] if r["family"] == "node_class")
        self.assertEqual(nc["parameter_count"], 22515)
        self.assertEqual(snaps[nc["run_id"]]["logits"].shape, (3, 1501, 5))
        self.assertIn("validation_hypotheses", snaps[nc["run_id"]])
        self.assertIn("train_conditional", nc)
        for key in ("train", "validation", "centers"):
            np.testing.assert_allclose(snaps[nc["run_id"]][key], snaps[first["run_id"]][key])
        with tempfile.TemporaryDirectory() as output:
            save(result, snaps, Path(output))
            for filename in ("metrics.json", "summary.csv", "per_class.csv", "representations.npz",
                             "paired.csv", "aggregate.csv", "inference.csv", "bayes.csv", "parameters.npz",
                             "sigmoid_accuracy.tex", "softplus_optimization.tex", "sigmoid_feature_selection.tex",
                             "sigmoid_generalization.tex", "bayes_rows.tex", "performance_rows.tex", "geometry_rows.tex",
                             "sample_margin_diagnostics.csv", "class_margin_mixing.csv",
                             "margin_mixing_rows.tex", "sigmoid_margin_cdf.tex", "softplus_margin_cdf.tex"):
                self.assertTrue((Path(output) / filename).is_file())
            with np.load(Path(output) / "parameters.npz") as parameters:
                for run in (node, nc):
                    np.testing.assert_array_equal(parameters[f"{run['run_id']}_logits"],
                                                  snaps[run["run_id"]]["logits"])
            with np.load(Path(output) / "representations.npz") as reps:
                self.assertNotIn(f"{node['run_id']}_logits", reps.files)
