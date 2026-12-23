"""Protocol checks, including independent reference trials and fixed queries."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from imc.data import load_config
from run import BASE_CONFIG, analyze, load_protocol, save


class ProtocolTests(unittest.TestCase):
    def test_fixed_queries_and_nested_trials(self):
        spec = load_config(BASE_CONFIG)
        result = analyze(spec, [30, 60], [11900, 11901])
        self.assertEqual(result["n_fixed_validation_queries"], 90)
        self.assertEqual(result["n_observed_feature_queries"], 416)
        self.assertEqual(len(result["replicate_data"]), 4)
        self.assertFalse(result["historical_test_accessed"])
        self.assertTrue(result["reference_sizes_nested_within_trial"])
        for grouped in result["comparison"]:
            rows = [
                r for r in result["replicate_data"]
                if r["n_reference"] == grouped["n_reference"]
            ]
            self.assertEqual(len(rows), 2)
            self.assertAlmostEqual(grouped["avg_mean_TV"], np.mean([r["mean_TV"] for r in rows]))
            self.assertAlmostEqual(grouped["sd_mean_TV"], np.std([r["mean_TV"] for r in rows], ddof=1))
        with tempfile.TemporaryDirectory() as out:
            save(result, Path(out))
            for filename in ("metrics.json", "summary.csv", "replicates.csv",
                             "per_feature.csv", "convergence_rows.tex", "feature_tv.tex"):
                self.assertTrue((Path(out) / filename).is_file())

    def test_invalid_protocol(self):
        with tempfile.TemporaryDirectory() as out:
            p = Path(out) / "config.json"
            p.write_text('{"reference_sizes": [60, 30], "reference_seeds": [1, 1]}')
            with self.assertRaises(ValueError):
                load_protocol(p)


if __name__ == "__main__":
    unittest.main()
