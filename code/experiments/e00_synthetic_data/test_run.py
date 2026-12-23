"""Experiment-specific checks for the E00 data artifact and Bayes report."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from imc.data import generate, load_config
from run import HERE, build_report, validate_generated_data, write_report


class E00ReportTests(unittest.TestCase):
    def setUp(self):
        self.spec = load_config(HERE / "config.json")

    def test_artifact_validation_and_historical_report(self):
        with tempfile.TemporaryDirectory() as out:
            directory = Path(out)
            generate(self.spec, directory)
            validate_generated_data(self.spec, directory)
            # Reporting must not require or score the historical test.
            (directory / "test.npz").unlink()
            (directory / "oracle_test.npz").unlink()
            rows = build_report(self.spec, directory)
            self.assertEqual([r["split"] for r in rows], ["train", "validation"])
            self.assertEqual([r["class_counts"] for r in rows], [[72, 147, 81], [13, 49, 28]])
            self.assertAlmostEqual(rows[0]["map"]["accuracy"], 248 / 300)
            self.assertAlmostEqual(rows[1]["map"]["accuracy"], 87 / 90)
            write_report(self.spec, rows, directory)
            for name in ("report.json", "summary.csv", "features.csv",
                         "bayes_rows.tex", "parameter_rows.tex"):
                self.assertTrue((directory / name).is_file())

    def test_missing_defined_transition_is_rejected(self):
        with tempfile.TemporaryDirectory() as out:
            directory = Path(out)
            generate(self.spec, directory)
            with np.load(directory / "finite_q_train.npz") as file:
                q = file["q_finite"]
            i, a = np.argwhere(np.isfinite(q).all(axis=-1))[0]
            q[i, a] = np.nan
            np.savez_compressed(directory / "finite_q_train.npz", q_finite=q)
            with self.assertRaises(ValueError):
                validate_generated_data(self.spec, directory)


if __name__ == "__main__":
    unittest.main()
