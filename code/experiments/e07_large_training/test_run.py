"""Smoke-test paired, checkpointed full-batch training and collection."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from collect import collect
from run import BASE_CONFIG, HERE, run_segment


class SegmentTests(unittest.TestCase):
    def test_resume_and_collect(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            cfg = json.loads((HERE / "config.json").read_text())
            cfg.update(reference_size=60, validation_size=30, delta=16,
                       block_size=8, batch_size=8, workers=2, seeds=cfg["seeds"][:2])
            cfg["walk"]["horizon"] = 4
            cfg["train"]["updates"] = 2
            config = root / "config.json"
            config.write_text(json.dumps(cfg))
            segments = root / "segments"
            for seed in cfg["seeds"]:
                for objective in ("sigmoid", "softplus"):
                    prefix = f"{seed}-{objective}"
                    args = dict(seed=seed, objective=objective)
                    first, second = segments / f"{prefix}-1", segments / f"{prefix}-3"
                    run_segment(config, BASE_CONFIG, **args, start=0, stop=1, out=first)
                    run_segment(config, BASE_CONFIG, **args, start=1, stop=3, out=second,
                                resume=first / "checkpoint.json")
                    if seed == cfg["seeds"][0]:
                        uninterrupted = root / prefix
                        run_segment(config, BASE_CONFIG, **args, start=0, stop=3, out=uninterrupted)
                        expected = json.loads((uninterrupted / "checkpoint.json").read_text())
                        actual = json.loads((second / "checkpoint.json").read_text())
                        self.assertEqual(expected, actual)
                        with np.load(second / "representations.npz") as a, np.load(
                            uninterrupted / "representations.npz"
                        ) as b:
                            for key in a.files:
                                np.testing.assert_array_equal(a[key], b[key])
                    with self.assertRaises(ValueError):
                        run_segment(config, BASE_CONFIG, **args, start=2, stop=3,
                                    out=root / "invalid", resume=first / "checkpoint.json")
            out = root / "report"
            collect(config, BASE_CONFIG, segments, out)
            report = json.loads((out / "metrics.json").read_text())
            self.assertEqual(len(report["runs"]), 12)
            self.assertEqual(report["training_origins"], "all_reference_samples")
            self.assertEqual(len((out / "bayes.csv").read_text().splitlines()), 5)
            self.assertTrue((out / "gradient_curves.tex").is_file())


if __name__ == "__main__":
    unittest.main()
