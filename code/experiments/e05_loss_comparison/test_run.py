"""Verify paired seeds, shared initialization, grouped baselines and artifacts."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from imc.data import load_config, validate_config
from imc.evaluation.fixed_policy import prepare_reference
from imc.policy import SharedPolicy
from imc.training import sigmoid_js_value_grad

from run import BASE_CONFIG, HERE, OBJECTIVES, analyze, aggregate_rows, load_protocol, paired_rows, save, summary_rows


class ProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spec = load_config(BASE_CONFIG)
        cls.params, cls.settings, cls.seeds, cls.batch = load_protocol(HERE/"config.json")
        # Small budget, two paired seeds. The actual workflow independently runs all six trainings.
        cls.result, cls.snapshots = analyze(cls.spec, cls.params,
            {**cls.settings,"updates":1}, cls.seeds[:2], cls.batch, workers=2)
        cls.rows = summary_rows(cls.result)

    def test_protocol_and_pairing(self):
        self.assertEqual(self.seeds,[20261102,20261103,20261104])
        self.assertEqual(self.settings,{"updates":100,"learning_rate":.12,"temperature":.005})
        self.assertEqual(len(self.result["runs"]),8)
        self.assertFalse(self.result["historical_test_accessed"])
        self.assertEqual(self.result["selected_step"],1)
        self.assertEqual(self.result["selection_rule"],"fixed_budget_no_validation_selection")
        for seed in self.seeds[:2]:
            a,b=[self.snapshots[f"s{seed}_{objective}_000"] for objective in OBJECTIVES]
            for split in a:
                np.testing.assert_array_equal(a[split],b[split])
            baseline_rows=[r for r in self.rows if r["data_seed"]==seed and r["step"]==0]
            self.assertEqual(len(baseline_rows),2)
            for row in baseline_rows:
                for split in ("train","validation"):
                    self.assertEqual(row[f"{split}_prediction_changes_from_baseline"],0)

    def test_paired_aggregate(self):
        pairs=paired_rows(self.result,self.rows)
        self.assertEqual(len(pairs),2)
        for p in pairs:
            self.assertAlmostEqual(p["delta_validation_balanced_accuracy"],
                p["softplus_validation_balanced_accuracy"]-p["sigmoid_validation_balanced_accuracy"])
        metrics={r["metric"]:r for r in aggregate_rows(pairs)}
        delta=[p["delta_validation_balanced_accuracy"] for p in pairs]
        self.assertAlmostEqual(metrics["validation_balanced_accuracy"]["delta_mean"],np.mean(delta))
        self.assertAlmostEqual(metrics["validation_balanced_accuracy"]["delta_sd"],np.std(delta,ddof=1))

    def test_sigmoid_directional_gradient_on_base_data(self):
        seed=self.seeds[0]
        walk,train_y,_,_,_=prepare_reference(validate_config({**self.spec.config,"seed":seed}))
        initial=next(r for r in self.result["runs"] if r["data_seed"]==seed
                     and r["objective"]=="sigmoid" and r["step"]==0)
        z=np.zeros((walk.graph.d+1,walk.graph.d))
        direction=np.random.default_rng(42).normal(size=z.shape)
        direction/=np.linalg.norm(direction)
        actual=np.sum(direction*np.asarray(initial["gradient"]))
        values=[]
        for sign in (-1,1):
            p=self.params.combine(walk.training_steps(
                SharedPolicy(z+sign*1e-4*direction),self.params.horizon,batch_size=self.batch))
            values.append(sigmoid_js_value_grad(p,train_y,self.settings["temperature"])[0])
        np.testing.assert_allclose(actual,(values[1]-values[0])/2e-4,atol=1e-7,rtol=2e-5)

    def test_artifacts(self):
        with tempfile.TemporaryDirectory() as output:
            save(self.result,self.snapshots,Path(output))
            for filename in ("metrics.json","summary.csv","per_class.csv","representations.npz",
                "paired.csv","aggregate.csv","paired_ba_rows.tex","geometry_rows.tex","comparison_curves.tex","diagnostic_curves.tex","gradient_curves.tex"):
                self.assertTrue((Path(output)/filename).is_file())
            diagnostic = (Path(output) / "diagnostic_curves.tex").read_text()
            paths = [line for line in diagnostic.splitlines() if "plot coordinates" in line]
            # Both metrics: one faint curve per seed/objective and two means, drawn last.
            n = len(self.result["data_seeds"])
            width = 2 * n + 2
            self.assertEqual(len(paths), 2 * width)
            for start in range(0, len(paths), width):
                panel = paths[start:start + width]
                self.assertTrue(all("blue!35!white,thin,solid" in line for line in panel[:n]))
                self.assertTrue(all("orange!55!white,thin,densely dashed" in line
                                    for line in panel[n:2*n]))
                self.assertIn("blue!75!black,solid", panel[-2])
                self.assertIn("orange!85!black,densely dashed", panel[-1])


if __name__=="__main__":
    unittest.main()
