"""Small end-to-end checks; the full 100-step workflow is manually dispatched."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from imc.data import sample_mixed_splits
from report import save
from run import CASES, HERE, analyze, load_protocol


class ProtocolTests(unittest.TestCase):
    def test_prespecified_design_and_paired_labels(self):
        params, settings, seeds, batch, specs=load_protocol(HERE/"config.json")
        self.assertEqual(tuple(specs),CASES)
        self.assertEqual(settings["updates"],100)
        self.assertEqual(len(seeds)*len(specs)*2,12)
        for seed in seeds:
            a,b=(sample_mixed_splits(specs[c],seed) for c in CASES)
            for split in a:
                np.testing.assert_array_equal(a[split][2],b[split][2])
                self.assertEqual(len(a[split][2]),300 if split=="train" else 90)

    def test_small_paired_training_and_export(self):
        config=json.loads((HERE/"config.json").read_text())
        config["walk"]["horizon"]=2
        config["train"]["updates"]=2
        config["seeds"]=[20261102,20261103]
        config["data"]["split_sizes"]={"train":36,"validation":24}
        config["batch_size"]=12
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            path=root/"config.json"
            path.write_text(json.dumps(config))
            params, settings, seeds, batch, specs=load_protocol(path)
            result,snaps,labels,obs,post=analyze(specs,params,settings,seeds,batch)
            self.assertEqual(len(result["runs"]),24)
            self.assertEqual(len(result["recoding_audit"]),24)
            self.assertTrue(all(r["prediction_changes"]==0 for r in result["recoding_audit"]))
            self.assertTrue(all(r["representation_max_abs_error"]<=1e-12
                                for r in result["recoding_audit"]))
            for p in post.values():
                np.testing.assert_allclose(p.sum(axis=1),1.,atol=1e-12)
            out=root/"results"
            save(result,snaps,labels,obs,post,out)
            for name in ("summary.csv","metrics.json","bayes.csv","observations.npz",
                         "bayes_posteriors.npz","geometric_margin_quantiles.csv","confusion_cells.csv",
                         "categorical_accuracy.tex","mixed_gradient.tex","mixed_margin_cdf.tex",
                         "mixed_confusion_train.tex","mixed_confusion_validation.tex","geometry_rows.tex"):
                self.assertTrue((out/name).is_file(),name)
            self.assertEqual(len((out/"confusion_cells.csv").read_text().splitlines())-1,108)
            # Distinct output files, no hard-coded data values.
            self.assertEqual(len((out/"bayes.csv").read_text().splitlines())-1,8)
