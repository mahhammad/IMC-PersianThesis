"""Pairing, information invariance, and end-to-end export tests."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from imc.data import load_config, validate_config
from design import HERE, BASE_CONFIG, CASES, SPLITS, scenarios
from run import analyze
from report import save


class TestMissingData(unittest.TestCase):
    def setUp(self):
        self.cfg = json.loads((HERE/"config.json").read_text())
        self.spec = load_config(BASE_CONFIG)

    def test_paired_masks_and_bayes(self):
        for seed in self.cfg["seeds"]:
            results = {r[0]:r[1:] for r in scenarios(self.spec,seed,self.cfg)}
            self.assertEqual(tuple(results), CASES)
            for s in SPLITS:
                x, _, y = results["mcar_0"][0][s]
                previous = np.ones_like(x,dtype=bool)
                for case in CASES[:5]:
                    z,m,l = results[case][0][s]
                    self.assertTrue(np.all(~m|previous))
                    self.assertTrue(m.any(axis=1).all())
                    self.assertEqual(int((~m).sum()),round(float(case[5:])/100*m.size))
                    np.testing.assert_array_equal(y,l)
                    np.testing.assert_array_equal(z[m],x[m])
                    previous=m
                for tag,protected in (("target_informative",self.spec.marginal_noise),
                                       ("target_noise",[a for a in range(x.shape[1])
                                                        if a not in self.spec.marginal_noise])):
                    z,m,l=results[tag][0][s]
                    self.assertTrue(m[:,protected].all())
                    self.assertEqual(int((~m).sum()),round(.25*m.size))
                    np.testing.assert_array_equal(y,l)
                z,m,l=results["complementary"][0][s]
                a=self.cfg["split_feature"]
                self.assertTrue(np.logical_xor(m[:,a],m[:,-1]).all())
                np.testing.assert_array_equal(np.where(m[:,a],z[:,a],z[:,-1]),x[:,a])
                np.testing.assert_array_equal(y,l)
                np.testing.assert_allclose(results["complementary"][1][s],results["mcar_0"][1][s],
                                           rtol=0,atol=1e-14)
                # Independent noise deletion must not affect true Bayes posterior.
                np.testing.assert_allclose(results["target_noise"][1][s],results["mcar_0"][1][s],
                                           rtol=0,atol=1e-13)

    def test_smoke_export(self):
        cfg=self.cfg
        cfg["seeds"]=cfg["seeds"][:1];cfg["train"]["updates"]=1;cfg["walk"]["horizon"]=2
        spec=validate_config({**self.spec.config,"split_sizes":{"train":72,"validation":30,"test":10}})
        r,s,o=analyze(spec,cfg,workers=1,progress=False)
        self.assertEqual(len(r["history"]),8*2*2)
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp);save(r,s,o,out)
            for name in ("trajectory.csv","metrics.json","aggregate.csv","confusion_cells.csv",
                         "margin_quantiles.csv","bayes.csv","observations.npz","mask_accuracy.tex"):
                self.assertTrue((out/name).is_file())


if __name__=="__main__":
    unittest.main()
