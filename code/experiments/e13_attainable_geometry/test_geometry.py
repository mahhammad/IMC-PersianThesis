"""Small known LPs, numerical hierarchy, and an exact graph export."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from imc.data import load_config, validate_config
from imc.metrics import class_centers
from geometry import capacity, centered_optimum, individual_optimum, margin_system
from run import HERE, BASE_CONFIG, analyze
from report import save


class TestGeometry(unittest.TestCase):
    def test_known_individual_tradeoff(self):
        q=np.array([[[1.,-1.],[-1.,1.]],[[2.,2.],[0.,0.]]])
        opt,p=individual_optimum(q,1e-8)
        np.testing.assert_allclose(opt,[0.,2.],atol=1e-9)
        np.testing.assert_allclose(p,[[.5,.5],[1.,0.]],atol=1e-9)

    def test_center_conservation(self):
        b=np.array([[[.95,.05],[.45,.55]],[[.8,.2],[.6,.4]],
                    [[.1,.9],[.3,.7]],[[.05,.95],[.6,.4]]])
        y=np.array([0,0,1,1]);centers=class_centers(b.mean(axis=1),y)
        q=margin_system(b,y,centers)
        optimum,_=individual_optimum(q,1e-8)
        margins=[q.mean(axis=1).min()]
        for labels in (np.zeros(len(y),int),y,np.arange(len(y))):
            a,p,z,e=centered_optimum(b,q,y,centers,labels,1e-8)
            self.assertLess(e,1e-8)
            np.testing.assert_allclose(class_centers(z,y),centers,atol=1e-8)
            margins.append(a)
        self.assertTrue((np.diff([*margins,optimum.min()])>=-1e-8).all())

    def test_rank_witness(self):
        b=np.array([[[.8,.2],[.6,.4]],[[.5,.5],[.7,.3]],
                    [[.3,.7],[.4,.6]],[[.2,.8],[.1,.9]]])
        y=np.array([0,0,1,1])
        ranks,p=capacity(b,y,1e-10)
        self.assertEqual(ranks[0]["rank_preserving"],1)
        self.assertTrue((p>0).all())
        moved=np.einsum("d,ndk->nk",p,b)
        np.testing.assert_allclose(class_centers(moved,y),class_centers(b.mean(axis=1),y),atol=1e-12)
        self.assertGreater(np.linalg.norm(moved-b.mean(axis=1)),.001)

    def test_smoke_export(self):
        cfg=json.loads((HERE/"config.json").read_text())
        cfg["seeds"]=cfg["seeds"][:1];cfg["feature_counts"]=[1,3,8]
        cfg["walk"]["horizon"]=2
        spec=validate_config({**load_config(BASE_CONFIG).config,
                              "split_sizes":{"train":60,"validation":30,"test":10}})
        results=analyze(spec,cfg,workers=1,progress=False)
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp);save(cfg,*results,out)
            for name in ("summary.csv","coverage.csv","ranks.csv","geometry_certificates.npz",
                         "geometry_capacity.tex","simplex_example.tex"):
                self.assertTrue((out/name).is_file())


if __name__=="__main__":
    unittest.main()
