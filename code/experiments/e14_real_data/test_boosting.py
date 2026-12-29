"""Offline checks plus a real two-tree smoke test when optional libs exist."""
import importlib.util
import unittest
import numpy as np
from boosting import cat_frame,xgb_features,fit_models,MODELS


class BoostingTests(unittest.TestCase):
    def setUp(self):
        self.x=np.array([[0,1.],[1,2.],[0,np.nan],[1,0.],[np.nan,1.],[0,2.],
                         [1,3.],[0,4.]])
        self.y=np.arange(len(self.x))%2
        self.q=np.array([[9,1.],[np.nan,2.],[1,np.nan]])

    def test_native_nominal_and_train_only_encoding(self):
        # CatBoost receives categorical strings, never float/NaN cat codes.
        if importlib.util.find_spec("pandas"):
            f=cat_frame(self.x,(0,))
            self.assertEqual(f.loc[4,"0"],"__MISSING__")
            self.assertEqual(f.loc[0,"0"],"0")
        a,b=xgb_features(self.x,self.q,(0,))
        self.assertEqual(a.shape[1],b.shape[1])
        self.assertTrue(np.isnan(b[2,0]))
        self.assertEqual(float(b[0,1:].sum()),0.)

    @unittest.skipUnless(importlib.util.find_spec("catboost") and importlib.util.find_spec("xgboost"),
                         "optional boosting libraries not installed")
    def test_real_model_smoke(self):
        scores={}
        results=list(fit_models(self.x,self.y,self.q,(0,),42,iterations=2,threads=1,score_output=scores))
        self.assertEqual(tuple(r[0] for r in results),MODELS)
        for method,pred,_ in results:
            self.assertEqual(len(pred["train"]),len(self.y))
            self.assertEqual(len(pred["validation"]),len(self.q))
            self.assertTrue(np.isin(pred["validation"],[0,1]).all())
            p=scores[method]["validation"]
            self.assertEqual(p.shape,(len(self.q),2))
            np.testing.assert_allclose(p.sum(axis=1),1.,atol=1e-6)
            self.assertTrue(np.all(p.max(axis=1)-p[np.arange(len(p)),pred["validation"]] <= 1e-10))
