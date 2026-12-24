"""Bayes oracle and reproducibility tests for mixed synthetic data."""
import unittest

import numpy as np

from imc.data import mixed_bayes_posterior, sample_mixed_splits, validate_mixed_config


class MixedDataTests(unittest.TestCase):
    def setUp(self):
        self.config={
            "class_priors":[.4,.6],
            "split_sizes":{"train":80,"validation":50},
            "cases":{"mixed":["n","c","noise"],"cat":["c","noise"]},
            "features":{
                "n":{"kind":"numeric","gamma":.8,"means":[-1.,1.],"stds":[1.,1.]},
                "c":{"kind":"categorical","gamma":2.,"probabilities":[[.8,.2],[.3,.7]]},
                "noise":{"kind":"categorical","gamma":2.,"probabilities":[[.2,.8],[.2,.8]]},
            }
        }
        self.spec=validate_mixed_config(self.config,"mixed")

    def test_posterior_matches_direct_product_and_ignores_noise(self):
        x=np.array([[-.7,0.,0.],[.2,1.,1.],[1.7,0.,1.]])
        p=mixed_bayes_posterior(self.spec,x)
        likelihood=np.exp(-.5*(x[:,0,None]-np.array([-1.,1.]))**2)
        likelihood*=np.array([[.8,.3],[.2,.7],[.8,.3]])
        expected=likelihood*np.array([.4,.6])
        expected/=expected.sum(1,keepdims=True)
        np.testing.assert_allclose(p,expected,atol=1e-14)
        x[:,2]=np.nan
        np.testing.assert_allclose(mixed_bayes_posterior(self.spec,x),p,atol=1e-14)

    def test_draws_are_reproducible_and_paired_by_label(self):
        a,b=sample_mixed_splits(self.spec,123),sample_mixed_splits(self.spec,123)
        cat=sample_mixed_splits(validate_mixed_config(self.config,"cat"),123)
        for split in a:
            for x,y in zip(a[split],b[split],strict=True):
                np.testing.assert_array_equal(x,y)
            np.testing.assert_array_equal(a[split][2],cat[split][2])
            self.assertTrue(a[split][1].all())
        self.assertEqual(self.spec.categorical,(1,2))
        self.assertEqual(self.spec.marginal_noise,(2,))

    def test_invalid_category_support(self):
        for invalid in (-1.,2.,.25):
            with self.assertRaises(ValueError):
                mixed_bayes_posterior(self.spec,np.array([[0.,invalid,1.]]))
