import unittest
import numpy as np
from imc.evaluation.geometry_diagnostics import balanced_weights,local_mixing,score_margins,confusion_margin_cells


class GeometryDiagnosticTests(unittest.TestCase):
    def test_self_exclusion_and_balancing(self):
        p=np.array([[.9,.1],[.85,.15],[.1,.9],[.2,.8]])
        y=np.array([0,0,1,1])
        np.testing.assert_array_equal(local_mixing(p,y,p,y,neighbors=(1,),same_set=True)[1],0)
        np.testing.assert_allclose(balanced_weights(np.array([0,0,0,1])),[1/6,1/6,1/6,1/2])
        mixed=np.array([[.9,.1],[.1,.9],[.85,.15],[.2,.8]])
        np.testing.assert_array_equal(local_mixing(mixed,y,mixed,y,neighbors=(1,),same_set=True)[1],1)

    def test_score_margin_sign_tracks_inference(self):
        centers=np.array([[.9,.1],[.1,.9]])
        p=centers.copy()
        y=np.array([0,1])
        gap,pred=score_margins(p,y,centers)
        np.testing.assert_array_equal(pred,y)
        self.assertTrue(np.all(gap>0))
        gap,pred=score_margins(p,y[::-1],centers)
        self.assertTrue(np.all(gap<0))

    def test_confusion_margin_conditional_mean(self):
        y = np.array([0,0,0,1,1])
        pred = np.array([0,1,1,1,1])
        margins = np.array([.2,-.1,-.3,.4,.6])
        n, prob, sums = confusion_margin_cells(y,pred,margins,2)
        np.testing.assert_array_equal(n, [[1,2],[0,2]])
        np.testing.assert_allclose(prob, [[1/3,2/3],[0,1]])
        mean = np.divide(sums,prob,out=np.full_like(sums,np.nan),where=prob>0)
        np.testing.assert_allclose(mean, [[.2,-.2],[np.nan,.5]],equal_nan=True)
