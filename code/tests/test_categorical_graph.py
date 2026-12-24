"""Regression checks for ordinal-free nominal graph kernels."""
import unittest

import numpy as np

from imc.graph import FeatureGraph
from imc.policy import SharedPolicy
from imc.walk import ExactWalk, WalkParameters
from imc.walk.gradient import training_vjp


class CategoricalGraphTests(unittest.TestCase):
    def setUp(self):
        self.x = np.array([[-1.,0.],[-.5,1.],[0.,0.],[.6,2.],[1.,2.],[1.5,1.]])
        self.y = np.array([0,0,1,1,2,2])
        self.gamma = [.8,np.log(10.)]
        self.graph = FeatureGraph(self.x,self.gamma,categorical=(1,))

    def test_equal_and_unequal_categories_have_positive_weights(self):
        # Excluding row zero itself, one equal and four unequal destinations.
        expected = np.array([0.,.1,1.,.1,.1,.1])/1.4
        np.testing.assert_allclose(self.graph.base[1,0],expected,atol=1e-14)
        # An unseen observed category has equally weighted reference edges.
        q = self.graph.query_weights(np.array([[0.,100.]]))
        np.testing.assert_allclose(q[0,:,1],1./6,atol=1e-14)
        self.assertTrue(np.all(self.graph.query_weights([[0.,np.nan]])[0,:,1]==0))

    def test_arbitrary_category_renaming_preserves_graph_walk_and_gradient(self):
        x2=self.x.copy()
        x2[:,1]=np.array([101.,-87.,7.])[x2[:,1].astype(int)]
        renamed=FeatureGraph(x2,self.gamma,categorical=(1,))
        np.testing.assert_array_equal(self.graph.base,renamed.base)
        z=np.array([[.4,-.2],[.1,.7],[.3,-.4]])
        walk,other=ExactWalk(self.graph,self.y,3),ExactWalk(renamed,self.y,3)
        params=WalkParameters(.4,.8,3)
        policy=SharedPolicy(z)
        p=walk.training_steps(policy,3)
        np.testing.assert_array_equal(p,other.training_steps(policy,3))
        q=self.x[:2].copy()
        q2=x2[:2].copy()
        np.testing.assert_array_equal(walk.query_steps(q,policy,3),other.query_steps(q2,policy,3))
        upstream=np.random.default_rng(42).normal(size=(len(self.y),3))
        grad=training_vjp(walk,policy,params,upstream,batch_size=2)
        np.testing.assert_array_equal(grad,training_vjp(other,policy,params,upstream,batch_size=2))
        numerical=np.empty_like(z)
        def f(logits):
            return float(np.sum(params.combine(walk.training_steps(SharedPolicy(logits),3))*upstream))
        for i,j in np.ndindex(z.shape):
            dz=np.zeros_like(z)
            dz[i,j]=1e-5
            numerical[i,j]=(f(z+dz)-f(z-dz))/(2e-5)
        np.testing.assert_allclose(grad,numerical,atol=2e-9,rtol=1e-6)

    def test_origin_exclusion_uses_discrete_kernel_in_underflow_fallback(self):
        # Each rare category appears twice. After excluding its other member,
        # every remaining edge can underflow in the original normalized row.
        graph=FeatureGraph(self.x[:,1:],1000.,categorical=(0,))
        origin=np.array([0])
        mass=np.zeros((1,6,1))
        mass[0,2,0]=1.
        norm=graph.origin_normalizers(origin)
        result=graph.advance(mass,origin,norm)
        np.testing.assert_allclose(result[0,:,0],[0.,.25,0.,.25,.25,.25],atol=1e-14)
        cotangent=np.arange(6,dtype=float)[None,:,None]
        adjoint=graph.advance_adjoint(cotangent,origin,norm)
        self.assertAlmostEqual(float(np.sum(result*cotangent)),float(np.sum(mass*adjoint)),places=12)

    def test_invalid_categorical_indices(self):
        for invalid in ((2,),(1,1),(-1,),(True,)):
            with self.assertRaises(ValueError):
                FeatureGraph(self.x,self.gamma,categorical=invalid)
