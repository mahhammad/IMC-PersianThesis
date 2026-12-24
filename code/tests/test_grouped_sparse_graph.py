"""Dense-equivalence and sparse mixed feature operator tests."""
import unittest
import numpy as np
from imc.graph import FeatureGraph,SparseFeatureGraph
from imc.policy import SharedPolicy
from imc.walk import ExactWalk,WalkParameters
from imc.walk.gradient import training_vjp


class GroupedSparseTests(unittest.TestCase):
    def setUp(self):
        self.x=np.array([[0,1.],[0,2.],[1,1.],[1,np.nan],[2,3.],[np.nan,4.],[2,2.]])
        self.y=np.arange(len(self.x))%2
        self.gamma=[np.log(10),.5]
        self.policy=SharedPolicy(np.arange(6).reshape(3,2)*.1)
        self.params=WalkParameters(.4,.8,4)

    def test_complete_forward_and_gradient(self):
        a=ExactWalk(FeatureGraph(self.x,self.gamma,categorical=(0,)),self.y,2)
        b=ExactWalk(SparseFeatureGraph(self.x,self.gamma,10,categorical=(0,)),self.y,2)
        for u,v in zip(a.training_steps(self.policy,4,return_features=True),
                       b.training_steps(self.policy,4,return_features=True)):
            np.testing.assert_allclose(u,v,atol=1e-12,rtol=0)
        q=np.array([[101,2.],[0,np.nan],[np.nan,1.]])
        for u,v in zip(a.query_steps(q,self.policy,4,return_features=True),
                       b.query_steps(q,self.policy,4,return_features=True)):
            np.testing.assert_allclose(u,v,atol=1e-12,rtol=0)
        upstream=np.random.default_rng(42).normal(size=(len(self.y),2))
        np.testing.assert_allclose(training_vjp(a,self.policy,self.params,upstream),
                                   training_vjp(b,self.policy,self.params,upstream),atol=1e-12,rtol=0)

    def test_compact_sparse_query_matches_original_forward(self):
        graph=SparseFeatureGraph(self.x,self.gamma,4,categorical=(0,))
        walk=ExactWalk(graph,self.y,2)
        q=np.array([[0,2.],[99,1.],[1,np.nan],[np.nan,7.]])
        m=walk._middle(self.policy)
        starts=self.policy.start(np.isfinite(q))
        p=np.empty((4,len(q),2))
        f=np.empty((4,len(q),2))
        p=walk._propagate(graph.query_weights(q)*starts[:,None,:],m,4,feature_output=f)
        pp,ff=walk.query_steps(q,self.policy,4,return_features=True)
        np.testing.assert_allclose(p,pp,atol=1e-12,rtol=0)
        np.testing.assert_allclose(f,ff,atol=1e-12,rtol=0)

    def test_categorical_recoding(self):
        b=SparseFeatureGraph(self.x,self.gamma,4,categorical=(0,))
        z=self.x.copy()
        z[:,0]=97-13*z[:,0]**2
        c=SparseFeatureGraph(z,self.gamma,4,categorical=(0,))
        a=ExactWalk(b,self.y,2);d=ExactWalk(c,self.y,2)
        np.testing.assert_allclose(a.training_steps(self.policy,4),d.training_steps(self.policy,4),atol=1e-12)
