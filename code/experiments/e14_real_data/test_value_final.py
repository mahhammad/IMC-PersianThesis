"""Small offline tests for the value-conditioned exact short walks."""
import unittest
import numpy as np
from imc.graph import SparseFeatureGraph
from value_walk import ValueWalk, percentile_data
from value_final import HERE, audit_walk, matrix, protocol, train_value


class ValueProtocol(unittest.TestCase):
    def test_registered_matrix(self):
        cfg=protocol(HERE/"config-value.json")
        self.assertEqual(len(matrix(cfg)),13)
        self.assertEqual([x for x in matrix(cfg) if x["dataset"]=="adult"],
                         [dict(dataset="adult",fold=-1,task="all")])

    def test_train_only_midrank(self):
        train=np.array([[1.,0.],[1.,1.],[3.,1.],[5.,2.]])
        query=np.array([[0.,7.],[5.,1.],[10.,2.],[np.nan,1.]])
        tr,va=percentile_data(train,query,[1])
        np.testing.assert_allclose(tr[:,0],[.25,.25,.625,.875])
        np.testing.assert_allclose(va[:,0],[0.,.875,1.,np.nan])
        np.testing.assert_array_equal(va[:,1],query[:,1])

    def test_exact_value_walk_and_training(self):
        rng=np.random.default_rng(42)
        n=36
        x=np.column_stack((np.arange(n)%4,np.arange(n)%7,rng.normal(size=n),rng.normal(size=n))).astype(float)
        x[::5,1]=np.nan
        x[::7,3]=np.nan
        y=np.arange(n)%3
        v=x[::4].copy()
        v[:,2]+=.01
        v[0,0]=99.
        x,v=percentile_data(x,v,[0])
        graph=SparseFeatureGraph(x,[.4,.1,.7,1.],8,categorical=(0,),grouped=(1,))
        walk=ValueWalk(graph,y,v,[0])
        audit=audit_walk(walk,y,y[::4],27)
        self.assertTrue(all(max(r["forward_train"],r["forward_validation"])<1e-10
                            and r["directional_fd"]<1e-7 for r in audit))
        cfg=protocol(HERE/"config-value.json")
        cfg["train"]["updates"]=1
        rows,paths=train_value(cfg,walk,y,y[::4],False)
        self.assertEqual(len(rows),6)
        self.assertEqual(len(paths),8)
        self.assertTrue(all(r["step"]==(0 if r["method"]=="uniform" else 1) for r in rows))


if __name__=="__main__":
    unittest.main()
