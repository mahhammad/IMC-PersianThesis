"""Numerical parity, data-only calibration and exact checkpoint continuation."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from calibration import calibrated_graph, initial_temperature
from imc.graph import FeatureGraph, SparseFeatureGraph
from imc.policy import SharedPolicy
from imc.walk import ExactWalk, WalkParameters
from imc.walk.gradient import training_vjp
from resume import load, train_segment, pending_matrix
from finalize import assemble
from baselines import METHODS
from run import protocol, matrix


class CalibratedTest(unittest.TestCase):
    def setUp(self):
        self.x=np.array([[0,1],[0,2],[1,1],[1,2],[2,1],[2,2],[2,np.nan]],dtype=float)
        self.y=np.array([0,1,1,0,1,0,0])
        self.val=np.array([[.25,1.5],[1.75,2.]])
        self.vy=np.array([0,1])
        self.params=WalkParameters(.25,.9,8)
        self.policy=SharedPolicy(np.arange(6).reshape(3,2)*.1)

    def test_grouped_ordered_matches_full(self):
        dense=ExactWalk(FeatureGraph(self.x,[.4,.4]),self.y,2)
        packed=ExactWalk(SparseFeatureGraph(self.x,[.4,.4],32,grouped=(0,1)),
                         self.y,2,packed_shared=True)
        for actual,expected in zip(packed.training_steps(self.policy,8,return_features=True),
                                    dense.training_steps(self.policy,8,return_features=True)):
            np.testing.assert_allclose(actual,expected,atol=1e-12,rtol=0.)
        for actual,expected in zip(packed.query_steps(self.val,self.policy,8,return_features=True),
                                    dense.query_steps(self.val,self.policy,8,return_features=True)):
            np.testing.assert_allclose(actual,expected,atol=1e-12,rtol=0.)
        u=np.random.default_rng(42).standard_normal((len(self.y),2))
        np.testing.assert_allclose(training_vjp(packed,self.policy,self.params,u),
                                   training_vjp(dense,self.policy,self.params,u),atol=1e-12,rtol=0.)

    def test_calibration_and_plan(self):
        path=Path(__file__).with_name("config-calibrated.json")
        cfg,params,_,seeds,_=protocol(path)
        self.assertEqual(len(matrix(cfg,seeds)),10)
        self.assertEqual([r["variant"] for r in matrix(cfg,seeds) if r["dataset"]=="car"],["ordinal"]*3)
        self.assertGreater(params.effective_depth,2.)
        graph,diag=calibrated_graph(self.x,(),delta=32,max_levels=128,entropy_fraction=.5)
        self.assertEqual(graph.grouped,{0,1})
        for row in diag["calibration"]:
            self.assertAlmostEqual(row["entropy_target"],row["entropy_achieved"],places=6)
        walk=ExactWalk(graph,self.y,2,packed_shared=True)
        p=params.combine(walk.training_steps(self.policy,params.horizon))
        self.assertGreater(initial_temperature(p,self.y),0.)

    def test_checkpoint_matches_uninterrupted(self):
        identity={"classes":["a","b"],"categorical":[],"fingerprints":{"train":"fixture","validation":"fixture"}}
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            cfg=json.loads(Path(__file__).with_name("config-calibrated.json").read_text())
            cfg["train"]["updates"]=2
            cfg["calibrated"]["origin_chunk"]=3
            path=root/"config.json";path.write_text(json.dumps(cfg))
            args=(path,root,"car","ordinal",20261102,"softplus")
            with patch("resume.prepared",return_value=(self.x,self.y,self.val,self.vy,identity)):
                train_segment(*args,root/"full.npz",workers=1)
                previous=None
                for i in range(30):
                    target=root/f"part{i}.npz"
                    state=train_segment(*args,target,previous,workers=1,max_chunks=2)
                    previous=target
                    if state["phase"]=="complete":
                        break
                self.assertEqual(state["phase"],"complete")
                m,a=load(root/"full.npz");v,b=load(previous)
                self.assertEqual(m["step"],v["step"])
                self.assertEqual(m["temperature"],v["temperature"])
                for key in a:
                    np.testing.assert_array_equal(a[key],b[key])
                for x,y in zip(m["runs"],v["runs"],strict=True):
                    x.pop("step_seconds");y.pop("step_seconds")
                    self.assertEqual(x,y)

    def test_completed_pair_aggregation(self):
        from hashlib import sha256
        identity={"classes":["a","b"],"categorical":[],
                  "fingerprints":{"train":"fixture","validation":"fixture"},
                  "source_sha256":"fixture","test_sha256":None,"source_rows":9,
                  "split_indices":{"train":list(range(7)),"validation":[7,8]}}
        item={"dataset":"car","variant":"ordinal","seed":20261102}
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            cfg=json.loads(Path(__file__).with_name("config-calibrated.json").read_text())
            cfg["train"]["updates"]=1
            cfg["calibrated"]["origin_chunk"]=3
            path=root/"config.json";path.write_text(json.dumps(cfg))
            found={}
            with patch("resume.prepared",return_value=(self.x,self.y,self.val,self.vy,identity)):
                for objective in ("sigmoid","softplus"):
                    obj=root/objective/"checkpoint.npz"
                    m=train_segment(path,root,"car","ordinal",20261102,objective,obj,workers=1)
                    found[("car","ordinal",20261102,objective)]=(m,obj)
            fake={m:{"train":self.y.copy(),"validation":self.vy.copy()} for m in METHODS}
            with patch("finalize.prepared",return_value=(self.x,self.y,self.val,self.vy,identity)), \
                 patch("finalize.matrix",return_value=[item]), patch("collect.matrix",return_value=[item]), \
                 patch("finalize.predictions",return_value=fake):
                assemble(found,path,root,root/"result")
            self.assertTrue(json.loads((root/"result/report/coverage.json").read_text())["complete"])
            self.assertTrue((root/"result/report/bandwidth_calibration.csv").exists())
            digest=sha256(path.read_bytes()).hexdigest()
            cfg,_,_,seeds,_=protocol(path)
            from resume import task_matrix
            tasks=task_matrix(cfg,seeds)
            status={"complete":False,"code_sha":"a"*40,"source_run_id":"123",
                    "config_sha256":digest,"tasks":[dict(**t,phase="complete" if i else "forward")
                                                   for i,t in enumerate(tasks)]}
            status_path=root/"status.json";status_path.write_text(json.dumps(status))
            self.assertEqual(pending_matrix(path,status_path,code_sha="a"*40,source_run_id="123"),tasks[:1])


if __name__=="__main__":
    unittest.main()
