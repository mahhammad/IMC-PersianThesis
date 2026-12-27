"""Offline parity, fold isolation and complete report checks for final E14."""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

from data import DATASETS, split_dataset
from final import HERE, REFERENCE_METHODS, matrix, protocol, run, short_audit
from short_walk import BinaryShortWalk
from collect_final import collect
from imc.graph import SparseFeatureGraph
from imc.walk import ExactWalk
from imc.evaluation.classification import classification_scores
from test_protocol import fixture


class FinalProtocol(unittest.TestCase):
    def test_registered_matrix_and_four_folds(self):
        cfg=protocol(HERE/"config-final.json")
        plan=matrix(cfg)
        self.assertEqual(len(plan),21)
        self.assertEqual([r for r in plan if r["dataset"]=="adult"],[dict(dataset="adult",fold=-1,task="all")])
        spec=replace(DATASETS["credit"],rows=36)
        seen=[]
        for f in range(4):
            x,y,v,vy,meta=split_dataset(fixture(),spec,cfg["seed"],.25,fold=f)
            self.assertEqual((len(y),len(vy)),(27,9))
            self.assertAlmostEqual(float(np.nanmean(x[:,1])),0.)
            ti=meta["split_indices"]["train"];vi=meta["split_indices"]["validation"]
            self.assertFalse(set(ti)&set(vi));seen.extend(vi)
        self.assertEqual(sorted(seen),list(range(36)))

    def test_student_binary_remapping(self):
        spec=replace(DATASETS["student"],rows=36)
        lines=[",".join([f"a{i}" for i in range(36)]+["Target"])]
        for i in range(36):
            lines.append(",".join([str((i+a)%5) for a in range(36)]+[spec.labels[i%3]]))
        raw=("\n".join(lines)+"\n").encode()
        for f in range(4):
            x,y,v,vy,meta=split_dataset(raw,spec,13,.25,classes=("Dropout","Graduate"),fold=f)
            self.assertEqual((len(y),len(vy)),(18,6));self.assertEqual(set(y),{0,1})
            self.assertEqual(meta["selected_rows"],24)
            self.assertTrue(all(i%3!=1 for s in meta["split_indices"].values() for i in s))

    def test_exact_short_walk_mixed_and_sparse(self):
        rng=np.random.default_rng(42);n=36
        x=np.column_stack((np.arange(n)%4,np.arange(n)%7,rng.normal(size=n),rng.normal(size=n))).astype(float)
        x[::5,1]=np.nan;x[::7,3]=np.nan
        y=np.arange(n)%2;v=x[::4].copy();v[:,2]+=.01
        graph=SparseFeatureGraph(x,[.4,.1,.7,1.],8,categorical=(0,),grouped=(1,))
        short=BinaryShortWalk(graph,y,v);walk=ExactWalk(graph,y,2,packed_shared=True)
        audit=short_audit(short,walk,v,27)
        self.assertTrue(all(max(r[k] for k in ("train","validation","gradient"))<1e-10 for r in audit))

    def test_full_fixture_collection(self):
        cfg=protocol(HERE/"config-final.json")
        cfg["datasets"]=["credit"];cfg["train"]["updates"]=1;cfg["walk"]["horizon"]=2
        spec=replace(DATASETS["credit"],rows=36)
        def prepared(c,root,dataset,fold):return split_dataset(fixture(),spec,c["seed"],.25,fold=fold)
        def reference_scores(c,tr,y,va,vy,identity,workers):
            return [dict(method=m,horizon=None,step=None,seconds=0.,
                         **{split:dict(predictions=labels.tolist(),**classification_scores(labels,labels,2))
                            for split,labels in (("train",y),("validation",vy))}) for m in REFERENCE_METHODS]
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);conf=root/"config.json";conf.write_text(json.dumps(cfg))
            with patch("final.prepared",prepared),patch("final.reference_scores",reference_scores):
                for f in range(4):run(cfg,conf,root,"credit",f,"all",root/"shards"/str(f),workers=1,progress=False)
            with patch("collect_final.protocol",return_value=cfg),patch("collect_final.DATASETS",{"credit":spec}):
                collect(root/"shards",conf,root/"report")
                self.assertTrue(json.loads((root/"report/coverage.json").read_text())["complete"])
                (root/"shards/3/shard.json").unlink()
                with self.assertRaises(ValueError):collect(root/"shards",conf,root/"partial")
            for name in ("aggregate.csv","confusion_counts.csv","margin_means.csv","trajectory.csv","imc_rows.tex"):
                self.assertTrue((root/"report"/name).stat().st_size>0)


if __name__=="__main__":unittest.main()
