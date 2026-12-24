"""Tiny offline run, with real schema conventions, manifest and collector."""
import json
from pathlib import Path
import tempfile
import unittest
from dataclasses import replace
import numpy as np
from data import DATASETS,parse,split_dataset
from run import analyze,protocol,matrix,save_shard,HERE
from collect import collect

def fixture(n=36,cols=15):
    # Credit-like raw table. Both classes occur; masked entries are preserved.
    rows=[]
    for i in range(n):
        tokens=[str((i+a)%4) if a in DATASETS["credit"].categorical else str((i+a)%11+.1)
                for a in range(cols)]
        if i%7==0:
            tokens[1]="?"
        rows.append(",".join(tokens+["+" if i%2 else "-"]))
    return ("\n".join(rows)+"\n").encode()


class E14Protocol(unittest.TestCase):
    def test_plan_and_split(self):
        cfg,p,s,seeds,b=protocol(HERE/"config.json")
        self.assertEqual(len(matrix(cfg,seeds)),13)
        credit=replace(DATASETS["credit"],rows=36)
        z,y,q,v,meta=split_dataset(fixture(),credit,seeds[0],.25)
        self.assertEqual(len(y)+len(v),36)
        self.assertTrue(np.isnan(z[:,1]).any())
        self.assertAlmostEqual(float(np.nanmean(z[:,1])),0.)
        student=replace(DATASETS["student"],rows=2)
        row=",".join(["1"]*36)
        header=",".join([f"a{i}" for i in range(36)]+["Target"])
        x,labels,_=parse((header+"\n"+row+",Dropout\n"+row+",Graduate\n").encode(),student)
        self.assertEqual(x.shape,(2,36))
        self.assertEqual(labels.tolist(),[0,2])
        adult=replace(DATASETS["adult"],rows=4,test_rows=2)
        row=",".join(["1"]*14)
        _,labels,_=parse(("|1x3 Cross validator\n"+row+",<=50K.\n"+row+",>50K.\n").encode(),
                         adult,test=True)
        self.assertEqual(labels.tolist(),[0,1])

    def test_small_paired_training_and_export(self):
        cfg,p,s,seeds,b=protocol(HERE/"config.json")
        from imc.walk import WalkParameters
        p=WalkParameters(.4,.8,2)
        spec=replace(DATASETS["credit"],rows=36)
        small={**s,"updates":1}
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            conf=root/"config.json"
            conf.write_text(json.dumps(cfg))
            shard,arrays=analyze(fixture(),spec,"credit","main",seeds[0],cfg,p,small,8,
                                 force_steps=1)
            save_shard(root/"shards"/"one",shard,arrays,conf)
            collect(root/"shards",conf,root/"report",partial=True)
            result=json.loads((root/"report"/"coverage.json").read_text())
            self.assertFalse(result["complete"])
            self.assertTrue(result["no_data_subsampling"])
            for name in ("aggregate.csv","confusion_cells.csv","feature_shares.csv","trajectory.csv","timing.csv"):
                self.assertTrue((root/"report"/name).stat().st_size>0)
