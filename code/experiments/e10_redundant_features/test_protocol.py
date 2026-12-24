"""Tests for the paired protocol, duplicate lift and end-to-end report."""
import csv
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from imc.data import load_config, validate_config
from imc.policy import SharedPolicy

from design import (BASE_CONFIG, HERE, SPLITS, augmented_data, audit_channel, base_data,
                    lift_duplicate_policy, load_protocol)
from report import save
from run import analyze


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.base = load_config(BASE_CONFIG)
        self.params,self.settings,self.seeds,self.batch,self.design = load_protocol(HERE/"config.json",self.base)

    def test_design_and_no_extra_observed_information(self):
        self.assertEqual(self.settings["updates"],100)
        self.assertEqual(len(self.seeds),3)
        self.assertEqual([v["variant"] for v in self.design["variants"]],
                         ["base","duplicate_1","duplicate_4","combination","dependent"])
        clean, splits, bayes, differences = base_data(self.base,self.design,self.seeds[0])
        self.assertLessEqual(max(differences.values()),1e-12)
        variants = self.design["variants"]
        for variant in variants:
            new,gamma,names = augmented_data(clean,splits,self.design,variant)
            self.assertEqual(len(names),3+variant["added"])
            np.testing.assert_array_equal(gamma[:3],clean.gamma)
            for split in SPLITS:
                x,m,y = splits[split]
                xx,mm,yy = new[split]
                np.testing.assert_array_equal(xx[:,:3],x)
                np.testing.assert_array_equal(yy,y)
                if variant["added"]:
                    eligible = m[:,variant["source_indices"]].all(axis=1)
                    np.testing.assert_array_equal(mm[:,3:],np.repeat(eligible[:,None],variant["added"],axis=1))
                if variant["kind"]=="duplicate":
                    np.testing.assert_array_equal(xx[:,3:],np.repeat(x[:,[1]],variant["added"],axis=1))
                    np.testing.assert_array_equal(gamma[3:],np.repeat(gamma[1],variant["added"]))
        variant = variants[-1]
        new,_,_ = augmented_data(clean,splits,self.design,variant)
        x,m,y = new["train"]
        i = np.flatnonzero(~m[:,1])[0]
        x[i,3] = 0.
        m[i,3] = True
        with self.assertRaisesRegex(ArithmeticError,"unobserved source"):
            audit_channel(splits,new,variant,clean,self.design)

    def test_duplicate_lift_nonuniform_and_masked(self):
        rng=np.random.default_rng(42)
        logits=rng.normal(size=(4,3))
        base=SharedPolicy(logits)
        groups=np.array([0,1,2,1,1,1,1])
        lifted=lift_duplicate_policy(logits,groups)
        mask=np.array([[True,False,True],[True,True,False],[True,True,True]])
        membership=np.eye(3)[groups]
        np.testing.assert_allclose(lifted.start(mask[:,groups])@membership,
                                   base.start(mask),atol=1e-14)
        np.testing.assert_allclose(lifted.intermediate(mask[:,groups])@membership,
                                   base.intermediate(mask)[:,groups,:],atol=1e-14)
        with self.assertRaises(ValueError):
            lift_duplicate_policy(logits,[0,1,1])

    def test_small_paired_training_and_export(self):
        spec = validate_config({**self.base.config,"split_sizes":{"train":45,"validation":30,"test":12}})
        settings = {**self.settings,"updates":1}
        seeds=self.seeds[:2]
        result,snapshots,labels=analyze(spec,self.params,settings,seeds,self.batch,self.design)
        expected=len(seeds)*len(self.design["variants"])*2*2
        self.assertEqual(len(result["runs"]),expected)
        self.assertEqual(len(result["datasets"]),len(seeds)*len(self.design["variants"]))
        self.assertTrue(result["duplicate_lift"])
        self.assertLessEqual(max(e["label_step_max_abs_error"] for e in result["duplicate_lift"]),1e-12)
        for run in result["runs"]:
            for split in SPLITS:
                total=sum(run[f"{split}_{name}_share"] for name in ("X1","X2","X4","added"))
                self.assertAlmostEqual(total,1.)
        with tempfile.TemporaryDirectory() as loc:
            out=Path(loc)
            save(result,snapshots,labels,out)
            for name in ("summary.csv","per_class.csv","metrics.json","labels.npz","bayes.csv",
                         "duplicate_lift.csv","paired.csv","aggregate.csv","trajectory_mean.csv",
                         "representations.npz","feature_shares.csv","accuracy_rows.tex",
                         "margin_mixing_aggregate.csv","uniform_margin_cdf.tex","sigmoid_margin_cdf.tex",
                         "softplus_optimization.tex","sigmoid_share.tex"):
                self.assertTrue((out/name).is_file(),name)
            with (out/"aggregate.csv").open(newline="") as fp:
                rows=list(csv.DictReader(fp,delimiter=";"))
            group=next(r for r in rows if (r["variant"],r["policy"],r["metric"])==
                       ("combination","sigmoid","train_source_group_share"))
            index={(r["data_seed"],r["variant"],r["objective"],r["step"]):r for r in result["runs"]}
            base_group=np.mean([sum(index[s,"base","sigmoid",1][f"train_X{i}_share"] for i in (1,2)) for s in seeds])
            self.assertAlmostEqual(float(group["base_value_mean"]),base_group)
            self.assertEqual(json.loads((out/"metrics.json").read_text())["selected_step"],1)
            bad={**result,"runs":result["runs"][:-1]}
            with self.assertRaisesRegex(ValueError,"trajectory"):
                save(bad,snapshots,labels,out)


if __name__=="__main__":
    unittest.main()
