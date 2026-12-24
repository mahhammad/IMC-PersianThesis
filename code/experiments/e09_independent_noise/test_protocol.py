"""Balanced subset selection, Bayes invariance and two-level averaging."""
from collections import Counter
import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from imc.data import load_config,validate_config
from imc.reporting import sha256_file,write_manifest

from collect import collect,bayes_matches
from design import BASE_CONFIG,EXPERIMENT,HERE,load_protocol,matrix_entries
from report import save_shard
from run import analyze
from pool import write_pool_archive,read_seed_pool,pool_hashes,audit_reconstructed_pools


class ProtocolTests(unittest.TestCase):
    def test_full_design(self):
        spec = load_config(BASE_CONFIG)
        _,settings,seeds,_,design = load_protocol(HERE/"config.json",spec)
        self.assertEqual(design["noise_counts"],[0,1,2,3,4,8,12])
        self.assertEqual(len(design["noise_pool_features"]),13)
        self.assertEqual(len(design["variants"]),37)
        self.assertEqual(len(matrix_entries(design)["include"]),37)
        self.assertEqual(settings["updates"],100)
        self.assertEqual(len(seeds),3)
        for q in design["noise_counts"][1:]:
            groups = [v["selected_noise_features"] for v in design["variants"] if v["noise_count"]==q]
            self.assertEqual(len({tuple(g) for g in groups}),6)
            self.assertTrue(all(len(g)==q for g in groups))
            counts = Counter(j for g in groups for j in g)
            freqs = [counts[j] for j in design["noise_pool_features"]]
            self.assertLessEqual(max(freqs)-min(freqs),1)
            self.assertEqual(sum(counts[j] for j in design["original_noise_features"]),round(6*q*2/13))
        for g in range(1,7):
            groups = [set(v["selected_noise_features"]) for v in design["variants"] if v["subset_id"]==g]
            self.assertTrue(all(a < b for a,b in zip(groups,groups[1:])))

    def test_shards_and_pool_pairing(self):
        base = load_config(BASE_CONFIG)
        spec = validate_config({**base.config,"split_sizes":{"train":45,"validation":30,"test":12}})
        with tempfile.TemporaryDirectory() as location:
            root = Path(location)
            cfg,data_cfg = root/"config.json",root/"data.json"
            protocol = json.loads((HERE/"config.json").read_text())
            protocol.update(noise_counts=[0,1,12],seeds=protocol["seeds"][:2])
            protocol["train"]["updates"] = 1
            cfg.write_text(json.dumps(protocol))
            data_cfg.write_text(json.dumps(spec.config))
            params,settings,seeds,batch,design = load_protocol(cfg,spec)
            archive = root/"pool.npz"
            write_pool_archive(cfg,data_cfg,archive)
            shards = root/"shards"
            for variant in design["variants"]:
                result,snaps = analyze(spec,params,settings,seeds,batch,design,variant,pool_archive=archive)
                self.assertEqual(len(result["runs"]),8)
                for d in result["datasets"]:
                    pool = read_seed_pool(archive,d["data_seed"],spec,design)
                    self.assertEqual((d["pool_fingerprint"],d["informative_fingerprint"]),
                                     pool_hashes(pool,design["informative_features"]))
                for run in result["runs"]:
                    for split in ("train","validation"):
                        self.assertAlmostEqual(run[f"{split}_informative_share"] +
                                               run[f"{split}_noise_share"],1.)
                        self.assertAlmostEqual(run[f"{split}_base_noise_share"] +
                                               run[f"{split}_added_noise_share"],run[f"{split}_noise_share"])
                path = shards/f"q{variant['noise_count']}-g{variant['subset_id']}"
                save_shard(result,snaps,path)
                write_manifest(path,experiment_id=EXPERIMENT,seed=spec.seed,config=cfg,
                               data_config_sha256=sha256_file(data_cfg),data_seeds=seeds,
                               variant=variant,historical_test_accessed=False)
            out = root/"report"
            final,averaged = collect(shards,cfg,data_cfg,out)
            self.assertEqual(len(final["datasets"]),26)
            self.assertEqual(len(final["runs"]),104)
            dataset_index = {(d["data_seed"],d["noise_count"],d["subset_id"]):d for d in final["datasets"]}
            proof = audit_reconstructed_pools(dataset_index,spec,design,seeds,[archive],cfg,data_cfg)
            self.assertEqual(proof["max_abs_observed_difference"],0.)
            import copy
            original = dataset_index[seeds[0],0,0]
            modified = copy.deepcopy(original["bayes"])
            modified["train"]["bayes_expected_accuracy_estimate"] = np.nextafter(
                modified["train"]["bayes_expected_accuracy_estimate"],1.)
            self.assertTrue(bayes_matches(modified,original["bayes"]))
            modified["train"]["map"]["accuracy"] -= .1
            self.assertFalse(bayes_matches(modified,original["bayes"]))
            bad = copy.deepcopy(dataset_index)
            bad[seeds[0],0,0]["pool_fingerprint"]["train"] = "0"*64
            with self.assertRaisesRegex(ArithmeticError,"no exact reconstructed pool hash"):
                audit_reconstructed_pools(bad,spec,design,seeds,[archive],cfg,data_cfg)
            self.assertTrue(all(r["n_subsets"]==(1 if r["noise_count"]==0 else 6) for r in averaged))
            with (out/"summary.csv").open(newline="") as file:
                summary = list(csv.DictReader(file,delimiter=";"))
            focus = next(r for r in averaged if r["noise_count"]==12 and r["step"]==1)
            individual = [float(r["validation_balanced_accuracy"]) for r in summary if
                          int(r["data_seed"])==focus["data_seed"] and int(r["noise_count"])==12
                          and r["objective"]==focus["objective"] and int(r["step"])==1]
            self.assertEqual(len(individual),6)
            self.assertAlmostEqual(focus["validation_balanced_accuracy"],np.mean(individual))
            with (out/"aggregate.csv").open(newline="") as file:
                aggregate = list(csv.DictReader(file,delimiter=";"))
            self.assertEqual({int(r["n_subsets"]) for r in aggregate},{1,6})
            for filename in ("summary.csv","per_class.csv","metrics.json","representations.npz",
                             "parameters.npz","bayes.csv","paired.csv","aggregate.csv",
                             "feature_shares.csv","seed_means.csv","trajectory_mean.csv","subset_plan.csv",
                             "accuracy_by_noise.tex","noise_share_by_count.tex","added_noise_share_by_count.tex",
                             "geometry_by_noise.tex","sigmoid_training_paths.tex","softplus_training_paths.tex",
                             "accuracy_rows.tex","mixing_rows.tex","margin_cdf_low.tex","margin_cdf_high.tex",
                             "margin_mixing_aggregate.csv","margin_mixing_by_class.csv",
                             "feature_rank_summary.csv","precision_summary.csv"):
                self.assertTrue((out/filename).is_file(),filename)
            with (shards/"q1-g1"/"metrics.json").open("a") as file:
                file.write(" ")
            with self.assertRaisesRegex(ValueError,"checksum"):
                collect(shards,cfg,data_cfg,out)
