"""Small-budget integration of paired noise levels and independent shard collection."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from imc.data import load_config, validate_config
from imc.reporting import sha256_file, write_manifest

from collect import collect
from report import save, summary_rows, paired_rows, verify_complete
from run import BASE_CONFIG, EXPERIMENT, HERE, analyze, load_protocol, save_shard


class ProtocolTests(unittest.TestCase):
    def test_nested_experiment_and_aggregation(self):
        params, settings, seeds, batch, counts, gamma = load_protocol(HERE/"config.json")
        self.assertEqual(counts,[0,1,2,4,8,16])
        self.assertEqual(settings["updates"],100)
        self.assertEqual(len(seeds),3)
        # One update on smaller draws is a test of code, not the experimental run.
        seeds, counts = seeds[:2], [0,2,16]
        settings = {**settings,"updates":1}
        base = load_config(BASE_CONFIG)
        spec = validate_config({**base.config,"split_sizes":{"train":45,"validation":30,"test":12}})
        result,snaps = analyze(spec,params,settings,seeds,batch,counts,gamma,workers=2)
        self.assertEqual(len(result["runs"]),24)
        self.assertFalse(result["historical_test_accessed"])
        ds = verify_complete(result,snaps)
        self.assertEqual(len(ds),6)
        for seed in seeds:
            self.assertEqual(ds[seed,0]["bayes"], ds[seed,16]["bayes"])
            self.assertEqual(ds[seed,2]["added_column_fingerprints"]["train"],
                             ds[seed,16]["added_column_fingerprints"]["train"][:2])
        rows = summary_rows(result)
        for row in rows:
            for split in ("train","validation"):
                self.assertAlmostEqual(row[f"{split}_base_noise_share"] +
                                       row[f"{split}_added_noise_share"],row[f"{split}_noise_share"])
                self.assertAlmostEqual(row[f"{split}_informative_share"] +
                                       row[f"{split}_noise_share"],1.)
                if row["noise_count"] == 0:
                    self.assertEqual(row[f"{split}_added_noise_share"],0.)
        pairs = paired_rows(result,rows)
        self.assertEqual(len(pairs),12)
        for p in pairs:
            self.assertAlmostEqual(p["delta_validation_balanced_accuracy"],
                                   p["trained_validation_balanced_accuracy"] -
                                   p["trained_no_added_validation_balanced_accuracy"])
            if p["noise_count"] == 0:
                self.assertEqual(p["delta_validation_balanced_accuracy"],0.)
        with tempfile.TemporaryDirectory() as location:
            root = Path(location)
            cfg = root/"config.json"
            data_cfg = root/"data.json"
            protocol = json.loads((HERE/"config.json").read_text())
            protocol.update(train=settings,seeds=seeds,noise_counts=counts)
            cfg.write_text(json.dumps(protocol))
            data_cfg.write_text(json.dumps(spec.config))
            shards = root/"shards"
            for q in counts:
                shard = {**result,"noise_counts":[q],
                         "datasets":[d for d in result["datasets"] if d["noise_count"] == q],
                         "runs":[r for r in result["runs"] if r["noise_count"] == q]}
                directory = shards/f"q{q}"
                save_shard(shard,{r["run_id"]:snaps[r["run_id"]] for r in shard["runs"]},directory)
                write_manifest(directory,experiment_id=EXPERIMENT,seed=spec.seed,config=cfg,
                               data_config_sha256=sha256_file(data_cfg),data_seeds=seeds,
                               noise_counts=[q],historical_test_accessed=False)
            reconstructed, arrays = collect(shards,cfg,data_cfg)
            self.assertEqual(len(reconstructed["runs"]),len(result["runs"]))
            self.assertEqual(len(arrays),len(snaps))
            for key in arrays:
                np.testing.assert_array_equal(arrays[key]["logits"],snaps[key]["logits"])
            out = root/"report"
            save(reconstructed,arrays,out)
            for filename in ("summary.csv","per_class.csv","metrics.json","representations.npz",
                             "parameters.npz","bayes.csv","paired.csv","aggregate.csv",
                             "feature_shares.csv","accuracy_by_noise.tex","noise_share_by_count.tex","added_noise_share_by_count.tex",
                             "geometry_by_noise.tex","sigmoid_training_paths.tex","softplus_training_paths.tex"):
                self.assertTrue((out/filename).is_file(),filename)
            # A corrupted shard cannot silently enter the paired comparison.
            with (shards/"q2"/"metrics.json").open("a") as file:
                file.write(" ")
            with self.assertRaisesRegex(ValueError,"checksum"):
                collect(shards,cfg,data_cfg)
