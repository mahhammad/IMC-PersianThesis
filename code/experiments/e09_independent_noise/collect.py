"""Verify and aggregate each planned subset shard without loading all trajectories."""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
import scipy

from imc.data import load_config
from imc.evaluation.fixed_policy import json_safe
from imc.evaluation.paired_training import OBJECTIVES
from imc.reporting import sha256_file,write_csv,write_json,write_manifest

from design import BASE_CONFIG,EXPERIMENT,HERE,SPLITS,load_protocol
from pool import TOLERANCE,audit_reconstructed_pools
from postprocess import write_diagnostics,write_tables
from report import (aggregate_rows,bayes_rows,paired_rows,seed_means,trajectory_means,write_curves)

CSV_FILES = ("summary.csv","per_class.csv","feature_shares.csv")
INTEGER_FIELDS = {"data_seed","noise_count","subset_id","step","n_features","parameter_count"}


def parse_row(row):
    return {k:(v if k in ("run_id","objective") else int(v) if k in INTEGER_FIELDS else float(v))
            for k,v in row.items()}


def append_csv(source,destination,first):
    """Stream-copy a CSV; only scalar summary rows are retained for aggregation."""
    records = []
    with source.open(newline="",encoding="utf-8") as src:
        reader = csv.DictReader(src,delimiter=";")
        with destination.open("w" if first else "a",newline="",encoding="utf-8") as dst:
            writer = csv.DictWriter(dst,fieldnames=reader.fieldnames,delimiter=";")
            if first:
                writer.writeheader()
            for row in reader:
                writer.writerow(row)
                if source.name=="summary.csv":
                    records.append(parse_row(row))
    return records


def bayes_matches(actual, reference):
    """Only the continuous posterior-maximum mean may differ by roundoff."""
    for split in SPLITS:
        a,b = actual[split],reference[split]
        if (a["map"] != b["map"] or a["balanced_rule"] != b["balanced_rule"]
                or not np.isclose(a["bayes_expected_accuracy_estimate"],
                                  b["bayes_expected_accuracy_estimate"],atol=TOLERANCE,rtol=0)):
            return False
    return True


def collect(shard_root,config,data_config,out,*,source_commit=None,audit_pools=()):
    source_commit = os.environ.get("GITHUB_SHA") if source_commit is None else source_commit
    spec = load_config(data_config)
    _,settings,seeds,_,design = load_protocol(config,spec)
    planned = {(v["noise_count"],v["subset_id"]):v for v in design["variants"]}
    manifests = sorted(shard_root.rglob("manifest.json"))
    if len(manifests)!=len(planned):
        raise ValueError(f"expected {len(planned)} shard manifests, found {len(manifests)}")
    out.mkdir(parents=True,exist_ok=True)
    by_variant = {}
    for path in manifests:
        manifest = json.loads(path.read_text(encoding="utf-8"))
        v = manifest["variant"]
        key = (v["noise_count"],v["subset_id"])
        if (key not in planned or planned[key]!=v or key in by_variant
                or manifest["data_seeds"]!=seeds or manifest["experiment_id"]!=EXPERIMENT
                or manifest["config_sha256"]!=sha256_file(config)
                or manifest["data_config_sha256"]!=sha256_file(data_config)
                or manifest["commit"]!=source_commit
                or manifest["historical_test_accessed"]):
            raise ValueError(f"incompatible shard: {path}")
        for name in (*CSV_FILES,"metrics.json","snapshots.npz"):
            if sha256_file(path.parent/name)!=manifest["artifacts"][name]:
                raise ValueError(f"checksum mismatch: {path.parent/name}")
        by_variant[key] = path.parent

    common = None
    datasets,rows,endpoints,snapshots = {},[],[],{}
    t = settings["updates"]
    expected_states = {(seed,obj,step) for seed in seeds for obj in OBJECTIVES for step in range(t+1)}
    for i,((q,g),variant) in enumerate(planned.items()):
        root = by_variant[q,g]
        shard = json.loads((root/"metrics.json").read_text(encoding="utf-8"))
        if shard["variant"]!=variant or shard["design"]!=design or shard["historical_test_accessed"]:
            raise ValueError("shard design mismatch")
        fixed = {k:v for k,v in shard.items() if k not in ("variant","datasets","runs")}
        if common is None:
            common = fixed
        elif fixed!=common:
            raise ValueError("protocol mismatch across shards")
        if sorted(d["data_seed"] for d in shard["datasets"])!=sorted(seeds):
            raise ValueError("missing or duplicate datasets")
        for d in shard["datasets"]:
            if (d["noise_count"],d["subset_id"])!=(q,g) or d["selected_noise_features"]!=variant["selected_noise_features"]:
                raise ValueError("dataset subset mismatch")
            datasets[d["data_seed"],q,g] = d
        states = append_csv(root/"summary.csv",out/"summary.csv",i==0)
        if (len(states)!=len(expected_states) or
                {(r["data_seed"],r["objective"],r["step"]) for r in states}!=expected_states
                or any((r["noise_count"],r["subset_id"])!=(q,g) for r in states)):
            raise ValueError("missing or duplicate trajectory states")
        rows.extend(states)
        for name in CSV_FILES[1:]:
            append_csv(root/name,out/name,i==0)
        expected_endpoints = {(seed,obj,step) for seed in seeds for obj in OBJECTIVES for step in (0,t)}
        if (len(shard["runs"])!=len(expected_endpoints) or
                {(r["data_seed"],r["objective"],r["step"]) for r in shard["runs"]}!=expected_endpoints
                or any((r["noise_count"],r["subset_id"])!=(q,g) for r in shard["runs"])):
            raise ValueError("missing or duplicate endpoints")
        endpoints.extend(shard["runs"])
        with np.load(root/"snapshots.npz",allow_pickle=False) as archive:
            for run in shard["runs"]:
                rid = run["run_id"]
                if rid in snapshots:
                    raise ValueError("duplicate snapshot")
                snapshots[rid] = {name:archive[f"{rid}_{name}"]
                                  for name in ("train","validation","centers","logits","gradient")}

    # For new runs, all shards must use the exact same observed pool.
    # Legacy recovery requires exact reconstruction of every original hash
    # before allowing numerically equivalent (not bit-identical) observations.
    audit = None
    if audit_pools:
        audit = audit_reconstructed_pools(datasets,spec,design,seeds,audit_pools,config,data_config)
    for seed in seeds:
        clean = datasets[seed,0,0]
        for (q,g),variant in planned.items():
            d = datasets[seed,q,g]
            if (audit is None and (d["pool_fingerprint"]!=clean["pool_fingerprint"]
                                   or d["informative_fingerprint"]!=clean["informative_fingerprint"])):
                raise ArithmeticError(f"pool fingerprint mismatch: seed={seed}, q={q}, g={g}")
            if (not bayes_matches(d["bayes"],clean["bayes"])
                    or d["n_features"]!=len(design["informative_features"])+q
                    or any(not np.isfinite(d["bayes_posterior_max_abs_difference"][s])
                           or d["bayes_posterior_max_abs_difference"][s]>TOLERANCE for s in SPLITS)):
                raise ArithmeticError(f"Bayes invariance failed: seed={seed}, q={q}, g={g}")
    indexed = {(r["data_seed"],r["noise_count"],r["subset_id"],r["objective"],r["step"]):r
               for r in endpoints}
    for seed in seeds:
        for q,g in planned:
            for split in SPLITS:
                a,b = [indexed[seed,q,g,obj,0][split]["predictions"] for obj in OBJECTIVES]
                if a!=b:
                    raise ArithmeticError("uniform initialization predictions disagree")
    result = {**common,"datasets":list(datasets.values()),"runs":endpoints,
              "history":"summary.csv contains all states; metrics and arrays contain states 0 and final",
              "source_training_commit":source_commit,"pool_reconstruction_audit":audit,
              "averaging":"six subsets within each seed, then three equally weighted seed means"}
    write_json(out/"metrics.json",json_safe(result))
    for filename,names in (("representations.npz",("train","validation","centers")),
                           ("parameters.npz",("logits","gradient"))):
        np.savez_compressed(out/filename,**{
            f"{rid}_{name}":snap[name] for rid,snap in snapshots.items() for name in names
        })
    seed_rows = seed_means(result,rows)
    pairs = paired_rows(result,rows,endpoints)
    subset_plan = [{
        "noise_count":v["noise_count"],"subset_id":v["subset_id"],
        "selected_noise_features_zero_based":",".join(map(str,v["selected_noise_features"])),
        "original_noise_count":sum(j in design["original_noise_features"]
                                   for j in v["selected_noise_features"]),
    } for v in design["variants"]]
    for name,recs in (("subset_plan",subset_plan),("bayes",bayes_rows(datasets)),("paired",pairs),
                      ("aggregate",aggregate_rows(result,pairs)),("seed_means",seed_rows),
                      ("trajectory_mean",trajectory_means(seed_rows))):
        write_csv(out/f"{name}.csv",recs,list(recs[0]))
    write_curves(result,seed_rows,datasets,out)
    write_diagnostics(out,data_config,verify_existing=False)
    write_tables(out)
    write_manifest(out,experiment_id=EXPERIMENT,seed=spec.seed,data_seeds=seeds,
                   config=config,data_config_sha256=sha256_file(data_config),
                   design=design,historical_test_accessed=False,scipy=scipy.__version__,
                   source_training_commit=source_commit,pool_reconstruction_audit=audit)
    return result,seed_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shards",type=Path,required=True)
    parser.add_argument("--config",type=Path,default=HERE/"config.json")
    parser.add_argument("--data-config",type=Path,default=BASE_CONFIG)
    parser.add_argument("--out",type=Path,default=Path("results")/EXPERIMENT)
    parser.add_argument("--source-commit",help="commit of the original training run (default GITHUB_SHA)")
    parser.add_argument("--audit-pool",action="append",type=Path,default=[],
                        help="legacy reconstructed pool archive; repeat for each numerical profile")
    args = parser.parse_args()
    collect(args.shards,args.config,args.data_config,args.out,
            source_commit=args.source_commit,audit_pools=args.audit_pool)


if __name__=="__main__":
    main()
