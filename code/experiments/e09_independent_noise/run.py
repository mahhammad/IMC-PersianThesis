"""One paired noise-subset shard, or the complete E09 experiment locally."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
import scipy

from imc.data import (append_independent_noise, bayes_posterior, load_config,
                      sample_named_splits, select_features, validate_config)
from imc.evaluation.bayes import bayes_reference
from imc.evaluation.fixed_policy import prepare_reference
from imc.evaluation.paired_training import OBJECTIVES
from imc.evaluation.training import TrainingEvaluator
from imc.reporting import sha256_file, write_manifest

from design import BASE_CONFIG, EXPERIMENT, HERE, SPLITS, load_protocol, matrix_entries


def fingerprint(*arrays):
    digest = hashlib.sha256()
    for array in arrays:
        a = np.ascontiguousarray(array)
        digest.update(str((a.shape,a.dtype.str)).encode("ascii"))
        digest.update(a.tobytes())
    return digest.hexdigest()


def analyze_seed(seed, *, spec, params, settings, batch_size, design, variant, progress=False):
    base = validate_config({**spec.config,"seed":seed})
    base_splits = sample_named_splits(base,SPLITS)
    pool,pool_splits = append_independent_noise(base,base_splits,design["added_noise_pool"],
                                               gamma=design["added_noise_gamma"])
    informative = design["informative_features"]
    selected = sorted(informative + variant["selected_noise_features"])
    clean,clean_splits = select_features(pool,pool_splits,informative)
    projected,splits = select_features(pool,pool_splits,selected)
    index = {global_id:j for j,global_id in enumerate(selected)}
    original = [index[j] for j in selected if j in design["original_noise_features"]]
    added = [index[j] for j in selected if j >= base.n_features]
    signals = [index[j] for j in informative]
    walk,y,val_x,val_y,meta = prepare_reference(projected,splits=splits)
    bayes,differences,base_hash,pool_hash = {},{},{},{}
    for split,(x,mask,labels) in splits.items():
        p = bayes_posterior(projected,x)
        q = bayes_posterior(clean,clean_splits[split][0])
        np.testing.assert_allclose(p,q,atol=1e-12,rtol=0,
                                   err_msg="noise subset changed Bayes posterior")
        differences[split] = float(np.max(np.abs(p-q)))
        bayes[split] = bayes_reference(labels,q,base.priors)
        base_hash[split] = fingerprint(x[:,signals],mask[:,signals],labels)
        pool_hash[split] = fingerprint(*pool_splits[split])
    meta.update(**variant, n_features=projected.n_features, training_performed=True,
                selected_feature_ids=selected, base_noise_features_zero_based=original,
                added_noise_features_zero_based=added, informative_features_zero_based=signals,
                bayes=bayes, bayes_posterior_max_abs_difference=differences,
                informative_fingerprint=base_hash,pool_fingerprint=pool_hash)
    evaluator = TrainingEvaluator(walk,y,val_x,val_y,params,projected.marginal_noise,batch_size)
    runs,snapshots = [],{}
    q,g = variant["noise_count"],variant["subset_id"]
    for objective in OBJECTIVES:
        for run,snap in evaluator.trajectory(
            objective,settings,f"s{seed}_q{q}_g{g}_{objective}",parameter_arrays=True,
        ):
            run.update(data_seed=seed,noise_count=q,subset_id=g,objective=objective,
                       n_features=projected.n_features, parameter_count=int(snap["logits"].size),
                       gradient_rms=run["gradient_norm"]/np.sqrt(snap["logits"].size))
            for split in SPLITS:
                share = np.asarray(run[split]["feature_selection"]["expected_share"])
                for name,ids in (("base_noise",original),("added_noise",added),("informative",signals)):
                    run[f"{split}_{name}_share"] = float(share[ids].sum())
            runs.append(run)
            if run["step"] in (0,settings["updates"]):
                snapshots[run["run_id"]] = snap
            if progress and run["step"] in (0,25,50,75,settings["updates"]):
                print(f"{seed} q={q} g={g} {objective} t={run['step']}: "
                      f"train BA={run['train']['balanced_accuracy']:.4%} "
                      f"val BA={run['validation']['balanced_accuracy']:.4%}",flush=True)
    return runs,snapshots,meta


def analyze(spec,params,settings,seeds,batch_size,design,variant,*,workers=1,progress=False):
    if type(workers) is not int or workers<1:
        raise ValueError("workers must be positive")
    one = partial(analyze_seed,spec=spec,params=params,settings=settings,batch_size=batch_size,
                  design=design,variant=variant,progress=progress)
    runs,snapshots,datasets = [],{},[]

    def combine(items):
        for r,s,d in items:
            runs.extend(r)
            snapshots.update(s)
            datasets.append(d)

    if workers==1:
        combine(map(one,seeds))
    else:
        with ProcessPoolExecutor(max_workers=min(workers,len(seeds))) as pool:
            combine(pool.map(one,seeds))
    return {"experiment_id":EXPERIMENT,"policy":"fixed_shared_matrix","objectives":list(OBJECTIVES),
            "data_seeds":seeds,"design":design,"variant":variant,
            "walk":{"beta":params.beta,"lambda":params.lam,"horizon":params.horizon},
            "settings":settings,"class_weights":"uniform","initialization":"zeros",
            "optimizer":"Adam","selected_step":settings["updates"],
            "selection_rule":"fixed_budget_no_validation_selection",
            "historical_test_accessed":False,"datasets":datasets,"runs":runs},snapshots


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,default=HERE/"config.json")
    parser.add_argument("--data-config",type=Path,default=BASE_CONFIG)
    parser.add_argument("--out",type=Path,default=Path("results")/EXPERIMENT)
    parser.add_argument("--workers",type=int,default=2)
    parser.add_argument("--noise-count",type=int)
    parser.add_argument("--subset-id",type=int)
    parser.add_argument("--matrix",action="store_true",help="emit the planned GitHub matrix without training")
    args = parser.parse_args()
    spec = load_config(args.data_config)
    params,settings,seeds,batch,design = load_protocol(args.config,spec)
    if args.matrix:
        print(json.dumps(matrix_entries(design),separators=(",",":")))
        return
    if (args.noise_count is None) != (args.subset_id is None):
        parser.error("--noise-count and --subset-id must be supplied together")

    from report import save_shard

    def execute(variant,out):
        result,snaps = analyze(spec,params,settings,seeds,batch,design,variant,
                               workers=args.workers,progress=True)
        save_shard(result,snaps,out)
        write_manifest(out,experiment_id=EXPERIMENT,seed=spec.seed,data_seeds=seeds,
                       variant=variant,config=args.config,data_config_sha256=sha256_file(args.data_config),
                       workers=args.workers,historical_test_accessed=False,scipy=scipy.__version__)

    if args.noise_count is not None:
        match = [v for v in design["variants"] if
                 (v["noise_count"],v["subset_id"])==(args.noise_count,args.subset_id)]
        if len(match)!=1:
            parser.error("unconfigured noise subset")
        execute(match[0],args.out)
    else:
        from collect import collect
        with tempfile.TemporaryDirectory(prefix="e09-shards-") as root:
            for variant in design["variants"]:
                execute(variant,Path(root)/f"q{variant['noise_count']}-g{variant['subset_id']}")
            collect(Path(root),args.config,args.data_config,args.out)


if __name__=="__main__":
    main()
