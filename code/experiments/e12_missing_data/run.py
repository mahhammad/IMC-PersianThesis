"""E12: paired missing-data benchmark with the unchanged shared IMC trainer."""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
import numpy as np

from imc.data import load_config
from imc.evaluation.training import TrainingEvaluator
from imc.evaluation.paired_training import OBJECTIVES
from imc.graph import FeatureGraph
from imc.reporting import write_manifest, sha256_file
from imc.training.config import validate_training_protocol
from imc.walk import ExactWalk
from design import HERE, BASE_CONFIG, CASES, SPLITS, scenarios


def scalar_row(run):
    row={k:run[k] for k in ("data_seed","case","objective","step","train_loss",
                            "validation_loss","gradient_norm","train_noise_share","validation_noise_share")}
    row.update(run["separation"])
    for split in SPLITS:
        z=run[split]
        for k in ("accuracy","balanced_accuracy","balanced_hard_margin_error"):
            row[f"{split}_{k}"]=z[k]
        row[f"{split}_macro_precision"]=None if None in z["precision"] else float(np.mean(z["precision"]))
        row[f"{split}_R_JS"]=z["compactness"]["R_JS"]
        row[f"{split}_R_KL"]=z["compactness"]["R_KL"]
        row[f"{split}_median_margin"]=z["margin_similarity_quantiles"]["0.5"]
    return row


def analyze_seed(seed,spec,cfg,progress=False):
    params,settings,batch=validate_training_protocol(cfg)
    datasets=[];runs=[];history=[];snapshots={};observations={}
    keep={0,25,settings["updates"]}
    for case,splits,posterior,gamma,meta in scenarios(spec,seed,cfg):
        datasets.append(meta)
        tr,_,y=splits["train"];va,_,vy=splits["validation"]
        walk=ExactWalk(FeatureGraph(tr,gamma),y,spec.n_classes)
        evaluator=TrainingEvaluator(walk,y,va,vy,params,meta["noise_features"],batch)
        for sp,(x,m,l) in splits.items():
            prefix=f"s{seed}_{case}_{sp}"
            observations.update({prefix+"_x":x,prefix+"_mask":m,prefix+"_y":l,
                                 prefix+"_bayes":posterior[sp]})
        for objective in OBJECTIVES:
            for run,snap in evaluator.trajectory(objective,settings,f"s{seed}_{case}_{objective}",
                                                 parameter_arrays=True):
                run.update(case=case,objective=objective,data_seed=seed)
                history.append(scalar_row(run))
                if run["step"] in keep:
                    runs.append(run);snapshots[run["run_id"]]=snap
                if progress and run["step"] in (0,25,50,75,settings["updates"]):
                    print(f"{seed} {case} {objective} {run['step']}: val BA "
                          f"{run['validation']['balanced_accuracy']:.4f}",flush=True)
    return datasets,runs,history,snapshots,observations


def analyze(spec,cfg,workers=2,progress=True):
    fn=partial(analyze_seed,spec=spec,cfg=cfg,progress=progress)
    datasets=[];runs=[];history=[];snapshots={};observations={}
    def collect(items):
        for d,r,h,s,o in items:
            datasets.extend(d);runs.extend(r);history.extend(h);snapshots.update(s);observations.update(o)
    if workers==1:
        collect(map(fn,cfg["seeds"]))
    else:
        with ProcessPoolExecutor(max_workers=min(workers,len(cfg["seeds"]))) as pool:
            collect(pool.map(fn,cfg["seeds"]))
    return dict(experiment_id="e12_missing_data",data_seeds=cfg["seeds"],cases=CASES,
                selected_step=cfg["train"]["updates"],objectives=OBJECTIVES,datasets=datasets,
                runs=runs,history=history),snapshots,observations


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,default=HERE/"config.json")
    parser.add_argument("--data-config",type=Path,default=BASE_CONFIG)
    parser.add_argument("--out",type=Path,default=Path("results/e12_missing_data"))
    parser.add_argument("--workers",type=int,default=2)
    a=parser.parse_args()
    cfg=json.loads(a.config.read_text())
    spec=load_config(a.data_config)
    result,snap,obs=analyze(spec,cfg,a.workers)
    from report import save
    save(result,snap,obs,a.out)
    write_manifest(a.out,experiment_id=result["experiment_id"],seed=spec.seed,
                   config=a.config,data_config_sha256=sha256_file(a.data_config),
                   data_seeds=cfg["seeds"],historical_test_accessed=False)


if __name__=="__main__":
    main()
