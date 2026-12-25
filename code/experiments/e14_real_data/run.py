"""E14: full reference/held-out data, fixed paired policies and timing budget."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import sklearn
from imc.evaluation.classification import classification_scores
from imc.evaluation.fixed_policy import json_safe
from imc.evaluation.paired_training import OBJECTIVES
from imc.evaluation.training import TrainingEvaluator
from imc.graph import FeatureGraph,SparseFeatureGraph
from imc.policy import SharedPolicy
from imc.reporting import write_manifest,write_json
from imc.training import js_objective
from imc.training.optimizer import Adam
from imc.training.shared import compute_training_step
from imc.training.config import load_seeded_protocol, validate_training_protocol
from imc.walk import ExactWalk
from imc.walk.gradient import training_vjp
from data import DATASETS,split_dataset
from baselines import predictions

HERE=Path(__file__).parent
EXPERIMENT=HERE.name


def protocol(path):
    config=json.loads(Path(path).read_text())
    if "calibrated" in config:
        nominal={**config, "train":{**config["train"],"temperature":config["calibrated"]["temperature_floor"]}}
        params,settings,batch=validate_training_protocol(nominal)
        seeds=config["seeds"]
        if len(seeds)<2 or len(set(seeds))!=len(seeds) or any(type(s) is not int or s<0 for s in seeds):
            raise ValueError("invalid seeds")
    else:
        params,settings,seeds,batch=load_seeded_protocol(path)
    if set(config["datasets"])!=set(DATASETS):
        raise ValueError("unexpected dataset protocol")
    if not 0<config["validation_fraction"]<1:
        raise ValueError("invalid validation fraction")
    if "calibrated" in config:
        c=config["calibrated"]
        if (not 0<c["entropy_fraction"]<1 or not 0<c["temperature_quantile"]<1
                or not c["temperature_floor"]>0 or c["max_grouped_levels"]<2
                or c["origin_chunk"]<1 or config["delta"]<=3):
            raise ValueError("invalid calibration protocol")
        return config,params,settings,seeds,batch
    for key in ("numeric_gamma","categorical_gamma","budget_seconds"):
        if not np.isfinite(config[key]) or config[key]<=0:
            raise ValueError(f"invalid {key}")
    if config["delta"]<=3 or config["pilot_origins"]<1:
        raise ValueError("invalid delta or pilot")
    return config,params,settings,seeds,batch


def matrix(cfg,seeds):
    return [{"dataset":d,"variant":v,"seed":s} for d in cfg["datasets"]
            for v in (("ordinal",) if "calibrated" in cfg and d=="car" else
                      ("nominal","ordinal") if d=="car" else ("main",))
            for s in (seeds[:1] if d=="adult" else seeds)]


def forward_all(walk,policy,params,batch,workers):
    # Use the same exact walk over disjoint origin ranges; no origin subsampling.
    if workers==1:
        return walk.training_steps(policy,params.horizon,batch_size=batch,return_features=True)
    chunks=np.array_split(np.arange(walk.graph.n),min(workers,walk.graph.n))
    def part(ids):
        return walk.training_steps(policy,params.horizon,origins=ids,batch_size=batch,
                                   return_features=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        result=list(pool.map(part,chunks))
    return np.concatenate([p for p,f in result],axis=1),np.concatenate([f for p,f in result],axis=1)


def analyze(raw,spec,dataset,variant,seed,config,params,settings,batch,*,test_raw=None,
            workers=1,progress=False,force_steps=None):
    tr,y,va,vy,meta=split_dataset(raw,spec,seed,config["validation_fraction"],
                                  test_raw=test_raw,ordinal=variant=="ordinal")
    k=len(spec.labels)
    cat=tuple(meta["categorical"])
    gamma=np.full(spec.columns,config["numeric_gamma"])
    gamma[list(cat)]=config["categorical_gamma"]
    started=perf_counter()
    # Full dense metric for small datasets and both Car variants; numeric
    # rank-band graph for Student/Adult, exact complete categorical subgraphs.
    if dataset in ("student","adult"):
        delta=min(config["delta"],len(tr)-1)
        graph=SparseFeatureGraph(tr,gamma,delta,categorical=cat)
        graph_kind="numeric_rank_band_categorical_complete"
    elif cat:
        delta=max(4,len(tr)-1)
        graph=SparseFeatureGraph(tr,gamma,delta,categorical=cat)
        graph_kind="complete_grouped_categorical"
    else:
        delta=None
        graph=FeatureGraph(tr,gamma)
        graph_kind="complete_dense"
    walk=ExactWalk(graph,y,k)
    evaluator=TrainingEvaluator(walk,y,va,vy,params,(),batch)
    graph_seconds=perf_counter()-started
    baseline=predictions(tr,y,va,cat,seed,k)
    baseline_seconds=perf_counter()-started-graph_seconds
    arrays={"train_y":y,"validation_y":vy}
    methods=[]
    for method,preds in baseline.items():
        for split,labels in (("train",y),("validation",vy)):
            p=preds[split]
            methods.append({"method":method,"split":split,"predictions":p.tolist(),
                            **classification_scores(labels,p,k)})
    shape=(spec.columns+1,spec.columns)
    uniform=SharedPolicy(np.zeros(shape))
    # Timing-only probe: no fit, no metrics, every real training update below
    # still uses all reference origins. Estimate two equal-budget objectives.
    probe=np.unique(np.linspace(0,len(tr)-1,min(config["pilot_origins"],len(tr))).astype(int))
    t=perf_counter()
    walk.training_steps(uniform,params.horizon,origins=probe,batch_size=batch,return_features=True)
    forward_est=(perf_counter()-t)*len(tr)/len(probe)
    t=perf_counter()
    upstream=np.ones((len(probe),k))/k
    training_vjp(walk,uniform,params,upstream,origins=probe,batch_size=batch)
    backward_est=(perf_counter()-t)*len(tr)/len(probe)
    # No speedup credit for additional workers; apply a safety margin.
    estimated_step=max(.001,1.35*(forward_est+backward_est))
    # Uniform is always evaluated on the complete dataset. Reserve time for it
    # and final reporting; paired steps are selected by timing alone.
    budget=max(0.,config["budget_seconds"]-(perf_counter()-started)-1.35*forward_est-120.)
    selected=min(settings["updates"],max(0,int(budget/(2*estimated_step))-1))
    if force_steps is not None:
        selected=force_steps
    if progress:
        print(f"{dataset}/{variant}/{seed}: n={len(tr)}, val={len(va)}, "
              f"estimated update={estimated_step:.2f}s, paired updates={selected}",flush=True)
    t=perf_counter()
    initial,initial_features=forward_all(walk,uniform,params,batch,workers)
    full_forward_seconds=perf_counter()-t
    planned_step=selected
    run_groups={o:[] for o in OBJECTIVES}
    optimizers={o:Adam(shape,settings["learning_rate"]) for o in OBJECTIVES}
    logits={o:np.zeros(shape) for o in OBJECTIVES}
    previous_pair_seconds=None
    for step in range(planned_step+1):
        # A wall-time check between *paired* iterates never looks at accuracy.
        # Preserve step zero and both objectives' same last completed update.
        if step>0 and force_steps is None:
            estimate=max(2*estimated_step,1.2*(previous_pair_seconds or 0.))
            if perf_counter()-started+estimate+120>config["budget_seconds"]:
                break
        pair_started=perf_counter()
        if step>1:
            for objective in OBJECTIVES:
                older=run_groups[objective][-1]
                for split in ("train","validation"):
                    for key in ("predictions","similarity_margins","js_margins"):
                        older[split].pop(key,None)
                prefix=f"{objective}_{step-1}_"
                for key in list(arrays):
                    if key.startswith(prefix):
                        del arrays[key]
        for objective in OBJECTIVES:
            loss_fn,value_grad=js_objective(objective)
            t=perf_counter()
            policy=SharedPolicy(logits[objective])
            if step==0:
                steps,features=initial,initial_features
                loss,up=value_grad(params.combine(steps),y,settings["temperature"])
                if planned_step:
                    if workers==1:
                        grad=training_vjp(walk,policy,params,up,batch_size=batch)
                    else:
                        ids=np.array_split(np.arange(len(tr)),min(workers,len(tr)))
                        def part(ix):
                            return training_vjp(walk,policy,params,up[ix],origins=ix,batch_size=batch)
                        with ThreadPoolExecutor(max_workers=workers) as pool:
                            grad=sum(pool.map(part,ids),np.zeros(shape))
                else:
                    grad=None
            else:
                state=compute_training_step(walk,params,
                         lambda p:value_grad(p,y,settings["temperature"]),
                         policy,step,batch_size=batch,workers=workers)
                steps,features,loss,grad=state.train_steps,state.train_feature_steps,state.loss,state.gradient
            run,snap=evaluator.record(f"{dataset}_{variant}_{seed}_{objective}_{step:03d}",
                  step,policy,steps,features,loss_function=loss_fn,temperature=settings["temperature"],
                  loss=loss,gradient=grad,parameter_arrays=True)
            run.update(dataset=dataset,variant=variant,data_seed=seed,objective=objective,
                       step_seconds=perf_counter()-t)
            run.pop("train_noise_share",None)
            run.pop("validation_noise_share",None)
            for key,value in snap.items():
                arrays[f"{objective}_{step}_{key}"]=value
            run_groups[objective].append(run)
            if progress:
                print(f"{dataset} {objective} t={step} BA={run['validation']['balanced_accuracy']:.5f} "
                      f"seconds={run['step_seconds']:.1f}",flush=True)
            if step<planned_step:
                logits[objective]=optimizers[objective].update(logits[objective],grad)
        previous_pair_seconds=perf_counter()-pair_started
    runs=[r for objective in OBJECTIVES for r in run_groups[objective]]
    selected=len(run_groups[OBJECTIVES[0]])-1
    return {
        "dataset":dataset,"variant":variant,"data_seed":seed,
        "data":meta,"runs":runs,"baselines":methods,"selected_step":selected,
        "requested_step":settings["updates"],"planned_step":planned_step,
        "selection_rule":"pilot_and_walltime_between_paired_iterates_no_accuracy_selection",
        "graph":{"kind":graph_kind,"numeric_delta":delta,"categorical_complete":bool(cat),
                 "gamma":gamma.tolist(),"n":len(tr),"d":spec.columns},
        "timing":{"pilot_origins":len(probe),"estimated_forward_seconds":forward_est,
                  "estimated_vjp_seconds":backward_est,"estimated_step_seconds":estimated_step,
                  "full_forward_seconds":full_forward_seconds,"graph_seconds":graph_seconds,
                  "baseline_seconds":baseline_seconds,"elapsed_seconds":perf_counter()-started,
                  "budget_seconds":config["budget_seconds"]},
        "bayes_oracle":"unavailable_unknown_population_distribution",
        "policy":"fixed_shared_matrix","class_weights":"uniform",
    },arrays


def save_shard(out,result,arrays,config_path):
    out.mkdir(parents=True,exist_ok=True)
    result["config_sha256"]=hashlib.sha256(Path(config_path).read_bytes()).hexdigest()
    write_json(out/"shard.json",json_safe(result))
    np.savez_compressed(out/"snapshots.npz",**arrays)
    write_manifest(out,experiment_id=EXPERIMENT,seed=result["data_seed"],config=config_path,
                   dataset=result["dataset"],variant=result["variant"],sklearn=sklearn.__version__,
                   historical_test_accessed=result["dataset"]=="adult")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,default=HERE/"config.json")
    parser.add_argument("--matrix",action="store_true")
    parser.add_argument("--dataset",choices=DATASETS)
    parser.add_argument("--variant",default="main")
    parser.add_argument("--seed",type=int)
    parser.add_argument("--data-dir",type=Path)
    parser.add_argument("--out",type=Path)
    parser.add_argument("--workers",type=int,default=2)
    a=parser.parse_args()
    cfg,params,settings,seeds,batch=protocol(a.config)
    plan=matrix(cfg,seeds)
    if a.matrix:
        print(json.dumps({"include":plan}))
        return
    if {"dataset":a.dataset,"variant":a.variant,"seed":a.seed} not in plan or not a.out or not a.data_dir or a.workers<1:
        parser.error("dataset, variant, configured seed, data-dir, positive workers and out are required")
    if "calibrated" in cfg:
        parser.error("use resume.py to train the calibrated protocol")
    spec=DATASETS[a.dataset]
    test=(a.data_dir/spec.test_file).read_bytes() if spec.test_file else None
    if a.dataset=="adult":
        batch=min(batch,8)
    result,arrays=analyze((a.data_dir/spec.file).read_bytes(),spec,a.dataset,a.variant,a.seed,
        cfg,params,settings,batch,test_raw=test,workers=a.workers,progress=True)
    save_shard(a.out,result,arrays,a.config)


if __name__=="__main__":
    main()
