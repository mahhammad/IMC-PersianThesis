"""Final E14 protocol: paired outer splits, fixed hyperparameters, exact walks."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
import os
import numpy as np

from baselines import sklearn_predictions
from boosting import MODELS as BOOST_MODELS, fit_models
from calibration import calibrated_graph, initial_temperature
from data import DATASETS, split_dataset
from short_walk import BinaryShortWalk
from imc.evaluation.classification import classification_scores
from imc.evaluation.fixed_policy import json_safe
from imc.evaluation.representations import evaluate_representations, js_distances
from imc.metrics import class_centers
from imc.numerics import softmax
from imc.policy import SharedPolicy
from imc.reporting import write_json, write_manifest
from imc.training import js_objective
from imc.training.optimizer import Adam
from imc.training.shared import compute_training_step
from imc.walk import ExactWalk, WalkParameters
from imc.walk.gradient import training_vjp

HERE=Path(__file__).parent
OBJECTIVES=("sigmoid","softplus")
REFERENCE_METHODS=("logistic","logistic_balanced",*BOOST_MODELS)


def protocol(path):
    cfg=json.loads(Path(path).read_text())
    if (cfg["datasets"]!=list(DATASETS) or cfg["folds"]!=4 or cfg["adult_split"]!="official"
            or cfg["student_classes"]!=["Dropout","Graduate"] or cfg["train"]["updates"]<1):
        raise ValueError("unexpected final public-data protocol")
    WalkParameters(cfg["walk"]["beta"],cfg["walk"]["lambda"],cfg["walk"]["horizon"])
    if cfg["adult_walks"]!=[{"beta":1.,"lambda":1.,"horizon":1},{"beta":0.,"lambda":.5,"horizon":2}]:
        raise ValueError("Adult is restricted to the two exact short-walk cases")
    return cfg


def matrix(cfg):
    return [dict(dataset=d,fold=f,task=t) for d in cfg["datasets"]
            for f in ([-1] if d=="adult" else range(cfg["folds"]))
            for t in (("sigmoid","softplus","reference") if d=="student" else ("all",))]


def prepared(cfg,data_dir,dataset,fold):
    spec=DATASETS[dataset]
    return split_dataset((data_dir/spec.file).read_bytes(),spec,cfg["seed"],.25,
                         test_raw=(data_dir/spec.test_file).read_bytes() if spec.test_file else None,
                         ordinal=dataset=="car",classes=cfg["student_classes"] if dataset=="student" else None,
                         fold=None if fold==-1 else fold,n_splits=cfg["folds"])


def short_coefficients(walk):
    """Fixed-length endpoint beta=0 is the finite normalized geometric sum."""
    if walk["horizon"]==1:
        return np.ones(1)
    if walk["beta"]!=0:
        raise ValueError("only the registered deterministic two-hop case is used")
    weights=walk["lambda"]**np.arange(walk["horizon"])
    return weights/weights.sum()


def basic_scores(p,y,centers):
    return classification_scores(y,js_distances(p,centers).argmin(axis=1),p.shape[1])


def endpoint(method,walk_cfg,weights,step,logits,tr_p,va_p,y,vy,temperature,seconds):
    centers=class_centers(tr_p,y)
    result=dict(method=method,horizon=walk_cfg["horizon"],walk=walk_cfg,
                coefficients=weights.tolist(),step=step,temperature=temperature,
                seconds=seconds,centers=centers.tolist(),logits=logits.tolist(),
                start_policy=softmax(logits[-1]).tolist())
    for split,p,labels in (("train",tr_p,y),("validation",va_p,vy)):
        scores=evaluate_representations(p,labels,centers)
        # Only the existing Chapter 3 normalized geometric margin is retained.
        scores.pop("js_margins",None)
        result[split]=scores
    return result


def trajectory_row(method,horizon,t,loss,g,tr_p,y):
    m=basic_scores(tr_p,y,class_centers(tr_p,y))
    return dict(method=method,horizon=horizon,step=t,train_loss=float(loss),
                gradient_norm=float(np.linalg.norm(g)),train_accuracy=m["accuracy"],
                train_balanced_accuracy=m["balanced_accuracy"])


def temperature(p,y,cfg):
    c=cfg["calibrated"]
    return initial_temperature(p,y,c["temperature_quantile"],c["temperature_floor"])


def short_audit(short,walk,va,seed):
    """Compare compact representations and VJPs against the original exact engine."""
    rng=np.random.default_rng(seed);d=walk.graph.d
    tr_ids=np.sort(rng.choice(walk.graph.n,min(16,walk.graph.n),replace=False))
    va_ids=np.sort(rng.choice(len(va),min(16,len(va)),replace=False))
    z=rng.normal(size=(d+1,d));policy=SharedPolicy(z)
    direct=walk.training_steps(policy,2,origins=tr_ids,batch_size=8)
    queries=walk.query_steps(va[va_ids],policy,2)
    u=rng.normal(size=(len(tr_ids),2));errors=[]
    for alpha in (np.ones(1),np.array([2./3,1./3])):
        p,cache=short.forward(z,alpha,origins=tr_ids)
        q,_=short.forward(z,alpha,"validation",origins=va_ids)
        g=short.vjp(alpha,cache,u)
        true_g=training_vjp(walk,policy,SimpleNamespace(horizon=len(alpha),coefficients=alpha),
                            u,origins=tr_ids,batch_size=8)
        errors.append(dict(horizon=len(alpha),train=float(np.max(np.abs(p-np.einsum("t,tik->ik",alpha,direct[:len(alpha)])))),
                           validation=float(np.max(np.abs(q-np.einsum("t,tik->ik",alpha,queries[:len(alpha)])))),
                           gradient=float(np.max(np.abs(g-true_g)))))
    if max(max(r[k] for k in ("train","validation","gradient")) for r in errors)>1e-9:
        raise ArithmeticError("exact short-walk parity failed")
    return errors


def train_short(cfg,short,walk,va,y,vy,progress):
    rows=[];paths=[];d=walk.graph.d;settings=cfg["train"]
    for walk_cfg in cfg["adult_walks"]:
        alpha=short_coefficients(walk_cfg);h=len(alpha);zero=np.zeros((d+1,d))
        p,_=short.forward(zero,alpha);pv,_=short.forward(zero,alpha,"validation")
        tau=temperature(p,y,cfg)
        rows.append(endpoint("uniform",walk_cfg,alpha,0,zero,p,pv,y,vy,tau,0.))
        for objective in OBJECTIVES:
            _,value_grad=js_objective(objective);z=zero.copy();opt=Adam(z.shape,settings["learning_rate"]);started=perf_counter()
            for t in range(settings["updates"]+1):
                p,cache=short.forward(z,alpha);loss,u=value_grad(p,y,tau);grad=short.vjp(alpha,cache,u)
                paths.append(trajectory_row(objective,h,t,loss,grad,p,y))
                if progress and t%25==0:print(f"adult H={h} {objective} {t}: train BA={paths[-1]['train_balanced_accuracy']:.5f}",flush=True)
                if t<settings["updates"]:z=opt.update(z,grad)
            pv,_=short.forward(z,alpha,"validation")
            rows.append(endpoint(objective,walk_cfg,alpha,t,z,p,pv,y,vy,tau,perf_counter()-started))
    return rows,paths


def train_regular(cfg,walk,va,y,vy,objectives,workers,progress):
    rows=[];paths=[];settings=cfg["train"];wcfg=cfg["walk"]
    params=WalkParameters(wcfg["beta"],wcfg["lambda"],wcfg["horizon"]);alpha=params.coefficients
    d=walk.graph.d;batch=cfg["batch_size"]
    for name in objectives:
        _,value_grad=js_objective(name);z=np.zeros((d+1,d));opt=Adam(z.shape,settings["learning_rate"])
        tau=None;started=perf_counter()
        def objective(p):
            nonlocal tau
            if tau is None:tau=temperature(p,y,cfg)
            return value_grad(p,y,tau)
        for t in range(settings["updates"]+1):
            policy=SharedPolicy(z)
            state=compute_training_step(walk,params,objective,policy,t,batch_size=batch,workers=workers)
            p=params.combine(state.train_steps);grad=state.gradient
            paths.append(trajectory_row(name,params.horizon,t,state.loss,grad,p,y))
            if t==0 and name=="sigmoid":
                pv=params.combine(walk.query_steps(va,policy,params.horizon,batch_size=batch))
                rows.append(endpoint("uniform",wcfg,alpha,0,z,p,pv,y,vy,tau,0.))
            if progress and t%10==0:print(f"{name} {t}: train BA={paths[-1]['train_balanced_accuracy']:.5f}, seconds={perf_counter()-started:.1f}",flush=True)
            if t<settings["updates"]:z=opt.update(z,grad)
        pv=params.combine(walk.query_steps(va,SharedPolicy(z),params.horizon,batch_size=batch))
        rows.append(endpoint(name,wcfg,alpha,t,z,p,pv,y,vy,tau,perf_counter()-started))
    return rows,paths


def reference_scores(cfg,tr,y,va,vy,identity,workers,*,ranking=False):
    cat=identity["categorical"];seed=cfg["seed"];k=len(identity["classes"])
    score_output={} if ranking else None
    def row(name,pred,seconds):
        result=dict(method=name,horizon=None,step=None,seconds=seconds)
        for split,labels in (("train",y),("validation",vy)):
            result[split]=dict(predictions=pred[split].tolist(),**classification_scores(labels,pred[split],k))
            if ranking:
                result[split]["ranking_scores"] = score_output[name][split].tolist()
        return result
    rows=[]
    for name in ("logistic","logistic_balanced"):
        start=perf_counter()
        pred=sklearn_predictions(tr,y,va,cat,seed,methods=(name,),score_output=score_output)[name]
        rows.append(row(name,pred,perf_counter()-start))
    for name,pred,seconds in fit_models(tr,y,va,cat,seed,iterations=cfg["boosting_iterations"],threads=workers,score_output=score_output):
        rows.append(row(name,pred,seconds))
    return rows


def run(cfg,config_path,data_dir,dataset,fold,task,out,workers=2,progress=True):
    if dict(dataset=dataset,fold=fold,task=task) not in matrix(cfg):
        raise ValueError("unexpected final task")
    started=perf_counter()
    tr,y,va,vy,identity=prepared(cfg,data_dir,dataset,fold)
    rows=[];paths=[];graph_meta=None;audit=None
    if task!="reference":
        c=cfg["calibrated"]
        graph,graph_meta=calibrated_graph(tr,identity["categorical"],delta=cfg["delta"],
                              max_levels=c["max_grouped_levels"],entropy_fraction=c["entropy_fraction"])
        walk=ExactWalk(graph,y,len(identity["classes"]),packed_shared=True)
        if dataset=="adult":
            short=BinaryShortWalk(graph,y,va);audit=short_audit(short,walk,va,cfg["seed"])
            rows,paths=train_short(cfg,short,walk,va,y,vy,progress)
        else:
            rows,paths=train_regular(cfg,walk,va,y,vy,OBJECTIVES if task=="all" else (task,),workers,progress)
    if task in ("all","reference"):
        rows.extend(reference_scores(cfg,tr,y,va,vy,identity,workers))
    out.mkdir(parents=True,exist_ok=True)
    shard=dict(dataset=dataset,fold=fold,task=task,data=identity,labels={"train":y.tolist(),"validation":vy.tolist()},
               graph=graph_meta,audit=audit,runs=rows,trajectory=paths,elapsed_seconds=perf_counter()-started,
               config_sha256=hashlib.sha256(Path(config_path).read_bytes()).hexdigest(),code_sha=os.getenv("GITHUB_SHA"))
    write_json(out/"shard.json",json_safe(shard))
    write_manifest(out,experiment_id="e14_final",seed=cfg["seed"],config=Path(config_path),dataset=dataset,fold=fold,task=task)
    return shard


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",type=Path,default=HERE/"config-final.json")
    p.add_argument("--matrix",action="store_true");p.add_argument("--dataset",choices=DATASETS)
    p.add_argument("--fold",type=int);p.add_argument("--task",choices=("all","sigmoid","softplus","reference"))
    p.add_argument("--data-dir",type=Path);p.add_argument("--out",type=Path);p.add_argument("--workers",type=int,default=2)
    a=p.parse_args();cfg=protocol(a.config)
    if a.matrix:print(json.dumps({"include":matrix(cfg)}));return
    if a.data_dir is None or a.out is None or a.workers<1:p.error("data-dir, out and positive workers are required")
    run(cfg,a.config,a.data_dir,a.dataset,a.fold,a.task,a.out,a.workers)


if __name__=="__main__":main()
