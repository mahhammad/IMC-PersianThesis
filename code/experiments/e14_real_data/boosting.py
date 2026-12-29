"""Independent boosting comparisons on exactly the frozen E14 input."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
from pathlib import Path
from time import perf_counter
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from imc.evaluation.classification import classification_scores
from imc.reporting import write_csv,write_json,write_manifest
from data import DATASETS,split_dataset
from run import protocol,matrix
from collect import score_fields

MODELS=("catboost","catboost_balanced","xgboost","xgboost_balanced")
ITERATIONS=500


def cat_frame(x,categorical):
    """CatBoost nominal columns are strings, with explicit missing token."""
    import pandas as pd
    result={}
    for a in range(x.shape[1]):
        if a in categorical:
            result[str(a)]=[str(int(v)) if np.isfinite(v) else "__MISSING__" for v in x[:,a]]
        else:
            result[str(a)]=x[:,a]
    return pd.DataFrame(result)


def xgb_features(train,validation,categorical):
    """Fit one-hot nominal encoding on training, leave numeric NaNs intact."""
    numeric=[a for a in range(train.shape[1]) if a not in categorical]
    steps=[]
    if numeric:
        steps.append(("numeric","passthrough",numeric))
    if categorical:
        steps.append(("nominal",make_pipeline(SimpleImputer(strategy="constant",fill_value=-1),
                      OneHotEncoder(handle_unknown="ignore",sparse_output=False)),list(categorical)))
    transform=ColumnTransformer(steps,sparse_threshold=0.)
    return transform.fit_transform(train),transform.transform(validation)


def fit_models(train,y,validation,categorical,seed,*,iterations=ITERATIONS,threads=2,score_output=None):
    """No early stopping or hyperparameter selection on the evaluation data."""
    from catboost import CatBoostClassifier
    from xgboost import XGBClassifier
    k=len(np.unique(y))
    counts=np.bincount(y,minlength=k)
    weights=len(y)/(k*counts[y])
    ct,cv=cat_frame(train,categorical),cat_frame(validation,categorical)
    xt,xv=xgb_features(train,validation,categorical)
    for name in MODELS:
        started=perf_counter()
        balanced=name.endswith("_balanced")
        if name.startswith("catboost"):
            kwargs=dict(iterations=iterations,depth=6,learning_rate=.05,random_seed=seed,
                        thread_count=threads,verbose=False,allow_writing_files=False,
                        loss_function="Logloss" if k==2 else "MultiClass")
            if balanced:
                kwargs["auto_class_weights"]="Balanced"
            model=CatBoostClassifier(**kwargs)
            model.fit(ct,y,cat_features=list(categorical))
            tr=np.asarray(model.predict(ct)).reshape(-1).astype(int)
            va=np.asarray(model.predict(cv)).reshape(-1).astype(int)
        else:
            model=XGBClassifier(n_estimators=iterations,max_depth=6,learning_rate=.05,
                               subsample=.9,colsample_bytree=.9,reg_lambda=1.,
                               tree_method="hist",n_jobs=threads,random_state=seed,
                               eval_metric="logloss" if k==2 else "mlogloss")
            model.fit(xt,y,sample_weight=weights if balanced else None)
            tr=np.asarray(model.predict(xt),dtype=int)
            va=np.asarray(model.predict(xv),dtype=int)
        if score_output is not None:
            np.testing.assert_array_equal(model.classes_, np.arange(k))
            a, b = (ct, cv) if name.startswith("catboost") else (xt, xv)
            score_output[name] = {"train": model.predict_proba(a), "validation": model.predict_proba(b)}
        yield name,{"train":tr,"validation":va},perf_counter()-started


def run(input_dir,out,source_run_id,*,iterations=ITERATIONS,threads=2,progress=True):
    import catboost,xgboost,pandas
    config_path=input_dir/"config.json"
    cfg,_,_,seeds,_=protocol(config_path)
    out.mkdir(parents=True,exist_ok=True)
    endpoints,per_class,confusions,identities,full=[],[],[],[],[]
    for item in matrix(cfg,seeds):
        d,v,s=item["dataset"],item["variant"],item["seed"]
        spec=DATASETS[d]
        data_dir=input_dir/"data"
        test=(data_dir/spec.test_file).read_bytes() if spec.test_file else None
        tr,y,va,vy,meta=split_dataset((data_dir/spec.file).read_bytes(),spec,s,
                                      cfg["validation_fraction"],test_raw=test,ordinal=v=="ordinal")
        info=dict(dataset=d,variant=v,data_seed=s)
        identities.append({**info,"data":meta})
        labels={"train":y,"validation":vy}
        k=len(spec.labels)
        for method,preds,seconds in fit_models(tr,y,va,tuple(meta["categorical"]),s,
                                                iterations=iterations,threads=threads):
            if progress:
                print(f"{d}/{v}/{s} {method}: {seconds:.1f}s",flush=True)
            for split,p in preds.items():
                m=classification_scores(labels[split],p,k)
                scalar,rec,prec,f=score_fields(m)
                row={**info,"method":method,"split":split,"iterations":iterations,
                     "n_samples":len(p),**scalar,"fit_predict_seconds":seconds}
                endpoints.append(row)
                full.append({**row,"predictions":p.tolist(),"confusion_matrix":m["confusion_matrix"]})
                for c in range(k):
                    per_class.append({**info,"method":method,"split":split,"class":spec.labels[c],
                                      "recall":rec[c],"precision":prec[c],"f1":f[c]})
                cm=np.asarray(m["confusion_matrix"])
                for i,j in np.ndindex(cm.shape):
                    confusions.append({**info,"method":method,"split":split,
                                       "true_class":spec.labels[i],"predicted_class":spec.labels[j],
                                       "count":int(cm[i,j]),"row_percent":100*cm[i,j]/cm[i].sum()})
    grouped=defaultdict(list)
    for r in endpoints:
        grouped[r["dataset"],r["variant"],r["method"],r["split"]].append(r)
    aggregate=[]
    for (d,v,m,sp),items in grouped.items():
        fields={}
        for metric in ("accuracy","balanced_accuracy","macro_f1","macro_precision"):
            values=[r[metric] for r in items]
            fields[metric+"_mean"]=float(np.mean(values))
            fields[metric+"_sd"]=float(np.std(values,ddof=1)) if len(values)>1 else None
        aggregate.append(dict(dataset=d,variant=v,method=m,split=sp,n_seeds=len(items),**fields))
    for name,rows in (("endpoints",endpoints),("aggregate",aggregate),("per_class",per_class),
                      ("confusion_cells",confusions)):
        write_csv(out/f"{name}.csv",rows,list(rows[0]))
    write_json(out/"metrics.json",{"source_run_id":str(source_run_id),"iterations":iterations,
               "catboost":catboost.__version__,"xgboost":xgboost.__version__,"pandas":pandas.__version__,
               "data_identities":identities,"predictions":full})
    write_manifest(out,experiment_id="e14_boosting",seed=seeds[0],config=config_path,
                   source_run_id=str(source_run_id),catboost=catboost.__version__,
                   xgboost=xgboost.__version__,iterations=iterations)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input-dir",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--source-run-id",required=True)
    a=p.parse_args()
    run(a.input_dir,a.out,a.source_run_id)


if __name__=="__main__":
    main()
