"""Validate the paired design and export tables, curves, and class-wise diagnostics."""
from __future__ import annotations
import numpy as np
from imc.evaluation.bayes import bayes_scalar_fields
from imc.evaluation.fixed_policy import policy_summary_rows, save_policy_results
from imc.evaluation.geometry_diagnostics import balanced_weights, confusion_margin_cells, weighted_quantiles
from imc.reporting import write_csv, write_step_panels, write_tex_rows, write_confusion_pairs
from imc.evaluation.training_plots import write_diagnostics_plot, write_gradient_plot
from design import SPLITS

POLICIES=("uniform","sigmoid","softplus")
SOURCE="code/experiments/e12_missing_data/report.py"
NAMES=dict(mcar_0="$0$",mcar_10="$10$",mcar_25="$25$",mcar_50="$50$",mcar_75="$75$",
           target_informative="حذف اطلاع‌رسان",target_noise="حذف بی‌اطلاع",complementary="مکمل")


def csv(out,name,rows):
    if not rows:
        raise ValueError(f"{name}: no rows")
    write_csv(out/name,rows,list(rows[0]))


def save(result,snapshots,observations,out):
    out.mkdir(parents=True,exist_ok=True)
    seeds=result["data_seeds"];cases=result["cases"];final=result["selected_step"]
    idx={(r["case"],r["data_seed"],r["objective"],r["step"]):r for r in result["runs"]}
    history={(r["case"],r["data_seed"],r["objective"],r["step"]):r for r in result["history"]}
    objectives=result["objectives"]
    expected={(c,s,o,t) for c in cases for s in seeds for o in objectives for t in range(final+1)}
    if set(history)!=expected or len(history)!=len(result["history"]):
        raise ValueError("incomplete or duplicated trajectory")
    keep={0,final}|({25} if final>=25 else set())
    if set(idx)!={k for k in expected if k[-1] in keep} or len(idx)!=len(result["runs"]):
        raise ValueError("missing endpoint snapshots")
    ds={(d["case"],d["data_seed"]):d for d in result["datasets"]}
    if set(ds)!={(c,s) for c in cases for s in seeds} or len(ds)!=len(result["datasets"]):
        raise ValueError("missing dataset")
    for s in seeds:
        for c in cases:
            if ds[c,s]["original_fingerprints"]!=ds[cases[0],s]["original_fingerprints"]:
                raise ValueError("unpaired source data")
            for sp in SPLITS:
                a=idx[c,s,"sigmoid",0][sp];b=idx[c,s,"softplus",0][sp]
                if a["predictions"]!=b["predictions"]:
                    raise ValueError("uniform mismatch")
    rows=policy_summary_rows(result,("data_seed","case","objective","step","train_loss",
                                    "validation_loss","gradient_norm","train_noise_share","validation_noise_share"),
                             baseline_group_fields=("case","data_seed","objective"))
    save_policy_results(result,snapshots,out,rows,per_class_fields=("data_seed","case","objective","step"))
    np.savez_compressed(out/"observations.npz",**observations)
    csv(out,"trajectory.csv",result["history"])
    bayes=[];aggregate=[];cells=[];quantiles=[];shares=[];accuracy_rows=[];bayes_rows=[]
    matrices={}; mask_diagnostics=[]; groups=[]
    for c in cases:
        for s in seeds:
            for sp in SPLITS:
                z=ds[c,s]["splits"][sp]
                bayes.append(dict(case=c,data_seed=s,split=sp,missing_fraction=z["missing_fraction"],
                                  no_informative_observation=z["no_informative_observation"],
                                  **bayes_scalar_fields(z["bayes"])))
        accuracy=[]
        for policy in POLICIES:
            obj="sigmoid" if policy=="uniform" else policy
            t=0 if policy=="uniform" else final
            for sp in SPLITS:
                rr=[idx[c,s,obj,t] for s in seeds]
                ms=[r[sp] for r in rr]
                metric={"accuracy":[m["accuracy"] for m in ms],
                        "balanced_accuracy":[m["balanced_accuracy"] for m in ms],
                        "macro_precision":[None if None in m["precision"] else np.mean(m["precision"]) for m in ms],
                        "noise_share":[r[f"{sp}_noise_share"] for r in rr],
                        "I":[r["separation"]["I"] for r in rr],
                        "R_JS":[m["compactness"]["R_JS"] for m in ms]}
                vals={}
                for name,values in metric.items():
                    vals[name+"_mean"]=None if None in values else float(np.mean(values))
                    vals[name+"_sd"]=None if None in values or len(values)<2 else float(np.std(values,ddof=1))
                aggregate.append(dict(case=c,policy=policy,split=sp,**vals))
                ba=100*vals["balanced_accuracy_mean"]
                sd=vals["balanced_accuracy_sd"]
                sdstr="" if sd is None else rf"\pm{100*sd:.2f}"
                accuracy.append(rf"\shortstack{{${100*vals['accuracy_mean']:.2f}$\\${ba:.2f}{sdstr}$}}")
                mats=[];margins=[];weights=[]
                for s,m in zip(seeds,ms,strict=True):
                    y=observations[f"s{s}_{c}_{sp}_y"]
                    margin=np.asarray(m["similarity_margins"]);pred=np.asarray(m["predictions"])
                    mat=confusion_margin_cells(y,pred,margin,len(m["confusion_matrix"]))
                    np.testing.assert_array_equal(mat[0],m["confusion_matrix"])
                    mats.append(mat);margins.append(margin);weights.append(balanced_weights(y)/len(seeds))
                    fs=m["feature_selection"]
                    observed=observations[f"s{s}_{c}_{sp}_mask"]
                    meta=ds[c,s]
                    counts=(1-rr[seeds.index(s)]["beta"])**np.arange(len(fs["step_marginals"])) @ np.asarray(fs["step_marginals"])
                    ranking=np.argsort(-np.asarray(fs["expected_share"]),kind="stable")
                    rank=np.empty(len(ranking),int);rank[ranking]=np.arange(1,len(ranking)+1)
                    for tag,group in (("informative",meta["informative_features"]),("noise",meta["noise_features"])):
                        groups.append(dict(case=c,data_seed=s,policy=policy,split=sp,group=tag,
                                           expected_share=float(np.sum(np.asarray(fs["expected_share"])[group])),
                                           expected_count=float(counts[group].sum())))
                    if c=="complementary":
                        group=[next(a for a,n in enumerate(meta["feature_names"]) if n.endswith("a")),len(meta["feature_names"])-1]
                        groups.append(dict(case=c,data_seed=s,policy=policy,split=sp,group="complementary_pair",
                                           expected_share=float(np.sum(np.asarray(fs["expected_share"])[group])),
                                           expected_count=float(counts[group].sum())))
                    informative=observed[:,meta["informative_features"]].any(axis=1)
                    for tag,selected in (("informative_observed",informative),("no_informative_observation",~informative)):
                        mask_diagnostics.append(dict(case=c,data_seed=s,policy=policy,split=sp,subgroup=tag,
                                                     n=int(selected.sum()),accuracy=float((pred[selected]==y[selected]).mean()) if selected.any() else None))
                    for a,name in enumerate(meta["feature_names"]):
                        shares.append(dict(case=c,data_seed=s,policy=policy,split=sp,feature=name,
                            expected_share=fs["expected_share"][a],first_step_share=fs["first_step_share"][a],
                            observation_share=fs["observation_share"][a],expected_count=float(counts[a]),
                            rank=int(rank[a]),available_fraction=float(observed[:,a].mean())))
                counts=sum(v[0] for v in mats);prob=np.mean([v[1] for v in mats],axis=0)
                sums=np.mean([v[2] for v in mats],axis=0)
                mean=np.divide(sums,prob,out=np.full_like(sums,np.nan),where=prob>0)
                matrices[c,policy,sp]=(counts,prob,mean)
                for i,j in np.ndindex(counts.shape):
                    cells.append(dict(case=c,policy=policy,split=sp,true_class=i+1,predicted_class=j+1,
                                      count=int(counts[i,j]),row_percent=float(100*prob[i,j]),
                                      mean_margin=float(sums[i,j]/prob[i,j]) if prob[i,j]>0 else None))
                w=np.concatenate(weights);v=np.concatenate(margins);q=weighted_quantiles(v,w)
                quantiles.append(dict(case=c,policy=policy,split=sp,q10=float(q[0]),median=float(q[1]),
                                      q90=float(q[2]),nonpositive=float(w@(v<=0))))
        accuracy_rows.append(" & ".join([NAMES[c],*accuracy])+r" \\")
        for sp in SPLITS:
            b=[r for r in bayes if r["case"]==c and r["split"]==sp]
            v=[100*np.mean([r[k] for r in b]) for k in ("missing_fraction","map_accuracy",
                   "map_balanced_accuracy","balanced_rule_balanced_accuracy","bayes_expected_accuracy_estimate")]
            bayes_rows.append(" & ".join([NAMES[c],"آموزش" if sp=="train" else "اعتبارسنجی",
                                          *[f"${x:.2f}$" for x in v]])+r" \\")
    for name,lst in (("bayes.csv",bayes),("aggregate.csv",aggregate),("confusion_cells.csv",cells),
                     ("margin_quantiles.csv",quantiles),("feature_shares.csv",shares),
                     ("group_shares.csv",groups),("mask_diagnostics.csv",mask_diagnostics)):
        csv(out,name,lst)
    write_tex_rows(out/"accuracy_rows.tex","IMCETwelveAccuracyRows",accuracy_rows,source=SOURCE)
    write_tex_rows(out/"bayes_rows.tex","IMCETwelveBayesRows",bayes_rows,source=SOURCE)
    # The five matched random-mask rates; targeted/complementary cases remain in tables.
    rates=np.array([0,10,25,50,75]);random_cases=cases[:5];panels=[]
    for left,sp,title in ((.95,"train",r"\mathrm{BA}_{\rm tr}"),(6.7,"validation",r"\mathrm{BA}_{\rm val}")):
        curves=[np.array([100*next(r["balanced_accuracy_mean"] for r in aggregate
                         if r["case"]==c and r["split"]==sp and r["policy"]==p)
                         for c in random_cases]) for p in POLICIES]
        curves.append(np.array([100*np.mean([r["balanced_rule_balanced_accuracy"] for r in bayes
                                             if r["case"]==c and r["split"]==sp]) for c in random_cases]))
        panels.append((left,curves,("gray!80,densely dotted","blue!75!black,solid",
                                   "orange!85!black,densely dashed","black,dash dot"),title+r"(\%)"))
    write_step_panels(rates,panels,out/"mask_accuracy.tex",source=SOURCE,x_label=r"\mathrm{missing}\ (\%)")

    for c in cases:
        for sp in SPLITS:
            write_confusion_pairs(out/f"{c}_{sp}_confusion.tex",matrices,
                                  [(c,p) for p in POLICIES],source=SOURCE,split=sp)
    for c in ("mcar_0","mcar_25","mcar_75","complementary"):
        subset=[r for r in result["history"] if r["case"]==c]
        write_diagnostics_plot(subset,result,out/f"{c}_diagnostics.tex",source=SOURCE)
        write_gradient_plot(subset,result,out/f"{c}_gradient.tex",source=SOURCE)
