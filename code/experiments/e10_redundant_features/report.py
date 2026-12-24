"""Paired summaries, actual feature shares and geometry from saved E10 states."""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from imc.evaluation.bayes import bayes_scalar_fields
from imc.evaluation.fixed_policy import policy_summary_rows, save_policy_results
from imc.evaluation.geometry_diagnostics import balanced_weights, local_mixing, score_margins, weighted_quantiles
from imc.evaluation.training import TRAINING_FIELDS
from imc.reporting import nice_tick_step, write_csv, write_margin_cdf, write_step_panels, write_tex_rows

from design import SPLITS, TOL

SOURCE = "code/experiments/e10_redundant_features/report.py"
NEIGHBORS = (1, 5, 10)
STYLES = ("gray!85!black,solid", "blue!75!black,solid", "violet!85!black,dash dot",
          "orange!85!black,densely dashed", "green!50!black,densely dotted")
FAINT = ("gray!35,thin", "blue!30,thin", "violet!30,thin,dash dot",
         "orange!35,thin,densely dashed", "green!25,thin,densely dotted")


def csv(out, name, rows):
    if not rows:
        raise ValueError(f"empty report: {name}")
    write_csv(out/name, rows, list(rows[0]))


def stats(values):
    """Leave a group undefined when any constituent metric is undefined."""
    x = np.asarray([float(v) if v is not None else np.nan for v in values])
    n = int(np.isfinite(x).sum())
    if n != len(x):
        return {"mean": None, "seed_sd": None, "n_defined": n}
    return {"mean": float(x.mean()), "seed_sd": float(x.std(ddof=1)) if n > 1 else 0., "n_defined": n}


def validate(result):
    seeds, objectives = result["data_seeds"], result["objectives"]
    variants = [v["variant"] for v in result["design"]["variants"]]
    final = result["selected_step"]
    expected = {(s,v,o,t) for s in seeds for v in variants for o in objectives for t in range(final+1)}
    lookup = {(r["data_seed"], r["variant"], r["objective"], r["step"]): r for r in result["runs"]}
    if set(lookup) != expected or len(lookup) != len(result["runs"]):
        raise ValueError("incomplete or duplicated trajectory")
    ds = {(d["data_seed"], d["variant"]): d for d in result["datasets"]}
    if set(ds) != {(s,v) for s in seeds for v in variants} or len(ds) != len(result["datasets"]):
        raise ValueError("incomplete or duplicated dataset")
    for s in seeds:
        base = ds[s,"base"]
        for v in variants:
            if (ds[s,v]["base_fingerprints"] != base["base_fingerprints"] or
                    ds[s,v]["bayes"] != base["bayes"]):
                raise ArithmeticError("paired data or Bayes reference differs")
            a,b = (lookup[s,v,o,0] for o in objectives)
            for split in SPLITS:
                if a[split]["predictions"] != b[split]["predictions"]:
                    raise ArithmeticError("zero-logit predictions disagree")
                np.testing.assert_allclose(a[split]["feature_selection"]["expected_share"],
                                           b[split]["feature_selection"]["expected_share"], atol=TOL, rtol=0)
    return lookup, ds, variants


def write_aggregates(result, rows, ds, variants, out):
    seeds, objectives, final = result["data_seeds"], result["objectives"], result["selected_step"]
    idx = {(r["data_seed"],r["variant"],r["objective"],r["step"]):r for r in rows}
    metric_keys = (
        "I", "T", "BT", "TNL", "BTNL", "min_pairwise_sqrt_JS",
        "train_loss", "validation_loss", "gradient_norm", "gradient_rms",
        *[f"{split}_{metric}" for split in SPLITS for metric in
          ("accuracy","balanced_accuracy","macro_precision","R_JS","R_KL","R_sqrt_JS",
           "median_similarity_margin","balanced_hard_margin_error","added_share","source_group_share",
           "X1_share","X2_share","X4_share")],
    )
    pairs, aggregates, trajectories = [], [], []
    design = {v["variant"]:v for v in result["design"]["variants"]}
    source_fields = result["design"]["base_feature_names"]
    for v in variants:
        for policy, obj, t in (("uniform",objectives[0],0), *[(o,o,final) for o in objectives]):
            for metric in metric_keys:
                paired = []
                for s in seeds:
                    r, base = idx[s,v,obj,t], idx[s,"base",obj,t]
                    value, reference = r[metric], base[metric]
                    # The combination's group includes X1 and X2; compare it
                    # against those same original features, not X2 alone.
                    if metric.endswith("_source_group_share"):
                        split = metric.split("_")[0]
                        reference = sum(base[f"{split}_{source_fields[j]}_share"]
                                        for j in design[v]["source_indices"])
                    delta = (float(value-reference) if value is not None and reference is not None
                             and np.isfinite(value) and np.isfinite(reference) else None)
                    pairs.append(dict(data_seed=s, variant=v, policy=policy, step=t, metric=metric,
                                      value=value, base_value=reference, delta=delta))
                    paired.append(pairs[-1])
                row = dict(variant=v, policy=policy, step=t, metric=metric, n_seeds=len(seeds))
                for field in ("value","base_value","delta"):
                    row.update({f"{field}_{k}": val for k,val in stats([p[field] for p in paired]).items()})
                aggregates.append(row)
        for obj in objectives:
            for t in range(final+1):
                for metric in metric_keys:
                    trajectories.append(dict(variant=v, objective=obj, step=t, metric=metric,
                                             **stats([idx[s,v,obj,t][metric] for s in seeds])))
    csv(out, "paired.csv", pairs)
    csv(out, "aggregate.csv", aggregates)
    csv(out, "trajectory_mean.csv", trajectories)
    bayes = [dict(data_seed=s, variant=v, split=split, **bayes_scalar_fields(ds[s,v]["bayes"][split]))
             for s in seeds for v in variants for split in SPLITS]
    csv(out, "bayes.csv", bayes)

    # Compact endpoint table, one row per variant. Ordinary accuracy and the
    # balanced accuracy (with sample SD) for both train and validation.
    agg = {(r["variant"],r["policy"],r["metric"]):r for r in aggregates}
    labels = {"base":r"$0$", "combination":r"$C$", "dependent":r"$R$"}
    def label(v):
        return labels.get(v, "$D_{"+v.split("_")[-1]+"}$")
    table = []
    for v in variants:
        cells = []
        for policy in ("uniform", *objectives):
            for split in SPLITS:
                a = agg[v,policy,f"{split}_accuracy"]["value_mean"]
                b = agg[v,policy,f"{split}_balanced_accuracy"]
                cells.append(rf"\shortstack{{${100*a:.2f}$\\${100*b['value_mean']:.2f}\pm{100*b['value_seed_sd']:.2f}$}}")
        table.append(" & ".join([label(v), *cells]) + r" \\")
    write_tex_rows(out/"accuracy_rows.tex","IMCETenAccuracyRows",table,source=SOURCE)
    return idx


def geometry(result, snapshots, labels, out):
    by_class, mixtures = [], defaultdict(list)
    final = result["selected_step"]
    for r in result["runs"]:
        t, obj = r["step"], r["objective"]
        if t not in (0,25,final) or (t==0 and obj != result["objectives"][0]):
            continue
        s, v = r["data_seed"], r["variant"]
        policy = "uniform" if t == 0 else obj
        snap = snapshots[r["run_id"]]
        ref, centers = snap["train"], snap["centers"]
        yr = labels[f"s{s}_train"]
        for split in SPLITS:
            y = labels[f"s{s}_{split}"]
            p = snap[split]
            gap, pred = score_margins(p,y,centers)
            if not np.array_equal(pred,r[split]["predictions"]):
                # Exact ties may differ after algebraically equivalent score
                # transforms, but non-tied predictions must be identical.
                if np.any((pred != r[split]["predictions"]) & (np.abs(gap)>TOL)
                          & ((pred==y) | (np.asarray(r[split]["predictions"])==y))):
                    raise ArithmeticError("decision margin replay differs")
            mix = local_mixing(p,y,ref,yr,neighbors=NEIGHBORS,same_set=split=="train")
            w = balanced_weights(y)
            mixtures[v,policy,t,split].append((gap,w))
            for c in (-1,*range(len(centers))):
                keep = np.ones(len(y),bool) if c==-1 else y==c
                weights = w[keep]/w[keep].sum()
                q = weighted_quantiles(gap[keep],weights)
                by_class.append(dict(data_seed=s,variant=v,policy=policy,step=t,split=split,
                                     class_zero_based=c,n=int(keep.sum()),score_gap_q10=float(q[0]),
                                     score_gap_median=float(q[1]),score_gap_q90=float(q[2]),
                                     score_gap_nonpositive=float(weights @ (gap[keep]<=0)),
                                     **{f"mix_{k}":float(weights @ mix[k][keep]) for k in NEIGHBORS}))
    csv(out,"margin_mixing_by_class.csv",by_class)
    groups, aggregate = {}, []
    seed_groups = defaultdict(list)
    for r in by_class:
        if r["class_zero_based"] == -1:
            seed_groups[r["variant"],r["policy"],r["step"],r["split"]].append(r)
    for key, items in mixtures.items():
        v,policy,t,split = key
        if len(items) != len(result["data_seeds"]):
            raise ValueError("incomplete geometric pairing")
        gaps = np.concatenate([g for g,_ in items])
        weights = np.concatenate([w/len(items) for _,w in items])
        groups[key] = gaps, weights
        q = weighted_quantiles(gaps,weights)
        row = dict(variant=v,policy=policy,step=t,split=split,n_seeds=len(items),
                   score_gap_q10=float(q[0]),score_gap_median=float(q[1]),score_gap_q90=float(q[2]),
                   score_gap_nonpositive=float(weights @ (gaps<=0)))
        for k in NEIGHBORS:
            row.update({f"mix_{k}_{field}":value for field,value in
                        stats([r[f"mix_{k}"] for r in seed_groups[key]]).items()})
        aggregate.append(row)
    csv(out,"margin_mixing_aggregate.csv",aggregate)
    variants = [v["variant"] for v in result["design"]["variants"]]
    # One common margin scale across the three policies and both splits.
    low = min(0.,min(float(v[0].min()) for v in groups.values()))
    high = max(0.,max(float(v[0].max()) for v in groups.values()))
    tick = nice_tick_step(high-low)
    low,high = np.floor(low/tick)*tick,np.ceil(high/tick)*tick
    if high <= low:
        high = low+tick
    for policy,t in (("uniform",0),*[(o,final) for o in result["objectives"]]):
        panels = [(left,[groups[v,policy,t,split] for v in variants],title)
                  for left,split,title in ((.95,"train",r"\mathrm{Train}"),(6.7,"validation",r"\mathrm{Validation}"))]
        write_margin_cdf(out/f"{policy}_margin_cdf.tex",panels,low,high,tick,
                         source=SOURCE,styles=STYLES[:len(variants)])


def plots(result, idx, variants, out):
    t = np.arange(result["selected_step"]+1)
    seeds = result["data_seeds"]
    for obj in result["objectives"]:
        def panel(left, field, title, mode):
            runs = np.asarray([[[idx[s,v,obj,int(i)][field] for i in t] for s in seeds]
                               for v in variants],float)
            if mode=="group_delta":
                split = field.split("_")[0]
                source_names = result["design"]["base_feature_names"]
                sources = {v["variant"]:v["source_indices"] for v in result["design"]["variants"]}
                reference = np.asarray([[[sum(idx[s,"base",obj,int(i)][f"{split}_{source_names[j]}_share"]
                                               for j in sources[v]) for i in t]
                                         for s in seeds] for v in variants])
                runs = 100*(runs-reference)
            elif mode=="relative":
                runs /= runs[:,:,0,None]
            elif mode=="percent":
                runs *= 100
            means = runs.mean(axis=1)
            if mode=="log":
                runs,means = np.log10(np.maximum(runs,1e-16)),np.log10(np.maximum(means,1e-16))
            curves = [a for per in runs for a in per] + list(means)
            styles = tuple(style for style in FAINT[:len(variants)] for _ in seeds)+STYLES[:len(variants)]
            return left, curves, styles, title
        for name, a,b in (
            ("accuracy",("train_balanced_accuracy",r"\mathrm{BA}_{\rm tr}(\%)","percent"),
             ("validation_balanced_accuracy",r"\mathrm{BA}_{\rm val}(\%)","percent")),
            ("optimization",("train_loss",r"\mathcal L_t/\mathcal L_0","relative"),
             ("gradient_norm",r"\log_{10}\|\nabla_Z\mathcal L\|_F","log")),
            ("share",("train_added_share",r"s^{\rm walk}_{\rm added,tr}(\%)","percent"),
             ("validation_added_share",r"s^{\rm walk}_{\rm added,val}(\%)","percent")),
            ("group_share_delta",("train_source_group_share",r"\Delta s^{\rm walk}_{\rm group,tr}","group_delta"),
             ("validation_source_group_share",r"\Delta s^{\rm walk}_{\rm group,val}","group_delta")),
        ):
            write_step_panels(t,[panel(.95,*a),panel(6.7,*b)],out/f"{obj}_{name}.tex",
                              source=SOURCE,checkpoints=(25,))


def save(result, snapshots, labels, out):
    _, ds, variants = validate(result)
    if len(variants) > len(STYLES):
        raise ValueError("too many variants for configured plot styles")
    extra = ("data_seed","variant","objective","n_features","parameter_count","gradient_rms",*TRAINING_FIELDS,
             *[f"{split}_{m}" for split in SPLITS for m in
               ("added_share","source_share","source_group_share","X1_share","X2_share","X4_share","macro_precision")])
    rows = policy_summary_rows(result, extra, baseline_group_fields=("data_seed","variant","objective"))
    out.mkdir(parents=True,exist_ok=True)
    save_policy_results(result, snapshots, out, rows,
                        per_class_fields=("data_seed","variant","objective","step"))
    np.savez_compressed(out/"labels.npz",**labels)
    # Dataset-level observations, masks, and gamma metadata are recorded in
    # metrics.json via their fingerprints and observed counts.
    features=[]
    for run in result["runs"]:
        s,v = run["data_seed"],run["variant"]
        names = ds[s,v]["feature_names"]
        for split in SPLITS:
            m = run[split]["feature_selection"]
            expected = np.asarray(m["expected_share"])
            rank = np.argsort(np.argsort(-expected,kind="stable"),kind="stable")+1
            for j,name in enumerate(names):
                features.append(dict(run_id=run["run_id"],data_seed=s,variant=v,objective=run["objective"],
                                     step=run["step"],split=split,feature=name,feature_index=j,
                                     is_added=j>=3,expected_share=expected[j],rank=int(rank[j]),
                                     first_step_share=m["first_step_share"][j],
                                     observation_share=m["observation_share"][j]))
    csv(out,"feature_shares.csv",features)
    csv(out,"duplicate_lift.csv",result["duplicate_lift"])
    idx = write_aggregates(result,rows,ds,variants,out)
    geometry(result,snapshots,labels,out)
    plots(result,idx,variants,out)
