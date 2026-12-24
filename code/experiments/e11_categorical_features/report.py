"""E11 paired, Bayes-referenced reports from the frozen training states."""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from imc.evaluation.bayes import bayes_scalar_fields
from imc.evaluation.fixed_policy import policy_summary_rows, save_policy_results
from imc.evaluation.geometry_diagnostics import balanced_weights, confusion_margin_cells, weighted_quantiles
from imc.evaluation.paired_training import COMMON_METRICS, OBJECTIVES, aggregate_rows, paired_rows
from imc.evaluation.training import TRAINING_FIELDS
from imc.evaluation.training_plots import STYLES, TRACE_STYLES, write_diagnostics_plot, write_gradient_plot
from imc.reporting import (
    nice_tick_step, write_csv, write_margin_cdf, write_step_panels, write_tex_rows,
    write_confusion_pairs,
)

SOURCE = "code/experiments/e11_categorical_features/report.py"
SPLITS = ("train", "validation")
POLICIES = ("uniform", *OBJECTIVES)
MARGIN_STYLES = ("gray!75!black,densely dotted", *STYLES)
CASE_LABELS = {"categorical": "دسته‌ای", "mixed": "مختلط"}
SHARES = tuple(f"{split}_{name}_share" for split in SPLITS
               for name in ("categorical", "numeric", *(f"feature_{a}" for a in range(1,6))))


def csv(out, name, rows):
    if not rows:
        raise ValueError(f"{name}: no rows")
    write_csv(out/name, rows, list(rows[0]))


def stats(values):
    values = np.asarray(values, dtype=float)
    return dict(mean=float(values.mean()), sd=float(values.std(ddof=1)))


def paired_reports(result, rows, out):
    """Reuse the existing paired-seed objective report separately by dataset."""
    pairs, aggregates, trajectories = [], [], []
    bayes = [dict(data_seed=d["data_seed"], dataset=d["dataset"], split=split,
                  **bayes_scalar_fields(d["bayes"][split]))
             for d in result["datasets"] for split in SPLITS]
    bayes_lookup = {(b["dataset"], b["split"], b["data_seed"]): b for b in bayes}
    steps = np.arange(result["selected_step"]+1)
    for case in result["cases"]:
        subset = {**result, "runs": [r for r in result["runs"] if r["dataset"] == case]}
        selected = [r for r in rows if r["dataset"] == case]
        pair = paired_rows(subset, selected)
        pairs.extend(dict(dataset=case, **r) for r in pair)
        aggregates.extend(dict(dataset=case, **r) for r in aggregate_rows(pair))
        lookup = {(r["data_seed"], r["objective"], r["step"]): r for r in selected}
        # Keep the complete scalar mean trajectories, including per-feature shares.
        for objective in OBJECTIVES:
            for t in steps:
                runs = [lookup[s,objective,int(t)] for s in result["data_seeds"]]
                for metric in dict.fromkeys((*COMMON_METRICS, *TRAINING_FIELDS[1:], *SHARES)):
                    trajectories.append(dict(dataset=case, objective=objective, step=int(t),
                                             metric=metric, **stats([r[metric] for r in runs])))
        # Absolute BA on both splits, individual traces + mean, with Bayes
        # and uniform baselines; no validation-based stopping.
        panels = []
        for left, split, label in ((.95,"train",r"\mathrm{BA}_{\mathrm{tr}}"),
                                    (6.70,"validation",r"\mathrm{BA}_{\mathrm{val}}")):
            field = f"{split}_balanced_accuracy"
            raw = [np.asarray([[100*lookup[s,o,int(t)][field] for t in steps]
                              for s in result["data_seeds"]]) for o in OBJECTIVES]
            baseline = float(raw[0][:,0].mean())
            bayes_ba = 100*np.mean([bayes_lookup[case,split,s]["balanced_rule_balanced_accuracy"]
                                    for s in result["data_seeds"]])
            curves = [v for a in raw for v in a] + [a.mean(axis=0) for a in raw]
            curves += [np.full(len(steps), baseline), np.full(len(steps), bayes_ba)]
            styles = tuple(st for st in TRACE_STYLES for _ in result["data_seeds"]) + STYLES + (
                "gray!80,densely dotted", "black,dash dot")
            panels.append((left, curves, styles, label+r"\ (\%)"))
        write_step_panels(steps, panels, out/f"{case}_accuracy.tex", source=SOURCE, checkpoints=(25,))
        write_diagnostics_plot(selected, subset, out/f"{case}_diagnostics.tex", source=SOURCE)
        write_gradient_plot(selected, subset, out/f"{case}_gradient.tex", source=SOURCE)
    csv(out, "paired.csv", pairs)
    csv(out, "aggregate.csv", aggregates)
    csv(out, "trajectory_mean.csv", trajectories)
    csv(out, "bayes.csv", bayes)

    a = {(r["dataset"],r["metric"]):r for r in aggregates}
    accuracy_rows, bayes_rows = [], []
    for case in result["cases"]:
        cells = []
        for policy in POLICIES:
            for split in SPLITS:
                ordinary = a[case,f"{split}_accuracy"][f"{policy}_mean"]
                balanced = a[case,f"{split}_balanced_accuracy"]
                cells.append(rf"\shortstack{{${100*ordinary:.2f}$\\${100*balanced[f'{policy}_mean']:.2f}\pm{100*balanced[f'{policy}_sd']:.2f}$}}")
        accuracy_rows.append(" & ".join([CASE_LABELS[case], *cells])+r" \\")
        for split, label in (("train","آموزش"),("validation","اعتبارسنجی")):
            b = [v for v in bayes if v["dataset"]==case and v["split"]==split]
            metrics = [100*np.mean([r[k] for r in b]) for k in (
                "map_accuracy","map_balanced_accuracy","balanced_rule_balanced_accuracy",
                "bayes_expected_accuracy_estimate")]
            bayes_rows.append(" & ".join([CASE_LABELS[case],label,*[f"${v:.2f}$" for v in metrics]])+r" \\")
    write_tex_rows(out/"accuracy_rows.tex","IMCEElevenAccuracyRows",accuracy_rows,source=SOURCE)
    write_tex_rows(out/"bayes_rows.tex","IMCEElevenBayesRows",bayes_rows,source=SOURCE)


def geometry_reports(result, labels, out):
    """Actual geometric margins, separate conditional confusion means, no mixing proxy."""
    final = result["selected_step"]
    groups = defaultdict(list)
    for r in result["runs"]:
        t, obj = r["step"], r["objective"]
        if t not in (0,25,final) or (t==0 and obj!=OBJECTIVES[0]):
            continue
        s, case = r["data_seed"], r["dataset"]
        policy = "uniform" if t==0 else obj
        for split in SPLITS:
            y = labels[f"s{s}_{split}"]
            m = r[split]
            margin = np.asarray(m["similarity_margins"])
            pred = np.asarray(m["predictions"],dtype=int)
            counts, prob, sums = confusion_margin_cells(y,pred,margin,len(r["centers"]))
            np.testing.assert_array_equal(counts, m["confusion_matrix"])
            groups[case,policy,t,split].append((s,margin,balanced_weights(y),counts,prob,sums))
    quantiles, cells, pools, matrices = [], [], {}, {}
    for key, items in groups.items():
        case,policy,t,split = key
        if sorted(s for s,*_ in items)!=sorted(result["data_seeds"]):
            raise ValueError(f"incomplete seed group: {key}")
        n = len(items)
        x = np.concatenate([a for _,a,_,_,_,_ in items])
        w = np.concatenate([b/n for _,_,b,_,_,_ in items])
        pools[key] = x,w
        q = weighted_quantiles(x,w)
        quantiles.append(dict(dataset=case,policy=policy,step=t,split=split,
                              q10=float(q[0]),median=float(q[1]),q90=float(q[2]),
                              nonpositive=float(w @ (x<=0))))
        count = sum(a for _,_,_,a,_,_ in items)
        prob = np.mean([a for _,_,_,_,a,_ in items],axis=0)
        sums = np.mean([a for _,_,_,_,_,a in items],axis=0)
        np.testing.assert_allclose(prob.sum(axis=1),1.,atol=1e-12,rtol=0)
        mean = np.divide(sums,prob,out=np.full_like(sums,np.nan),where=prob>0)
        matrices[key] = (count,prob,mean)
        for i,j in np.ndindex(count.shape):
            cells.append(dict(dataset=case,policy=policy,step=t,split=split,
                              true_class=i+1,predicted_class=j+1,pooled_count=int(count[i,j]),
                              row_percent=100*prob[i,j],
                              mean_margin=float(mean[i,j]) if np.isfinite(mean[i,j]) else None))
    csv(out,"geometric_margin_quantiles.csv",quantiles)
    csv(out,"confusion_cells.csv",cells)
    lookup = {(r["dataset"],r["policy"],r["step"],r["split"]):r for r in quantiles}
    table = []
    names = {"uniform":"یکنواخت","sigmoid":"سیگموئید","softplus":"سافت‌پلاس"}
    for case in result["cases"]:
        for policy in POLICIES:
            step = 0 if policy=="uniform" else final
            matching = [r for r in result["runs"] if r["dataset"]==case and r["step"]==step
                        and r["objective"]==(OBJECTIVES[0] if policy=="uniform" else policy)]
            values = [np.mean([r["separation"]["I"] for r in matching]),
                      np.mean([r["train"]["compactness"]["R_JS"] for r in matching]),
                      lookup[case,policy,step,"train"]["q10"],
                      lookup[case,policy,step,"validation"]["q10"]]
            shares = [100*np.mean([r[f"{split}_noise_share"] for r in matching]) for split in SPLITS]
            table.append(" & ".join([CASE_LABELS[case],names[policy],
                         *[f"${v:.5f}$" for v in values],*[f"${v:.2f}$" for v in shares]])+r" \\")
    write_tex_rows(out/"geometry_rows.tex","IMCEElevenGeometryRows",table,source=SOURCE)
    # Use one common margin axis for the two different data designs.
    endpoints = [pools[c,p,0 if p=="uniform" else final,s][0]
                 for c in result["cases"] for p in POLICIES for s in SPLITS]
    low0 = min(0.,*(float(v.min()) for v in endpoints))
    high0 = max(0.,*(float(v.max()) for v in endpoints))
    tick = nice_tick_step(max(high0-low0,.01))
    low,high = min(-tick,np.floor(low0/tick)*tick),max(tick,np.ceil(high0/tick)*tick)
    for case in result["cases"]:
        keys = [(case,p,0 if p=="uniform" else final) for p in POLICIES]
        for split in SPLITS:
            write_confusion_pairs(out/f"{case}_confusion_{split}.tex", matrices, keys,
                                  source=SOURCE, split=split)
        panels = [(left,[pools[case,p,0 if p=="uniform" else final,s] for p in POLICIES],title)
                  for left,s,title in ((.95,"train",r"\mathrm{Train}"),
                                       (6.7,"validation",r"\mathrm{Validation}"))]
        write_margin_cdf(out/f"{case}_margin_cdf.tex",panels,low,high,tick,source=SOURCE,
                         styles=MARGIN_STYLES,x_label=r"\gamma_{y_i}^{(s)}(\mathscr Y_i)")


def save(result, snapshots, labels, observations, posteriors, out):
    rows = policy_summary_rows(result,("dataset","data_seed","objective",*TRAINING_FIELDS,*SHARES),
                               baseline_group_fields=("dataset","data_seed","objective"))
    save_policy_results(result,snapshots,out,rows,per_class_fields=("dataset","data_seed","objective","step"))
    np.savez_compressed(out/"labels.npz",**labels)
    np.savez_compressed(out/"observations.npz",**observations)
    np.savez_compressed(out/"bayes_posteriors.npz",**posteriors)
    csv(out,"recoding_audit.csv",result["recoding_audit"])
    paired_reports(result,rows,out)
    geometry_reports(result,labels,out)
