"""Export raw geometry certificates, publication-ready summaries and simplex example."""
from __future__ import annotations

import numpy as np
from scipy.spatial import ConvexHull
from imc.reporting import write_csv, write_step_panels, write_tex_rows

SOURCE = "code/experiments/e13_attainable_geometry/report.py"


def save(cfg, summary, coverage, ranks, individuals, arrays, out):
    out.mkdir(parents=True, exist_ok=True)
    seeds, counts = cfg["seeds"], cfg["feature_counts"]
    ids = {(r["data_seed"], r["features"]) for r in summary}
    if ids != {(s,d) for s in seeds for d in counts} or len(ids) != len(summary):
        raise ValueError("incomplete paired geometry cases")
    for s in seeds:
        if len({r["source_fingerprint"] for r in summary if r["data_seed"] == s}) != 1:
            raise ValueError("inconsistent nested source data")
    quantities = ("reference_min","shared_opt","class_opt","free_opt","independent_min",
                  "reference_q10","reference_median","reference_q90",
                  "independent_q10","independent_median","independent_q90",
                  "unattainable_fraction","unattainable_balanced","boundary_balanced",
                  "independently_repairable_balanced","witness_move",
                  "map_accuracy","map_balanced_accuracy","balanced_rule_balanced_accuracy",
                  "bayes_expected_accuracy_estimate")
    aggregate = []
    agg_ranks = []
    for d in counts:
        cases = [r for r in summary if r["features"] == d]
        row = dict(features=d)
        for key in quantities:
            v = [r[key] for r in cases]
            row[key+"_mean"] = float(np.mean(v))
            row[key+"_sd"] = float(np.std(v,ddof=1)) if len(v)>1 else None
        row["max_center_error"] = max(r["max_center_error"] for r in cases)
        aggregate.append(row)
        for name in ("shared","class","free"):
            cases = [r for r in ranks if r["features"]==d and r["family"]==name]
            agg_ranks.append(dict(features=d,family=name,**{
                key+"_mean":float(np.mean([r[key] for r in cases]))
                for key in ("parameters","rank_Y","rank_V","rank_preserving","kernel_Y","kernel_V")}))
    for name,rows in (("summary",summary),("aggregate",aggregate),("coverage",coverage),
                      ("ranks",ranks),("aggregate_ranks",agg_ranks),("individuals",individuals)):
        write_csv(out/(name+".csv"),rows,list(rows[0]))
    np.savez_compressed(out/"geometry_certificates.npz",**arrays)
    margin_rows=[]
    for row in aggregate:
        margin_rows.append(" & ".join([str(row["features"]),*[
            f"${row[k+'_mean']:.4f}$" for k in quantities[:5]],
            f"${100*row['unattainable_balanced_mean']:.2f}$"])+r" \\")
    write_tex_rows(out/"margin_rows.tex","IMCEThirteenMarginRows",margin_rows,source=SOURCE)
    rank_rows=[]
    for row in agg_ranks:
        rank_rows.append(" & ".join([str(row["features"]),row["family"],*[
            f"${row[k+'_mean']:.2f}$" for k in ("rank_Y","rank_V","rank_preserving")]])+r" \\")
    write_tex_rows(out/"rank_rows.tex","IMCEThirteenRankRows",rank_rows,source=SOURCE)
    x = np.arange(len(counts))
    if len(x)>1:
        styles=("gray!75,densely dotted","blue!75!black,solid","orange!85!black,densely dashed",
                "green!45!black,dash dot","black,solid")
        curves=[np.array([r[k+"_mean"] for r in aggregate]) for k in quantities[:5]]
        right=[np.array([r["rank_preserving_mean"] for r in agg_ranks if r["family"]==f])
               for f in ("shared","class")]
        write_step_panels(x,[(.95,curves,styles,r"\widetilde\gamma"),
                             (6.7,right,styles[1:3],r"\dim\mathcal T_Y")],
                          out/"geometry_capacity.tex",source=SOURCE,x_label="d",
                          tick_labels=tuple(str(d) for d in counts))
        d = counts[-1]
        rows = [r for r in coverage if r["features"]==d]
        levels=cfg["coverage_levels"]
        cov = [np.array([100*np.mean([r["coverage_balanced"] for r in rows
                        if r["family"]==f and r["target"]==t]) for t in levels])
               for f in ("reference","independent")]
        write_step_panels(np.rint(100*np.asarray(levels)).astype(int),[(.95,cov,(styles[0],styles[1]),r"\mathrm{Cov}^{\mathrm{bal}}_{\mathrm{mar}}\ (\%)")],
                          out/"coverage.tex",source=SOURCE,x_label=r"100\,\widetilde\gamma")
    # Deterministic representative difficult origin, not picked by favorable result.
    d = 5 if 5 in counts else counts[-1]
    seed = seeds[0]; key=f"s{seed}_d{d}"
    b = arrays[key+"_basis"]
    if b.shape[-1] == 3:
        best = [r for r in individuals if r["data_seed"]==seed and r["features"]==d]
        i = min(best,key=lambda r:r["attainable_margin"])["sample"]
        triangle=np.array([[0.,0.],[1.,0.],[.5,np.sqrt(3)/2]])
        points=b[i]@triangle
        ref=arrays[key+"_reference"][i]@triangle
        centers=arrays[key+"_centers"]@triangle
        p=arrays[key+"_independent_start"][i]@points
        unique=np.unique(points,axis=0)
        if len(unique)>2 and np.linalg.matrix_rank(unique-unique.mean(axis=0),tol=1e-10)==2:
            hull=unique[ConvexHull(unique).vertices]
        else:
            hull=unique[[0,-1]]
        dump=[dict(data_seed=seed,features=d,sample=i,kind="basis",index=a+1,x=v[0],y=v[1])
              for a,v in enumerate(points)]
        for kind,values in (("hull",hull),("center",centers),("reference",[ref]),("optimum",[p])):
            dump.extend(dict(data_seed=seed,features=d,sample=i,kind=kind,index=a+1,x=v[0],y=v[1])
                        for a,v in enumerate(values))
        write_csv(out/"simplex_example.csv",dump,list(dump[0]))
        def point(v):
            return f"({v[0]:.7f},{v[1]:.7f})"
        lines=[f"% Generated by {SOURCE}",r"\begin{tikzpicture}[x=8cm,y=8cm]",
               r"\draw[gray] (0,0)--(1,0)--(.5,.8660254)--cycle;",
               r"\draw[blue!75!black,fill=blue!10] "+"--".join(map(point,hull))+"--cycle;",
               *[r"\fill[blue!70!black] "+point(v)+r" circle[radius=.45pt];" for v in points],
               *[r"\node[font=\small,anchor=south] at "+point(v)+f" {{$V_{a+1}$}};" for a,v in enumerate(centers)],
               r"\fill[black] "+point(ref)+r" circle[radius=1.2pt];",
               r"\draw[orange!85!black,thick] "+point(p)+r" circle[radius=1.5pt];",
               r"\end{tikzpicture}"]
        (out/"simplex_example.tex").write_text("\n".join(lines)+"\n",encoding="utf-8")
