"""Generate compact final manuscript fragments from verified E14 value report."""
from __future__ import annotations
import argparse
import csv
from pathlib import Path
from imc.reporting import write_tex_rows

DATASETS = {"credit":"اعتبار", "car":"خودرو", "student":"دانشجو", "adult":"بزرگسالان"}
METHODS = {"uniform":"یکنواخت", "sigmoid":"سیگموئید", "softplus":"سافت‌پلاس",
           "logistic":"لجستیک", "logistic_balanced":"لجستیک متوازن",
           "catboost":r"\lr{CatBoost}", "catboost_balanced":r"\lr{CatBoost} متوازن",
           "xgboost":r"\lr{XGBoost}", "xgboost_balanced":r"\lr{XGBoost} متوازن"}


def read(path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter=";"))


def cell(r):
    a=100*float(r["accuracy_mean"]);b=100*float(r["balanced_accuracy_mean"])
    sd=r["balanced_accuracy_sd"]
    return rf"\shortstack{{${a:.2f}$\\${b:.2f}"+(rf"\pm{100*float(sd):.2f}" if sd else "")+"$}"


def mat(cells,k,field):
    v=[]
    for i in range(k):
        row=[]
        for c in cells[i*k:(i+1)*k]:
            x=c[field]
            row.append(str(int(x)) if field=="count" else (f"{1000*float(x):.2f}" if x else r"\text{--}"))
        v.append("&".join(row))
    return r"$\begin{pmatrix}"+r"\\".join(v)+r"\end{pmatrix}$"


def generate(report,out):
    out.mkdir(parents=True,exist_ok=True)
    records=read(report/"aggregate.csv")
    idx={(r["dataset"],r["method"],r["horizon"],r["split"]):r for r in records}
    for h in ("1","2"):
        rows=[]
        for d,name in DATASETS.items():
            for m in ("uniform","sigmoid","softplus"):
                rows.append(" & ".join([name,METHODS[m],cell(idx[d,m,h,"train"]),
                                        cell(idx[d,m,h,"validation"])])+r" \\")
        write_tex_rows(out/f"value_accuracy_h{h}.tex",f"IMCEFourteenValueRows{'One' if h=='1' else 'Two'}",rows,source="value_report_tex.py")
    rows=[]
    for m in ("logistic","logistic_balanced","catboost","catboost_balanced","xgboost","xgboost_balanced"):
        rows.append(" & ".join([METHODS[m]]+[cell(idx[d,m,"","validation"]) for d in DATASETS])+r" \\")
    write_tex_rows(out/"value_benchmark_rows.tex","IMCEFourteenValueBenchmarkRows",rows,source="value_report_tex.py")
    counts=read(report/"confusion_counts.csv");margins=read(report/"margin_means.csv")
    for d in DATASETS:
        rows=[]
        for h in ("1","2"):
            for m in ("uniform","sigmoid","softplus"):
                key=lambda r:r["dataset"]==d and r["method"]==m and r["horizon"]==h and r["split"]=="validation"
                c=[r for r in counts if key(r)];v=[r for r in margins if key(r)]
                k=len({r["true_class"] for r in c})
                assert len(c)==len(v)==k*k and [(r["true_class"],r["predicted_class"]) for r in c]==[(r["true_class"],r["predicted_class"]) for r in v]
                rows.append(" & ".join([f"${h}$",METHODS[m],mat(c,k,"count"),mat(v,k,"mean_margin")])+r" \\[2pt]")
        write_tex_rows(out/f"value_confusion_{d}.tex","IMCEFourteenValueConfusion"+d.capitalize(),rows,source="value_report_tex.py")


    ranking_path = report/"ranking_aggregate.csv"
    if ranking_path.is_file():
        ranking = {(r["dataset"],r["method"],r["horizon"],r["split"]): r
                   for r in read(ranking_path)}
        rows = []
        for h, m in [(h,m) for h in ("1","2") for m in ("uniform","sigmoid","softplus")] + [
            ("",m) for m in METHODS if m not in ("uniform","sigmoid","softplus")]:
            cells = []
            for d in DATASETS:
                r = ranking[d,m,h,"validation"]
                roc, pr = 100*float(r["roc_auc_mean"]), 100*float(r["pr_auc_mean"])
                cells.append(rf"\shortstack{{${roc:.2f}$\\${pr:.2f}$}}")
            rows.append(" & ".join([METHODS[m], f"${h}$" if h else r"\text{--}", *cells])+r" \\")
        write_tex_rows(out/"value_ranking_rows.tex","IMCEFourteenValueRankingRows",rows,
                       source="value_report_tex.py")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--report",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True);a=p.parse_args();generate(a.report,a.out)
