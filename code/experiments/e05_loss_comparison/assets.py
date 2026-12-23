"""Generate compact paired endpoint tables and descriptive training paths."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from imc.reporting import write_step_panels, write_tex_rows

SOURCE = "code/experiments/e05_loss_comparison/run.py"
OBJECTIVES = ("sigmoid", "softplus")
STYLES = ("blue!75!black,solid", "orange!85!black,densely dashed")


def write_assets(rows: list[dict], pairs: list[dict], aggregates: list[dict], result: dict, outdir: Path):
    metrics = {a["metric"]: a for a in aggregates}
    ba_fields = [
        f"{objective}_{split}_balanced_accuracy" for split in ("train", "validation")
        for objective in ("uniform", *OBJECTIVES)
    ]
    table = []
    for p in pairs:
        values = [f"{100*p[k]:.2f}" for k in ba_fields]
        table.append(f"${p['data_seed']}$ & " + " & ".join(f"${v}$" for v in values) + r" \\")
    for stat, label in (("mean", "میانگین"), ("sd", "انحراف معیار")):
        values = [f"{100*metrics[f'{split}_balanced_accuracy'][f'{objective}_{stat}']:.2f}"
                  for split in ("train", "validation") for objective in ("uniform", *OBJECTIVES)]
        table.append(label + " & " + " & ".join(f"${v}$" for v in values) + r" \\")
    write_tex_rows(outdir / "paired_ba_rows.tex", "IMCEFivePairedBARows", table, source=SOURCE)

    table = []
    for key, label, scale, decimals in (
        ("I", r"$I(\mathcal V)$", 1, 5),
        ("train_R_JS", r"$R_{\mathrm{JS}}$", 1, 5),
        ("validation_median_similarity_margin", "میانهٔ حاشیهٔ اعتبارسنجی", 1, 5),
        ("train_noise_share", "سهم بی‌اطلاع آموزش (درصد)", 100, 2),
        ("validation_noise_share", "سهم بی‌اطلاع اعتبارسنجی (درصد)", 100, 2),
    ):
        m = metrics[key]
        cells = [f"${scale*m[f'{objective}_mean']:.{decimals}f}\\pm{scale*m[f'{objective}_sd']:.{decimals}f}$"
                 for objective in ("uniform", *OBJECTIVES)]
        table.append(label+" & "+" & ".join(cells)+r" \\")
    write_tex_rows(outdir / "geometry_rows.tex", "IMCEFiveGeometryRows", table, source=SOURCE)
    write_comparison_plot(rows, result, outdir / "comparison_curves.tex")
    write_diagnostics_plot(rows, result, outdir / "diagnostic_curves.tex")


def write_comparison_plot(rows: list[dict], result: dict, path: Path):
    """Mean within-seed BA differences (percentage points), no model selection."""
    lookup = {(r["data_seed"], r["objective"], r["step"]):r for r in rows}
    x = np.arange(result["selected_step"]+1)
    panels = []
    for left, split, label in ((.95,"train",r"\Delta\mathrm{BA}_{\mathrm{tr}}"),
                               (6.70,"validation",r"\Delta\mathrm{BA}_{\mathrm{val}}")):
        field = f"{split}_balanced_accuracy"
        curves = []
        for objective in OBJECTIVES:
            per_seed = [
                [100*(lookup[seed,objective,int(step)][field]-lookup[seed,objective,0][field])
                 for step in x] for seed in result["data_seeds"]
            ]
            curves.append(np.mean(per_seed, axis=0))
        panels.append((left, curves, STYLES, label))
    write_step_panels(x, panels, path, source=SOURCE)

def write_diagnostics_plot(rows: list[dict], result: dict, path: Path):
    """Average relative gradient norm and actual noise selection on train."""
    lookup = {(r["data_seed"], r["objective"], r["step"]):r for r in rows}
    x = np.arange(result["selected_step"]+1)
    gradient_curves, noise_curves = [], []
    for objective in OBJECTIVES:
        gradients, shares = [], []
        for seed in result["data_seeds"]:
            initial = lookup[seed,objective,0]["gradient_norm"]
            if initial <= 0:
                raise ValueError("relative gradient diagnostic requires a nonzero initial norm")
            gradients.append([lookup[seed,objective,int(step)]["gradient_norm"]/initial for step in x])
            shares.append([100*lookup[seed,objective,int(step)]["train_noise_share"] for step in x])
        gradient_curves.append(np.mean(gradients, axis=0))
        noise_curves.append(np.mean(shares, axis=0))
    panels = [
        (.95, gradient_curves, STYLES, r"g_t/g_0"),
        (6.70, noise_curves, STYLES, r"s_{A_0}^{\mathrm{walk}}\ (\%)"),
    ]
    write_step_panels(x, panels, path, source=SOURCE)
