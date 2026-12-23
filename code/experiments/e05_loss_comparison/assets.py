"""Generate compact paired endpoint tables and descriptive training paths."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from imc.reporting import write_tex_rows
from imc.evaluation.training_plots import (write_comparison_plot, write_diagnostics_plot, write_gradient_plot)

SOURCE = "code/experiments/e05_loss_comparison/run.py"
OBJECTIVES = ("sigmoid", "softplus")
STYLES = ("blue!75!black,solid", "orange!85!black,densely dashed")
TRACE_STYLES = ("blue!35!white,thin,solid", "orange!55!white,thin,densely dashed")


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
    write_gradient_plot(rows, result, outdir / "gradient_curves.tex")


