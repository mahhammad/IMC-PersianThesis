"""Generate compact paired endpoint tables and descriptive training paths."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from imc.reporting import axis_label, write_step_panels, write_tex_rows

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
    write_step_panels(x, panels, path, source=SOURCE, checkpoints=(25,), x_tick_intervals=4)

def write_diagnostics_plot(rows: list[dict], result: dict, path: Path):
    """Individual and mean within-seed relative training loss and actual noise selection."""
    lookup = {(r["data_seed"], r["objective"], r["step"]):r for r in rows}
    x = np.arange(result["selected_step"]+1)
    loss_runs, noise_runs = [], []
    for objective in OBJECTIVES:
        losses, shares = [], []
        for seed in result["data_seeds"]:
            initial = lookup[seed,objective,0]["train_loss"]
            if initial <= 0:
                raise ValueError("relative loss diagnostic requires a positive initial loss")
            losses.append([lookup[seed,objective,int(step)]["train_loss"]/initial for step in x])
            shares.append([100*lookup[seed,objective,int(step)]["train_noise_share"] for step in x])
        loss_runs.append(np.asarray(losses))
        noise_runs.append(np.asarray(shares))

    # Draw all individual runs first, then both means on top.
    def with_means(runs):
        return [curve for objective_runs in runs for curve in objective_runs] + [
            objective_runs.mean(axis=0) for objective_runs in runs
        ]

    styles = tuple(style for style in TRACE_STYLES for _ in result["data_seeds"]) + STYLES
    panels = [
        (.95, with_means(loss_runs), styles, r"\mathcal L_t/\mathcal L_0"),
        (6.70, with_means(noise_runs), styles, r"s_{A_0}^{\mathrm{walk}}\ (\%)"),
    ]
    write_step_panels(x, panels, path, source=SOURCE, checkpoints=(25,), x_tick_intervals=4)


def write_gradient_plot(rows: list[dict], result: dict, path: Path):
    """Absolute Frobenius gradient norms, with a separate log axis per objective."""
    lookup = {(r["data_seed"], r["objective"], r["step"]): r for r in rows}
    x = np.arange(result["selected_step"]+1)
    panels = []
    seed_styles = ("gray!65,thin,solid", "gray!65,thin,densely dashed",
                   "gray!65,thin,densely dotted")
    for left, objective, title in (
        (.95, "sigmoid", r"\|\nabla_Z\mathcal L_{\mathrm{SG}}\|_F"),
        (6.70, "softplus", r"\|\nabla_Z\mathcal L_{\mathrm{SP}}\|_F"),
    ):
        raw = np.asarray([
            [lookup[seed,objective,int(step)]["gradient_norm"] for step in x]
            for seed in result["data_seeds"]
        ], dtype=float)
        if not np.isfinite(raw).all() or np.any(raw <= 0):
            raise ValueError("log-scale gradient plot requires positive finite norms")
        curves = [*np.log10(raw), np.log10(raw.mean(axis=0))]
        styles = tuple(seed_styles[i % len(seed_styles)] for i in range(len(raw))) + ("blue!75!black,solid",)
        panels.append((left, curves, styles, title))
    # Plot on log coordinates, but label ticks with the actual raw norm.
    def raw_norm_label(value):
        return r"10^{" + axis_label(value) + "}"
    write_step_panels(x, panels, path, source=SOURCE, checkpoints=(25,), x_tick_intervals=4,
                      y_label=raw_norm_label)
