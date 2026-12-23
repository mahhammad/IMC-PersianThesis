"""Shared descriptive training-trajectory figures."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from imc.reporting import axis_label, write_step_panels

SOURCE = "code/experiments/e05_loss_comparison/run.py"
OBJECTIVES = ("sigmoid", "softplus")
STYLES = ("blue!75!black,solid", "orange!85!black,densely dashed")
TRACE_STYLES = ("blue!35!white,thin,solid", "orange!55!white,thin,densely dashed")


def write_comparison_plot(rows: list[dict], result: dict, path: Path, *, source: str = SOURCE):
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
    write_step_panels(x, panels, path, source=source, checkpoints=(25,), x_tick_intervals=4)

def write_diagnostics_plot(rows: list[dict], result: dict, path: Path, *, source: str = SOURCE):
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
    write_step_panels(x, panels, path, source=source, checkpoints=(25,), x_tick_intervals=4)


def write_gradient_plot(rows: list[dict], result: dict, path: Path, *, source: str = SOURCE):
    """Absolute Frobenius gradient norms, with a separate log axis per objective."""
    lookup = {(r["data_seed"], r["objective"], r["step"]): r for r in rows}
    x = np.arange(result["selected_step"]+1)
    panels, raw_by_objective = [], {}
    for objective in OBJECTIVES:
        raw_by_objective[objective] = np.asarray([
            [lookup[seed,objective,int(step)]["gradient_norm"] for step in x]
            for seed in result["data_seeds"]
        ], dtype=float)
    if any(not np.isfinite(raw).all() or np.any(raw < 0) for raw in raw_by_objective.values()):
        raise ValueError("gradient norms must be finite and nonnegative")
    logarithmic = all(np.all(raw > 0) for raw in raw_by_objective.values())
    seed_styles = ("gray!65,thin,solid", "gray!65,thin,densely dashed",
                   "gray!65,thin,densely dotted")
    for left, objective, title in (
        (.95, "sigmoid", r"\|\nabla_Z\mathcal L_{\mathrm{SG}}\|_F"),
        (6.70, "softplus", r"\|\nabla_Z\mathcal L_{\mathrm{SP}}\|_F"),
    ):
        raw = raw_by_objective[objective]
        curves = [*raw, raw.mean(axis=0)]
        if logarithmic:
            curves = [np.log10(curve) for curve in curves]
        styles = tuple(seed_styles[i % len(seed_styles)] for i in range(len(raw))) + ("blue!75!black,solid",)
        panels.append((left, curves, styles, title))
    # Plot on log coordinates, but label ticks with the actual raw norm.
    def raw_norm_label(value):
        return r"10^{" + axis_label(value) + "}"
    write_step_panels(x, panels, path, source=source, checkpoints=(25,), x_tick_intervals=4,
                      y_label=raw_norm_label if logarithmic else axis_label)
