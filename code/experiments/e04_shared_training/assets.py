"""Generate the endpoint table and compact training-path figures."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from imc.reporting import write_step_panels, write_tex_rows

SOURCE = "code/experiments/e04_shared_training/run.py"


def write_assets(rows: list[dict], result: dict, outdir: Path) -> None:
    trained = [r for r in rows if r["step"] is not None]
    guided = next(r for r in rows if r["run_id"] == "guided")
    table = []
    for name, r in (("یکنواخت", trained[0]), ("هدایت‌شده", guided), ("آموخته‌شده", trained[-1])):
        values = (
            f"{1000*r['train_loss']:.3f}", f"{100*r['train_balanced_accuracy']:.2f}",
            f"{100*r['validation_balanced_accuracy']:.2f}", f"{r['I']:.5f}",
            f"{r['train_R_JS']:.5f}", f"{100*r['train_noise_share']:.2f}",
        )
        table.append(name + " & " + " & ".join(f"${v}$" for v in values) + r" \\")
    write_tex_rows(outdir / "endpoints_rows.tex", "IMCEFourEndpointRows", table, source=SOURCE)
    write_learning_plot(trained, outdir / "learning_curves.tex")
    write_behavior_plot(trained, result, outdir / "behavior_curves.tex")


def write_learning_plot(rows: list[dict], path: Path) -> None:
    """Keep titles, axes and the caption's line-style key in separate spaces."""
    x = np.asarray([r["step"] for r in rows])
    loss_curves = [
        np.array([r[key] / rows[0][key] for r in rows])
        for key in ("train_loss", "validation_loss")
    ]
    grad_curve = 1e4 * np.array([r["gradient_norm"] for r in rows])
    panels = [
        (.95, loss_curves, ("blue!75!black,solid", "orange!85!black,densely dashed"),
         r"\mathcal L/\mathcal L^{(0)}"),
        (6.70, [grad_curve], ("blue!75!black,solid",),
         r"10^4\|\nabla_Z\mathcal L_{\mathrm{tr}}\|_F"),
    ]
    write_step_panels(x, panels, path, source=SOURCE)


def write_behavior_plot(rows: list[dict], result: dict, path: Path) -> None:
    """Show BA changes and actual selection shares without repeating training."""
    x = np.asarray([r["step"] for r in rows])
    ba_curves = [
        100 * np.array([r[key] - rows[0][key] for r in rows])
        for key in ("train_balanced_accuracy", "validation_balanced_accuracy")
    ]
    trained = sorted((r for r in result["runs"] if r["step"] is not None),
                     key=lambda r: r["step"])
    if [r["step"] for r in trained] != x.tolist():
        raise ValueError("training steps do not match report rows")
    shares = 100 * np.asarray([
        r["train"]["feature_selection"]["expected_share"] for r in trained
    ])
    noise = result["noise_features_zero_based"]
    # Show the noise group and each individual member in the base protocol.
    noise_curves = [100 * np.array([r["train_noise_share"] for r in rows])]
    noise_curves.extend(shares[:, feature] for feature in noise)
    styles = ("blue!75!black,solid", "green!45!black,densely dashed",
              "orange!85!black,densely dotted", "purple,dash dot")
    noise_styles = tuple(styles[i % len(styles)] for i in range(len(noise_curves)))
    panels = [
        (.95, ba_curves, ("blue!75!black,solid", "orange!85!black,densely dashed"),
         r"\Delta\mathrm{BA}"),
        (6.70, noise_curves, noise_styles, r"s^{\mathrm{walk}}\ (\%)"),
    ]
    write_step_panels(x, panels, path, source=SOURCE)


