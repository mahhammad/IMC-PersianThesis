"""Check archived E07 states and full Adam continuity without optimization."""
from __future__ import annotations

import numpy as np

from imc.evaluation.classification import classification_scores
from imc.evaluation.representations import js_distances, predict_nearest
from imc.metrics import class_centers
from imc.training.optimizer import Adam

from paired_data import SPLITS, TOL


def max_error(actual, expected, name):
    """Fail closed on mismatched shape, non-finite values or numerical drift."""
    a, b = np.asarray(actual, dtype=float), np.asarray(expected, dtype=float)
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError(f"{name}: invalid arrays")
    err = float(np.max(np.abs(a-b), initial=0.))
    if err > TOL:
        raise ArithmeticError(f"{name}: difference {err:.17g} exceeds {TOL}")
    return err


def audit_state(run, snap, labels):
    """Replay nearest-center predictions, label counts and all signed margins."""
    centers = snap["centers"]
    result = {"center_max_abs_error": max(
        max_error(class_centers(snap["train"], labels["train"]), centers, "training centers"),
        max_error(run["centers"], centers, "saved centers"))}
    for split in SPLITS:
        p = snap[split]
        y = labels[split]
        distances = js_distances(p, centers)
        prediction = predict_nearest(distances)
        stored = run[split]
        if not np.array_equal(prediction, stored["predictions"]):
            raise ArithmeticError(f"saved predictions differ: {run['run_id']} {split}")
        expected = classification_scores(y, prediction, len(centers))
        if any(stored[key] != value for key, value in expected.items()):
            raise ArithmeticError(f"saved labeled scores differ: {run['run_id']} {split}")
        own = distances[np.arange(len(y)), y].copy()
        distances[np.arange(len(y)), y] = np.inf
        margin = distances.min(axis=1)-own
        result[f"{split}_margin_max_abs_error"] = max(
            max_error(margin, stored["js_margins"], "JS margin"),
            max_error(margin/np.log(2), stored["similarity_margins"], "similarity margin"))
    return result


def replay_adam(indexed, checkpoints, cfg, objectives, shape):
    """Recover every optimizer state from recorded gradients, not new gradients."""
    updates = cfg["train"]["updates"]
    errors = []
    for seed in cfg["seeds"]:
        for objective in objectives:
            adam = Adam(shape, cfg["train"]["learning_rate"])
            z = np.zeros(shape)
            maximum = 0.
            for step in range(updates+1):
                run = indexed[seed,objective,step]
                g = np.asarray(run["gradient"], dtype=float)
                if g.shape != shape:
                    raise ValueError("incorrect gradient shape")
                maximum = max(maximum, max_error(z, run["logits"], "recorded logits"),
                              max_error(np.linalg.norm(g), run["gradient_norm"], "gradient norm"))
                if step < updates:
                    z = adam.update(z, g)
                key = (seed, objective, step+1)
                if key in checkpoints:
                    check = checkpoints[key]
                    if adam.steps != check["adam_steps"]:
                        raise ValueError("Adam count differs")
                    for name, value in (("logits",z),("m",adam.m),("v",adam.v)):
                        maximum = max(maximum, max_error(value, check[name], f"checkpoint {name}"))
            errors.append({"data_seed":seed,"objective":objective,"states":updates+1,
                           "max_abs_error":maximum})
    return errors
