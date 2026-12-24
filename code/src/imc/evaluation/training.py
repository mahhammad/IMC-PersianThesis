"""Shared reporting of frozen training iterates and held-out predictions."""
from __future__ import annotations

import numpy as np

from imc.evaluation.feature_selection import feature_selection_summary
from imc.evaluation.fixed_policy import evaluate_policy_run
from imc.evaluation.hypotheses import (choose_hypothesis, hypothesis_scores,
                                        query_hypotheses, training_hypotheses)
from imc.evaluation.representations import evaluate_representations
from imc.metrics import class_centers
from imc.policy import ClassPolicy
from imc.training import js_objective, train_matrix


TRAINING_FIELDS = (
    "step", "train_loss", "validation_loss", "gradient_norm",
    "train_noise_share", "validation_noise_share",
)


class TrainingEvaluator:
    """Use one reference and validation set for every objective and frozen policy.

    Only training labels are passed into the optimizer. Validation is evaluated
    and recorded after each fixed iterate, without influencing its updates.
    """

    def __init__(self, walk, train_y, val_x, val_y, params, noise, batch_size):
        self.walk = walk
        self.train_y = train_y
        self.val_x = val_x
        self.val_y = val_y
        self.params = params
        self.noise = list(noise)
        self.batch_size = batch_size

    def record(self, run_id, step, policy, train_steps, train_features, *,
               loss_function, temperature, loss=None, gradient=None, parameter_arrays=False):
        if isinstance(policy, ClassPolicy):
            run, snap, train_features, val_features = self._class_record(
                run_id, policy, train_steps, train_features,
            )
        else:
            val_steps, val_features = self.walk.query_steps(
                self.val_x, policy, self.params.horizon,
                batch_size=self.batch_size, return_features=True,
            )
            run, snap = evaluate_policy_run(
                run_id, self.params, train_steps, val_steps, self.train_y, self.val_y,
            )
        run["step"] = step
        # The conditional objective is evaluated with the known label after prediction;
        # it is a diagnostic of the training criterion, not a held-out decision rule.
        run["train_loss"] = (loss_function(snap.get("train_conditional", snap["train"]),
                                           self.train_y, snap["centers"], temperature)
                             if loss is None else loss)
        run["validation_loss"] = loss_function(
            snap.get("validation_conditional", snap["validation"]),
            self.val_y, snap["centers"], temperature,
        )
        run["gradient_norm"] = None if gradient is None else float(np.linalg.norm(gradient))
        for split, features, labels in (("train", train_features, self.train_y),
                                        ("validation", val_features, self.val_y)):
            summary = feature_selection_summary(
                features, labels, self.params, self.walk.n_classes,
            )
            run[split]["feature_selection"] = summary
            run[f"{split}_noise_share"] = float(np.asarray(summary["expected_share"])[self.noise].sum())
        if gradient is not None:
            if parameter_arrays:
                snap["logits"] = policy.logits
                snap["gradient"] = gradient
            else:
                run["logits"] = policy.logits.tolist()
                run["gradient"] = gradient.tolist()
        return run, snap

    def _class_record(self, run_id, policy, train_steps, train_features):
        params = self.params
        train_conditional = params.combine(train_steps)
        centers = class_centers(train_conditional, self.train_y)
        tr, tr_f = training_hypotheses(
            self.walk, policy, params.horizon, train_steps, train_features,
            batch_size=self.batch_size,
        )
        va, va_f = query_hypotheses(
            self.walk, policy, params.horizon, self.val_x, batch_size=self.batch_size,
        )
        # The hypothesis dimension is independent of observed origin labels.
        tr_p = np.einsum("t,tnck->nck", params.coefficients, tr)
        va_p = np.einsum("t,tnck->nck", params.coefficients, va)
        tr_scores = hypothesis_scores(tr_p, centers)
        va_scores = hypothesis_scores(va_p, centers)
        tr_sel, tr_features = choose_hypothesis(tr, tr_f, tr_scores["max_margin"])
        va_sel, va_features = choose_hypothesis(va, va_f, va_scores["max_margin"])
        run, snap = evaluate_policy_run(
            run_id, params, train_steps, va_sel, self.train_y, self.val_y,
            validation_scores=va_scores["max_margin"],
        )
        run["train_conditional"] = run["train"]
        run["train_conditional"]["feature_selection"] = feature_selection_summary(
            train_features, self.train_y, params, self.walk.n_classes,
        )
        snap["train_conditional"] = snap["train"]
        snap["train"] = params.combine(tr_sel)
        snap["validation_conditional"] = va_p[np.arange(len(self.val_y)), self.val_y]
        snap["train_hypotheses"] = tr_p
        snap["validation_hypotheses"] = va_p
        run["inference"] = {}
        for split, p, scores, y in (("train", tr_p, tr_scores, self.train_y),
                                    ("validation", va_p, va_scores, self.val_y)):
            run["inference"][split] = {}
            for rule, score in scores.items():
                if split == "validation" and rule == "max_margin":
                    continue  # Already evaluated with the primary decision scores.
                selected = p[np.arange(len(y)), score.argmax(axis=1)]
                metrics = evaluate_representations(selected, y, centers, decision_scores=score)
                if rule == "max_margin":
                    run[split] = metrics
                else:
                    run["inference"][split][rule] = metrics
        return run, snap, tr_features, va_features

    def trajectory(self, objective: str, settings: dict, prefix: str = "shared", *,
                   family: str = "shared", parameter_arrays: bool = False):
        """Yield metrics/snapshots for step zero and every fixed-budget iterate."""
        loss_function, value_grad = js_objective(objective)
        tau = settings["temperature"]

        def training_objective(p):
            return value_grad(p, self.train_y, tau)

        for state in train_matrix(
            self.walk, self.params, training_objective, updates=settings["updates"],
            learning_rate=settings["learning_rate"], batch_size=self.batch_size, family=family,
        ):
            yield self.record(
                f"{prefix}_{state.index:03d}", state.index, state.policy,
                state.train_steps, state.train_feature_steps, loss_function=loss_function,
                temperature=tau, loss=state.loss, gradient=state.gradient,
                parameter_arrays=parameter_arrays,
            )
