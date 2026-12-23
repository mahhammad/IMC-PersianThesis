"""Shared reporting of frozen training iterates and held-out predictions."""
from __future__ import annotations

import numpy as np

from imc.evaluation.feature_selection import feature_selection_summary
from imc.evaluation.fixed_policy import evaluate_policy_run
from imc.training import js_objective, train_shared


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
               loss_function, temperature, loss=None, gradient=None):
        val_steps, val_features = self.walk.query_steps(
            self.val_x, policy, self.params.horizon,
            batch_size=self.batch_size, return_features=True,
        )
        run, snap = evaluate_policy_run(
            run_id, self.params, train_steps, val_steps, self.train_y, self.val_y,
        )
        run["step"] = step
        run["train_loss"] = (loss_function(snap["train"], self.train_y, snap["centers"], temperature)
                             if loss is None else loss)
        run["validation_loss"] = loss_function(
            snap["validation"], self.val_y, snap["centers"], temperature,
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
            run["logits"] = policy.logits.tolist()
            run["gradient"] = gradient.tolist()
        return run, snap

    def trajectory(self, objective: str, settings: dict, prefix: str = "shared"):
        """Yield metrics/snapshots for step zero and every fixed-budget iterate."""
        loss_function, value_grad = js_objective(objective)
        tau = settings["temperature"]

        def training_objective(p):
            return value_grad(p, self.train_y, tau)

        for state in train_shared(
            self.walk, self.params, training_objective, updates=settings["updates"],
            learning_rate=settings["learning_rate"], batch_size=self.batch_size,
        ):
            yield self.record(
                f"{prefix}_{state.index:03d}", state.index, state.policy,
                state.train_steps, state.train_feature_steps, loss_function=loss_function,
                temperature=tau, loss=state.loss, gradient=state.gradient,
            )
