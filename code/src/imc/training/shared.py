"""Full-batch training of a shared score matrix with the exact walk engine."""
from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Callable, Iterator

import numpy as np

from imc.policy import SharedPolicy
from imc.walk import ExactWalk, WalkParameters
from imc.walk.gradient import training_vjp
from imc.training.optimizer import Adam

Objective = Callable[[np.ndarray], tuple[float, np.ndarray]]


@dataclass(frozen=True)
class TrainingStep:
    index: int
    policy: SharedPolicy
    train_steps: np.ndarray
    train_feature_steps: np.ndarray
    loss: float
    gradient: np.ndarray


def train_shared(walk: ExactWalk, params: WalkParameters, objective: Objective, *,
                 updates: int, learning_rate: float, batch_size: int = 64,
                 initial_logits: np.ndarray | None = None) -> Iterator[TrainingStep]:
    """Yield the initial state and each fixed-budget iterate without validation.

    Gradients are analytical, full-batch and computed at the yielded policy.
    The caller may evaluate held-out data, but cannot select the stopping step
    from validation inside this routine.
    """
    if type(updates) is not int or updates < 1:
        raise ValueError("updates must be a positive integer")
    d = walk.graph.d
    z = (np.zeros((d + 1, d)) if initial_logits is None
         else SharedPolicy(initial_logits).logits.copy())
    if z.shape != (d + 1, d):
        raise ValueError("initial logits must match the graph dimension")
    adam = Adam(z.shape, learning_rate)
    for step in range(updates + 1):
        policy = SharedPolicy(z)
        distributions, feature_steps = walk.training_steps(
            policy, params.horizon, batch_size=batch_size, return_features=True,
        )
        loss, upstream = objective(params.combine(distributions))
        if not np.isfinite(loss):
            raise ArithmeticError("nonfinite training objective")
        gradient = training_vjp(walk, policy, params, upstream, batch_size=batch_size)
        yield TrainingStep(step, policy, distributions, feature_steps, loss, gradient)
        if step < updates:
            z = adam.update(z, gradient)
