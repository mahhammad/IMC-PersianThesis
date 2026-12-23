"""Full-batch training of a shared score matrix with the exact walk engine."""
from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor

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


def compute_training_step(walk: ExactWalk, params: WalkParameters, objective: Objective,
                          policy: SharedPolicy, index: int, *, batch_size: int = 64,
                          workers: int = 1) -> TrainingStep:
    """Evaluate every origin before forming the global, center-dependent objective."""
    if type(workers) is not int or workers < 1:
        raise ValueError("workers must be a positive integer")
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")

    def value(distributions):
        loss, upstream = objective(params.combine(distributions))
        if not np.isfinite(loss):
            raise ArithmeticError("nonfinite training objective")
        return loss, upstream

    if workers == 1:
        distributions, features = walk.training_steps(
            policy, params.horizon, batch_size=batch_size, return_features=True,
        )
        loss, upstream = value(distributions)
        gradient = training_vjp(walk, policy, params, upstream, batch_size=batch_size)
    else:
        batches = [np.arange(i, min(i + batch_size, walk.graph.n))
                   for i in range(0, walk.graph.n, batch_size)]

        def forward(ids):
            return walk.training_steps(policy, params.horizon, batch_size=batch_size,
                                       origins=ids, return_features=True)

        def backward(ids):
            return training_vjp(walk, policy, params, upstream[ids],
                                batch_size=batch_size, origins=ids)

        with ThreadPoolExecutor(max_workers=min(workers, len(batches))) as pool:
            parts = list(pool.map(forward, batches))
            distributions = np.concatenate([p[0] for p in parts], axis=1)
            features = np.concatenate([p[1] for p in parts], axis=1)
            loss, upstream = value(distributions)
            gradient = np.zeros_like(policy.logits)
            # Ordered reduction, the same full-batch sum as the serial engine.
            for contribution in pool.map(backward, batches):
                gradient += contribution
    return TrainingStep(index, policy, distributions, features, loss, gradient)


def train_shared(walk: ExactWalk, params: WalkParameters, objective: Objective, *,
                 updates: int, learning_rate: float, batch_size: int = 64,
                 initial_logits: np.ndarray | None = None, workers: int = 1) -> Iterator[TrainingStep]:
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
        state = compute_training_step(walk, params, objective, SharedPolicy(z), step,
                                      batch_size=batch_size, workers=workers)
        yield state
        if step < updates:
            z = adam.update(z, state.gradient)
