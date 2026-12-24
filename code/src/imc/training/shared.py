"""Full-batch training of fixed score matrices with the exact walk engine."""
from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from imc.policy import ClassNodePolicy, ClassPolicy, NodePolicy, SharedPolicy
from imc.walk import ExactWalk, WalkParameters
from imc.walk.gradient import training_vjp
from imc.training.optimizer import Adam

Objective = Callable[[np.ndarray], tuple[float, np.ndarray]]


@dataclass(frozen=True)
class TrainingStep:
    index: int
    policy: SharedPolicy | ClassPolicy | NodePolicy
    train_steps: np.ndarray
    train_feature_steps: np.ndarray
    loss: float
    gradient: np.ndarray


def compute_training_step(walk: ExactWalk, params: WalkParameters, objective: Objective,
                          policy: SharedPolicy | ClassPolicy | NodePolicy, index: int, *, batch_size: int = 64,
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

    if isinstance(policy, ClassPolicy):
        if len(policy.members) != walk.n_classes or policy.logits.shape[2] != walk.graph.d:
            raise ValueError("class policy must match the reference graph")
        # All members contribute to one loss, with one set of training centers.
        labels = walk.labels.argmax(axis=1)
        groups = [np.flatnonzero(labels == c) for c in range(walk.n_classes)]
        if any(not len(ids) for ids in groups):
            raise ValueError("every training class must be present")
        distributions = np.empty((params.horizon, walk.graph.n, walk.n_classes))
        features = np.empty((params.horizon, walk.graph.n, walk.graph.d))

        def forward_class(c):
            return walk.training_steps(policy.members[c], params.horizon,
                                       origins=groups[c], batch_size=batch_size,
                                       return_features=True)

        def backward_class(c):
            return training_vjp(walk, policy.members[c], params, upstream[groups[c]],
                                origins=groups[c], batch_size=batch_size)

        def class_step(mapper):
            for ids, (p, f) in zip(groups, mapper(forward_class, range(walk.n_classes)), strict=True):
                distributions[:, ids] = p
                features[:, ids] = f
            loss, upstream_value = value(distributions)
            # Backpropagate only after computing the global center-dependent cotangent.
            return loss, upstream_value

        if workers == 1:
            loss, upstream = class_step(map)
            gradient = np.stack(list(map(backward_class, range(walk.n_classes))))
        else:
            with ThreadPoolExecutor(max_workers=min(workers, walk.n_classes)) as pool:
                loss, upstream = class_step(pool.map)
                gradient = np.stack(list(pool.map(backward_class, range(walk.n_classes))))
    elif workers == 1:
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


def train_matrix(walk: ExactWalk, params: WalkParameters, objective: Objective, *,
                 updates: int, learning_rate: float, batch_size: int = 64,
                 initial_logits: np.ndarray | None = None, workers: int = 1,
                 family: str = "shared") -> Iterator[TrainingStep]:
    """Yield the initial state and each fixed-budget iterate without validation.

    Gradients are analytical, full-batch and computed at the yielded policy.
    The caller may evaluate held-out data, but cannot select the stopping step
    from validation inside this routine.
    """
    if type(updates) is not int or updates < 1:
        raise ValueError("updates must be a positive integer")
    d = walk.graph.d
    if family == "shared":
        shape, factory = (d + 1, d), SharedPolicy
    elif family == "class":
        shape, factory = (walk.n_classes, d + 1, d), ClassPolicy
    elif family == "node":
        shape, factory = (walk.graph.n * d + 1, d), NodePolicy
    elif family == "node_class":
        shape, factory = (walk.n_classes, walk.graph.n * d + 1, d), ClassNodePolicy
    else:
        raise ValueError("family must be shared, class, node or node_class")
    z = np.zeros(shape) if initial_logits is None else factory(initial_logits).logits.copy()
    if z.shape != shape:
        raise ValueError("initial logits must match the graph dimension")
    adam = Adam(z.shape, learning_rate)
    for step in range(updates + 1):
        state = compute_training_step(walk, params, objective, factory(z), step,
                                      batch_size=batch_size, workers=workers)
        yield state
        if step < updates:
            z = adam.update(z, state.gradient)


def train_shared(walk: ExactWalk, params: WalkParameters, objective: Objective, *,
                 updates: int, learning_rate: float, batch_size: int = 64,
                 initial_logits: np.ndarray | None = None, workers: int = 1) -> Iterator[TrainingStep]:
    """Compatibility entry point for the shared-policy experiments."""
    return train_matrix(walk, params, objective, updates=updates, learning_rate=learning_rate,
                        batch_size=batch_size, initial_logits=initial_logits, workers=workers)
