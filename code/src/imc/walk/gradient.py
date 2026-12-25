"""Analytical reverse-mode differentiation of the exact walk."""
from __future__ import annotations

import numpy as np

from imc.numerics import softmax_vjp
from imc.policy import NodePolicy, SharedPolicy
from imc.walk.exact import ExactWalk
from imc.walk.shared_horizontal import SharedHorizontal
from imc.walk.weights import WalkParameters


def training_vjp(walk: ExactWalk, policy: SharedPolicy | NodePolicy, params: WalkParameters,
                 cotangent: np.ndarray, *, batch_size: int = 64, origins=None) -> np.ndarray:
    """Differentiate the combined training representations with respect to Z.

    The upstream cotangent already includes center dependence. Recompute
    trajectories by origin batch to bound memory; use the same forward
    propagation as inference and its exact origin-dependent vertical adjoint.
    """
    walk._check_sizes(params.horizon, batch_size)
    g = walk.graph
    ids = np.arange(g.n) if origins is None else np.asarray(origins)
    if (ids.ndim != 1 or not len(ids) or not np.issubdtype(ids.dtype, np.integer)
            or np.any((ids < 0) | (ids >= g.n))):
        raise ValueError("invalid origin indices")
    upstream = np.asarray(cotangent, dtype=float)
    if upstream.shape != (len(ids), walk.n_classes) or not np.isfinite(upstream).all():
        raise ValueError("cotangent must be a finite (n_origins,K) array")
    starts = walk._checked_policy(policy.start(g.available), g.available)
    middle = walk._training_middle(policy)
    packed = isinstance(middle, SharedHorizontal)
    alpha = params.coefficients
    gradient = np.zeros_like(policy.logits)
    for first in range(0, len(ids), batch_size):
        batch = ids[first:first + batch_size]
        normalizers = g.origin_normalizers(batch)
        initial = walk._training_initial_state(starts, batch)
        trajectory = []
        walk._propagate(initial, middle, params.horizon, batch,
                        normalizers=normalizers, trajectory=trajectory)
        reward = (upstream[first:first + len(batch)] @ walk.labels.T)[:, :, None]
        adjoint = np.broadcast_to(alpha[-1] * reward, initial.shape).copy()
        middle_adjoint = None if packed else np.zeros_like(middle)
        for t in range(params.horizon - 2, -1, -1):
            selected_adjoint = g.advance_adjoint(adjoint, batch, normalizers)
            if packed:
                gradient[:-1] += middle.parameter_vjp(trajectory[t], selected_adjoint)
                adjoint = alpha[t] * reward + middle.adjoint(selected_adjoint)
            else:
                middle_adjoint += np.einsum(
                    "mja,mjb->jab", trajectory[t], selected_adjoint, optimize=True,
                )
                adjoint = alpha[t] * reward + np.einsum(
                    "mjb,jab->mja", selected_adjoint, middle, optimize=True,
                )
        # Only the shared family ties intermediate scores across nodes.
        # The nonparametric family keeps each node's masked VJP separately.
        if not packed:
            middle_grad = softmax_vjp(middle, middle_adjoint)
            if isinstance(policy, NodePolicy):
                gradient[:-1] += middle_grad.reshape(-1, g.d)
            else:
                gradient[:-1] += middle_grad.sum(axis=0)
        base = g.training_weights(batch)
        start_adjoint = (adjoint * base).sum(axis=1)
        gradient[-1] += softmax_vjp(starts[batch], start_adjoint).sum(axis=0)
    if not np.isfinite(gradient).all():
        raise ArithmeticError("nonfinite policy gradient")
    return gradient
