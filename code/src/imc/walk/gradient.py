"""Analytical reverse-mode differentiation of the shared exact walk."""
from __future__ import annotations

import numpy as np

from imc.numerics import softmax_vjp
from imc.policy import SharedPolicy
from imc.walk.exact import ExactWalk
from imc.walk.weights import WalkParameters


def training_vjp(walk: ExactWalk, policy: SharedPolicy, params: WalkParameters,
                 cotangent: np.ndarray, *, batch_size: int = 64) -> np.ndarray:
    """Differentiate the combined training representations with respect to Z.

    The upstream cotangent already includes center dependence. Recompute
    trajectories by origin batch to bound memory; use the same forward
    propagation as inference and its exact origin-dependent vertical adjoint.
    """
    walk._check_sizes(params.horizon, batch_size)
    g = walk.graph
    upstream = np.asarray(cotangent, dtype=float)
    if upstream.shape != (g.n, walk.n_classes) or not np.isfinite(upstream).all():
        raise ValueError("cotangent must be a finite (n,K) array")
    starts = walk._checked_policy(policy.start(g.available), g.available)
    middle = walk._middle(policy)
    alpha = params.coefficients
    gradient = np.zeros_like(policy.logits)
    for first in range(0, g.n, batch_size):
        batch = np.arange(first, min(first + batch_size, g.n))
        normalizers = g.origin_normalizers(batch)
        initial = walk._training_initial_state(starts, batch)
        trajectory = []
        walk._propagate(initial, middle, params.horizon, batch,
                        normalizers=normalizers, trajectory=trajectory)
        reward = (upstream[batch] @ walk.labels.T)[:, :, None]
        adjoint = np.broadcast_to(alpha[-1] * reward, initial.shape).copy()
        middle_adjoint = np.zeros_like(middle)
        for t in range(params.horizon - 2, -1, -1):
            selected_adjoint = g.advance_adjoint(adjoint, batch, normalizers)
            middle_adjoint += np.einsum(
                "mja,mjb->jab", trajectory[t], selected_adjoint, optimize=True,
            )
            adjoint = alpha[t] * reward + np.einsum(
                "mjb,jab->mja", selected_adjoint, middle, optimize=True,
            )
        gradient[:-1] += softmax_vjp(middle, middle_adjoint).sum(axis=0)
        base = g.base[:, batch, :].transpose(1, 2, 0)
        start_adjoint = (adjoint * base).sum(axis=1)
        gradient[-1] += softmax_vjp(starts[batch], start_adjoint).sum(axis=0)
    if not np.isfinite(gradient).all():
        raise ArithmeticError("nonfinite shared-policy gradient")
    return gradient
