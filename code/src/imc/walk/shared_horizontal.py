"""Exact shared policy horizontal operators grouped by observation mask."""
from __future__ import annotations

import numpy as np
from imc.numerics import softmax_vjp


class SharedHorizontal:
    """All nodes with the same mask share the same intermediate matrix."""
    def __init__(self, walk, policy):
        masks, inverse = np.unique(walk.graph.available, axis=0, return_inverse=True)
        self.groups = [slice(None) if len(masks)==1 else np.flatnonzero(inverse==i)
                       for i in range(len(masks))]
        self.matrices = walk._checked_policy(
            policy.intermediate(masks), np.broadcast_to(masks[:, None], (len(masks), walk.graph.d, walk.graph.d)))

    def forward(self, state):
        out = np.empty_like(state)
        for group, matrix in zip(self.groups, self.matrices, strict=True):
            out[:, group, :] = state[:, group, :] @ matrix
        return out

    def adjoint(self, cotangent):
        out = np.empty_like(cotangent)
        for group, matrix in zip(self.groups, self.matrices, strict=True):
            out[:, group, :] = cotangent[:, group, :] @ matrix.T
        return out

    def parameter_vjp(self, state, cotangent):
        d = state.shape[-1]
        grad = np.zeros((d,d))
        for group, matrix in zip(self.groups, self.matrices, strict=True):
            x = state[:, group, :].reshape(-1,d)
            g = cotangent[:, group, :].reshape(-1,d)
            grad += softmax_vjp(matrix, x.T @ g)
        return grad
