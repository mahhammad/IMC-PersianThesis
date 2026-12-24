"""Policy interfaces for feature selection independently of vertical kernels."""
from __future__ import annotations

from typing import Protocol

import numpy as np

from imc.numerics import softmax


class FeaturePolicy(Protocol):
    """Provide probabilities after the feature mask, without any class labels."""

    def start(self, available: np.ndarray) -> np.ndarray: ...
    def intermediate(self, available: np.ndarray) -> np.ndarray: ...


class SharedPolicy:
    """Shared softmax scores Z: d intermediate rows, then the start row."""

    def __init__(self, logits: np.ndarray):
        z = np.asarray(logits, dtype=float)
        if z.ndim != 2 or z.shape[0] != z.shape[1] + 1 or not z.shape[1]:
            raise ValueError("shared logits must have shape (d+1,d)")
        if not np.isfinite(z).all():
            raise ValueError("shared logits must be finite")
        self.logits = z.copy()
        self.logits.setflags(write=False)

    @classmethod
    def uniform(cls, d: int) -> SharedPolicy:
        """Uniform over available features, not over destination samples."""
        if type(d) is not int or d < 1:
            raise ValueError("d must be a positive integer")
        return cls(np.zeros((d + 1, d)))

    def start(self, available: np.ndarray) -> np.ndarray:
        return softmax(np.where(available, self.logits[-1], -np.inf))

    def intermediate(self, available: np.ndarray) -> np.ndarray:
        return softmax(np.where(
            available[:, None, :], self.logits[None, :-1, :], -np.inf
        ))


class GuidedMixturePolicy:
    """Mix two masked uniform probability laws, not their softmax scores.

    The guided law is uniform over the available informative features.
    A positive guided weight requires nonempty guided support in each row.
    The same law is used at the start and from every previous feature.
    """

    def __init__(self, d: int, informative, guided_weight: float):
        if type(d) is not int or d < 1:
            raise ValueError("d must be a positive integer")
        ids = np.asarray(informative)
        if (ids.ndim != 1 or not len(ids) or not np.issubdtype(ids.dtype, np.integer)
                or np.any((ids < 0) | (ids >= d)) or len(np.unique(ids)) != len(ids)):
            raise ValueError("informative features must be distinct valid indices")
        if (isinstance(guided_weight, (bool, np.bool_)) or not np.isscalar(guided_weight)
                or not isinstance(guided_weight, (int, float, np.integer, np.floating))
                or not 0 <= guided_weight <= 1):
            raise ValueError("guided_weight must belong to [0,1]")
        self.guided_weight = float(guided_weight)
        self.informative = np.zeros(d, dtype=bool)
        self.informative[ids] = True
        self.informative.setflags(write=False)

    def start(self, available: np.ndarray) -> np.ndarray:
        mask = np.asarray(available)
        if (mask.ndim != 2 or mask.shape[1] != len(self.informative)
                or mask.dtype != np.bool_ or not mask.any(axis=1).all()):
            raise ValueError("available must be a boolean (n,d) mask with nonempty rows")
        uniform = mask / mask.sum(axis=1, keepdims=True)
        if self.guided_weight == 0:
            return uniform
        guided_mask = mask & self.informative
        counts = guided_mask.sum(axis=1, keepdims=True)
        if np.any(counts == 0):
            raise ValueError("positive guided weight requires an available informative feature")
        guided = guided_mask / counts
        return (1 - self.guided_weight) * uniform + self.guided_weight * guided

    def intermediate(self, available: np.ndarray) -> np.ndarray:
        p = self.start(available)
        return np.broadcast_to(p[:, None, :], (len(p), p.shape[1], p.shape[1]))


class ClassPolicy:
    """One score-matrix policy per hypothesized origin class.

    Each member is a shared fixed matrix by default. Subfamilies may
    replace the member parameterization without changing class inference.
    Select the member before starting a walk and keep it throughout.
    """

    member_type = SharedPolicy

    def __init__(self, logits: np.ndarray):
        z = np.asarray(logits, dtype=float)
        if z.ndim != 3 or z.shape[0] < 2:
            raise ValueError("class logits must contain K >= 2 two-dimensional score matrices")
        self.members = tuple(self.member_type(row) for row in z)
        self.logits = z.copy()
        self.logits.setflags(write=False)


class NodePolicy:
    """Reference-node-specific intermediate scores, one shared start row.

    Packed logits have shape (n*d+1,d): n blocks of d intermediate rows
    followed by the single trainable start row. A new query only needs the
    start row; its walk subsequently uses the original reference nodes.
    """

    def __init__(self, logits: np.ndarray):
        z = np.asarray(logits, dtype=float)
        if (z.ndim != 2 or not z.shape[1] or z.shape[0] <= 1
                or (z.shape[0] - 1) % z.shape[1] or not np.isfinite(z).all()):
            raise ValueError("node logits must have shape (n*d+1,d)")
        self.n = (z.shape[0] - 1) // z.shape[1]
        self.d = z.shape[1]
        self.logits = z.copy()
        self.logits.setflags(write=False)

    def start(self, available: np.ndarray) -> np.ndarray:
        if available.ndim != 2 or available.shape[1] != self.d:
            raise ValueError("start mask must have d feature columns")
        return softmax(np.where(available, self.logits[-1], -np.inf))

    def intermediate(self, available: np.ndarray) -> np.ndarray:
        if available.shape != (self.n, self.d):
            raise ValueError("intermediate mask must match the reference nodes")
        return softmax(np.where(
            available[:, None, :], self.logits[:-1].reshape(self.n, self.d, self.d), -np.inf
        ))


class ClassNodePolicy(ClassPolicy):
    """Node-specific intermediate matrices per origin-class hypothesis.

    Shape (K,n*d+1,d), with one start row shared across all origins
    within each class member. Distinct members have distinct start rows
    and intermediate matrices, and every member covers all reference nodes.
    """

    member_type = NodePolicy
