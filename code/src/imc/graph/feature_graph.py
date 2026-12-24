"""Shared feature-wise reference transitions; no policy or class labels."""
from __future__ import annotations

import numpy as np

from imc.graph.kernels import feature_logits
from imc.numerics import feature_matrix, feature_vector, softmax


def validate_reference_mask(mask: np.ndarray) -> None:
    """Check Chapter 3 coverage/connectivity assumptions without building kernels."""
    mask = np.asarray(mask)
    if mask.ndim != 2 or mask.dtype != np.bool_ or not all(mask.shape):
        raise ValueError("reference mask must be a nonempty Boolean matrix")
    if not mask.any(axis=1).all() or np.any(mask.sum(axis=0) < 3):
        raise ValueError("each sample needs a feature and each feature at least three reference nodes")
    reached = mask[0].copy()
    while True:
        expanded = mask[(mask & reached).any(axis=1)].any(axis=0)
        if np.array_equal(expanded, reached):
            break
        reached = expanded
    if not reached.all():
        raise ValueError("reference graph is structurally disconnected")


class FeatureGraph:
    """Dense feature graph under the Chapter 3 feature-coverage assumptions.

    Base matrices have shape (d,n,n), no self-loops and zero missing rows.
    The origin-dependent correction is applied on demand, not stored for
    every origin. Class labels and kernel weights remain independent.
    """

    def __init__(self, x: np.ndarray, gamma, *, categorical=()):
        x = np.asarray(x, dtype=float)
        if x.ndim != 2 or not all(x.shape):
            raise ValueError("reference must be a nonempty feature matrix")
        self.n, self.d = x.shape
        categorical = tuple(categorical)
        if (len(set(categorical)) != len(categorical)
                or any(not isinstance(a, (int, np.integer)) or isinstance(a, (bool, np.bool_))
                       or not 0 <= a < self.d for a in categorical)):
            raise ValueError("categorical indices must be distinct valid column indices")
        self.categorical = frozenset(categorical)
        self.x = feature_matrix(x, self.d, "reference").copy()
        self.gamma = feature_vector(gamma, self.d, "gamma").copy()
        self.available = np.isfinite(self.x)
        if np.any(self.gamma <= 0):
            raise ValueError("gamma must be positive")
        validate_reference_mask(self.available)
        self.base = np.empty((self.d, self.n, self.n))
        for a in range(self.d):
            logits = self._logits(a, self.x[:, a], self.x[:, a])
            np.fill_diagonal(logits, -np.inf)
            self.base[a] = softmax(logits, allow_empty=True)
        # Prevent stale cached transitions caused by mutation.
        for arr in (self.x, self.gamma, self.available, self.base):
            arr.setflags(write=False)

    def _logits(self, a, source, destination):
        return feature_logits(source, destination, self.gamma[a],
                              categorical=a in self.categorical)

    def training_weights(self, origins: np.ndarray) -> np.ndarray:
        """First-hop vertical matrices for reference origins (batch,n,d)."""
        return self.base[:, origins, :].transpose(1, 2, 0)

    def query_weights(self, queries: np.ndarray) -> np.ndarray:
        """First-hop vertical matrices (m,n,d); no query becomes a reference."""
        queries = feature_matrix(queries, self.d, "queries")
        if not np.isfinite(queries).any(axis=1).all():
            raise ValueError("every query needs at least one observed feature")
        return np.stack([
            softmax(self._logits(a, queries[:, a], self.x[:, a]), allow_empty=True)
            for a in range(self.d)
        ], axis=-1)

    def origin_normalizers(self, origins: np.ndarray) -> list[np.ndarray]:
        """Retained mass of each base row after excluding each batch origin."""
        return [w.sum(axis=1)[None, :] - w[:, origins].T for w in self.base]

    def _conditional_weights(self, a, rows, current, origins):
        """Stable fallback for rows whose retained mass is numerically tiny."""
        logits = self._logits(a, self.x[current, a], self.x[:, a])
        logits[np.arange(len(rows)), current] = -np.inf
        logits[np.arange(len(rows)), origins[rows]] = -np.inf
        return softmax(logits, allow_empty=True)

    def advance(self, selected: np.ndarray, origins: np.ndarray | None = None,
                normalizers: list[np.ndarray] | None = None) -> np.ndarray:
        """Propagate selected-feature mass (batch,n,d), excluding self/origin.

        Re-normalize before applying each vertical matrix. When subtraction
        would be ill-conditioned, normalize the remaining raw log weights
        directly, including cases where every remaining base weight underflowed.
        """
        moved = np.empty_like(selected)
        for a, w in enumerate(self.base):
            mass = selected[:, :, a]
            if origins is None:
                moved[:, :, a] = mass @ w
                continue
            if normalizers is None:
                raise ValueError("training propagation requires origin normalizers")
            den = normalizers[a]
            safe = den > 1e-5
            scaled = np.divide(mass, den, out=np.zeros_like(mass), where=safe)
            dest = scaled @ w
            dest[np.arange(len(origins)), origins] = 0.0
            # Exceptional rows avoid cancellation and underflow after exclusion.
            rows, current = np.nonzero((~safe) & (mass > 0))
            for first in range(0, len(rows), 128):
                r, i = rows[first:first + 128], current[first:first + 128]
                probs = self._conditional_weights(a, r, i, origins)
                np.add.at(dest, r, mass[r, i, None] * probs)
            moved[:, :, a] = dest
        return moved

    def advance_adjoint(self, cotangent: np.ndarray, origins: np.ndarray,
                        normalizers: list[np.ndarray]) -> np.ndarray:
        """Transpose of the origin-excluding vertical propagation operator.

        The fallback uses exactly the same conditional kernel as advance,
        including underflowed rows. No dense origin-specific graph is stored.
        """
        result = np.empty_like(cotangent)
        for a, w in enumerate(self.base):
            destination = cotangent[:, :, a].copy()
            destination[np.arange(len(origins)), origins] = 0.0
            den = normalizers[a]
            safe = den > 1e-5
            values = np.divide(destination @ w.T, den,
                               out=np.zeros_like(destination), where=safe)
            rows, current = np.nonzero((~safe) & self.available[None, :, a])
            for first in range(0, len(rows), 128):
                r, i = rows[first:first + 128], current[first:first + 128]
                probs = self._conditional_weights(a, r, i, origins)
                values[r, i] = np.einsum("ij,ij->i", probs, destination[r])
            result[:, :, a] = values
        return result
