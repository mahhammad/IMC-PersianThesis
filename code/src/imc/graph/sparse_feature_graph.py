"""Degree-capped undirected feature graphs with exact sparse propagation."""
from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix

from imc.graph.feature_graph import validate_reference_mask
from imc.graph.banded_vertical import BandedVertical
from imc.graph.kernels import gaussian_edge_logits
from imc.graph.grouped_vertical import GroupedVertical
from imc.graph.grouped_metric import GroupedMetricVertical
from imc.numerics import feature_matrix, feature_vector, softmax


def _feature_edges(values: np.ndarray, delta: int):
    """Undirected rank-band edges plus a closing edge for a spanning cycle.

    Observed reference indices are sorted by (feature value, index). Add all
    pairs at rank offset <= floor(delta/2), plus the endpoint edge. If the
    full graph fits the cap keep it. For a fixed data set, supports are nested
    as delta grows, connected, and have degree in [2, min(delta, m-1)].
    """
    ids = np.flatnonzero(np.isfinite(values))
    ids = ids[np.argsort(values[ids], kind="stable")]
    m = len(ids)
    radius = m - 1 if m - 1 <= delta else delta // 2
    src = np.concatenate([ids[:-k] for k in range(1, radius + 1)])
    dst = np.concatenate([ids[k:] for k in range(1, radius + 1)])
    if radius < m - 1:
        src = np.append(src, ids[0])
        dst = np.append(dst, ids[-1])
    return np.concatenate([src, dst]), np.concatenate([dst, src])


class SparseFeatureGraph:
    """CSR vertical kernels with optional exact packed-band multiplication.

    The stored sparsity pattern is symmetric; normalized probabilities are
    generally asymmetric. Explicit zero-weight edges are retained so that
    removing an origin can recover positive mass even after underflow.
    """

    def __init__(self, x: np.ndarray, gamma, delta: int, *, block_size: int | None = None, categorical=(), grouped=()):
        x = np.asarray(x, dtype=float)
        if x.ndim != 2 or not all(x.shape):
            raise ValueError("reference must be a nonempty feature matrix")
        if type(delta) is not int or delta <= 3:
            raise ValueError("delta must be an integer > 3")
        if block_size is not None and (type(block_size) is not int or block_size < 1):
            raise ValueError("block_size must be a positive integer or None")
        self.n, self.d = x.shape
        categorical = tuple(categorical)
        if (len(set(categorical)) != len(categorical)
                or any(not isinstance(a, (int, np.integer)) or isinstance(a, (bool, np.bool_))
                       or not 0 <= a < self.d for a in categorical)):
            raise ValueError("invalid categorical indices")
        self.categorical = frozenset(categorical)
        grouped = tuple(grouped)
        if len(set(grouped)) != len(grouped) or any(not isinstance(a, (int, np.integer)) or not 0 <= a < self.d for a in grouped):
            raise ValueError("invalid grouped indices")
        self.grouped = self.categorical | frozenset(grouped)
        self.delta = delta
        self.x = feature_matrix(x, self.d, "reference").copy()
        self.gamma = feature_vector(gamma, self.d, "gamma").copy()
        self.available = np.isfinite(self.x)
        if np.any(self.gamma <= 0):
            raise ValueError("gamma must be positive")
        validate_reference_mask(self.available)
        base = []
        for a in range(self.d):
            if a in self.categorical:
                base.append(GroupedVertical(self.x[:, a], self.gamma[a]))
                continue
            if a in self.grouped:
                base.append(GroupedMetricVertical(self.x[:, a], self.gamma[a]))
                continue
            src, dst = _feature_edges(self.x[:, a], delta)
            logits = gaussian_edge_logits(self.x[src, a], self.x[dst, a], self.gamma[a])
            maximum = np.full(self.n, -np.inf)
            np.maximum.at(maximum, src, logits)
            weights = np.exp(logits - maximum[src])
            total = np.bincount(src, weights=weights, minlength=self.n)
            weights /= total[src]
            w = csr_matrix((weights, (src, dst)), shape=(self.n, self.n))
            # Do not eliminate numerical zeros: the structural graph matters.
            for arr in (w.data, w.indices, w.indptr):
                arr.setflags(write=False)
            base.append(w)
        self.base = tuple(base)
        self.banded = None
        if block_size is not None:
            packed = []
            for a, w in enumerate(self.base):
                if a in self.grouped:
                    packed.append(None)
                    continue
                ids = np.flatnonzero(self.available[:, a])
                ids = ids[np.argsort(self.x[ids, a], kind="stable")]
                radius = len(ids) - 1 if len(ids) - 1 <= delta else delta // 2
                packed.append(BandedVertical(w, ids, radius, block_size))
            self.banded = tuple(packed)
        for arr in (self.x, self.gamma, self.available):
            arr.setflags(write=False)

    def training_weights(self, origins: np.ndarray) -> np.ndarray:
        return np.stack([w.rows(origins) if a in self.grouped else w[origins].toarray()
                         for a,w in enumerate(self.base)], axis=-1)

    def query_weights(self, queries: np.ndarray) -> np.ndarray:
        """Keep at most delta nearest observed destinations per query-feature."""
        queries = feature_matrix(queries, self.d, "queries")
        if not np.isfinite(queries).any(axis=1).all():
            raise ValueError("every query needs at least one observed feature")
        out = np.zeros((len(queries), self.n, self.d))
        for a in range(self.d):
            if a in self.grouped:
                out[:,:,a] = self.base[a].query_rows(queries[:,a])
                continue
            ids = np.flatnonzero(self.available[:, a])
            values = self.x[ids, a]
            for i in np.flatnonzero(np.isfinite(queries[:, a])):
                # Stable sorting breaks equal distances by reference index.
                nearest = np.argsort(np.abs(values - queries[i, a]), kind="stable")[:self.delta]
                dst = ids[nearest]
                logits = gaussian_edge_logits(queries[i, a], self.x[dst, a], self.gamma[a])
                out[i, dst, a] = softmax(logits)
        return out

    def query_projectors(self, queries):
        """Compact first-hop operators for inference without dense query states.

        Numeric nearest ties follow the same stable index convention as
        query_weights. Categorical projections retain all observed destinations.
        """
        projectors = []
        for a in range(self.d):
            if a in self.grouped:
                w, q = self.base[a], queries[:, a].copy()
                projectors.append(lambda rewards, w=w, q=q: w.query_project(q, rewards))
                continue
            ids = np.flatnonzero(self.available[:,a])
            vals = self.x[ids,a]
            src, dst, weight = [], [], []
            k = min(self.delta,len(ids))
            for i in np.flatnonzero(np.isfinite(queries[:,a])):
                dist = np.abs(vals-queries[i,a])
                if k == len(ids):
                    selected = np.arange(k)
                else:
                    boundary = np.partition(dist,k-1)[k-1]
                    strict = np.flatnonzero(dist<boundary)
                    ties = np.flatnonzero(dist==boundary)[:k-len(strict)]
                    selected = np.concatenate((strict,ties))
                js = ids[selected]
                raw = softmax(gaussian_edge_logits(queries[i,a],self.x[js,a],self.gamma[a]))
                src.extend([i]*len(js))
                dst.extend(js)
                weight.extend(raw)
            matrix = csr_matrix((weight,(src,dst)),shape=(len(queries),self.n))
            projectors.append(lambda rewards, matrix=matrix: matrix @ rewards)
        return projectors

    def origin_normalizers(self, origins: np.ndarray) -> list[np.ndarray]:
        return [w.origin_normalizers(origins) if a in self.grouped
                else np.asarray(w.sum(axis=1)).ravel()[None, :] - w[:, origins].toarray().T
                for a,w in enumerate(self.base)]

    def _multiply(self, a, values, *, adjoint=False):
        if a in self.grouped:
            return self.base[a].apply(values, adjoint=adjoint)
        if self.banded is not None:
            return self.banded[a].apply(values, adjoint=adjoint)
        w = self.base[a]
        return ((w if adjoint else w.T) @ values.T).T

    def _conditional_row(self, a, i, origin):
        w = self.base[a]
        js = w.indices[w.indptr[i]:w.indptr[i + 1]]
        js = js[js != origin]
        logits = gaussian_edge_logits(self.x[i, a], self.x[js, a], self.gamma[a])
        return js, softmax(logits)

    def advance(self, selected: np.ndarray, origins: np.ndarray | None = None,
                normalizers: list[np.ndarray] | None = None) -> np.ndarray:
        """Exact sparse vertical propagation with permanent origin exclusion."""
        moved = np.empty_like(selected)
        for a, w in enumerate(self.base):
            mass = selected[:, :, a]
            if origins is None:
                moved[:, :, a] = self._multiply(a, mass)
                continue
            if normalizers is None:
                raise ValueError("training propagation requires origin normalizers")
            den = normalizers[a]
            safe = den > 1e-5
            scaled = np.divide(mass, den, out=np.zeros_like(mass), where=safe)
            dest = self._multiply(a, scaled)
            dest[np.arange(len(origins)), origins] = 0.0
            rows, current = np.nonzero((~safe) & (mass > 0))
            if a in self.grouped and len(rows):
                raise ArithmeticError("unexpected unstable grouped transition")
            for r, i in zip(rows, current, strict=True):
                js, probs = self._conditional_row(a, i, origins[r])
                dest[r, js] += mass[r, i] * probs
            moved[:, :, a] = dest
        return moved

    def advance_adjoint(self, cotangent: np.ndarray, origins: np.ndarray,
                        normalizers: list[np.ndarray]) -> np.ndarray:
        """Exact transpose of the origin-conditioned vertical operator."""
        result = np.empty_like(cotangent)
        for a in range(self.d):
            destination = cotangent[:, :, a].copy()
            destination[np.arange(len(origins)), origins] = 0.
            den = normalizers[a]
            safe = den > 1e-5
            values = np.divide(self._multiply(a, destination, adjoint=True), den,
                               out=np.zeros_like(destination), where=safe)
            rows, current = np.nonzero((~safe) & self.available[None, :, a])
            if a in self.grouped and len(rows):
                raise ArithmeticError("unexpected unstable grouped adjoint")
            for r, i in zip(rows, current, strict=True):
                js, probs = self._conditional_row(a, i, origins[r])
                values[r, i] = probs @ destination[r, js]
            result[:, :, a] = values
        return result
