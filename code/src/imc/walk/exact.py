"""Batched exact propagation on sample-feature states (no Monte Carlo)."""
from __future__ import annotations

import numpy as np

from imc.graph.feature_graph import FeatureGraph
from imc.graph.sparse_feature_graph import SparseFeatureGraph
from imc.numerics import feature_matrix
from imc.policy import FeaturePolicy, SharedPolicy
from imc.walk.shared_horizontal import SharedHorizontal


class ExactWalk:
    """Use one compiled graph with any fixed masked feature policy.

    Training origins are permanently excluded after departure. Held-out
    queries enter the reference graph once; their labels are never inputs.
    The returned array contains label distributions at every requested step.
    """

    def __init__(self, graph: FeatureGraph | SparseFeatureGraph, labels: np.ndarray, n_classes: int, *, packed_shared: bool = False):
        labels = np.asarray(labels)
        if (type(n_classes) is not int or n_classes < 2
                or labels.shape != (graph.n,)
                or not np.issubdtype(labels.dtype, np.integer)
                or np.any((labels < 0) | (labels >= n_classes))
                or len(np.unique(labels)) != n_classes):
            raise ValueError("reference must have valid integer labels covering all classes")
        self.graph = graph
        self.n_classes = n_classes
        self.labels = np.eye(n_classes)[labels]
        self.labels.setflags(write=False)
        self._query_cache = None
        self.packed_shared = packed_shared

    @staticmethod
    def _checked_policy(p, mask: np.ndarray) -> np.ndarray:
        p = np.asarray(p, dtype=float)
        if (p.shape != mask.shape or not np.isfinite(p).all() or np.any(p < 0)
                or np.any(p[~mask] != 0)
                or not np.allclose(p.sum(axis=-1), 1, atol=1e-12, rtol=0)):
            raise ValueError("policy must be normalized on available features only")
        return p

    def _middle(self, policy: FeaturePolicy) -> np.ndarray:
        g = self.graph
        return self._checked_policy(
            policy.intermediate(g.available),
            np.broadcast_to(g.available[:, None, :], (g.n, g.d, g.d))
        )

    def _training_middle(self, policy):
        if self.packed_shared and isinstance(policy, SharedPolicy):
            return SharedHorizontal(self, policy)
        return self._middle(policy)

    @staticmethod
    def _check_sizes(horizon: int, batch_size: int) -> None:
        if any(type(x) is not int or x < 1 for x in (horizon, batch_size)):
            raise ValueError("horizon and batch_size must be positive integers")

    def _propagate(self, state, middle, horizon, origins=None, *,
                   normalizers=None, trajectory=None, feature_output=None):
        g = self.graph
        if origins is not None and normalizers is None:
            normalizers = g.origin_normalizers(origins)
        distributions = np.empty((horizon, len(state), self.n_classes))
        for t in range(horizon):
            if (not np.isfinite(state).all() or np.any(state < 0)
                    or not np.allclose(state.sum(axis=(1, 2)), 1, atol=1e-10, rtol=0)):
                raise ArithmeticError(f"walk lost probability mass at step {t + 1}")
            if trajectory is not None:
                trajectory.append(state)
            distributions[t] = state.sum(axis=2) @ self.labels
            if feature_output is not None:
                feature_output[t] = state.sum(axis=1)
            if t + 1 < horizon:
                selected = (middle.forward(state) if isinstance(middle, SharedHorizontal) else
                            np.einsum("mja,jab->mjb", state, middle, optimize=True))
                state = g.advance(selected, origins, normalizers)
        return distributions

    def _training_initial_state(self, starts, batch):
        return self.graph.training_weights(batch) * starts[batch, None, :]

    def training_steps(self, policy: FeaturePolicy, horizon: int, *,
                       batch_size: int = 64, origins=None,
                       return_features: bool = False) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """Label distributions (H,n_origins,K), optionally feature marginals (H,n_origins,d)."""
        self._check_sizes(horizon, batch_size)
        g = self.graph
        ids = np.arange(g.n) if origins is None else np.asarray(origins)
        if (ids.ndim != 1 or not len(ids) or not np.issubdtype(ids.dtype, np.integer)
                or np.any((ids < 0) | (ids >= g.n))):
            raise ValueError("invalid origin indices")
        middle = self._training_middle(policy)
        starts = self._checked_policy(policy.start(g.available), g.available)
        result = np.empty((horizon, len(ids), self.n_classes))
        features = np.empty((horizon, len(ids), g.d)) if return_features else None
        for first in range(0, len(ids), batch_size):
            batch = ids[first:first + batch_size]
            state = self._training_initial_state(starts, batch)
            feature_output = features[:, first:first + len(batch)] if return_features else None
            result[:, first:first + len(batch)] = self._propagate(
                state, middle, horizon, batch, feature_output=feature_output)
        return (result, features) if return_features else result

    def _compact_query_steps(self, queries, middle, starts, horizon, return_features):
        """Exact reverse reward propagation on the common query graph.

        External queries never become reference nodes, so all of them share
        the same continuation operator. Evaluate the K (+ d) state rewards
        once per horizon instead of propagating a state vector per query.
        """
        g = self.graph
        k = self.n_classes
        width = k + (g.d if return_features else 0)
        reward = np.empty((g.n,g.d,width))
        reward[:,:,:k] = self.labels[:,None,:]
        if return_features:
            reward[:,:,k:] = np.eye(g.d)[None,:,:]
        # A fixed held-out split is evaluated repeatedly during training.
        # Cache only one immutable query set; different values rebuild it.
        cached = self._query_cache
        if cached is None or not np.array_equal(cached[0],queries,equal_nan=True):
            frozen = queries.copy()
            frozen.setflags(write=False)
            cached = (frozen,g.query_projectors(frozen))
            self._query_cache = cached
        projectors = cached[1]
        steps = np.empty((horizon,len(queries),width))
        for t in range(horizon):
            values = np.zeros((len(queries),width))
            for a,project in enumerate(projectors):
                values += starts[:,a,None]*project(reward[:,a,:])
            if not np.allclose(values[:,:k].sum(axis=1),1.,atol=1e-10,rtol=0):
                raise ArithmeticError("compact query lost label mass")
            if return_features and not np.allclose(values[:,k:].sum(axis=1),1.,atol=1e-10,rtol=0):
                raise ArithmeticError("compact query lost feature mass")
            steps[t] = values
            if t+1 < horizon:
                vertical = np.stack([g._multiply(a,reward[:,a,:].T,adjoint=True).T
                                     for a in range(g.d)],axis=1)
                reward = np.einsum("jab,jbr->jar",middle,vertical,optimize=True)
        return (steps[:,:,:k],steps[:,:,k:]) if return_features else steps

    def query_steps(self, queries: np.ndarray, policy: FeaturePolicy, horizon: int, *,
                    batch_size: int = 64, return_features: bool = False) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """Label distributions for external queries, optionally feature marginals."""
        self._check_sizes(horizon, batch_size)
        g = self.graph
        queries = feature_matrix(queries, g.d, "queries")
        available = np.isfinite(queries)
        if not len(queries) or not available.any(axis=1).all():
            raise ValueError("queries require at least one observed feature")
        middle = self._middle(policy)
        starts = self._checked_policy(policy.start(available), available)
        if isinstance(g,SparseFeatureGraph) and g.grouped:
            return self._compact_query_steps(queries,middle,starts,horizon,return_features)
        result = np.empty((horizon, len(queries), self.n_classes))
        features = np.empty((horizon, len(queries), g.d)) if return_features else None
        for first in range(0, len(queries), batch_size):
            batch = queries[first:first + batch_size]
            state = g.query_weights(batch) * starts[first:first + len(batch), None, :]
            feature_output = features[:, first:first + len(batch)] if return_features else None
            result[:, first:first + len(batch)] = self._propagate(
                state, middle, horizon, feature_output=feature_output)
        return (result, features) if return_features else result
