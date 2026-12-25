"""Exact complete vertical kernel on a finite set of ordered numeric values."""
from __future__ import annotations

import numpy as np
from imc.graph.kernels import gaussian_edge_logits
from imc.numerics import softmax


class GroupedMetricVertical:
    """Group by equal observed value; weights are constant between groups.

    The raw kernel includes all distinct sample pairs, not just distinct values.
    Only the level-by-level matrix is materialized.
    """
    def __init__(self, values, gamma):
        self.values = np.asarray(values, dtype=float)
        self.ids = np.flatnonzero(np.isfinite(self.values))
        self.n = len(self.values)
        self.levels, self.groups = np.unique(self.values[self.ids], return_inverse=True)
        self.order = np.argsort(self.groups, kind="stable")
        self.counts = np.bincount(self.groups)
        self.starts = np.r_[0, np.cumsum(self.counts)[:-1]]
        self.gamma = gamma
        self.kernel = np.exp(gaussian_edge_logits(
            self.levels[:, None], self.levels[None, :], gamma))
        if self.kernel.min() < 1e-4 - 1e-12:
            raise ValueError("grouped metric gamma exceeds stable range")
        self.lookup = np.full(self.n, -1, dtype=int)
        self.lookup[self.ids] = self.groups
        self.den = (self.kernel @ self.counts)[self.groups] - 1.
        self.full_den = np.ones(self.n)
        self.full_den[self.ids] = self.den

    def raw(self, values):
        x = values[:, self.ids]
        by_group = np.add.reduceat(x[:, self.order], self.starts, axis=1)
        out = np.zeros_like(values)
        out[:, self.ids] = (by_group @ self.kernel)[:, self.groups] - x
        return out

    def apply(self, values, *, adjoint=False):
        if adjoint:
            return self.raw(values) / self.full_den
        out = self.raw(values / self.full_den)
        return np.maximum(out, 0.) if np.all(values >= 0) else out

    def rows(self, origins):
        group = self.lookup[origins]
        out = np.zeros((len(origins), self.n))
        out[:, self.ids] = self.kernel[group[:, None], self.groups[None, :]]
        out[np.arange(len(origins)), origins] = 0.
        out[group < 0] = 0.
        return out / self.full_den[origins, None]

    def origin_normalizers(self, origins):
        group = self.lookup[origins]
        prob = self.kernel[group[:, None], self.groups[None, :]] / self.den
        prob[group < 0] = 0.
        out = np.zeros((len(origins), self.n))
        out[:, self.ids] = 1. - prob
        observed = group >= 0
        out[np.arange(len(origins))[observed], origins[observed]] = 1.
        return out

    def query_rows(self, values):
        observed = np.isfinite(values)
        out = np.zeros((len(values), self.n))
        logits = gaussian_edge_logits(values[observed, None],
                                      self.levels[self.groups][None, :], self.gamma)
        out[np.ix_(observed, self.ids)] = softmax(logits, axis=1)
        return out

    def query_project(self, values, rewards):
        observed = np.isfinite(values)
        out = np.zeros((len(values), rewards.shape[1]))
        by_group = np.add.reduceat(rewards[self.ids][self.order], self.starts, axis=0)
        logits = gaussian_edge_logits(values[observed, None], self.levels[None, :], self.gamma)
        # Query weights include the multiplicity of each distinct reference value.
        probs = softmax(logits + np.log(self.counts)[None, :], axis=1)
        out[observed] = probs @ (by_group / self.counts[:, None])
        return out
