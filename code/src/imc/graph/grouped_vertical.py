"""Implicit complete discrete-metric kernel, with no quadratic edge storage."""
from __future__ import annotations

import numpy as np


class GroupedVertical:
    def __init__(self, values, gamma):
        self.values = np.asarray(values, dtype=float)
        self.ids = np.flatnonzero(np.isfinite(self.values))
        self.n = len(self.values)
        self.levels, groups = np.unique(self.values[self.ids], return_inverse=True)
        self.groups = groups
        self.order = np.argsort(groups, kind="stable")
        self.starts = np.r_[0, np.cumsum(np.bincount(groups))[:-1]]
        self.counts = np.bincount(groups)
        self.cross = float(np.exp(-gamma))
        # Gamma is deliberately modest. Very small cross weights would require
        # a separate log-domain origin-removal fallback.
        if self.cross < 1e-4:
            raise ValueError("grouped categorical gamma exceeds stable range")
        self.den = self.cross*(len(self.ids)-self.counts[groups])+self.counts[groups]-1
        self.lookup = np.full(self.n, -1, dtype=int)
        self.lookup[self.ids] = groups
        self.full_den = np.ones(self.n)
        self.full_den[self.ids] = self.den

    def raw(self, values):
        """Apply symmetric unnormalized weights, excluding self and missing."""
        x = values[:, self.ids]
        by_group = np.add.reduceat(x[:, self.order], self.starts, axis=1)
        # Within-group sum excluding self + cross-category group sums.
        group = by_group[:, self.groups]
        other = x.sum(axis=1, keepdims=True)-group
        out = np.zeros_like(values)
        out[:, self.ids] = (group-x)+self.cross*other
        return out

    def apply(self, values, *, adjoint=False):
        if adjoint:
            return self.raw(values)/self.full_den
        out = self.raw(values/self.full_den)
        return np.maximum(out,0.) if np.all(values>=0) else out

    def rows(self, origins):
        origin_group = self.lookup[origins]
        out = np.zeros((len(origins), self.n))
        out[:, self.ids] = np.where(origin_group[:, None]==self.groups[None,:],1.,self.cross)
        out[np.arange(len(origins)), origins] = 0.
        out[origin_group < 0] = 0.
        out /= self.full_den[origins,None]
        return out

    def origin_normalizers(self, origins):
        # Matrix of retained row mass for each origin; origin itself has
        # no self edge, and missing origins have no edge to remove.
        result = np.zeros((len(origins), self.n))
        group = self.lookup[origins]
        prob = np.where(group[:,None]==self.groups[None,:],1.,self.cross)/self.den
        prob[group < 0] = 0.
        result[:,self.ids] = 1.-prob
        observed = group >= 0
        result[np.arange(len(origins))[observed], origins[observed]] = 1.
        return result

    def query_rows(self, values):
        q = np.asarray(values)
        out = np.zeros((len(q),self.n))
        observed = np.isfinite(q)
        raw = np.where(q[observed,None] == self.levels[self.groups][None,:],1.,self.cross)
        out[np.ix_(observed,self.ids)] = raw/raw.sum(axis=1,keepdims=True)
        return out

    def query_project(self, values, rewards):
        """Project query initial vertical laws onto arbitrary state rewards."""
        q = np.asarray(values)
        r = rewards[self.ids]
        by_group = np.add.reduceat(r[self.order], self.starts, axis=0)
        total = r.sum(axis=0)
        out = np.zeros((len(q),rewards.shape[1]))
        observed = np.flatnonzero(np.isfinite(q))
        ids = np.searchsorted(self.levels,q[observed])
        clipped = np.minimum(ids,len(self.levels)-1)
        known = (ids<len(self.levels)) & (self.levels[clipped]==q[observed])
        out[observed] = total/len(r)
        ix, g = observed[known], ids[known]
        den = self.counts[g]+self.cross*(len(r)-self.counts[g])
        out[ix] = (by_group[g]+self.cross*(total-by_group[g]))/den[:,None]
        return out
