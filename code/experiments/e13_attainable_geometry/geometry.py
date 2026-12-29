"""Fixed-middle attainable simplex geometry and linear-program certificates."""
from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.optimize import linprog

from imc.metrics import class_centers
from imc.metrics.geometry import class_means
from imc.policy import SharedPolicy


class ForcedStart:
    """One exact simplex vertex with the unchanged uniform middle policy."""

    def __init__(self, feature, d):
        self.feature = feature
        self.middle = SharedPolicy.uniform(d)

    def start(self, available):
        if not available.all():
            raise ValueError("this complete-data basis requires all features present")
        starts = np.zeros(available.shape)
        starts[:, self.feature] = 1.
        return starts

    def intermediate(self, available):
        return self.middle.intermediate(available)


def attainable_basis(walk, params, batch):
    d = walk.graph.d
    b = np.stack([params.combine(walk.training_steps(
        ForcedStart(a, d), params.horizon, batch_size=batch))
        for a in range(d)], axis=1)
    reference = params.combine(walk.training_steps(
        SharedPolicy.uniform(d), params.horizon, batch_size=batch))
    np.testing.assert_allclose(b.mean(axis=1), reference, atol=1e-11, rtol=0)
    return b, reference


def margin_system(basis, y, centers):
    """Chapter 3 directed KL relative margins, normalized per competitor."""
    k = centers.shape[0]
    if np.any(centers <= 0):
        raise ValueError("relative KL margins require positive centers")
    rivals = np.stack([np.delete(np.arange(k), c) for c in y])
    a = np.log(centers[y, None, :]/centers[rivals])
    normalizer = np.einsum("nrk,nk->nr", a, centers[y])
    if np.any(normalizer <= 1e-12):
        raise ValueError("relative margins require distinct centers")
    q = np.einsum("ndk,nrk->ndr", basis, a/normalizer[..., None])
    np.testing.assert_allclose(
        class_means(q.mean(axis=1), y, k), 1., atol=1e-10, rtol=0)
    return q


def _solve(cost, a_ub, b_ub, a_eq, b_eq):
    fit = linprog(cost, A_ub=a_ub, b_ub=b_ub, A_eq=a_eq, b_eq=b_eq,
                  bounds=[(0, None)]*(len(cost)-1)+[(None, None)], method="highs",
                  options={"primal_feasibility_tolerance": 1e-9,
                           "dual_feasibility_tolerance": 1e-9})
    if not fit.success:
        raise ArithmeticError(f"attainable-margin LP: {fit.message}")
    return fit.x[:-1], float(fit.x[-1])


def individual_optimum(q, atol):
    """Independent sample optima; no center-conservation constraint."""
    n, d, r = q.shape
    if d == 1:
        return q[:, 0].min(axis=1), np.ones((n, 1))
    scores = np.empty(n)
    p = np.empty((n, d))
    obj = np.r_[np.zeros(d), -1.]
    eq = np.r_[np.ones(d), 0.][None, :]
    for i, qi in enumerate(q):
        p[i], opt = _solve(obj, np.column_stack((-qi.T, np.ones(r))),
                           np.zeros(r), eq, [1.])
        scores[i] = (p[i] @ qi).min()
        if abs(scores[i]-opt) > atol or abs(p[i].sum()-1.) > atol:
            raise ArithmeticError("invalid individual margin certificate")
    return scores, p


def centered_optimum(b, q, y, centers, groups, atol):
    """One simplex row per group; preserve all reference centers exactly.

    groups=all zero: shared start; groups=y: class-specific start;
    groups=arange(n): independently chosen sample starts.
    The LP is a geometric feasibility diagnostic, not a held-out classifier.
    """
    n, d, k = b.shape
    ng = int(groups.max())+1
    r = k-1
    size = ng*d
    cols = groups[:, None]*d+np.arange(d)
    m_rows = np.repeat(np.arange(n*r), d)
    m_cols = np.broadcast_to(cols[:, None, :], (n, r, d)).ravel()
    margins = sparse.coo_matrix((-q.transpose(0, 2, 1).ravel(),
                                  (m_rows, m_cols)), shape=(n*r, size)).tocsr()
    ub = sparse.hstack((margins, np.ones((n*r, 1))), format="csr")

    # Per-group simplex constraints.
    simplex = sparse.kron(sparse.eye(ng), np.ones((1, d)), format="csr")
    # K-1 coordinates suffice because every probability row sums to one.
    rows = np.broadcast_to(y[:, None, None]*r+np.arange(r)[None, None, :],
                           (n, d, r)).ravel()
    ccols = np.broadcast_to(cols[:, :, None], (n, d, r)).ravel()
    counts = np.bincount(y, minlength=k)
    mass = (b[:, :, :r]/counts[y, None, None]).ravel()
    conservation = sparse.coo_matrix((mass, (rows, ccols)),
                                      shape=(k*r, size)).tocsr()
    eq = sparse.vstack((simplex, conservation), format="csr")
    eq = sparse.hstack((eq, sparse.csr_matrix((ng+k*r, 1))), format="csr")
    rhs = np.r_[np.ones(ng), centers[:, :r].ravel()]
    p, opt = _solve(np.r_[np.zeros(size), -1.], ub, np.zeros(n*r), eq, rhs)
    p = p.reshape(ng, d)[groups]
    representation = np.einsum("nd,ndk->nk", p, b)
    actual = float(np.einsum("nd,ndr->nr", p, q).min())
    error = float(np.max(np.abs(class_centers(representation, y)-centers)))
    if (error > atol or abs(actual-opt) > atol or p.min() < -atol
            or np.max(np.abs(p.sum(axis=1)-1)) > atol):
        raise ArithmeticError("invalid center-preserving LP certificate")
    return actual, p, representation, error


def rank(matrix, atol):
    return int(np.count_nonzero(np.linalg.svd(matrix, compute_uv=False) > atol))


def capacity(b, y, atol):
    """Ranks in simplex coordinates; r_Y-r_V is center-preserving image dimension."""
    n, d, k = b.shape
    diff = (b[:, 1:, :-1]-b[:, :1, :-1]).transpose(0, 2, 1)
    j = diff.reshape(n*(k-1), d-1)
    c = class_means(diff, y, k).reshape(k*(k-1), d-1)
    families = []
    def add(name, parameters, ry, rv):
        if rv > ry:
            raise ArithmeticError("center rank exceeds representation rank")
        families.append(dict(family=name, parameters=parameters, rank_Y=ry,
                             rank_V=rv, rank_preserving=ry-rv,
                             kernel_Y=parameters-ry, kernel_V=parameters-rv))
    add("shared", d-1, rank(j, atol), rank(c, atol))
    ry = rv = free_y = free_v = 0
    for label in range(k):
        dc = diff[y == label]
        ry += rank(dc.reshape(-1, d-1), atol) if d > 1 else 0
        rv += rank(dc.mean(axis=0), atol)
        free_y += sum(rank(ds, atol) for ds in dc)
        free_v += rank(dc.transpose(1, 0, 2).reshape(k-1, len(dc)*(d-1)), atol)
    add("class", k*(d-1), ry, rv)
    add("free", n*(d-1), free_y, free_v)

    # Construct one strictly positive common start row from ker J_V.
    p = np.full(d, 1./d)
    if d > 1:
        _, _, vh = np.linalg.svd(c, full_matrices=True)
        z = vh[rank(c, atol):].T
        if z.shape[1]:
            projected = j @ z
            _, s, v = np.linalg.svd(projected, full_matrices=False)
            if s[0] > atol:
                delta = z @ v[0]
                delta = np.r_[-delta.sum(), delta]
                p += (.5*np.min(p[delta < 0]/(-delta[delta < 0])))*delta
    return families, p
