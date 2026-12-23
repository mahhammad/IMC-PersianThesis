"""Packed rank-band blocks for exact multiplication of a sparse feature kernel."""
from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix


class BandedVertical:
    """Apply the existing CSR matrix via local dense BLAS blocks.

    Rows/columns are ordered by feature rank. Only a narrow band and the
    two closing-cycle entries are stored; internal padded zeros do not
    alter the graph or its weights. No global dense matrix is formed.
    """

    def __init__(self, weights: csr_matrix, ids: np.ndarray, radius: int, block_size: int):
        self.ids = ids.copy()
        self.ids.setflags(write=False)
        self.n = weights.shape[0]
        self.m = len(ids)
        ordered = weights[ids][:, ids]
        self.blocks = []
        closing = radius < self.m - 1
        self.wrap = ((float(ordered[-1, 0]), float(ordered[0, -1]))
                     if closing else (0., 0.))
        for start in range(0, self.m, block_size):
            stop = min(start + block_size, self.m)
            lo, hi = max(0, start - radius), min(self.m, stop + radius)
            a = ordered[lo:hi, start:stop].toarray()
            if closing:
                if start == 0 and hi == self.m:
                    a[-1, 0] = 0.
                if stop == self.m and lo == 0:
                    a[0, -1] = 0.
            a.setflags(write=False)
            self.blocks.append((start, stop, lo, hi, a))

    def apply(self, values: np.ndarray, *, adjoint: bool = False) -> np.ndarray:
        """values are batch x reference; apply W or W^T as row operators."""
        x = np.ascontiguousarray(values[:, self.ids])
        y = np.zeros_like(x)
        if adjoint:
            for start, stop, lo, hi, a in self.blocks:
                y[:, lo:hi] += x[:, start:stop] @ a.T
            y[:, -1] += x[:, 0] * self.wrap[0]
            y[:, 0] += x[:, -1] * self.wrap[1]
        else:
            for start, stop, lo, hi, a in self.blocks:
                y[:, start:stop] = x[:, lo:hi] @ a
            y[:, 0] += x[:, -1] * self.wrap[0]
            y[:, -1] += x[:, 0] * self.wrap[1]
        out = np.zeros_like(values)
        out[:, self.ids] = y
        return out
