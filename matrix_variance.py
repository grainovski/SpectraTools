"""A per-cell variance matrix carried beside a gamma-gamma matrix (v7.0.1).

Why. A random-subtracted matrix S = P - w R (Sort List-Mode γγ Data) is
not Poisson: each cell's variance is

    Var(S) = P + w² R

which is larger than |S| wherever there are randoms, and positive where S
is zero or negative. Before 7.0.1 the panel took the counts as the
variance, clamped at zero -- right for raw counts, too small for every
subtracted cell. Now the sort keeps Var exactly, files store it, and the
panel's projections and cuts use it.

How it is held. At the digitizer's 16384 x 16384 a dense float64
variance is another 2 GiB beside the 2 GiB matrix, while Var has exactly
the cells of P and R -- a few 10**5 to 10**7 of 2.7 * 10**8. So a sparse
variance is held as a scipy CSR array (8 bytes per value, 4 per column
index, one row pointer per row) and only a variance that is mostly
non-zero (a compressed matrix, say) is held dense. `CellVariance` hides
which; everything reads it through line_sums / projection / diagonal.

What is NOT here: the counts. The matrix itself stays a dense numpy array
in the panel exactly as before; this is only its companion.
"""

import numpy as np


def _sp():
    """scipy.sparse, imported on first use: the app keeps scipy out of its
    start-up (main_window warms it up behind the window)."""
    from scipy import sparse
    return sparse

#: A sparse variance is kept sparse while its CSR form is at most this
#: fraction of the dense array's bytes; above it, dense is smaller.
SPARSE_MAX_FRACTION = 0.5

# CSR bytes per stored cell: float64 value + int32 column index (int64
# when the cell count needs it), and the COO arrays alive while it is
# built. Used for estimates made before the CSR exists.
_SPARSE_BUILD_BYTES_PER_CELL = 32


def _keep_sparse(shape, nnz):
    ny, nx = (int(v) for v in shape)
    return 12 * int(nnz) + 8 * (ny + 1) <= SPARSE_MAX_FRACTION * 8 * ny * nx


def estimate_bytes(shape, nnz):
    """Peak bytes of building a CellVariance of `shape` with `nnz` stored
    cells (from_sparse), for memory checks made before it exists."""
    ny, nx = (int(v) for v in shape)
    if _keep_sparse(shape, nnz):
        return _SPARSE_BUILD_BYTES_PER_CELL * int(nnz) + 8 * (ny + 1)
    return 8 * ny * nx + 16 * int(nnz)


class CellVariance:
    """The variance of every cell of a [y][x] matrix: a dense float64
    array or a scipy CSR array of the same shape. Values are >= 0."""

    def __init__(self, data):
        if _sp().issparse(data):
            self._data = _sp().csr_array(data, dtype=np.float64)
            self._data.sum_duplicates()
        else:
            arr = np.asarray(data, dtype=np.float64)
            if arr.ndim != 2:
                raise ValueError(f"a variance matrix must be 2-D (got {arr.ndim}-D)")
            self._data = arr
        self.shape = tuple(int(v) for v in self._data.shape)

    # ---------------------------------------------------------- building
    @classmethod
    def from_sparse(cls, shape, flat, values):
        """From the sparse triple (shape, flat [y][x] indices, values);
        duplicates summed. Kept sparse unless dense is smaller."""
        ny, nx = (int(v) for v in shape)
        flat = np.asarray(flat, dtype=np.int64)
        values = np.asarray(values, dtype=np.float64)
        _check_values(values)
        if _keep_sparse((ny, nx), len(flat)):
            coo = _sp().coo_array((values, (flat // nx, flat % nx)), shape=(ny, nx))
            return cls(coo.tocsr())
        dense = np.zeros(ny * nx, dtype=np.float64)
        np.add.at(dense, flat, values)
        return cls(dense.reshape(ny, nx))

    @classmethod
    def from_dense(cls, array):
        arr = np.asarray(array, dtype=np.float64)
        _check_values(arr)
        return cls(arr)

    # ---------------------------------------------------------- reading
    @property
    def is_sparse(self):
        return _sp().issparse(self._data)

    @property
    def nnz(self):
        return int(self._data.nnz) if self.is_sparse else int(np.count_nonzero(self._data))

    def to_dense(self):
        return self._data.toarray() if self.is_sparse else np.array(self._data)

    def dense_array(self):
        """The dense array without a copy when it is held dense -- this
        object's own array, so for reading only."""
        return self._data.toarray() if self.is_sparse else self._data

    def to_sparse_triple(self):
        """(shape, sorted flat indices, values) of the non-zero cells."""
        ny, nx = self.shape
        if self.is_sparse:
            coo = self._data.tocoo()
            flat = coo.row.astype(np.int64) * nx + coo.col.astype(np.int64)
            vals = np.asarray(coo.data, dtype=np.float64)
        else:
            flat = np.flatnonzero(self._data)
            vals = self._data.ravel()[flat]
        # flatnonzero is ascending, and so is a CSR with sorted indices: a
        # stable argsort of strictly increasing indices is the identity,
        # so it is skipped (an O(n) check against an O(n log n) sort).
        if flat.size > 1 and not np.all(flat[1:] > flat[:-1]):
            order = np.argsort(flat, kind="stable")
            flat, vals = flat[order], vals[order]
        keep = vals != 0
        return (ny, nx), flat[keep], vals[keep]

    def diagonal(self):
        return np.asarray(self._data.diagonal(), dtype=np.float64)

    def projection(self, axis):
        """axis='x': summed over rows, indexed by X (like compute_projection);
        axis='y': summed over columns, indexed by Y."""
        if axis not in ("x", "y"):
            raise ValueError(f"axis must be 'x' or 'y', got {axis!r}")
        return np.asarray(self._data.sum(axis=0 if axis == "x" else 1),
                          dtype=np.float64).ravel()

    def line_sums(self, axis, merged):
        """Sum over the gated lines `merged` (inclusive index ranges along
        the axis gated ON), as matrix_cut._sum_and_lines does for counts:
        axis='y' sums rows, giving a spectrum of X; axis='x' sums columns,
        giving a spectrum of Y."""
        size = self.shape[1] if axis == "y" else self.shape[0]
        total = np.zeros(size, dtype=np.float64)
        for lo, hi in merged:
            if axis == "y":
                part = self._data[lo:hi + 1, :].sum(axis=0)
            else:
                part = self._data[:, lo:hi + 1].sum(axis=1)
            total += np.asarray(part, dtype=np.float64).ravel()
        return total

    # ---------------------------------------------------------- deriving
    def folded(self):
        """V + Vᵀ: the variance of S = M + Mᵀ cell by cell, for i != j.
        The diagonal comes out 2 V_ii, as S's diagonal is 2 M_ii; the
        missing 2 V_ii (Var(2 M_ii) = 4 V_ii) is added where a cut or a
        projection includes the cell, exactly as matrix_cut does for the
        counts' doubled diagonal -- see matrix_cut._diagonal_extra."""
        if self.shape[0] != self.shape[1]:
            raise ValueError("only a square variance matrix can be folded")
        if self.is_sparse:
            return CellVariance((self._data + self._data.T).tocsr())
        return CellVariance(self._data + self._data.T)

    def rebinned(self, fx, fy):
        """Summed over fy x fx blocks, as matrix_rebin does for the counts,
        with the same remainder left out. Returns a new CellVariance."""
        from matrix_rebin import rebin_dense, rebin_sparse

        if self.is_sparse:
            shape, flat, vals = self.to_sparse_triple()
            new_shape, idx, summed, _left = rebin_sparse(shape, flat, vals, fx, fy,
                                                         exact=False)
            return CellVariance.from_sparse(new_shape, idx, summed)
        out, _left = rebin_dense(self._data, fx, fy)
        return CellVariance(out)


def variance_problem(values):
    """What makes `values` unusable as variances: "not finite", "negative"
    (checked in that order) or None. The one check behind every variance
    the app takes in -- here, and json_matrix_io's writer and reader --
    each of which words its own message."""
    if values.size and not np.all(np.isfinite(values)):
        return "not finite"
    if values.size and np.any(values < 0):
        return "negative"
    return None


def _check_values(values):
    problem = variance_problem(values)
    if problem == "not finite":
        raise ValueError("variance values must be finite")
    if problem == "negative":
        raise ValueError("variance values must not be negative")


def as_cell_variance(value, shape=None):
    """A CellVariance from a CellVariance, a dense array or a scipy sparse
    matrix; checked against `shape` when given."""
    cv = value if isinstance(value, CellVariance) else (
        CellVariance(value) if _sp().issparse(value) else CellVariance.from_dense(value))
    if shape is not None and tuple(cv.shape) != tuple(int(v) for v in shape):
        raise ValueError(
            f"the variance matrix is {cv.shape[1]} x {cv.shape[0]} but the "
            f"matrix is {shape[1]} x {shape[0]} (X x Y)")
    return cv
