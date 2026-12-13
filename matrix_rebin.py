"""Rebinning a gamma-gamma matrix with independent X and Y factors (v7.0.1).

The user's request: "an option to rebin the lengths of x and y by user
choice". A matrix indexed [y][x] is rebinned by summing blocks of
fy rows x fx columns: new cell (r, c) holds old rows fy*r .. fy*r + fy - 1
and old columns fx*c .. fx*c + fx - 1. Counts (and a per-cell variance,
matrix_variance) are summed exactly; nothing is interpolated or split.

Channel axes. A bin made of f old bins sits at the centre of the group --
channel_axis.rebinned -- so on a one-bin-per-ADC-channel axis it is
ChannelAxis(offset (f - 1)/2, width f), exactly json_matrix_io's
axis_for_compression, and on an axis that already has a width w (a ROOT
matrix, a compressed JSON, an earlier rebin) it is offset + w (f - 1)/2,
width w f. A peak therefore keeps its ADC channel through any rebin.

A remainder. When a factor does not divide an axis -- a ROOT CoMPASS
matrix has 1023 bins, which no power of two divides -- the last
n mod f bins do not fill a whole new bin. They are LEFT OUT and the counts
in them are reported, never folded into a short last bin: a short bin
would hold fewer channels than its neighbours and sit off the axis the
others share. Step 5 of Sort List-Mode never meets this case: it only
offers factors that divide the ADC's channel count.
"""

import numpy as np

from channel_axis import rebinned

#: The factors offered, per axis: powers of two from x1 to x64.
FACTORS = (1, 2, 4, 8, 16, 32, 64)

#: Output rows summed per pass over a dense matrix, so a 16384 x 16384
#: source is never copied whole (a trim or a dtype change would be 2 GiB).
_BAND_ROWS = 256


class RebinError(ValueError):
    """A factor that cannot be used, with a message meant for the user."""


def check_factor(factor, name="factor"):
    if isinstance(factor, bool) or not isinstance(factor, (int, np.integer)) or factor < 1:
        raise RebinError(f"The rebin {name} must be a positive whole number, got {factor!r}.")
    return int(factor)


def dividing_factors(n, factors=FACTORS):
    """The factors of `factors` that divide an axis of n bins exactly."""
    n = int(n)
    return [f for f in factors if n % f == 0]


def usable_factors(n, factors=FACTORS):
    """The factors of `factors` that leave at least one whole bin of an
    axis of n bins (a remainder is allowed; see the module docstring)."""
    n = int(n)
    return [f for f in factors if f <= n]


def rebinned_shape(shape, fx, fy):
    """(ny', nx') = (ny // fy, nx // fx), whole new bins only."""
    ny, nx = (int(v) for v in shape)
    return ny // int(fy), nx // int(fx)


def rebinned_axis(axis, factor):
    """The ChannelAxis of an axis after summing `factor` bins into one;
    `axis` unchanged (None stays None) for a factor of 1."""
    if int(factor) == 1:
        return axis
    return rebinned(axis, int(factor))


def check_factors(shape, fx, fy):
    """Validate (fx, fy) for a [y][x] matrix of `shape`; raise RebinError
    with the reason. Both 1 (nothing to do) and a factor larger than its
    axis (no whole bin left) are refused."""
    fx = check_factor(fx, "X factor")
    fy = check_factor(fy, "Y factor")
    ny, nx = (int(v) for v in shape)
    if fx == 1 and fy == 1:
        raise RebinError("Both factors are ×1, so there is nothing to rebin.")
    if fx > nx:
        raise RebinError(f"The X factor ×{fx} is larger than the X axis ({nx} bins).")
    if fy > ny:
        raise RebinError(f"The Y factor ×{fy} is larger than the Y axis ({ny} bins).")
    return fx, fy


def rebin_singles(counts, factor):
    """A 1-D spectrum rebinned by summing every `factor` bins (7.4.1): exact
    block sums, the same as the matrix's. The factors Sort List-Mode offers
    all divide the ADC's channel count, so a length that `factor` does not
    divide is a mistake and raises rather than dropping counts. Its axis is
    channel_axis.rebinned(None, factor)."""
    factor = check_factor(factor)
    counts = np.asarray(counts)
    if counts.ndim != 1 or counts.size % factor:
        raise RebinError(f"A spectrum of {counts.size} bins cannot be "
                         f"rebinned by {factor}: {factor} does not divide it.")
    return counts.reshape(-1, factor).sum(axis=1, dtype=counts.dtype)


def rebin_dense(matrix, fx, fy, progress=None):
    """(rebinned [y][x] array, counts left out in the remainder).

    Integer input stays int64; anything else becomes float64. The
    remainder rows/columns (see the module docstring) are not summed; the
    returned total is what they held (a float for a float matrix). Works a
    band of output rows at a time; `progress(done, total)` is called per
    band."""
    m = np.asarray(matrix)
    if m.ndim != 2:
        raise RebinError(f"A matrix must be 2-D (got {m.ndim}-D).")
    fx, fy = int(fx), int(fy)
    ny, nx = m.shape
    cy, cx = rebinned_shape(m.shape, fx, fy)
    if cy < 1 or cx < 1:
        raise RebinError("The factors leave no whole bin.")
    dtype = np.int64 if m.dtype.kind in "iub" else np.float64
    out = np.empty((cy, cx), dtype=dtype)
    for r0 in range(0, cy, _BAND_ROWS):
        r1 = min(cy, r0 + _BAND_ROWS)
        band = m[r0 * fy:r1 * fy, :cx * fx].astype(dtype, copy=False)
        out[r0:r1] = band.reshape(r1 - r0, fy, cx, fx).sum(axis=(1, 3))
        if progress is not None:
            progress(r1, cy)
    left_out = 0
    if cy * fy < ny:
        left_out += m[cy * fy:, :].astype(dtype, copy=False).sum()
    if cx * fx < nx:
        left_out += m[:cy * fy, cx * fx:].astype(dtype, copy=False).sum()
    return out, (int(left_out) if dtype == np.int64 else float(left_out))


def rebin_sparse(shape, flat, values, fx, fy, exact=True):
    """The sparse triple (shape, flat_indices, values) of a [y][x] matrix
    rebinned by (fx, fy), as ((ny', nx'), sorted unique flat indices,
    summed values, left out).

    exact=True refuses factors that do not divide the shape (step 5's
    case, where only dividing factors are offered); exact=False leaves the
    remainder out and returns what it held. Never builds the dense
    matrix. Cells that sum to exactly zero are dropped."""
    ny, nx = (int(v) for v in shape)
    fx, fy = int(fx), int(fy)
    if exact and (ny % fy or nx % fx):
        raise RebinError(
            f"×{fx} on X and ×{fy} on Y do not divide the {nx} × {ny} matrix.")
    cy, cx = rebinned_shape(shape, fx, fy)
    flat = np.asarray(flat, dtype=np.int64)
    values = np.asarray(values)
    rows, cols = flat // nx, flat % nx
    r, c = rows // fy, cols // fx
    inside = (r < cy) & (c < cx)
    left_out = values[~inside].sum() if len(values) else 0
    target = r[inside] * cx + c[inside]
    v = values[inside]
    if len(target) == 0:
        empty = np.zeros(0, dtype=np.int64)
        return (cy, cx), empty, np.zeros(0, dtype=values.dtype), left_out
    uniq, inv = np.unique(target, return_inverse=True)
    if values.dtype.kind in "iu":
        summed = np.zeros(len(uniq), dtype=np.int64)
        np.add.at(summed, inv, v.astype(np.int64))
    else:
        summed = np.bincount(inv, weights=v.astype(np.float64), minlength=len(uniq))
    keep = summed != 0
    return (cy, cx), uniq[keep], summed[keep], left_out


def binning_suffix(fx, fy):
    """The file-name tag of a binning: '' for x1/x1, '_x<f>' for equal
    factors (the dense JSON's established '_x16'), '_x<fx>y<fy>' else."""
    fx, fy = int(fx), int(fy)
    if fx == fy == 1:
        return ""
    if fx == fy:
        return f"_x{fx}"
    return f"_x{fx}y{fy}"


def binning_text(fx, fy):
    """'×4' for equal factors, '×2 on X, ×4 on Y' otherwise."""
    fx, fy = int(fx), int(fy)
    if fx == fy:
        return f"×{fx}"
    return f"×{fx} on X, ×{fy} on Y"
