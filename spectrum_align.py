"""Aligning spectra to a peak: put the same line at the same place in
several spectra of one detector whose gain has drifted between runs.

A gain drift scales the whole channel axis by a factor g about channel 0,
so aligning is a re-binning: the content that sat at channel c moves to
g*c. `stretch` does that re-binning.

Why a proportional split. The new bins do not line up with the old ones,
so each old bin's content has to be shared out among the new bins it
overlaps. Sharing it in proportion to the overlap (as if uniform across
the old bin) conserves the total, keeps negative counts of a subtracted
spectrum as they are, and moves a peak's centroid by exactly the factor.
Interpolating the values instead would not conserve counts, and would
turn Poisson data into something with no honest variance.

The variance follows the same split: a fraction f of a bin carries f**2 of
its variance. The new bins that share one old bin are therefore correlated
(they are fractions of the same Poisson sample); that covariance is
neglected, so neighbouring bins' variances add as if independent. For a
stretch near 1 each new bin is mostly one old bin and the error is small.
"""

import math

import numpy as np

from channel_axis import to_channel, to_index
from spectrum_operations import poisson_variance


class AlignError(ValueError):
    """The alignment cannot be done with what was given."""


def stretch(data, variance, axis, g):
    """Re-bin `data` as if the channel axis were scaled by `g` about
    channel 0; returns (new_data, new_variance, lost).

    The scaling is done on the detector CHANNEL (`axis` maps bin index to
    channel, None being the identity), because that is what a gain drift
    scales -- on a coarse axis with a non-zero offset, scaling the bin
    index would not be the same thing. `variance` None means Poisson.

    `lost` is the content that the stretch pushed off either end of the
    spectrum; it is the sum of what fell off, so it is negative if the
    spectrum had negative counts there. new_data.sum() + lost equals
    data.sum().
    """
    g = float(g)
    if not (math.isfinite(g) and g > 0.0):
        raise AlignError(f"stretch factor must be finite and positive, got {g!r}")
    data = np.asarray(data, dtype=float)
    var = poisson_variance(data) if variance is None else np.asarray(variance, dtype=float)
    if abs(g - 1.0) <= 1e-9:
        return data.copy(), var.copy(), 0.0

    n = data.size
    edges = np.arange(n + 1, dtype=float) - 0.5
    new_edges = to_index(axis, g * to_channel(axis, edges))
    lo, hi = new_edges[:-1], new_edges[1:]
    span = hi - lo
    first = np.floor(lo + 0.5)          # first new bin each old bin reaches

    new_data = np.zeros(n)
    new_var = np.zeros(n)
    lost = 0.0
    # An old bin spans g new bins, so it reaches at most ceil(g) + 1 of
    # them; one more offset is slack against rounding at the edges.
    for k in range(int(math.ceil(g)) + 2):
        j = first + k
        overlap = np.clip(np.minimum(hi, j + 0.5) - np.maximum(lo, j - 0.5), 0.0, None)
        f = overlap / span
        inside = (j >= 0) & (j < n)
        idx = j[inside].astype(int)
        new_data += np.bincount(idx, weights=(f * data)[inside], minlength=n)
        new_var += np.bincount(idx, weights=(f * f * var)[inside], minlength=n)
        lost += float(np.sum((f * data)[~inside]))
    return new_data, new_var, lost
