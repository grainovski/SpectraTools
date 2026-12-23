"""Aligning spectra to a peak: put the same line at the same place in
several spectra of one detector whose gain has drifted between runs.

A drift is a gain and an offset: it maps the detector channel c to
a + b*c; a gain that is not linear adds a curvature term, a + b*c + d*c**2,
which `quadratic_map` fits from four regions. Aligning is a re-binning: the
content that sat at channel c moves to its mapped position. `affine_rebin`
does that re-binning for the straight line and `poly_rebin` for the
quadratic; the one-point align is the case a = 0 (a pure gain factor g = b
about channel 0), which is what `stretch` is.

Why a proportional split. The new bins do not line up with the old ones,
so each old bin's content has to be shared out among the new bins it
overlaps. Sharing it in proportion to the overlap (as if uniform across
the old bin) conserves the total, keeps negative counts of a subtracted
spectrum as they are, and moves a peak's centroid by the factor up to the
bin-sampling error, negligible for lines many bins wide.
Interpolating the values instead would not conserve counts, and would
turn Poisson data into something with no honest variance.

The variance follows the same split LINEARLY: a fraction f of a bin
carries f of its variance (var_new_j = sum_i f_ij * var_i). The new bins
that share one old bin are correlated (they are fractions of the same
Poisson sample), and the fits treat bins as independent. Giving each
fraction f**2 of the variance would be right for one bin alone but drops
the covariance, so sums and fitted areas over several bins come out about
a third too low -- at ANY g, because across a 16k spectrum the edge
fractions are spread over [0, 1) even at g = 1.001. The linear split keeps
a Poisson spectrum Poisson (variance ~= counts), so sums and areas carry
the right uncertainty; the price is that single-bin variances, and so the
per-bin fit weights, are somewhat too large.
"""

import math
from dataclasses import dataclass

import numpy as np

from channel_axis import to_channel, to_index
from peak_fit import channel_indices
from spectrum_operations import poisson_variance, regridded_floor

#: The gain change that can still be a drift of one detector: Align Spectra,
#: list-mode gain-shift tracking and re-anchoring all doubt more than this.
DRIFT_BAND = (0.8, 1.25)

SEARCH_HALF_WIDTH_FWHM = 3.0     # without a window: +-3 FWHM about the mark
# A fit that does not describe the peak it was seeded on would stretch a
# spectrum by a wrong factor (audit 7.4.2 A1: a LaBr bump fitted 0.75 found
# FWHM off and 2.6x as wide moved g by 1.1%). Good lines fit within
# 0.15 found FWHM of the found channel and 0.9-1.4x its width.
RUNAWAY_WIDTH_RATIO = 2.0        # a fit wider than this x the found FWHM is a runaway
NARROW_WIDTH_RATIO = 0.5         # ... or narrower than this x the found FWHM
CENTROID_SHIFT_FWHM = 0.5        # ... or this many found FWHM from the found channel
# peak_search measures a found FWHM on a 9-channel Savitzky-Golay smoothed
# spectrum, so below about 10 channels the width it reports is set by the
# smoothing: a line of true FWHM 1.5-3 channels is found ~5 wide, and its
# (right) fit is 0.3-0.6x that. The narrow test is made only above this.
NARROW_CHECK_MIN_FOUND_FWHM = 10.0
# A marked region fitted with no marked background reads it from this
# fraction of the region's width just outside each edge, at least
# REGION_BG_MIN_BINS bins, and refuses with fewer than REGION_BG_MIN_ROOM
# bins left on a side after clipping to the spectrum (audit 7.4.2 A2).
REGION_BG_FRACTION = 0.15
REGION_BG_MIN_BINS = 3
REGION_BG_MIN_ROOM = 2


class AlignError(ValueError):
    """The alignment cannot be done with what was given."""


def poly_rebin(data, variance, axis, coeffs):
    """Re-bin `data` as if the detector channel x were moved to
    a + b*x (`coeffs` = (a, b)) or a + b*x + c*x**2 (`coeffs` = (a, b, c));
    returns (new_data, new_variance, lost).

    The map is made on the detector CHANNEL (`axis` maps bin index to
    channel, None being the identity), because that is what a drift
    changes -- on a coarse axis with a non-zero offset, mapping the bin
    index would not be the same thing. The coefficients are in detector
    channels and finite. The map must be strictly increasing over the
    whole channel range of the spectrum, [to_channel(axis, -0.5),
    to_channel(axis, n - 0.5)]; otherwise AlignError ("turns back").
    `variance` None means Poisson.

    `lost` is the content that the map pushed off either end of the
    spectrum; it is the sum of what fell off, so it is negative if the
    spectrum had negative counts there. new_data.sum() + lost equals
    data.sum().
    """
    coeffs = tuple(float(v) for v in coeffs)
    if len(coeffs) not in (2, 3):
        raise AlignError(f"expected 2 or 3 map coefficients, got {len(coeffs)}")
    if not all(math.isfinite(v) for v in coeffs):
        if not math.isfinite(coeffs[0]):
            raise AlignError(f"offset must be finite, got {coeffs[0]!r}")
        raise AlignError(f"map coefficients must be finite, got {coeffs!r}")
    a, b = coeffs[0], coeffs[1]
    c = coeffs[2] if len(coeffs) == 3 else 0.0
    data = np.asarray(data, dtype=float)
    n = data.size
    if c == 0.0:
        if not b > 0.0:
            raise AlignError(f"stretch factor must be finite and positive, got {b!r}")
    else:
        x_lo = float(to_channel(axis, -0.5))
        x_hi = float(to_channel(axis, n - 0.5))
        if not (b + 2.0 * c * x_lo > 0.0 and b + 2.0 * c * x_hi > 0.0):
            raise AlignError(
                f"the map {a:g} + {b:g}*x + {c:g}*x^2 turns back (is not strictly "
                f"increasing) within channels {x_lo:g}..{x_hi:g}")
    var = poisson_variance(data) if variance is None else np.asarray(variance, dtype=float)
    if var.shape != data.shape:
        raise AlignError("variance does not match the counts")
    if c == 0.0 and abs(b - 1.0) <= 1e-9 and abs(a) <= 1e-9:
        return data.copy(), var.copy(), 0.0

    edges = np.arange(n + 1, dtype=float) - 0.5
    x = to_channel(axis, edges)
    mapped = a + b * x if c == 0.0 else a + b * x + c * x * x
    new_edges = to_index(axis, mapped)
    lo, hi = new_edges[:-1], new_edges[1:]
    span = hi - lo
    first = np.floor(lo + 0.5)          # first new bin each old bin reaches

    new_data = np.zeros(n)
    new_var = np.zeros(n)
    lost = 0.0
    # An old bin spans at most max(span) new bins, so it reaches at most
    # ceil(max span) + 1 of them; one more offset is slack against
    # rounding at the edges.
    for k in range(int(math.ceil(float(np.max(span)))) + 2 if n else 0):
        j = first + k
        overlap = np.clip(np.minimum(hi, j + 0.5) - np.maximum(lo, j - 0.5), 0.0, None)
        f = overlap / span
        inside = (j >= 0) & (j < n)
        idx = j[inside].astype(int)
        new_data += np.bincount(idx, weights=(f * data)[inside], minlength=n)
        new_var += np.bincount(idx, weights=(f * var)[inside], minlength=n)
        lost += float(np.sum((f * data)[~inside]))
    return new_data, new_var, lost


def poly_floor(floor, axis, coeffs):
    """The variance floor of a re-binned spectrum: unchanged, or for one
    value per channel the mean over the old bins each new bin was made
    from, weighted as `poly_rebin` shares their counts."""
    return regridded_floor(floor, lambda values: poly_rebin(values, values, axis, coeffs)[0])


def affine_rebin(data, variance, axis, a, b):
    """The straight-line map a + b*c of the detector channel: `poly_rebin`
    with (a, b), bit for bit what 7.4.4 did."""
    return poly_rebin(data, variance, axis, (a, b))


def affine_floor(floor, axis, a, b):
    """The variance floor of a re-binned spectrum, see `poly_floor`."""
    return poly_floor(floor, axis, (a, b))


def stretch(data, variance, axis, g):
    """Re-bin `data` as if the channel axis were scaled by `g` about
    channel 0: the affine re-binning with offset a = 0."""
    return affine_rebin(data, variance, axis, 0.0, g)


def stretched_floor(floor, axis, g):
    """The variance floor of a stretched spectrum (offset a = 0)."""
    return affine_floor(floor, axis, 0.0, g)


@dataclass(frozen=True)
class Line:
    """A fitted line, in the spectrum's BINS.

    `others` counts the other found peaks that were also candidates (in
    the window, or near enough the mark): non-zero means the nearest was
    taken from two or more, which the caller may want to point out."""
    centroid: float
    fwhm: float
    others: int = 0
    centroid_err: float = math.nan


def find_line(counts, variance, near, window=None, *, fit_region=False,
              background=None, variance_floor=1.0):
    """Fit the line nearest `near` (a bin position) and return it.

    The whole spectrum is searched once. Candidates are the found peaks
    inside `window` (bins, inclusive) or, with no window, within
    SEARCH_HALF_WIDTH_FWHM of their own found FWHM of `near`; the nearest
    to `near` is fitted, with peak_search's automatic fit and background
    windows (peak_search.fit_one).

    `fit_region` (needs a window): fit the line over the window itself
    instead -- what the user marked -- seeded on the found peak nearest
    `near` in it, or on the window's highest bin when none is found. The
    background is read from `background`, a pair of (lo, hi) bin regions,
    when given; otherwise from REGION_BG_FRACTION of the window's width
    (at least REGION_BG_MIN_BINS bins) just outside each edge, clipped to
    the spectrum (see _region_markers).

    `variance_floor` is the spectrum's own (spectrum.variance_floor),
    passed to the peak search and the fit, with `variance`. Raises
    AlignError if there is no line, no background can be read, the fit
    fails, the fit does not describe the peak it was seeded on (see
    CENTROID_SHIFT_FWHM, RUNAWAY_WIDTH_RATIO, NARROW_WIDTH_RATIO), or the
    fitted centroid left the search range.
    """
    # Imported here, not at the top: it pulls in scipy, which the main
    # window must not load before it appears (tests/test_startup_imports.py).
    import peak_search

    counts = np.asarray(counts, dtype=float)
    if fit_region and window is None:
        raise AlignError("a region fit needs a region")
    # The search is told the spectrum's variance too, so a scaled spectrum
    # finds the lines its raw counts do (audit 7.4.2, A5).
    found = peak_search.search(counts, variance=variance, variance_floor=variance_floor)
    if window is not None:
        lo, hi = window
        cands = [p for p in found if lo <= p.channel <= hi]
    else:
        cands = [p for p in found
                 if abs(p.channel - near) <= SEARCH_HALF_WIDTH_FWHM * p.fwhm]
    x = channel_indices(counts.size)
    if fit_region:
        peak = (min(cands, key=lambda p: abs(p.channel - near)) if cands
                else _highest_bin_peak(counts, window))
        markers = _region_markers(counts.size, window, background, peak.channel)
        result, _reason = peak_search.fit_markers(x, counts, markers, variance,
                                                  variance_floor)
    else:
        if not cands:
            raise AlignError("no peak in the search window")
        peak = min(cands, key=lambda p: abs(p.channel - near))
        result, _reason = peak_search.fit_one(x, counts, peak, found, variance,
                                              variance_floor)
        if result is None and _reason == "skipped":
            raise AlignError("no background beside the peak")
    if result is None or not result.peaks:
        raise AlignError("fit failed")
    one = result.peaks[0]
    centroid, fwhm = float(one.position), float(one.fwhm)
    if not (math.isfinite(centroid) and math.isfinite(fwhm)):
        raise AlignError("fit failed")
    if not (one.area > 0.0):
        raise AlignError("fit failed")
    # A runaway fit (far from, or far wider or narrower than, the peak it
    # was seeded on) would stretch a spectrum by a wrong factor.
    too_narrow = (peak.fwhm > NARROW_CHECK_MIN_FOUND_FWHM
                  and fwhm < NARROW_WIDTH_RATIO * peak.fwhm)
    if (abs(centroid - peak.channel) > CENTROID_SHIFT_FWHM * peak.fwhm
            or fwhm > RUNAWAY_WIDTH_RATIO * peak.fwhm or too_narrow):
        raise AlignError("fit does not describe the peak")
    if window is not None:
        inside = window[0] <= centroid <= window[1]
    else:
        inside = abs(centroid - near) <= SEARCH_HALF_WIDTH_FWHM * peak.fwhm
    if not inside:
        raise AlignError("fitted centroid outside the search window")
    centroid_err = float(getattr(one, "position_err", math.nan))
    return Line(centroid, fwhm, others=max(len(cands) - 1, 0),
                centroid_err=centroid_err)


def _region_markers(n, window, background, position):
    """(bg_left, bg_right, fit_region, [position]) for fitting a marked
    region of a spectrum of `n` bins. With `background` (two (lo, hi) bin
    regions, either order) those are used as given. Otherwise k =
    max(REGION_BG_MIN_BINS, round(REGION_BG_FRACTION * width)) bins
    just outside each edge of the window, clipped to the spectrum; with
    fewer than REGION_BG_MIN_ROOM bins left on a side, AlignError -- a
    background read from almost nothing would tilt the fit."""
    lo, hi = float(window[0]), float(window[1])
    if background is not None:
        left, right = sorted((tuple(map(float, r)) for r in background),
                             key=lambda r: r[0] + r[1])
        return left, right, (lo, hi), [position]
    first = max(int(math.ceil(lo)), 0)
    last = min(int(math.floor(hi)), n - 1)
    k = max(REGION_BG_MIN_BINS, int(round(REGION_BG_FRACTION * (last - first + 1))))
    left = (max(first - k, 0), first - 1)
    right = (last + 1, min(last + k, n - 1))
    if min(left[1] - left[0], right[1] - right[0]) + 1 < REGION_BG_MIN_ROOM:
        raise AlignError("no room for a background beside the region")
    return ((float(left[0]), float(left[1])), (float(right[0]), float(right[1])),
            (lo, hi), [position])


def _highest_bin_peak(counts, window):
    """A stand-in found peak for a region with none found in it: the
    region's highest bin, with its width at half height (scipy's
    peak_widths, on the raw counts). Its width is what the fit is checked
    against, as a found peak's would be."""
    from scipy.signal import peak_widths
    import peak_search

    first = max(int(math.ceil(window[0])), 0)
    last = min(int(math.floor(window[1])), counts.size - 1)
    if last < first:
        raise AlignError("no peak in the search window")
    top = first + int(np.argmax(counts[first:last + 1]))
    if top in (first, last) and last > first:
        # The highest bin on the region's edge is a neighbour's flank.
        raise AlignError("no peak in the search window")
    width = float(peak_widths(counts, [top], rel_height=0.5)[0][0])
    if not (math.isfinite(width) and width > 0.0):
        raise AlignError("no peak in the search window")
    return peak_search.FoundPeak(channel=float(top), fwhm=width, prominence=0.0,
                                 significance=0.0, height=float(counts[top]))


def gain_factor(p_ref, p):
    """The stretch that moves a line found at `p` onto `p_ref`."""
    if not p > 0:
        raise AlignError("peak at or below channel 0")
    g = p_ref / p
    if not math.isfinite(g):
        raise AlignError("peak at or below channel 0")
    return g


def gain_factor_with_error(p_ref, err_ref, p, err):
    """(g, g_err): `gain_factor` and its error from the two centroid
    errors, g_err = g * sqrt((err_ref/p_ref)**2 + (err/p)**2). An unknown
    (nan) error gives a nan g_err."""
    g = gain_factor(p_ref, p)
    g_err = g * math.hypot(float(err_ref) / p_ref, float(err) / p)
    return g, g_err


@dataclass(frozen=True)
class LinearMap:
    """x_ref = a + b*x with its errors; chi2_ndf is nan at two points."""
    a: float
    b: float
    a_err: float
    b_err: float
    cov_ab: float
    chi2_ndf: float


def _line_fit(t, y, var):
    """(intercept, slope, covariance) of y = c0 + c1*t with variances
    `var` (None: unweighted, covariance unscaled)."""
    design = np.vander(t, 2, increasing=True)
    w = np.ones_like(t) if var is None else 1.0 / var
    gram = design.T @ (design * w[:, None])
    cov = np.linalg.inv(gram)
    coef = cov @ (design.T @ (w * y))
    return coef[0], coef[1], cov


def linear_map(p_ref, err_ref, p, err):
    """The straight-line map x_ref = a + b*x taking channels `p` onto the
    reference's `p_ref`, fitted to n >= 2 pairs of line positions.

    Each pair's variance is err_ref**2 + b**2 * err**2 (both positions are
    uncertain); b is iterated from an unweighted start until it settles.
    The covariance is the absolute (X^T W X)^-1, multiplied by
    max(1, chi2/ndf) when n > 2 -- inflate-only, as
    calibration._absolute_covariance; at n == 2 there is no chi2 and the
    absolute covariance stands. Solved in scaled channels for conditioning.
    A nan or negative error, or a pair with no variance at all, falls back
    to the unweighted fit with the residual-scaled covariance (nan errors
    at n == 2, chi2_ndf nan). Always linear, never quadratic."""
    try:
        xr = np.asarray(p_ref, dtype=float).ravel()
        er = np.asarray(err_ref, dtype=float).ravel()
        x = np.asarray(p, dtype=float).ravel()
        ex = np.asarray(err, dtype=float).ravel()
    except (TypeError, ValueError):
        raise AlignError("line positions must be numbers")
    n = x.size
    if not (xr.size == er.size == x.size == ex.size):
        raise AlignError("position and error lists differ in length")
    if n < 2:
        raise AlignError("a straight-line map needs at least two lines")
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(xr))):
        raise AlignError("line positions must be finite")
    if np.ptp(x) == 0.0:
        raise AlignError("lines must be at different channels")

    scale = float(np.max(np.abs(x))) or 1.0
    t = x / scale
    c0, c1, _ = _line_fit(t, xr, None)
    b = c1 / scale
    if not (math.isfinite(b) and b > 0):
        raise AlignError(f"slope must be finite and positive, got {b!r}")

    usable = (np.all(np.isfinite(er)) and np.all(np.isfinite(ex))
              and np.all(er >= 0.0) and np.all(ex >= 0.0))
    var = None
    if usable:
        # Not converging in 20 passes is benign: the final refit below is
        # still a valid weighted fit.
        for _ in range(20):
            var = er ** 2 + b ** 2 * ex ** 2
            if not np.all(var > 0.0):
                usable = False
                break
            c0, c1, cov = _line_fit(t, xr, var)
            b_new = c1 / scale
            if not (math.isfinite(b_new) and b_new > 0):
                raise AlignError(f"slope must be finite and positive, got {b_new!r}")
            settled = abs(b_new - b) <= 1e-10 * abs(b_new)
            b = b_new
            if settled:
                break
        if usable:
            var = er ** 2 + b ** 2 * ex ** 2   # weights at the final b
            c0, c1, cov = _line_fit(t, xr, var)
            b = c1 / scale
    a = float(c0)
    resid = xr - (c0 + c1 * t)
    if usable:
        if n > 2:
            chi2_ndf = float(np.sum(resid ** 2 / var) / (n - 2))
            cov = cov * max(1.0, chi2_ndf)
        else:
            chi2_ndf = math.nan
    else:
        chi2_ndf = math.nan
        if n > 2:
            _, _, cov = _line_fit(t, xr, None)
            cov = cov * float(np.sum(resid ** 2) / (n - 2))
        else:
            cov = np.full((2, 2), math.nan)
    a_err = math.sqrt(cov[0, 0]) if cov[0, 0] >= 0 else math.nan
    b_err = math.sqrt(cov[1, 1]) / scale if cov[1, 1] >= 0 else math.nan
    return LinearMap(a=a, b=float(b), a_err=a_err, b_err=b_err,
                     cov_ab=float(cov[0, 1] / scale), chi2_ndf=chi2_ndf)


@dataclass(frozen=True)
class QuadraticMap:
    """x_ref = a + b*x + c*x**2 in detector channels with its errors; `cov`
    is the 3x3 covariance (order a, b, c) as a tuple of tuples."""
    a: float
    b: float
    c: float
    a_err: float
    b_err: float
    c_err: float
    cov: tuple
    chi2_ndf: float


def _poly_fit(t, y, var, degree):
    """(coefficients, covariance) of y = sum c_k t**k with variances `var`
    (None: unweighted, covariance unscaled)."""
    design = np.vander(t, degree + 1, increasing=True)
    w = np.ones_like(t) if var is None else 1.0 / var
    gram = design.T @ (design * w[:, None])
    cov = np.linalg.inv(gram)
    return cov @ (design.T @ (w * y)), cov


def quadratic_map(p_ref, err_ref, p, err):
    """The parabola x_ref = a + b*x + c*x**2 taking channels `p` onto the
    reference's `p_ref`, fitted to n >= 4 pairs of line positions.

    Each pair's variance is err_ref**2 + (b + 2*c*x)**2 * err**2 (the local
    slope carries the channel error across); the coefficients are iterated
    from an unweighted start until they settle (<= 20 passes), then refitted
    at the final weights. The covariance is the absolute (X^T W X)^-1,
    multiplied by max(1, chi2/(n-3)) -- inflate-only, as `linear_map`.
    Solved in scaled channels for conditioning and converted back to channel
    units. A nan or negative error, or a pair with no variance at all, falls
    back to the unweighted fit with the residual-scaled covariance and
    chi2_ndf nan. Whether the map is monotonic is the caller's check."""
    try:
        xr = np.asarray(p_ref, dtype=float).ravel()
        er = np.asarray(err_ref, dtype=float).ravel()
        x = np.asarray(p, dtype=float).ravel()
        ex = np.asarray(err, dtype=float).ravel()
    except (TypeError, ValueError):
        raise AlignError("line positions must be numbers")
    n = x.size
    if not (xr.size == er.size == x.size == ex.size):
        raise AlignError("position and error lists differ in length")
    if n < 4:
        raise AlignError("a quadratic map needs at least four lines")
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(xr))):
        raise AlignError("line positions must be finite")
    if np.unique(x).size < 3:
        raise AlignError("a quadratic map needs lines at three different channels")

    scale = float(np.max(np.abs(x))) or 1.0
    t = x / scale
    coef, cov = _poly_fit(t, xr, None, 2)
    if not np.all(np.isfinite(coef)):
        raise AlignError("quadratic fit is singular")

    def slope(c):
        return (c[1] + 2.0 * c[2] * t) / scale   # dx_ref/dx at each line

    usable = (np.all(np.isfinite(er)) and np.all(np.isfinite(ex))
              and np.all(er >= 0.0) and np.all(ex >= 0.0))
    var = None
    if usable:
        # Not converging in 20 passes is benign: the final refit below is
        # still a valid weighted fit.
        for _ in range(20):
            var = er ** 2 + slope(coef) ** 2 * ex ** 2
            if not np.all(var > 0.0):
                usable = False
                break
            new_coef, cov = _poly_fit(t, xr, var, 2)
            settled = np.all(np.abs(new_coef - coef)
                             <= 1e-10 * np.maximum(np.abs(new_coef), 1e-300))
            coef = new_coef
            if settled:
                break
        if usable:
            var = er ** 2 + slope(coef) ** 2 * ex ** 2   # weights at the final fit
            coef, cov = _poly_fit(t, xr, var, 2)
    resid = xr - (coef[0] + coef[1] * t + coef[2] * t ** 2)
    ndf = n - 3
    if usable:
        chi2_ndf = float(np.sum(resid ** 2 / var) / ndf)
        cov = cov * max(1.0, chi2_ndf)
    else:
        chi2_ndf = math.nan
        _, cov = _poly_fit(t, xr, None, 2)
        cov = cov * float(np.sum(resid ** 2) / ndf)
    # t = x/scale: b = c1/scale, c = c2/scale**2
    d = np.array([1.0, 1.0 / scale, 1.0 / scale ** 2])
    cov = cov * np.outer(d, d)
    errs = [math.sqrt(cov[i, i]) if cov[i, i] >= 0 else math.nan
            for i in range(3)]
    return QuadraticMap(
        a=float(coef[0]), b=float(coef[1] / scale),
        c=float(coef[2] / scale ** 2),
        a_err=errs[0], b_err=errs[1], c_err=errs[2],
        cov=tuple(tuple(float(v) for v in row) for row in cov),
        chi2_ndf=chi2_ndf)
