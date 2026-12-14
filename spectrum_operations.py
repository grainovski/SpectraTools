"""Pure-logic spectrum-processing operations (multiply/rebin/normalize)
-- no Qt dependency, mirroring calibration.py's split from its own Qt
dialog layer. main_window.py is the thin UI layer on top of this."""

import numpy as np


# 7.1.0: Add, Subtract and Multiply no longer round each channel to an
# integer. Rounding per channel is not a harmless display choice at low
# counts: with A - 0.4*B at about one count per channel, round-half-to-even
# turns most of the 0.4s into zeros, and 29% of f*B was simply never
# subtracted (Multiply by 0.4 lost 29% the same way), while the propagated
# variance -- which describes the UNROUNDED result -- no longer matched the
# numbers it was attached to. TV's own SpcAdd/SpcSub are plain floating
# += and -= with no rounding (tv-1.9.13/lib/tv/vsSpectra.c). The results
# are float64 now, exactly like a matrix cut already was; the one place an
# integer is unavoidable is a file format that can only hold integers, and
# those writers round at write time (spk_io.save_spk,
# histogram_io.save_histogram).


def _checked_finite(result):
    """The float64 result, or ValueError when a channel came out non-finite.

    float64 has no int64-style wrap-around, but a validated-positive-finite
    UI factor can still be large enough (e.g. 1e308) to overflow to
    infinity, and an inf channel would poison every later sum, fit and
    plot. Raised as ValueError so the existing "Could not multiply/add/
    subtract" warnings in main_window still catch it."""
    result = np.asarray(result, dtype=np.float64)
    with np.errstate(invalid="ignore"):
        if not np.all(np.isfinite(result)):
            raise ValueError("Result is out of range -- try a smaller factor.")
    return result


def multiply(data, factor):
    """Every channel's count scaled by `factor`, kept as float64 (no
    rounding since 7.1.0 -- see the note at the top of this module).
    `factor` is assumed already validated (> 0) by the caller."""
    with np.errstate(over="ignore", invalid="ignore"):
        return _checked_finite(np.asarray(data, dtype=np.float64) * float(factor))


def rebin(data, factor):
    """Sums every `factor` adjacent channels into one. Zero-pads the
    end of `data` up to the next multiple of `factor` first if it
    doesn't divide evenly, so the final output bin sums fewer real
    channels than the others (the padding contributes zero) rather
    than dropping real counts. `factor` is assumed already validated
    (integer >= 2) by the caller."""
    remainder = len(data) % factor
    if remainder:
        pad = np.zeros(factor - remainder, dtype=data.dtype)
        data = np.concatenate([data, pad])
    return data.reshape(-1, factor).sum(axis=1)


def reference_value(data, channel=None, region=None):
    """The value to normalize a spectrum against: the count at a single
    channel, or the summed counts across a (lo, hi) region (inclusive,
    clamped to data's own bounds -- spectra being normalized against
    each other may have different lengths). Exactly one of
    channel/region should be given. Returns 0 for an out-of-range
    channel or an empty clamped region, rather than raising."""
    if region is not None:
        lo, hi = region
        lo = max(0, int(round(lo)))
        hi = min(len(data) - 1, int(round(hi)))
        if lo > hi:
            return 0
        return data[lo:hi + 1].sum().item()
    index = int(round(channel))
    if index < 0 or index >= len(data):
        return 0
    # .item() keeps an integer spectrum's value an int and a float one's a
    # float. This used to be int(...), which TRUNCATED a float spectrum's
    # reference (a matrix cut, or any Add/Subtract/Multiply result since
    # 7.1.0) toward zero and so skewed every Normalize factor built on it.
    return data[index].item()


def normalize_factors(values):
    """Given each visible spectrum's reference value, returns a
    parallel list of scale factors: 1.0 for the maximum, max/value for
    every other positive entry, or None where the value is 0 (can't be
    scaled up to a nonzero max by multiplication -- the caller should
    skip that spectrum). If every value is 0, every factor is 1.0 (all
    already "at the max" trivially)."""
    peak = max(values)
    factors = []
    for value in values:
        if value == peak:
            factors.append(1.0)
        elif value == 0:
            factors.append(None)
        else:
            factors.append(peak / value)
    return factors


def add(data_a, data_b, factor):
    """result[i] = A[i] + factor * B[i], as float64 with no rounding
    (since 7.1.0, matching TV's own unrounded SpcAdd). A and B are assumed
    already validated as equal length by the caller. Unlike rebin(),
    negative results are NOT clamped -- matches TV's own SpcAdd, which
    never clamps (tv-1.9.13/lib/tv/vsSpectra.c). The variance of the
    result is combined_variance(), exactly: var(A) + factor**2 * var(B)."""
    with np.errstate(over="ignore", invalid="ignore"):
        return _checked_finite(
            np.asarray(data_a, dtype=np.float64)
            + float(factor) * np.asarray(data_b, dtype=np.float64)
        )


def subtract(data_a, data_b, factor):
    """result[i] = A[i] - factor * B[i], as float64 with no rounding.
    Same assumptions and TV-parity notes as add() above."""
    with np.errstate(over="ignore", invalid="ignore"):
        return _checked_finite(
            np.asarray(data_a, dtype=np.float64)
            - float(factor) * np.asarray(data_b, dtype=np.float64)
        )


def scaled_variance(variance, factor, data):
    """Variance of multiply()'s result: var(f*X) = f**2 * var(X).

    Multiply and Normalize used to replace a spectrum's counts and leave
    its propagated variance untouched, which told every later fit the data
    was far better known than it is -- measured on a real matrix cut scaled
    by 3, the reported peak area uncertainty came out 668.93 against a
    correct 2006.80, understated by exactly the factor and with no warning
    of any kind.

    `data` is the spectrum's counts BEFORE the multiply. It matters for a
    spectrum with no propagated variance (None, meaning "came from a file,
    assume Poisson"): that assumption is a statement about THESE counts,
    and it stops being true the moment they are scaled. After multiply the
    counts are f*N, and reading them as Poisson claims var = f*N where the
    truth is f**2 * var(X) = f**2 * N -- wrong by exactly the factor, in
    every fit weight, error bar and chi-square that follows, with no
    warning of any kind. So the Poisson variance is materialized here,
    from the pre-scale counts, and scaled like any other variance. (This
    used to pass None through on the grounds that "the counts themselves
    still describe it"; for any factor other than 1 they do not.)

    A factor of exactly 1 leaves the counts untouched, so the Poisson
    assumption remains exactly true and None stays None -- a no-op
    multiply must not change what the spectrum claims about itself (a
    materialized variance also flips behaviour that keys on "carries a
    variance", e.g. integrate_region's negative-count refusal).
    """
    if variance is None:
        if factor == 1:
            return None
        variance = poisson_variance(data)
    return np.asarray(variance, dtype=float) * float(factor) ** 2


def scaled_floor(floor, factor):
    """The variance floor of multiply()'s result: one count in the
    spectrum's own units, scaled like the variance (f**2), in either
    direction.

    The fit floors every channel's variance so a channel with zero variance
    cannot take an infinite weight. For raw counts that floor is 1 count.
    After a multiply by f the variance is f**2 * N, so one original count
    is worth f**2: a floor of 1 would overwrite the honest variance of
    every channel with f**2 * N < 1 and flatten the fit weights (audit
    7.4.2, S1). Scaling UP is not capped: on a x10 spectrum one count is
    a variance of 100, and a floor of 1 there would weight an empty
    channel 100 times as heavily as the raw spectrum does, and let the
    peak search read a single count as a 20-sigma peak (A5). Multiply by
    0.01 then by 100 returns the floor to 1.
    """
    return float(floor) * float(factor) ** 2


def rebinned_variance(variance, factor):
    """Variance of rebin()'s result.

    Rebinning SUMS adjacent channels, and variances of summed independent
    channels add, so this is the identical grouping and the identical sum --
    rebin() itself does the work, on floats rather than counts.

    Getting this wrong was not merely inaccurate: leaving the variance at
    its pre-rebin length made the spectrum permanently unfittable, because
    fit_peaks checks the variance against the spectrum's length and raises.
    """
    if variance is None:
        return None
    return rebin(np.asarray(variance, dtype=float), factor)


def poisson_variance(data):
    """Variance to assume for a spectrum that does not carry its own:
    the counts themselves, floored at zero.

    Correct for raw counts read from a file, where each channel is a
    Poisson sample. The floor matters because a spectrum may already
    hold subtracted, negative counts -- there is no Poisson variance to
    read off those, and zero is the honest answer rather than a negative
    variance.
    """
    return np.maximum(np.asarray(data, dtype=float), 0.0)


def combined_variance(data_a, data_b, factor, variance_a=None, variance_b=None):
    """Per-channel variance of add()/subtract()'s result.

        var(A +/- f*B) = var(A) + f**2 * var(B)

    The factor is squared either way, so addition and subtraction share
    this. Note the variances ADD even when the counts cancel: two
    spectra that subtract to zero produce a result whose uncertainty is
    larger than either input's, not zero. Fitting such a result with
    sqrt(counts) weights would claim near-perfect knowledge of a channel
    about which nothing is known.

    A None variance means the corresponding spectrum came from a file and
    is assumed Poisson. Mirrors matrix_cut's `pos + factor**2 * bg`.
    """
    va = poisson_variance(data_a) if variance_a is None else np.asarray(variance_a, dtype=float)
    vb = poisson_variance(data_b) if variance_b is None else np.asarray(variance_b, dtype=float)
    return va + float(factor) ** 2 * vb
