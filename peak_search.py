"""Finding peaks in a spectrum, and choosing regions to fit them in.

Everything else in this application fits peaks the user has already
marked. This module is the missing first step: given only the counts, say
where the peaks are, how wide they are, which of them are not photopeaks
at all, and where beside each one the background can honestly be read.

Qt-free and pure, like peak_fit itself, so the search can be tested
against synthetic spectra with a known answer.

## What counts as a peak

Prominence divided by the noise it stands in. A peak's prominence is its
height above the higher of the two saddles bounding it, which is already
a local measurement and needs no separate continuum model. The noise on
a channel holding N counts is sqrt(N), so

    significance = prominence / sqrt(max(continuum, 1))

is the familiar "how many sigma above the background" and means the same
thing at 100 counts and at 100000. A fixed count threshold does not: it
would find nothing in a weak spectrum and everything in a strong one.

A spectrum that is not raw counts (Multiply, Normalize, a matrix cut, an
Add/Subtract result) carries its own propagated variance, and its counts
are not their own variance: f * N has variance f**2 * N. Given that
variance, the search divides by it instead,

    significance = prominence / sqrt(max(continuum variance, variance_floor))

where the continuum variance is the variance smoothed exactly as the
counts are and read at the same point the continuum is (the higher of the
peak's two bases), and `variance_floor` is the spectrum's own one count
in its own units (spectrum.variance_floor, as the fit floors it). A
spectrum scaled by f then finds the peaks its raw counts do (audit 7.4.2,
A5: a LaBr Eu-152 spectrum found 8 peaks raw, 3 at x0.01 and 305 at x10).

## Peaks are fitted one at a time

Each found peak gets its own fit, with its own markers: a fit window
around it alone, and two background windows chosen for that peak. This
replaced fitting nearby peaks together as a group, which on a real
Eu-152 spectrum chained the strongest line in the spectrum -- 121.78 keV
-- to a broad Compton feature 8 channels away whose spurious 23-channel
width gave the group a 68-channel reach; the four-peak fit that resulted
produced nothing usable and the strongest line went unassigned. Broad
features are now rejected before anything is fitted (see reject_broad),
and what remains is fitted individually.
"""

from dataclasses import dataclass

import numpy as np
from scipy.signal import find_peaks, peak_widths, savgol_filter

from spectrum_operations import floor_in, regridded_floor

#: Default significance a peak must reach to be reported. Three sigma is
#: too loose here -- a 16k-channel spectrum has enough channels that
#: three-sigma noise fluctuations are common -- and eight is strict
#: enough to miss real calibration lines. Five is the usual compromise
#: in gamma spectroscopy and finds the lines a person would point at.
DEFAULT_SENSITIVITY = 5.0

#: Channels smoothed over before searching. Wide enough to stop single-
#: channel noise spikes registering as peaks, narrow enough not to merge
#: a close doublet. The position and width are read off the smoothed
#: copy too -- a half-maximum crossing on raw Poisson counts is anyone's
#: guess -- and are within a quarter of the truth on synthetic peaks,
#: which is all region placement needs; the fit that follows measures
#: them properly. Only the height is read from the raw counts.
_SMOOTH_WINDOW = 9
_SMOOTH_ORDER = 2

#: A found peak wider than this multiple of the width expected at its
#: channel is not a photopeak. On a real Eu-152 spectrum the genuine
#: peaks sat between 0.23 and 1.83 times the trend and the Compton edges,
#: backscatter bumps and steps between 2.4 and 11 times it -- eight of 76
#: candidates -- so two separates them with room on both sides.
BROAD_FEATURE_RATIO = 2.0

#: The fit window reaches this many widths either side of the peak, but
#: never past the midpoint to a neighbouring found peak: a neighbour
#: inside the window would be absorbed into this peak's area.
#:
#: There used to be a floor under that clipping -- the window was never
#: narrower than 1.2 widths either side, so a very close neighbour still
#: left something to fit. It did more harm than good, because the width
#: it was measured in is read off a smoothed copy and comes out one and
#: a half to two times the fitted width: on a real Eu-152 spectrum the
#: 416.02 keV line, eight channels from a line twenty times stronger,
#: had its window floored back out to the stronger line, and the fit
#: promptly ran there. A window that honours the clip fits it at 665.81
#: with a 2.7-channel width, and recovers four other peaks besides.
#:
#: So the clip now always wins. A neighbour close enough to clip the
#: window to nothing leaves a fit that fails or strays, which the
#: settling pass in auto_calibrate drops -- an honest miss, where
#: widening onto the neighbour produced a confident wrong answer.
FIT_HALF_WIDTH_FWHM = 3.0

#: Background windows: each is BG_WINDOW_FWHM wide, the search for one
#: starts BG_INNER_FWHM out from the peak (just clear of the widest fit
#: window) and gives up BG_MAX_REACH_FWHM out. A window is only
#: considered if it keeps PEAK_CLEARANCE_FWHM of every other found
#: peak's own width away from that peak -- broad features included, since
#: they are exactly what a background must not be read from.
#:
#: 1.5 widths of clearance, not more: a Gaussian is at 0.2% of its
#: height 1.5 FWHM from its centre, so beyond that a neighbour
#: contributes nothing a background window can see. And 1.5 widths of
#: window -- seven or eight channels on a typical HPGe spectrum -- is
#: enough to fix a straight line through. Both were larger at first
#: (2.0 and 2.5), and on a real Eu-152 spectrum with a peak every 54
#: channels that left 35 of 68 photopeaks with no clear window within
#: reach and unfitted.
BG_WINDOW_FWHM = 1.5
BG_INNER_FWHM = 3.25
BG_STEP_FWHM = 0.5
BG_MAX_REACH_FWHM = 25.0
PEAK_CLEARANCE_FWHM = 1.5

#: How far a BROAD feature is kept away from, at most, in multiples of
#: the width of the peak being fitted -- not of its own width.
#:
#: A broad feature's reported width is the distance between the
#: half-prominence crossings of a smooth bump, which is not a photopeak
#: width and carries no promise of being modest: a Compton structure at
#: channel 643 of a real Eu-152 spectrum was measured 56 channels wide,
#: and 1.5 of those widths blanked out 169 channels. Six peaks below it
#: could then find no background on their right and three above it none
#: on their left, so five source lines -- 344.28, 367.79, 411.12, 416.02
#: and 443.97 keV, the first of them the cleanest strong line in the
#: spectrum -- were never fitted and never assigned.
#:
#: A window must still not be read from the crest of a bump, so the
#: clearance is capped rather than dropped, and `flatness` -- which is
#: what actually detects a window sitting on structure -- decides the
#: rest. Reading a background close to a peak matters more than reading
#: it far from a smooth feature: a straight line through two distant
#: windows misjudges a curved continuum by more than a nearby bump does.
BROAD_CLEARANCE_FWHM = 3.0

#: When no window within reach is clear of EVERY found peak, the search
#: tries again avoiding only the neighbours that would actually bias
#: this peak's background: broad features always, and peaks whose
#: prominence is at least this fraction of the target's. A neighbour a
#: twentieth as high perturbs a background window by less than the
#: window's own Poisson noise; refusing to fit the peak at all would lose
#: far more than admitting it.
WEAK_NEIGHBOUR_FRACTION = 0.05

#: Local background for the refit of a claimed line (group_regions, 7.4.6):
#: each window is BG_WINDOW_FWHM wide with its inner edge this many found
#: widths beyond the outermost peak of the group on that side, so it spans
#: 2.5-4.0 widths. `regions` instead searches outward for a window clear
#: of EVERY neighbour, and on a LaBr3 Eu-152 spectrum that put the
#: windows of 867, 964 and 1408 keV 150-250 keV away, where a straight
#: line does not follow the curved continuum under the peak (areas +9 %,
#: -11 %, -14 %). Here a neighbour near the window is fitted with the line
#: instead of being avoided, so the window can stay this close. The width
#: is the found one, read off a smoothed copy and wider than the fitted
#: width (about 1.8x on HPGe), so 2.5 found widths is well clear of the peak's
#: own tail; any farther and a curved continuum is misjudged again.
LOCAL_BG_INNER_FWHM = 2.5

#: At most this many neighbours, both sides together, are fitted with a
#: line in one group. Each one adds three free parameters and its own
#: chance to run away; more than three means a crowded stretch where a
#: comb of peaks would chain the window far from the target, and the
#: valley windows (valley_regions) read the background closer.
MAX_GROUP_NEIGHBOURS = 3

#: Width of a valley window, in found widths of the target: one width
#: centred on the lowest point between two peaks (valley_regions, the
#: fallback when no group can be built). Narrower than BG_WINDOW_FWHM
#: because a valley between close peaks is short and a wider window would
#: climb both flanks; it only has to fix the floating line's level there,
#: not its slope, which the two valleys together give.
VALLEY_WINDOW_FWHM = 1.0

#: A window whose flatness score is below this is taken as soon as it is
#: found, so backgrounds are read as near the peak as an honest reading
#: allows. Above it, the search continues and the best-scoring window in
#: reach is used. The score is a reduced chi-squared of a straight line
#: through the window plus a tilt term, so 1 is Poisson-flat and 3 means
#: something structured is in there.
FLAT_SCORE = 3.0

#: A width narrower than this is a noise spike, not a photopeak; wider
#: than this at any realistic gain is a step or a broad structure.
#:
#: Kept at 60 in 7.0.1 for scintillators on a 16k ADC too, by measurement
#: rather than habit: their lines are wider (Na-22 run: 66 ch at 511 keV,
#: 105 at 1275), and raising this to 120 does let a full-resolution search
#: find them in the 600-s run -- but not in the 30-s fixture's CH1, which
#: has too few counts per channel and needs summing anyway, while
#: gain_match.find_peaks' compression (x2 there) finds 511 and 1275 keV in
#: all four spectra. And this limit is read by every search, so raising it
#: would hand 60-120 channel humps (Compton edges, sums) on HPGe spectra
#: to the fit as peaks. The workaround stays where the problem is.
_MIN_FWHM = 1.2
_MAX_FWHM = 60.0


class FoundPeak:
    """One candidate, in channels. `broad` is set by reject_broad on a
    candidate judged not to be a photopeak; it is still kept in the list
    so that fit and background windows steer clear of it."""

    __slots__ = ("channel", "fwhm", "prominence", "significance", "height", "broad")

    def __init__(self, channel, fwhm, prominence, significance, height, broad=False):
        self.channel = channel
        self.fwhm = fwhm
        self.prominence = prominence
        self.significance = significance
        self.height = height
        self.broad = broad

    def __repr__(self):
        return (f"FoundPeak(channel={self.channel:.2f}, fwhm={self.fwhm:.2f}, "
                f"significance={self.significance:.1f})")


def _smoothed(counts):
    """Savitzky-Golay keeps a peak's height while removing the spikes;
    a plain moving average would flatten the very features being looked
    for. Falls back to the raw counts for a spectrum too short to
    filter."""
    if len(counts) < _SMOOTH_WINDOW:
        return np.asarray(counts, dtype=float)
    return savgol_filter(np.asarray(counts, dtype=float),
                         _SMOOTH_WINDOW, _SMOOTH_ORDER)


def search(counts, sensitivity=DEFAULT_SENSITIVITY, variance=None, variance_floor=1.0):
    """Candidate peaks in `counts`, weakest first removed, sorted by
    channel.

    `sensitivity` is the number of standard deviations a peak must stand
    above the continuum around it. Lower finds more.

    `variance` is the spectrum's propagated per-channel variance, or None
    for raw counts (their own variance; the search is then exactly what
    it was before 7.4.3). With it, the noise under a peak is the smoothed
    variance at the peak's continuum, floored at `variance_floor` (the
    spectrum's one count in its own units), and the find_peaks prominence
    floor is sqrt(variance_floor): one count in those units. The floor
    may be one value per channel (an efficiency-corrected copy); a peak is
    then held against its own channel's, and a channel whose floor is 0,
    zeroed by the correction, holds no peak.
    """
    counts = np.asarray(counts, dtype=float)
    if counts.size < _SMOOTH_WINDOW or not np.any(counts > 0):
        return []
    if variance is not None:
        variance = np.asarray(variance, dtype=float)
        if variance.shape != counts.shape:
            raise ValueError(f"variance has length {variance.size}, "
                             f"expected {counts.size} to match the spectrum")
        if np.ndim(variance_floor) and np.shape(variance_floor) != counts.shape:
            raise ValueError(f"variance floor has length {np.size(variance_floor)}, "
                             f"expected {counts.size} to match the spectrum")

    smooth = _smoothed(counts)
    # A tiny absolute floor keeps find_peaks from returning every ripple
    # in an empty region before the significance test can see them: one
    # count, in the spectrum's own units when it carries a variance.
    floor = 1.0 if variance is None else np.sqrt(variance_floor)
    indices, props = find_peaks(smooth, prominence=(floor, None))
    if indices.size == 0:
        return []

    widths, _h, left_ips, right_ips = peak_widths(smooth, indices, rel_height=0.5)
    prominences = props["prominences"]
    if variance is None:
        # The continuum under a peak is its height less its prominence:
        # what would be there if the peak were removed. Clamped at 1 so a
        # peak standing on nothing does not divide by zero.
        continuum = np.maximum(smooth[indices] - prominences, 1.0)
    else:
        own_floor = floor_in(variance_floor, indices)
        continuum = np.maximum(_continuum_variance(smooth, variance, props), own_floor)
        if np.ndim(own_floor):
            continuum[own_floor == 0.0] = np.inf
    significance = prominences / np.sqrt(continuum)

    found = []
    for i, index in enumerate(indices):
        fwhm = float(widths[i])
        if not (_MIN_FWHM <= fwhm <= _MAX_FWHM):
            continue
        if significance[i] < sensitivity:
            continue
        found.append(FoundPeak(
            channel=float(index),
            fwhm=fwhm,
            prominence=float(prominences[i]),
            significance=float(significance[i]),
            height=float(counts[index]),
        ))
    return found


def _continuum_variance(smooth, variance, props):
    """The variance of the continuum under each peak find_peaks found in
    `smooth`: `variance` smoothed as the counts were (_smoothed), read at
    the base the continuum is read at. A peak's height less its
    prominence is the smoothed counts at the higher of its two bases, so
    the variance is taken there too."""
    smooth_var = _smoothed(variance)
    left, right = props["left_bases"], props["right_bases"]
    base = np.where(smooth[left] >= smooth[right], left, right)
    return smooth_var[base]


def compress(counts, factor):
    """`counts` summed in blocks of `factor` channels; a tail shorter than
    `factor` is dropped. factor 1 returns `counts` itself, below 1 raises
    ValueError. The one block-summing rule (search_compressed and
    gain_match share it)."""
    k = int(factor)
    if k < 1:
        raise ValueError("compression factor must be at least 1")
    if k == 1:
        return counts
    counts = np.asarray(counts)
    n = (counts.size // k) * k
    return counts[:n].reshape(-1, k).sum(axis=1)


def compressed_floor(variance_floor, factor):
    """The variance floor of a spectrum summed by `compress`: unchanged,
    or the mean of each block's for one value per channel."""
    return regridded_floor(variance_floor, lambda values: compress(values, factor))


def full_channel(channel, factor):
    """The full-resolution channel at the centre of compressed `channel`:
    block j holds channels j*k ... j*k + k - 1, so k*c + (k - 1)/2. The
    one place the conversion is written."""
    k = factor
    return k * channel + (k - 1) / 2.0


def search_compressed(counts, factor, sensitivity=DEFAULT_SENSITIVITY,
                      variance=None, variance_floor=1.0):
    """`search` on `counts` summed in blocks of `factor` (a shorter tail
    is dropped), with every peak converted to full-resolution channels:
    channel = k*c + (k-1)/2, fwhm *= k; prominence and height are divided
    by k (counts per original channel). factor 1 is `search` itself.
    `variance` (or None) is summed in the same blocks as the counts --
    the variance of a sum of independent channels -- and the floor stays
    one count (compressed_floor)."""
    k = int(factor)
    if k < 1:
        raise ValueError("compression factor must be at least 1")
    if k == 1:
        return search(counts, sensitivity, variance, variance_floor)
    summed = compress(np.asarray(counts, dtype=float), k)
    if variance is not None:
        variance = compress(np.asarray(variance, dtype=float), k)
        variance_floor = compressed_floor(variance_floor, k)
    return [FoundPeak(channel=full_channel(p.channel, k),
                      fwhm=p.fwhm * k,
                      prominence=p.prominence / k,
                      significance=p.significance,
                      height=p.height / k,
                      broad=p.broad)
            for p in search(summed, sensitivity, variance, variance_floor)]


# ------------------------------------------------------------- widths


def expected_widths(channels, fwhms):
    """The FWHM a well-fitted peak should have at each channel, from a
    robust straight line through the fitted widths.

    Resolution worsens with energy, so one width for the whole spectrum
    would be too loose at the bottom and too tight at the top -- on the
    spectra this was developed on the widths span a factor of seven from
    end to end, so a flat median would have put the lowest peaks at a
    third of it and the highest at nearly twice, where the outlier test
    would have thrown them out. A straight line is the right shape over
    that range.

    The line is Siegel's repeated median rather than least squares,
    because the widths this exists to set aside -- runaway components ten
    times too wide -- are precisely the points that would pull a
    least-squares line towards themselves. It survives up to half the
    peaks being junk; Theil-Sen's one third is not enough at four or five
    peaks, where a single outlier is already a quarter of them.

    Falls back to the median width when there are too few usable widths
    to define a slope, and never returns less than a fifth of the median,
    so a line steep enough to cross zero cannot leave a peak with no
    tolerance at all. A fifth and not a half: the lowest peaks of a real
    spectrum sit at a third of the median width, and a floor above them
    would loosen exactly the tolerances that need to be tightest. NaN
    where a channel is not finite, and everywhere when no width is
    usable.
    """
    channels = np.asarray(channels, dtype=float)
    fwhms = np.asarray(fwhms, dtype=float)
    good = np.isfinite(channels) & np.isfinite(fwhms) & (fwhms > 0.0)
    if not np.any(good):
        return np.full(channels.shape, np.nan)
    c, w = channels[good], fwhms[good]
    median = float(np.median(w))
    if c.size < 3 or np.ptp(c) == 0.0:
        return np.full(channels.shape, median)

    dc = c[:, None] - c[None, :]
    dw = w[:, None] - w[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        slopes = np.where(dc != 0.0, dw / dc, np.nan)
    row_medians = [np.nanmedian(row) for row in slopes if np.any(np.isfinite(row))]
    slope = float(np.median(row_medians))
    intercept = float(np.median(w - slope * c))
    return np.maximum(intercept + slope * channels, 0.2 * median)


def reject_broad(found, ratio=BROAD_FEATURE_RATIO):
    """(photopeaks, broad features): the found peaks split by width
    against the trend the spectrum as a whole establishes.

    A broad feature is not fitted and never assigned an energy, but it
    is still kept in view -- a background window must not be read from
    one, and a fit window must not reach into one -- which is why callers
    pass the FULL found list to `regions` and only the photopeaks to the
    fitter.

    With fewer than three candidates there is no trend to judge against
    and everything is kept.
    """
    if len(found) < 3:
        return list(found), []
    expected = expected_widths([p.channel for p in found], [p.fwhm for p in found])
    peaks, broad = [], []
    for peak, width in zip(found, expected):
        is_peak = np.isfinite(width) and peak.fwhm <= ratio * width
        peak.broad = not is_peak
        (peaks if is_peak else broad).append(peak)
    return peaks, broad


# ------------------------------------------------------------ regions


def fit_window(peak, found):
    """(lo, hi) around `peak`, clipped at the midpoint to any other found
    peak that would otherwise fall inside it. The clip is never undone:
    see FIT_HALF_WIDTH_FWHM."""
    half = FIT_HALF_WIDTH_FWHM * peak.fwhm
    lo, hi = peak.channel - half, peak.channel + half
    for other in found:
        if other is peak or other.channel == peak.channel:
            continue
        midpoint = 0.5 * (peak.channel + other.channel)
        if lo < other.channel < peak.channel:
            lo = max(lo, midpoint)
        elif peak.channel < other.channel < hi:
            hi = min(hi, midpoint)
    return lo, hi


def _holds_zeroed(variance, variance_floor, lo, hi):
    """Whether a window contains a channel an efficiency correction
    zeroed (its own variance floor is 0): nothing was measured there, so
    no background can be read from it."""
    return (variance is not None and np.ndim(variance_floor) > 0
            and bool(np.any(np.asarray(variance_floor)[int(round(lo)):int(round(hi)) + 1] <= 0.0)))


def flatness(counts, lo, hi, variance=None, variance_floor=1.0):
    """How much a window looks like a background: the reduced chi-squared
    of a straight line through it with Poisson weights, plus the line's
    relative change across the window.

    Without `variance` the counts are their own variance, at least one
    count. With it the weights are the spectrum's own, floored as the fit
    floors them, so the score does not depend on the spectrum's scale:
    weighted by its counts, a spectrum scaled by 10 scored every window
    ten times too rough, and one scaled by 0.01 passed anything (7.4.3).

    1 means the window is as flat as counting statistics allow; a hidden
    peak, a Compton edge or a step drives it up. Infinite for a window
    too short to fit a line through, or holding a zeroed channel.
    """
    lo, hi = int(round(lo)), int(round(hi))
    y = np.asarray(counts[lo:hi + 1], dtype=float)
    if y.size < 4 or _holds_zeroed(variance, variance_floor, lo, hi):
        return float("inf")
    x = np.arange(y.size, dtype=float)
    if variance is None:
        weight, one_count = 1.0 / np.maximum(y, 1.0), 1.0
    else:
        window = slice(lo, hi + 1)
        floor = floor_in(variance_floor, window)
        weight = 1.0 / np.maximum(np.asarray(variance, dtype=float)[window], floor)
        one_count = float(np.mean(np.sqrt(floor)))
    design = np.vstack([x, np.ones_like(x)]).T * np.sqrt(weight)[:, None]
    slope, intercept = np.linalg.lstsq(design, y * np.sqrt(weight), rcond=None)[0]
    residual = y - (slope * x + intercept)
    chi2 = float(np.sum(weight * residual * residual)) / (y.size - 2)
    tilt = abs(slope) * (y.size - 1) / max(float(np.mean(y)), one_count)
    return chi2 + 2.0 * tilt


def _keep_away(peak, other):
    """(lo, hi) a background window for `peak` must not touch on account
    of `other`: PEAK_CLEARANCE_FWHM of the other peak's width, and for a
    broad feature never more than BROAD_CLEARANCE_FWHM of the width of
    the peak being fitted."""
    reach = PEAK_CLEARANCE_FWHM * other.fwhm
    if other.broad:
        reach = min(reach, BROAD_CLEARANCE_FWHM * peak.fwhm)
    return other.channel - reach, other.channel + reach


def _clear_window(counts, peak, direction, avoid, variance=None, variance_floor=1.0):
    """The nearest window on one side of `peak` that is clear of every
    peak in `avoid` and flatter than FLAT_SCORE; failing that, the
    flattest clear window within reach; None when nothing clear fits
    between the peak and the spectrum edge. A window holding a channel an
    efficiency correction zeroed is passed over."""
    counts = np.asarray(counts, dtype=float)
    width = BG_WINDOW_FWHM * peak.fwhm
    exclusions = [_keep_away(peak, other) for other in avoid]
    best = None
    distance = BG_INNER_FWHM * peak.fwhm
    limit = BG_MAX_REACH_FWHM * peak.fwhm
    while distance <= limit:
        if direction < 0:
            hi = peak.channel - distance
            lo = hi - width
        else:
            lo = peak.channel + distance
            hi = lo + width
        if lo < 0 or hi > counts.size - 1:
            break
        distance += BG_STEP_FWHM * peak.fwhm
        if any(not (hi < a or lo > b) for a, b in exclusions):
            continue
        if _holds_zeroed(variance, variance_floor, lo, hi):
            continue
        score = flatness(counts, lo, hi, variance, variance_floor)
        if score < FLAT_SCORE:
            return lo, hi
        if best is None or score < best[0]:
            best = (score, (lo, hi))
    return None if best is None else best[1]


def background_window(counts, peak, direction, found, variance=None, variance_floor=1.0):
    """(lo, hi) of a background window on one side of `peak`, or None.

    Searched outward from just beyond the fit window, in two tiers. First
    a window clear of EVERY other found peak, broad features included --
    a stretch where no peak was identified, which is what a background
    should be read from. Only when a crowded spectrum offers none within
    reach does the search relax to avoiding just the neighbours that
    would actually bias the reading (see WEAK_NEIGHBOUR_FRACTION). None
    when even that fails, in which case the peak is skipped rather than
    fitted against a background read from something that is not one.

    `variance` and `variance_floor` are the spectrum's own, for flatness.
    """
    others = [other for other in found if other is not peak]
    window = _clear_window(counts, peak, direction, others, variance, variance_floor)
    if window is not None:
        return window
    matter = [other for other in others
              if other.broad
              or other.prominence >= WEAK_NEIGHBOUR_FRACTION * peak.prominence]
    return _clear_window(counts, peak, direction, matter, variance, variance_floor)


def regions(peak, counts, found, variance=None, variance_floor=1.0):
    """(bg_left, bg_right, fit_region, [position]) for fitting `peak`
    alone, or None when a background cannot be read on both sides.

    `found` is the FULL found list, broad features included: both the
    fit window and the background windows steer clear of everything in
    it. Refusing rather than clipping to the edge is deliberate -- a
    background region read from almost nothing reports a slope fitted to
    almost nothing, and the peak's area inherits it. `variance` and
    `variance_floor` are the spectrum's own (see flatness).

    Kept as it is in 7.4.6, on purpose, when the refit of claimed lines
    moved to group_regions: its callers (fit_one: auto-calibration's
    identification pass, gain matching, Align) use centroids and widths,
    not areas; the identification fits are replaced by the refit before
    anything is exported; and the HPGe calibration, gain-match and Align
    tests rest on these windows.
    """
    left = background_window(counts, peak, -1, found, variance, variance_floor)
    right = background_window(counts, peak, +1, found, variance, variance_floor)
    if left is None or right is None:
        return None
    return left, right, fit_window(peak, found), [peak.channel]


# ------------------------------------------------- local regions (refit)


@dataclass
class LocalRegions:
    """Markers for fitting a line together with its neighbours against a
    floating background read beside them (group_regions, valley_regions).

    `bg_left` and `bg_right` are (lo, hi) in channels; `fit_region` runs
    from the left window's outer edge to the right window's outer edge;
    `group` holds the found peaks to fit, the target first and then its
    neighbours by channel; `kind` is "group" or "valley"."""

    bg_left: tuple
    bg_right: tuple
    fit_region: tuple
    group: list
    kind: str


def _counting_neighbours(peak, found):
    """The found peaks a local background must reckon with: photopeaks
    (not broad) at least WEAK_NEIGHBOUR_FRACTION as prominent as `peak`.
    A broad feature is a smooth bump the floating background absorbs; a
    weaker peak perturbs a window by less than its own Poisson noise."""
    return [other for other in found
            if other is not peak and other.channel != peak.channel
            and not other.broad
            and other.prominence >= WEAK_NEIGHBOUR_FRACTION * peak.prominence]


def _side_window(centre, fwhm, side):
    """(lo, hi) of the group-style window on one side (side -1 or +1) of
    a peak at `centre` with found width `fwhm`: LOCAL_BG_INNER_FWHM to
    LOCAL_BG_INNER_FWHM + BG_WINDOW_FWHM widths out."""
    inner = centre + side * LOCAL_BG_INNER_FWHM * fwhm
    outer = centre + side * (LOCAL_BG_INNER_FWHM + BG_WINDOW_FWHM) * fwhm
    return (min(inner, outer), max(inner, outer))


def _window_usable(window, n, variance, variance_floor):
    """Whether a window lies inside the spectrum, channels 0 to n - 1,
    and holds no channel an efficiency correction zeroed."""
    lo, hi = window
    return (lo >= 0 and hi <= n - 1
            and not _holds_zeroed(variance, variance_floor, lo, hi))


def group_regions(peak, counts, found, variance=None, variance_floor=1.0):
    """LocalRegions for fitting `peak` with the neighbours whose tails
    reach its background windows, or None.

    Grown outward one side at a time. The window on a side spans
    LOCAL_BG_INNER_FWHM to LOCAL_BG_INNER_FWHM + BG_WINDOW_FWHM found
    widths of the outermost group peak on that side beyond its centre. A
    counting neighbour (see _counting_neighbours) whose keep-away zone
    (_keep_away) overlaps the window, or lies between it and the group,
    joins the group, and the window moves out beyond it. Broad features
    neither block a window nor join. With no neighbour in reach the group
    is `peak` alone, with the same windows: one method for every line.

    None when more than MAX_GROUP_NEIGHBOURS would join (both sides
    together), or a window leaves the spectrum or holds a zeroed channel;
    the caller then tries valley_regions. `found` is the FULL found list.
    """
    counts = np.asarray(counts)
    counting = _counting_neighbours(peak, found)
    joined = []
    windows = {}
    for side in (-1, +1):
        outer = peak
        beyond = sorted((other for other in counting
                         if side * (other.channel - peak.channel) > 0),
                        key=lambda other: side * (other.channel - peak.channel))
        while True:
            window = _side_window(outer.channel, outer.fwhm, side)
            far_edge = window[0] if side < 0 else window[1]
            ahead = [other for other in beyond
                     if side * (other.channel - outer.channel) > 0]
            # A zone overlapping the window or lying between it and the
            # group is one whose near edge falls short of the window's
            # far edge.
            if not any(side * (far_edge - _keep_away(peak, other)[1 if side < 0 else 0]) >= 0
                       for other in ahead):
                break
            # The nearest peak ahead joins first, even if only one farther
            # out reaches: it lies inside the fit region either way.
            joined.append(ahead[0])
            if len(joined) > MAX_GROUP_NEIGHBOURS:
                return None
            outer = ahead[0]
        windows[side] = window
    n = counts.size
    if not all(_window_usable(w, n, variance, variance_floor) for w in windows.values()):
        return None
    bg_left, bg_right = windows[-1], windows[+1]
    group = [peak] + sorted(joined, key=lambda other: other.channel)
    return LocalRegions(bg_left, bg_right, (bg_left[0], bg_right[1]), group, "group")


def valley_regions(peak, counts, found, variance=None, variance_floor=1.0):
    """LocalRegions with each window in the valley next to `peak`, for
    when group_regions gives none; or None.

    On each side the window is VALLEY_WINDOW_FWHM found widths of `peak`
    wide, centred on the lowest point of the smoothed counts (_smoothed)
    strictly between `peak` and its nearest counting neighbour on that
    side. With no counting neighbour on a side, that side takes the
    group-style window of a group of one (LOCAL_BG_INNER_FWHM out). The
    group is `peak` alone: a neighbour beyond a valley has its centre
    outside the fit region, so no data there could fix it, and its tail
    at the valley is left to the floating background.

    Only channels whose window would hold no zeroed channel (an
    efficiency correction's, as _holds_zeroed sees it) are candidates: a
    zeroed channel, and the smoothed channels it drags down beside it,
    never count as the lowest point. A valley window must keep 1.0
    found width of `peak` clear of both peaks' channels: nearer than that
    it is on a flank, not in a valley.

    None when a side has neither a valley nor room for the plain window
    (no channel between the two peaks, a valley too narrow for a window
    clear of both peaks, or the window leaves the spectrum or holds a
    zeroed channel).
    """
    counts = np.asarray(counts, dtype=float)
    n = counts.size
    smooth = _smoothed(counts)
    counting = _counting_neighbours(peak, found)
    half = 0.5 * VALLEY_WINDOW_FWHM * peak.fwhm
    windows = {}
    for side in (-1, +1):
        beyond = [other for other in counting
                  if side * (other.channel - peak.channel) > 0]
        if not beyond:
            window = _side_window(peak.channel, peak.fwhm, side)
        else:
            nearest = min(beyond, key=lambda other: abs(other.channel - peak.channel))
            a, b = sorted((peak.channel, nearest.channel))
            first, last = int(np.floor(a)) + 1, int(np.ceil(b)) - 1
            first, last = max(first, 0), min(last, n - 1)
            candidates = [i for i in range(first, last + 1)
                          if not _holds_zeroed(variance, variance_floor, i - half, i + half)]
            if not candidates:
                return None
            lowest = min(candidates, key=lambda i: smooth[i])
            window = (lowest - half, lowest + half)
            if window[0] < a + peak.fwhm or window[1] > b - peak.fwhm:
                return None
        if not _window_usable(window, n, variance, variance_floor):
            return None
        windows[side] = window
    bg_left, bg_right = windows[-1], windows[+1]
    return LocalRegions(bg_left, bg_right, (bg_left[0], bg_right[1]), [peak], "valley")


# ------------------------------------------------------------ fitting one peak


def fit_markers(x, y, markers, variance, variance_floor=1.0):
    """(FitResult or None, reason) for one fit with the given markers,
    (bg_left, bg_right, fit_region, [position]). The one place a single
    found line is handed to peak_fit -- fit_one and Align's marked-region
    fit both come here -- so a fit that raises reads the same everywhere:
    (None, "failed"). `variance_floor` is the spectrum's own
    (spectrum.variance_floor), passed to the fit.

    peak_fit (and with it scipy.optimize) is imported here, not at the
    top, so importing this module does not load it."""
    from peak_fit import FitError, fit_peaks

    bg_left, bg_right, fit_region, positions = markers
    try:
        return fit_peaks(x, y, bg_left, bg_right, fit_region, positions,
                         variance=variance, variance_floor=variance_floor), None
    except (FitError, ValueError, RuntimeError):
        return None, "failed"


def fit_one(x, y, peak, found, variance, variance_floor=1.0):
    """(FitResult or None, reason) for one peak fitted on its own, with
    its own markers: a fit window around it alone and two background
    windows read from flat, peak-free stretches beside it (see regions).
    reason is None for a fit, "skipped" when no background could be read
    on both sides, "failed" when the fit raised. Shared by
    auto-calibration, gain matching and Align (7.4.3, audit C2).

    Keeps `regions`' windows in 7.4.6, on purpose: these callers use the
    centroid and width, not the area, and the areas that are exported
    come from the refit (group_regions), which replaces these fits first.
    See regions."""
    markers = regions(peak, y, found, variance, variance_floor)
    if markers is None:
        return None, "skipped"
    return fit_markers(x, y, markers, variance, variance_floor)
