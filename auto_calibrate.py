"""Deciding which found peak is which source line, with no calibration.

This is the circular part of an automatic calibration: knowing a peak's
energy needs a calibration, and building the calibration needs the
energies. It is broken the way star trackers and point-cloud registration
break it -- guess a correspondence, see how much of the rest it explains,
and keep the guess that explains the most.

Two peaks paired with two source lines fix a straight line exactly. Every
such pairing is tried; each one predicts an energy for every other peak;
a peak whose prediction lands on a real line within the spectrum's
resolution is an inlier. The pairing with the most inliers wins, ties
broken by the tighter residual -- and then the winner has to pass a
second, independent test: the peak areas it implies must follow a
detector efficiency curve (see efficiency_scatter).

Only the STRONGEST peaks and lines are used to propose the pairing, since
trying every combination of everything is needless -- the anchors only
have to be right, and a strong peak in a calibration spectrum is far more
likely to be a strong line of the source than a contaminant. Verification
then runs against every peak and every line.

Qt-free and pure, so a match can be tested against a spectrum whose
answer is known.
"""

import hashlib
import math

import numpy as np

import peak_search
from peak_search import expected_widths  # noqa: F401  (re-exported; it lived here first)

#: Strongest peaks and lines considered when PROPOSING a pairing. The
#: cost is quadratic in each, and 10 x 15 is 4725 candidate lines --
#: fast, and enough that the true pairing is among them whenever the
#: source dominates the spectrum, which is what a calibration source is
#: for. Verification is never restricted this way.
ANCHOR_PEAKS = 10
ANCHOR_LINES = 15

#: How near a predicted energy must fall to a real line to count as an
#: inlier, in units of the FWHM expected at that channel converted to
#: energy. Half a width is generous enough to absorb the nonlinearity a
#: straight line cannot follow, and tight enough that a wrong pairing
#: does not collect inliers by accident.
INLIER_FWHM = 0.5

#: A fitted peak whose width exceeds this multiple of the width expected
#: at its channel is set aside: not an anchor, not an inlier, never
#: assigned, never exported. Real single-peak widths scatter between a
#: quarter and 1.8 times the trend on a real Eu-152 spectrum; a fit that
#: has slid onto a neighbour or absorbed background comes back at 2.3
#: times it and more, and the runaways this first existed for were ten
#: times it. Two separates them with room on both sides.
#:
#: This was three while nearby peaks were fitted together, because the
#: real half of a doublet whose other half ran away inherited its
#: partner's width. Every fit is now a single peak, so nothing
#: legitimately inherits a width -- and three let through two fits on the
#: real spectrum, one of them 674.64 keV fitted 6.3 channels off its line
#: at 2.6 times the expected width, that would have reached CalEnEff as
#: measurements.
WIDTH_OUTLIER_RATIO = 2.0

#: A refitted centroid this many expected widths from the found peak it
#: was seeded on has not fitted that peak: it has slid onto a neighbour.
#: The 674.64 keV case above landed on the 678.62 keV peak six channels
#: away, inside a fit window that had been clipped to keep it out -- a
#: window bounds the data fitted, not where the centroid may go.
REFIT_MAX_SHIFT_FWHM = 1.0

#: Two fitted centroids closer together than this many expected widths
#: are one peak fitted twice, not two peaks. Nothing is lost by dropping
#: the weaker of them: lines half a width apart are not resolved by a
#: single-peak fit anyway, so both fits describe the same blob, and
#: keeping both lets the matcher hand one physical peak two energies.
DUPLICATE_FWHM = 0.5

#: Fewer inliers than this is not a calibration, it is a coincidence.
#: Three points can be fitted by a quadratic exactly, so four is the
#: smallest number that can disagree with the fit and thereby support it.
MIN_INLIERS = 4

#: A rival solution whose gain differs by more than this is a genuinely
#: DIFFERENT calibration, not a refinement of the winner. If such a rival
#: explains as many peaks and the efficiency test cannot separate them,
#: the evidence does not choose and the match is refused.
#:
#: This is the failure this guard exists for, seen while developing it: a
#: spectrum yielding only four peaks was "matched" with all four
#: assignments wrong and an rms of 0.5 keV, because two of the four were
#: the anchors and the other two confirmed nothing that a coincidence
#: could not. A wrong calibration passes through every point it was
#: fitted to, so nothing downstream would have questioned it.
AMBIGUOUS_GAIN_RATIO = 0.05

#: Confirmations required BEYOND the two anchor peaks. The anchors are
#: fitted exactly by construction and so are not evidence for anything.
MIN_CONFIRMATIONS = 2

#: The strongest peaks in a calibration spectrum ARE the source's lines
#: -- that is what a calibration source is. So an assignment that leaves
#: most of them unexplained has found a coincidence among the weak ones,
#: however self-consistent it looks.
#:
#: The failure this catches, seen while developing it: a Co-56 spectrum
#: offered the Am-241 file matched 5 of 24 peaks at a gain of 0.028
#: instead of 0.5, every assignment wrong. Am-241's eight lines all lie
#: below 103 keV, so a small enough gain lets them drift across the
#: spectrum until some weak peaks happen to sit near them. None of the
#: strong peaks was among them.
#:
#: Three of five rather than five of five leaves room for a genuine
#: contaminant -- a background K-40 or Tl-208 line is often among the
#: strongest peaks present and belongs to no calibration source -- and
#: for a strong doublet the fitter could not resolve.
STRONG_PEAKS_CHECKED = 5
STRONG_PEAKS_REQUIRED = 3

#: The efficiency test. For a correct assignment, area / intensity is
#: the detector's full-energy-peak efficiency at that energy times a
#: constant, and an HPGe efficiency curve is smooth -- a quadratic in
#: log-log is the standard parametrisation and follows the low-energy
#: turnover as well as the power-law fall above it. For a WRONG
#: assignment the intensities belong to other lines and the ratios
#: scatter by orders of magnitude.
#:
#: Measured on a real Eu-152 spectrum: the 32 correct assignments
#: scatter about the curve by 0.12 dex (a factor 1.3); shifting every
#: assignment to the neighbouring line gives 0.76 dex (a factor 5.7).
#: The limit below is a factor of ~2.8, three times the real scatter and
#: less than half the wrong one.
EFFICIENCY_MAX_SCATTER = 0.45
#: A point this many scatters from the curve is SUSPECT -- a wrong line,
#: a misfitted area, or a genuine doublet -- and is handed back for the
#: user to see hollow on the plot rather than silently included in the
#: fit. Never tighter than 0.3 dex (a factor 2), so a tightly consistent
#: spectrum does not flag its own noise.
EFFICIENCY_SUSPECT_SIGMA = 3.0
EFFICIENCY_SUSPECT_FLOOR = 0.3
#: Fewer points than this and the curve is not constrained enough to
#: judge anything; the test is skipped, not failed.
EFFICIENCY_MIN_POINTS = 5

#: Sanity bounds on the provisional straight line. A gain outside this
#: range or an offset this large is not a spectrometer, it is a pairing
#: that happens to be arithmetically consistent.
MIN_GAIN, MAX_GAIN = 1e-3, 1e3
MAX_OFFSET = 500.0

#: The refit pass looks for a found peak within this many expected
#: widths of where the calibration says a source line should be. Half a
#: width: the calibration is already good to a fraction of a channel
#: (0.12 keV rms on the real Eu-152 spectrum, a fifth of a channel), so
#: a peak further off than that is a different peak, and claiming it
#: would export a wrong area under this line's intensity.
REFIT_SEARCH_FWHM = 0.5

#: A weak line fitted with a stronger neighbour borrows that neighbour's
#: width (refit_source_lines, 7.4.6) -- but only from a neighbour whose
#: FOUND width is within this fraction of the found-width trend at its
#: channel. A neighbour wider than that is not one line: on a LaBr3
#: Eu-152 spectrum the "1464 keV" peak is the unresolved La-138 1436 +
#: 1468 keV structure, about 1.3 times the trend, and tying 1408 keV to
#: it widened 1408 keV to 28 keV. A quarter: the found widths of single
#: lines scatter about the trend by up to about a tenth, a doublet that
#: matters is wider by a third or more.
TIE_WIDTH_TOLERANCE = 0.25

#: A refitted line is flagged as having a suspicious background when its
#: fitted FWHM is more than this fraction off the trend through the
#: fitted widths of the lines whose width was free, or when its reduced
#: chi-squared is above SUSPICIOUS_CHI2. Flagged fits are still exported
#: and listed in the summary: the user unticks a point if they disagree.
#: Twenty, not a few: on the LaBr3 Eu-152 spectrum the strong lines at
#: 122, 344 and 1408 keV (0.6-4.3 M counts) give a reduced chi-squared
#: of 43-128 from the line shape alone, with areas within 0.9 % of hand
#: fits, and a hard cut would drop the lowest efficiency point.
WIDTH_TREND_TOLERANCE = 0.10
SUSPICIOUS_CHI2 = 20.0

#: A refit whose background was read from valley windows or, as the last
#: resort, from `peak_search.regions`' searched windows is flagged unless
#: each window's outer edge lies within this many fitted FWHM of the
#: outermost fitted peak on its side (_windows_near): neither search has
#: a distance limit of its own short of 25 widths, and a window that far
#: out reads a continuum the straight line under the peak does not follow.
NEAR_WINDOW_FWHM = 5.0

#: How near an unticked energy has to be to a source line to be taken as
#: that line, in keV.
#:
#: The energies come back from the calibration dialog as the user left
#: them: normally the line's own value to full precision, since that is
#: what the automatic pass and Suggest put in the cell, but a hand-typed
#: row may be a rounded reading of it. Three tenths of a keV covers a
#: couple of decimal places and is still under half the closest spacing
#: in the sample sources -- 0.69 keV, between the 963.37 and 964.06 keV
#: lines of Eu-152 -- so it cannot reach a neighbouring line by mistake.
EXCLUDED_MATCH_KEV = 0.3

#: Rounds of the quadratic extension of an accepted pairing (match,
#: extend=True): each round refits the quadratic through every pair so
#: far and pairs what it now reaches unambiguously; it stops early when a
#: round adds nothing. gain_match._extend's count, for the same reason --
#: each round can only reach a little further than the last.
EXTEND_ROUNDS = 5

#: How far beyond the paired channel range the extension may reach in one
#: round, as a fraction of that range: a quadratic is not extrapolated far.
EXTEND_REACH = 0.25

#: How far beyond the other pairs' channel range the quadratic's re-check
#: of the straight pairs (_recheck) may judge a pair, as a fraction of
#: that range. Far wider than EXTEND_REACH on purpose: the pair a
#: straight line gets wrong under curvature is typically the OUTERMOST
#: one (on a synthetic Co-56 layout, 3253.50 keV on the 3273 keV peak, a
#: whole span above the rest at 0.25 x span it was never judged, stayed
#: in every other pair's quadratic and bent it, and correct pairs were
#: dropped instead), so the re-check must judge the top of the pairing.
#: A long extrapolation here can only cost a dropped pair, never add one
#: -- the extension has its own guards and keeps EXTEND_REACH -- and
#: dropping is capped at a quarter of the pairs.
RECHECK_REACH = 1.0

#: How many OTHER straight pairs the quadratic needs before it may judge a
#: pair beyond RECHECK_REACH (_recheck_far). With fewer, its long
#: extrapolation is not trusted: in the audit 7.3.0 sweep (S9) correct
#: far pairs with only three or four others were missed by up to nine
#: tolerances (Ba-133, 4-5 pairs), while every wrong one had five or
#: more. MIN_INLIERS + MIN_CONFIRMATIONS - 1: the floor _recheck stops
#: at, less the pair being judged.
RECHECK_FAR_OTHERS = 5


class MatchResult:
    """What the search concluded.

    `pairs` is [(peak index, energy)] -- indices into the peaks list as
    given. `reason` is set only when the search failed, and says why in
    words meant for the status line. `unusable` counts the peaks set
    aside before matching for an implausible width or area. `suspect` is
    the subset of `pairs` whose area does not sit on the efficiency curve
    the others define; `efficiency_scatter` is that curve's residual rms
    in dex, or None when there were too few points to fit one.
    `extended` counts the pairs (at the end of `pairs`) that the
    quadratic extension added beyond the straight line; `dropped` counts
    the straight-line pairs the quadratic's re-check removed (_recheck)
    before it. `gain`, `offset` and `rms` stay those of the straight line.
    """

    __slots__ = ("pairs", "gain", "offset", "rms", "reason", "considered",
                 "unusable", "suspect", "efficiency_scatter", "extended",
                 "dropped")

    def __init__(self, pairs=(), gain=0.0, offset=0.0, rms=float("inf"),
                 reason=None, considered=0, unusable=0, suspect=(),
                 efficiency_scatter=None, extended=0, dropped=0):
        self.pairs = list(pairs)
        self.gain = gain
        self.offset = offset
        self.rms = rms
        self.reason = reason
        self.considered = considered
        self.unusable = unusable
        self.suspect = list(suspect)
        self.efficiency_scatter = efficiency_scatter
        self.extended = extended
        self.dropped = dropped

    @property
    def ok(self):
        return self.reason is None and len(self.pairs) >= MIN_INLIERS

    def __repr__(self):
        if self.reason:
            return f"MatchResult(failed: {self.reason})"
        return (f"MatchResult({len(self.pairs)} pairs, gain={self.gain:.5g}, "
                f"offset={self.offset:.4g}, rms={self.rms:.3g} keV)")


# strongest_indices, usable_peaks, greedy_inliers and the MIN_GAIN /
# MAX_GAIN / MAX_OFFSET bounds are public (7.0.1; they were underscored):
# gain_match pairs two detectors' peaks with exactly these rules, so that
# the count it finds is the count match would find.


def strongest_indices(values, count):
    """Indices of the `count` largest, in their original order."""
    if len(values) <= count:
        return list(range(len(values)))
    keep = np.argsort(np.asarray(values, dtype=float))[-count:]
    return sorted(int(i) for i in keep)


def usable_peaks(fwhms, weights, expected):
    """Which fitted peaks may take part at all.

    A width the fit could not determine, a width far outside the trend,
    or a weight that is not positive -- a fitted area that came out
    negative is a component modelling background, not a line -- each
    mean the centroid is not the centroid of a peak.
    """
    return (np.isfinite(fwhms) & (fwhms > 0.0)
            & np.isfinite(weights) & (weights > 0.0)
            & np.isfinite(expected) & (fwhms <= WIDTH_OUTLIER_RATIO * expected))


def _most_pairs(low, high, channels, unit_tolerance, energies, lines):
    """[a, b] -> the most pairs greedy_inliers can return with channel
    `low` on the lower and `high` on the higher of energies[lines[a]] and
    energies[lines[b]]: the peaks whose nearest line lies within tolerance,
    with a little room for rounding. All line pairs at once."""
    e = energies[np.asarray(lines, dtype=int)]
    first = np.minimum(e[:, None], e[None, :])
    gain = np.abs(e[:, None] - e[None, :]) / (high - low)
    usable = unit_tolerance >= 0
    predicted = (first[..., None]
                 + gain[..., None] * (channels[usable] - low))
    at = np.clip(np.searchsorted(energies, predicted), 1, energies.size - 1)
    nearest = np.minimum(np.abs(predicted - energies[at - 1]),
                         np.abs(predicted - energies[at]))
    reach = gain[..., None] * unit_tolerance[usable] * (1 + 1e-9) + 1e-6
    return np.count_nonzero(nearest <= reach, axis=-1)


def greedy_inliers(channels, tolerances, energies, gain, offset):
    """Greedy one-to-one nearest matching under a provisional line.

    Greedy rather than optimal on purpose: this runs thousands of times,
    and it only has to RANK pairings. The winner is re-matched properly
    afterwards, where being exact is worth the cost.

    A negative tolerance means the peak is not to be matched at all.
    """
    count = len(energies)
    predicted = offset + gain * channels
    insertion = np.searchsorted(energies, predicted)
    order = np.argsort(np.abs(
        predicted - energies[np.clip(insertion, 0, count - 1)]))

    # Every peak's three candidate lines and their distances, computed
    # once for the whole array rather than per peak inside the loop
    # below. This function runs thousands of times per match and was two
    # thirds of the matcher's time, almost all of it in 130,000 scalar
    # searchsorted calls. The candidates and the ordering are exactly
    # what the scalar version produced -- an out-of-range neighbour is
    # given an infinite distance rather than being skipped, which comes
    # to the same thing under the minimum.
    neighbours = np.stack([insertion - 1, insertion, insertion + 1])
    inside = (neighbours >= 0) & (neighbours < count)
    safe = np.clip(neighbours, 0, count - 1)
    distances = np.where(inside, np.abs(energies[safe] - predicted), np.inf)

    taken_lines, pairs, total = set(), [], 0.0
    for k in order:
        # nearest line, checking the neighbour on each side
        best_j, best_d = -1, float("inf")
        for row in range(3):
            cand = int(safe[row, k])
            if inside[row, k] and cand not in taken_lines and distances[row, k] < best_d:
                best_j, best_d = cand, float(distances[row, k])
        if best_j < 0 or best_d > tolerances[k]:
            continue
        taken_lines.add(best_j)
        pairs.append((int(k), best_j))
        total += best_d * best_d
    rms = math.sqrt(total / len(pairs)) if pairs else float("inf")
    return pairs, rms


def efficiency_scatter(energies, areas, intensities):
    """(rms in dex, per-point residuals in dex) of log10(area/intensity)
    about a quadratic in log10(energy) -- or (None, None) with fewer than
    EFFICIENCY_MIN_POINTS usable points.

    This is what makes a set of assignments physically consistent rather
    than merely arithmetically consistent: the ratios must trace one
    smooth efficiency curve. Points with a non-positive energy, area or
    intensity are left out of the fit and get NaN residuals.
    """
    e = np.asarray(energies, dtype=float)
    a = np.asarray(areas, dtype=float)
    i = np.asarray(intensities, dtype=float)
    ok = np.isfinite(e) & np.isfinite(a) & np.isfinite(i) & (e > 0) & (a > 0) & (i > 0)
    residuals = np.full(e.shape, np.nan)
    if int(ok.sum()) < EFFICIENCY_MIN_POINTS:
        return None, residuals
    x = np.log10(e[ok])
    y = np.log10(a[ok] / i[ok])
    degree = 2 if ok.sum() >= 6 else 1
    coefficients = np.polyfit(x, y, degree)
    residuals[ok] = y - np.polyval(coefficients, x)
    return float(np.sqrt(np.mean(residuals[ok] ** 2))), residuals


def extend_quadratic(pairs, xs, x_ok, ys, tolerance, y_ok=None, refused=(),
                     reach=EXTEND_REACH):
    """The pairs a quadratic y(x) through `pairs` reaches unambiguously,
    in rounds (EXTEND_ROUNDS) -- only the new ones, as [(x index, y)].

    The one extension core (7.3.1, audit C2): automatic calibration runs
    it with x = peak channels and y = line energies (_extend), the gain
    match with x = CH1 and y = CH0 centroids (gain_match._extend). Two
    copies had drifted -- 7.2.1's guards reached only one of them.

    `pairs` is [(index into xs, y value)]. A free x (x_ok, unpaired) takes
    its nearest free y (y_ok, its value not already paired) only when

    - it lies within `reach` (a fraction of the paired x range, by
      default EXTEND_REACH) beyond that range: a quadratic is not
      extrapolated far,
    - the quadratic is rising there (past its turning point a falling
      curve would map a higher x onto a lower y),
    - the nearest y is within `tolerance(x index, y index, slope)`,
    - the runner-up free y is more than twice as far (sou_io.match_line's
      rule for an unambiguous nearest),
    - no other free x lands nearer that y (mutual), and
    - (x index, y value) is not in `refused`.

    Anything less is left unpaired, not guessed.
    """
    xs = np.asarray(xs, dtype=float)
    ys = np.asarray(ys, dtype=float)
    y_ok = np.ones(ys.size, dtype=bool) if y_ok is None else np.asarray(y_ok, dtype=bool)
    paired = list(pairs)
    refused = set(refused)
    added_all = []
    for _round in range(EXTEND_ROUNDS):
        x = xs[[k for k, _v in paired]]
        y = np.asarray([v for _k, v in paired], dtype=float)
        coefficients = np.polynomial.polynomial.polyfit(x, y, 2)
        taken_x = {k for k, _v in paired}
        taken_y = {v for _k, v in paired}
        lo, hi = float(x.min()), float(x.max())
        margin = reach * (hi - lo)
        free_x = [k for k in range(xs.size)
                  if x_ok[k] and k not in taken_x
                  and lo - margin <= xs[k] <= hi + margin]
        free_j = [j for j in range(ys.size) if y_ok[j] and float(ys[j]) not in taken_y]
        if not free_x or not free_j:
            break
        free_y = ys[free_j]
        predicted = np.polynomial.polynomial.polyval(xs[free_x], coefficients)
        slope = coefficients[1] + 2.0 * coefficients[2] * xs[free_x]
        added = []
        for i, k in enumerate(free_x):
            if not slope[i] > 0.0:
                continue
            d = np.abs(free_y - predicted[i])
            order = np.argsort(d)
            nearest = float(d[order[0]])
            if not nearest <= tolerance(k, free_j[order[0]], slope[i]):
                continue
            if order.size > 1 and not d[order[1]] > 2.0 * nearest:
                continue
            value = float(free_y[order[0]])
            if free_x[int(np.argmin(np.abs(predicted - value)))] != k:
                continue
            if (int(k), value) in refused:
                continue  # a pair the re-check dropped is not made again
            added.append((int(k), value))
        if not added:
            break
        added.sort()
        paired.extend(added)
        added_all.extend(added)
    return added_all


def _extend(pairs, channels, expected, usable, energies, inlier_fwhm,
            dropped=()):
    """The pairs a quadratic through the accepted `pairs` reaches
    unambiguously -- only the new ones, as [(peak index, energy)]: the
    shared extend_quadratic in energy, a free peak's tolerance being
    `inlier_fwhm` of its expected width converted to keV by the
    quadratic's slope there.

    `dropped`: the straight-line pairs _recheck dropped. None of them is
    ever made again -- their peak and line are free, and each may be
    paired otherwise, but never with each other.
    """
    return extend_quadratic(
        pairs, channels, usable, energies,
        lambda k, _j, slope: inlier_fwhm * expected[k] * slope,
        refused=dropped)


def _recheck_ratios(remaining, channels, expected, inlier_fwhm):
    """How far the quadratic through the other `remaining` pairs misses
    each pair, in `inlier_fwhm` of its expected width (converted to keV by
    that quadratic's slope) -- one ratio per pair, None where the pair
    cannot be judged (see _recheck)."""
    ratios = []
    for i, (k, energy) in enumerate(remaining):
        others = remaining[:i] + remaining[i + 1:]
        x = channels[[o for o, _e in others]]
        if np.unique(x).size < 3:
            ratios.append(None)  # no quadratic through fewer than three channels
            continue
        y = np.asarray([e for _o, e in others], dtype=float)
        coefficients = np.polynomial.polynomial.polyfit(x, y, 2)
        lo, hi = float(x.min()), float(x.max())
        reach = RECHECK_REACH * (hi - lo)
        channel = float(channels[k])
        if not lo - reach <= channel <= hi + reach:
            ratios.append(None)
            continue
        slope = coefficients[1] + 2.0 * coefficients[2] * channel
        if not slope > 0.0:
            ratios.append(None)
            continue
        miss = abs(float(np.polynomial.polynomial.polyval(channel, coefficients))
                   - energy)
        ratios.append(miss / (inlier_fwhm * expected[k] * slope))
    return ratios


def _recheck_far(pairs, channels, expected, inlier_fwhm, energies):
    """The straight-line pairs BEYOND RECHECK_REACH of the others that the
    quadratic through those others puts on a different source line -- to
    be dropped, as [(peak index, energy)]. (audit 7.3.0, S9)

    _recheck cannot judge such a pair, and on a germanium Co-56 spectrum
    with about 2% curvature the one it misses is the top one: the
    straight line puts 3273.08 keV on the 3253.50 keV peak (or the
    reverse), more than a span above the rest. A long extrapolation can
    miss by several tolerances on its own, so a miss alone is not
    enough. A far pair is dropped only when all of these hold:

    - at least RECHECK_FAR_OTHERS other pairs, on three or more distinct
      channels, and none of them contradicted among themselves
      (_recheck_ratios, the pair left out) -- the curve is sound,
    - the quadratic is rising at the pair,
    - its prediction misses the paired line by more than one tolerance
      (`inlier_fwhm` of the expected width, by the slope), and
    - ANOTHER source line is nearest the prediction, the paired line more
      than twice as far (sou_io.match_line's unambiguous-nearest rule):
      the curve recognises a different line there.

    Only dropped, never re-paired: _extend keeps EXTEND_REACH, so the
    peak stays unpaired. In the S9 sweep the wrong top pairs missed by
    9.8-12.5 tolerances with the swapped line within 1.04; no correct
    far pair with five or more others missed by more than 2.05, and none
    had another line nearer.
    """
    pairs = list(pairs)
    if len(pairs) - 1 < RECHECK_FAR_OTHERS:
        return []
    lines = np.asarray(energies, dtype=float)
    far = []
    for i, (k, energy) in enumerate(pairs):
        others = pairs[:i] + pairs[i + 1:]
        x = channels[[o for o, _e in others]]
        if np.unique(x).size < 3:
            continue
        lo, hi = float(x.min()), float(x.max())
        reach = RECHECK_REACH * (hi - lo)
        channel = float(channels[k])
        if lo - reach <= channel <= hi + reach:
            continue  # _recheck's to judge
        coefficients = np.polynomial.polynomial.polyfit(
            x, np.asarray([e for _o, e in others], dtype=float), 2)
        slope = coefficients[1] + 2.0 * coefficients[2] * channel
        if not slope > 0.0:
            continue
        tolerance = inlier_fwhm * expected[k] * slope
        predicted = float(np.polynomial.polynomial.polyval(channel, coefficients))
        miss = abs(predicted - energy)
        if not miss > tolerance:
            continue
        alternatives = lines[lines != energy]
        if alternatives.size == 0:
            continue
        if not 2.0 * float(np.min(np.abs(alternatives - predicted))) < miss:
            continue
        rest = _recheck_ratios(others, channels, expected, inlier_fwhm)
        if any(r is not None and r > 1.0 for r in rest):
            continue
        far.append((k, energy))
    return far


def _recheck(pairs, channels, expected, inlier_fwhm, energies=None):
    """The straight-line pairs a quadratic through the others clearly
    contradicts -- to be dropped, as [(peak index, energy)].

    Under strong curvature the straight line can put one line of a close
    doublet on the other's peak: the pair sits inside the straight
    line's window and passes every check, while the quadratic through
    the rest predicts a different line there. Each pair is judged by the
    quadratic through all the OTHER remaining pairs, its miss measured in
    `inlier_fwhm` of its expected width (converted to keV by that
    quadratic's slope); a pair is contradicted when it misses by more
    than one such tolerance (_recheck_ratios).

    Of the contradicted pairs, ONE is dropped per round, and the rest are
    judged again without it: the one whose removal leaves the others
    least contradicted -- fewest still missing by more than a tolerance,
    then the smallest largest miss; a tie goes to the larger miss of its
    own. Not simply the worst: a wrong pair bends the quadratic through
    the others, so a correct pair far from the rest can miss THAT curve
    by more than the wrong one misses its own. On a real LaBr3 Eu-152 run
    1100.07 keV sat on the ~1087 keV component, 13 keV off; it bent the
    others' quadratic so 1408.013 keV (on the straight line to 0.00 of a
    tolerance) missed by 1.53 tolerances against 1100's 1.27, and
    worst-first dropped 1408 first, then 1100. Without 1100 alone,
    1408 misses by 0.08.

    Only a pair within RECHECK_REACH of the others' channel range, where
    their quadratic is still rising, can be judged, and only when the
    others sit on at least three distinct channels; any other is kept.
    It stops once MIN_INLIERS + MIN_CONFIRMATIONS pairs remain. A
    quadratic that contradicts more than a quarter of the pairs (at least
    one allowed) is not trusted at all: then nothing more is dropped.

    Given the source's `energies`, a pair beyond RECHECK_REACH is first
    judged by the stricter _recheck_far (audit 7.3.0, S9); what it drops
    is dropped before the rounds above, and kept dropped. Without
    `energies` no far pair is judged.
    """
    remaining = list(pairs)
    far = []
    if energies is not None:
        far = _recheck_far(remaining, channels, expected, inlier_fwhm, energies)
        remaining = [pair for pair in remaining if pair not in far]
    dropped = list(far)
    limit = len(far) + max(1, len(pairs) // 4)
    while len(remaining) > MIN_INLIERS + MIN_CONFIRMATIONS:
        ratios = _recheck_ratios(remaining, channels, expected, inlier_fwhm)
        contradicted = [i for i, r in enumerate(ratios) if r is not None and r > 1.0]
        if not contradicted:
            break
        if len(dropped) + 1 > limit:
            return far

        def left_after(i):
            rest = _recheck_ratios(remaining[:i] + remaining[i + 1:],
                                   channels, expected, inlier_fwhm)
            judged = [r for r in rest if r is not None]
            return (sum(1 for r in judged if r > 1.0),
                    max(judged, default=0.0), -ratios[i])

        choice = min(contradicted, key=left_after)
        dropped.append(remaining.pop(choice))
    return dropped


def match(peak_channels, peak_fwhms, peak_weights, line_energies,
          line_intensities=None, inlier_fwhm=INLIER_FWHM, extend=True):
    """Assign source lines to peaks with no prior calibration.

    `peak_weights` ranks peaks for anchor selection and, being the fitted
    areas, feeds the efficiency test. A peak whose weight is not positive
    is never assigned; see usable_peaks. `line_intensities` rank the lines
    and feed the efficiency test too; without them the first
    ANCHOR_LINES are used and the efficiency test is skipped.

    Returns a MatchResult. Failure is reported, never guessed at: a
    calibration built on a wrong pairing looks entirely reasonable, since
    it passes through every point it was fitted to.

    `extend`: once the straight-line pairing has passed every check, pair
    the lines a quadratic through it reaches unambiguously (_extend) --
    a LaBr3 detector's high lines can sit outside the straight line's
    window. Before it, the quadratic re-checks the straight-line pairs
    and drops those it clearly contradicts, one at a time, each time the
    one whose removal leaves the rest most consistent (_recheck; counted
    in `dropped`; never more than a quarter of them -- if it contradicts
    more, it is not trusted and drops none). A dropped pair's peak and
    line are free for _extend to pair again, but never with each other
    -- under strong curvature a straight line can put one line of a
    close doublet on the other's peak. Both run only on an accepted result, and the acceptance
    is not re-run, so they never turn a refusal into an acceptance or the
    reverse; the efficiency gate judges the straight-line pairs alone.
    After a drop the straight-line efficiency curve is taken over the
    straight pairs that remain. The suspect
    flagging that follows keeps the straight-line pairs' verdict from the
    straight-line efficiency curve alone, exactly as without the
    extension, so a wrong added pair cannot make a correct straight pair
    suspect; the added pairs are judged too, against the curve through
    all the pairs, and only they may be flagged by that pass.
    `efficiency_scatter` is the straight-line kept-curve value.
    gain_match passes False: its own _extend does this on the gain map.
    """
    channels = np.asarray(peak_channels, dtype=float)
    fwhms = np.asarray(peak_fwhms, dtype=float)
    weights = np.asarray(peak_weights, dtype=float)
    energies = np.asarray(sorted(line_energies), dtype=float)

    if channels.size < MIN_INLIERS:
        return MatchResult(reason=(
            f"only {channels.size} peak(s) were fitted; at least "
            f"{MIN_INLIERS} are needed to establish a calibration"))
    if energies.size < 2:
        return MatchResult(reason="the source file has fewer than two lines")

    expected = expected_widths(channels, fwhms)
    usable = usable_peaks(fwhms, weights, expected)
    usable_count = int(np.count_nonzero(usable))
    unusable = int(channels.size - usable_count)
    if usable_count < MIN_INLIERS:
        return MatchResult(reason=(
            f"only {usable_count} of {channels.size} fitted peaks have a "
            f"plausible width and area; at least {MIN_INLIERS} are needed "
            f"to establish a calibration"), unusable=unusable)

    # The tolerance in channels, before the gain is known. From the
    # resolution the spectrum as a whole establishes, never from the
    # peak's own width -- see WIDTH_OUTLIER_RATIO for the failure that
    # taught this. Negative for a peak that must not be matched.
    unit_tolerance = np.where(usable, expected * inlier_fwhm, -1.0)

    anchor_p = [i for i in strongest_indices(np.where(usable, weights, -np.inf), ANCHOR_PEAKS)
                if usable[i]]
    intensity_of = None
    if line_intensities is None:
        anchor_l = list(range(min(ANCHOR_LINES, energies.size)))
    else:
        order = np.argsort(np.asarray(line_energies, dtype=float))
        sorted_int = np.asarray(line_intensities, dtype=float)[order]
        anchor_l = strongest_indices(sorted_int, ANCHOR_LINES)
        intensity_of = dict(zip(energies.tolist(), sorted_int.tolist()))

    best = MatchResult(reason="no consistent assignment was found")
    # Best solution whose gain is incompatible with the winner's, kept so
    # an unresolvable tie can be recognised rather than broken arbitrarily.
    rival = MatchResult()
    considered = 0
    for ai in range(len(anchor_p)):
        for aj in range(ai + 1, len(anchor_p)):
            i, j = anchor_p[ai], anchor_p[aj]
            if channels[j] == channels[i]:
                continue
            lo_c, hi_c = (i, j) if channels[i] < channels[j] else (j, i)
            most = _most_pairs(channels[lo_c], channels[hi_c], channels,
                               unit_tolerance, energies, anchor_l)
            for bi in range(len(anchor_l)):
                for bj in range(bi + 1, len(anchor_l)):
                    p, q = anchor_l[bi], anchor_l[bj]
                    lo_e, hi_e = (p, q) if energies[p] < energies[q] else (q, p)
                    span_c = channels[hi_c] - channels[lo_c]
                    span_e = energies[hi_e] - energies[lo_e]
                    if span_c <= 0 or span_e <= 0:
                        continue
                    gain = span_e / span_c
                    if not (MIN_GAIN <= gain <= MAX_GAIN):
                        continue
                    offset = energies[lo_e] - gain * channels[lo_c]
                    if abs(offset) > MAX_OFFSET:
                        continue
                    considered += 1
                    # Most hypotheses cannot reach the best or the rival
                    # whatever greedy_inliers finds; it is not called for
                    # them (7.5.0: about 10 times faster, same result).
                    if most[bi, bj] < len(best.pairs) and (
                            most[bi, bj] < len(rival.pairs)
                            or abs(best.gain - gain) / best.gain
                            <= AMBIGUOUS_GAIN_RATIO):
                        continue
                    tolerances = gain * unit_tolerance
                    pairs, rms = greedy_inliers(channels, tolerances, energies,
                                          gain, offset)
                    better = (len(pairs) > len(best.pairs)
                              or (len(pairs) == len(best.pairs) and rms < best.rms))
                    if better:
                        # the outgoing winner becomes a rival if its gain
                        # is incompatible with the new one
                        if (best.pairs and gain > 0 and best.gain > 0
                                and abs(best.gain - gain) / gain > AMBIGUOUS_GAIN_RATIO
                                and len(best.pairs) > len(rival.pairs)):
                            rival = best
                        best = MatchResult(
                            pairs=[(k, float(energies[m])) for k, m in pairs],
                            gain=gain, offset=offset, rms=rms, considered=considered)
                    elif (pairs and best.gain > 0
                          and abs(best.gain - gain) / best.gain > AMBIGUOUS_GAIN_RATIO
                          and (len(pairs) > len(rival.pairs)
                               or (len(pairs) == len(rival.pairs) and rms < rival.rms))):
                        rival = MatchResult(
                            pairs=[(k, float(energies[m])) for k, m in pairs],
                            gain=gain, offset=offset, rms=rms)

    best.considered = considered
    best.unusable = unusable
    if len(best.pairs) < MIN_INLIERS or len(best.pairs) < 2 + MIN_CONFIRMATIONS:
        return MatchResult(
            reason=(f"no assignment matched more than {len(best.pairs)} peak(s) "
                    f"to the source; the spectrum may not be this nuclide, or "
                    f"too few of its lines were found"),
            considered=considered, unusable=unusable)

    def scatter_of_pairs(pairs):
        if intensity_of is None or not pairs:
            return None, None
        idx = [k for k, _e in pairs]
        e = [en for _k, en in pairs]
        return efficiency_scatter(e, weights[idx], [intensity_of[en] for en in e])

    def scatter_of(result):
        return scatter_of_pairs(result.pairs)

    best_scatter, best_residuals = scatter_of(best)

    # Over every peak, usable or not: a strong peak set aside for its
    # width still counts against the match, since the ratio below
    # already allows for a couple of them.
    strongest = strongest_indices(peak_weights, STRONG_PEAKS_CHECKED)
    matched_rows = {k for k, _e in best.pairs}
    strong_hits = sum(1 for k in strongest if k in matched_rows)
    if strong_hits < min(STRONG_PEAKS_REQUIRED, len(strongest)):
        return MatchResult(
            reason=(f"only {strong_hits} of the {len(strongest)} strongest peaks "
                    f"could be identified; the spectrum does not look like this "
                    f"source"),
            considered=considered, unusable=unusable)

    if len(rival.pairs) >= len(best.pairs):
        # Equal counts. The efficiency test is independent evidence: if
        # one candidate's areas trace an efficiency curve and the other's
        # do not, that one is right. If neither is clearly better, refuse.
        rival_scatter, _r = scatter_of(rival)
        decided = False
        if best_scatter is not None and rival_scatter is not None:
            if best_scatter < 0.5 * rival_scatter:
                decided = True
            elif rival_scatter < 0.5 * best_scatter:
                best, best_scatter, best_residuals = rival, rival_scatter, _r
                best.considered, best.unusable = considered, unusable
                decided = True
        if not decided:
            return MatchResult(
                reason=(f"two different calibrations explain the spectrum equally "
                        f"well ({len(best.pairs)} peaks each, gains "
                        f"{best.gain:.4g} and {rival.gain:.4g} keV/channel); "
                        f"assign two peaks by hand to settle it"),
                considered=considered, unusable=unusable)

    if best_scatter is not None and best_scatter > EFFICIENCY_MAX_SCATTER:
        return MatchResult(
            reason=(f"the peak areas do not follow a detector efficiency curve "
                    f"under this assignment (scatter a factor of "
                    f"{10 ** best_scatter:.1f} about the curve); the lines are "
                    f"probably paired wrongly"),
            considered=considered, unusable=unusable)

    # Accepted. Only now may the pairing grow, so nothing added here can
    # have decided the acceptance.
    if extend:
        # The quadratic first re-checks the straight pairs and drops those
        # it clearly contradicts (never more than a quarter of them; if it
        # contradicts more, it is not trusted and drops none), so that
        # their peaks (and lines) are free for _extend to pair again --
        # never a dropped peak with its dropped line.
        # The acceptance above was decided on the
        # original pairing and is not re-run; the straight pairs'
        # efficiency verdict is taken over the pairs that remain.
        dropped = _recheck(best.pairs, channels, expected, inlier_fwhm, energies)
        if dropped:
            best.pairs = [pair for pair in best.pairs if pair not in dropped]
            best.dropped = len(dropped)
            best_scatter, best_residuals = scatter_of(best)
        added = _extend(best.pairs, channels, expected, usable, energies, inlier_fwhm,
                        dropped)
        if added:
            straight_count = len(best.pairs)
            best.pairs = best.pairs + added
            best.extended = len(added)
            all_scatter, all_residuals = scatter_of(best)

    if best_scatter is not None:
        limit = max(EFFICIENCY_SUSPECT_SIGMA * best_scatter, EFFICIENCY_SUSPECT_FLOOR)
        straight = best.pairs[:len(best_residuals)]
        best.suspect = [pair for pair, r in zip(straight, best_residuals)
                        if np.isfinite(r) and abs(r) > limit]
        if best.extended and all_scatter is not None:
            # the added pairs, judged against the curve through all
            all_limit = max(EFFICIENCY_SUSPECT_SIGMA * all_scatter,
                            EFFICIENCY_SUSPECT_FLOOR)
            best.suspect += [pair for pair, r in zip(best.pairs[straight_count:],
                                                     all_residuals[straight_count:])
                             if np.isfinite(r) and abs(r) > all_limit]
        # Report the scatter of the curve that SURVIVES, not the one the
        # doubted points distorted. A suspect point is already kept out
        # of the calibration fit and out of the export -- it opens
        # unticked -- so a number computed with it in describes a curve
        # nothing downstream uses.
        #
        # This is not cosmetic. On a real Eu-152 spectrum one peak in a
        # crowded triplet was flagged suspect, correctly, and still
        # carried the reported scatter from 0.045 to 0.078 on its own --
        # which is what made a better-fitting peak shape look worse than
        # the one it would replace.
        #
        # Deliberately NOT iterated: dropping a point lowers the scatter,
        # which lowers the limit, which can flag another. One pass is
        # enough to stop a known-bad point inflating the number, and
        # chasing the sequence risks trimming a spectrum down to whatever
        # happens to be self-consistent.
        kept = [pair for pair in best.pairs[:len(best_residuals)]
                if pair not in best.suspect]
        kept_scatter, _kept_residuals = scatter_of_pairs(kept)
        best.efficiency_scatter = (
            best_scatter if kept_scatter is None else kept_scatter
        )
    return best


# --------------------------------------------------------------- fitting


class AutoFitOutcome:
    """What the automatic fitting pass produced.

    `results` are FitResults ready to commit to a spectrum, one per
    fitted peak, in channel order. `peaks` is (result index, PeakResult)
    in the same order, which is what the matcher and the calibration
    dialog see. `broad` counts the found peaks set aside as not being
    photopeaks; `skipped` the photopeaks that had no clear background on
    both sides; `failed` the fits that did not converge; `runaway` those
    that converged on something other than the peak they were seeded on;
    `duplicate` those that landed on a peak another fit had already
    taken. None of those stops the rest.
    """

    __slots__ = ("results", "peaks", "attempted", "failed", "skipped", "broad",
                 "runaway", "duplicate")

    def __init__(self, results, peaks, attempted, failed, skipped, broad,
                 runaway=0, duplicate=0):
        self.results = results
        self.peaks = peaks
        self.attempted = attempted
        self.failed = failed
        self.skipped = skipped
        self.broad = broad
        self.runaway = runaway
        self.duplicate = duplicate


def _settle(fitted, runaways=None):
    """(FitResults worth keeping, runaways dropped, duplicates dropped).

    A single-peak fit is free to walk out of the window it was seeded in,
    and on a crowded spectrum it does. Of 67 fits attempted on a real
    Eu-152 spectrum, ten came back as something other than the peak they
    were seeded on: components up to eighteen times the width of that
    spectrum's own peaks, three of them with a negative area, two of
    them sitting on a peak another fit had already caught. Committed,
    each is a peak in Fit Results that is not in the spectrum, and the
    matcher is free to name it -- while the fit window was still
    widening onto close neighbours, two fits of one peak gave it two
    different energies, 1084.00 and 1085.84 keV.

    So a fit is dropped when it converged on something other than the
    peak it was seeded on -- displaced by more than REFIT_MAX_SHIFT_FWHM
    of the expected width, wider than WIDTH_OUTLIER_RATIO of it, or with
    no positive area -- and, of two fits that landed on the same peak,
    the one with the smaller area goes. This is the same guard the refit
    pass applies, for the same reason and against the same trend through
    the FITTED widths rather than each peak's own width.

    `runaways`, when a list, receives the (seed, result) pairs dropped as
    runaways (refit_source_lines tries such a line again further down its
    chain of backgrounds).
    """
    if not fitted:
        return [], 0, 0
    widths = expected_widths([result.peaks[0].position for _p, result in fitted],
                             [result.peaks[0].fwhm for _p, result in fitted])
    sound, runaway = [], 0
    for (seed, result), expected in zip(fitted, widths):
        one = result.peaks[0]
        if _ran_away(one, seed, expected):
            runaway += 1
            if runaways is not None:
                runaways.append((seed, result))
            continue
        sound.append((result, one, float(expected)))

    # Strongest first, so the fit that actually caught the peak is the
    # one kept and the stray that landed beside it is the one dropped.
    kept, duplicate = [], 0
    for entry in sorted(sound, key=lambda s: -s[1].area):
        if any(abs(entry[1].position - other.position) < DUPLICATE_FWHM * entry[2]
               for _r, other, _e in kept):
            duplicate += 1
            continue
        kept.append(entry)
    kept.sort(key=lambda s: s[1].position)
    return [result for result, _one, _expected in kept], runaway, duplicate


def fit_found_peaks(x, y, found, link_widths=True, variance=None, variance_floor=1.0):
    """Fit every photopeak among `found`, one at a time.

    Individual fits, each with its own markers -- that is what the user
    does by hand, and it keeps one bad neighbour from spoiling a good
    peak. Broad features are set aside first and never fitted, but they
    stay in the list every fit is told about, so no fit window reaches
    into one and no background is read from one.

    A fit that raises is dropped and counted, never allowed to abort the
    pass. `link_widths` is accepted for the caller's convenience and has
    no effect on a single-peak fit. `variance` is the spectrum's
    propagated per-channel variance, or None for counts read from a
    file, exactly as the interactive Fit passes it, and `variance_floor`
    its spectrum.variance_floor (one count in its own units).
    """
    fitted, attempted, failed, skipped, broad = _fit_each(x, y, found, variance,
                                                          variance_floor)
    results, runaway, duplicate = _settle(fitted)
    peaks = [(index, one)
             for index, result in enumerate(results) for one in result.peaks]
    return AutoFitOutcome(results, peaks, attempted, failed, skipped, broad,
                          runaway, duplicate)


def _fit_each(x, y, found, variance, variance_floor=1.0):
    """(fitted, attempted, failed, skipped, broad): every photopeak among
    `found` fitted on its own, in channel order, as [(seed, FitResult)]
    -- the loop fit_found_peaks and gain_match._fit_significant share
    (7.3.1, audit C8); each then settles the fits its own way."""
    peaks_to_fit, broad = peak_search.reject_broad(found)
    fitted = []
    attempted = failed = skipped = 0
    for peak in sorted(peaks_to_fit, key=lambda p: p.channel):
        result, reason = peak_search.fit_one(x, y, peak, found, variance, variance_floor)
        if reason == "skipped":
            skipped += 1
            continue
        attempted += 1
        if result is None or not result.peaks:
            failed += 1
            continue
        fitted.append((peak, result))
    return fitted, attempted, failed, skipped, len(broad)


# ------------------------------------------------------------ the whole run


def _plural(count, noun):
    return f"{count} {noun}{'' if count == 1 else 's'}"


class AutoCalibration:
    """Everything one automatic run produced: the peaks found, the fits
    made from them, and what the matcher made of those.

    The fits are kept whether or not the match succeeded -- they are
    real fits of real peaks, and the user can still assign them by hand.
    """

    __slots__ = ("found", "fits", "match", "compression")

    def __init__(self, found, fits, match, compression=1):
        self.found = found
        self.fits = fits
        self.match = match
        self.compression = compression

    @property
    def results(self):
        """FitResults to commit to the spectrum, in channel order."""
        return self.fits.results

    @property
    def peaks(self):
        """Every fitted PeakResult, in the order the matcher indexed."""
        return [peak for _index, peak in self.fits.peaks]

    @property
    def pairs(self):
        """[(channel, energy)] on the FITTED centroids -- what the
        calibration dialog restores from, and since these are the very
        centroids it will list, each lands on its own row exactly."""
        peaks = self.peaks
        return [(peaks[k].position, energy) for k, energy in self.match.pairs]

    @property
    def suspect_energies(self):
        """Energies of the assignments the efficiency test doubts. The
        dialog opens with these UNTICKED and hollow on the plot: still
        assigned, so the user sees what was doubted and why, but out of
        the fit until they decide otherwise."""
        return tuple(energy for _k, energy in self.match.suspect)

    def summary(self, existing_fits, source_name):
        """One line for the status bar, honest about every count: what
        was found, what was set aside, what could not be fitted, what was
        identified, and that nothing already on the spectrum was
        touched."""
        fits = self.fits
        text = (f"{len(self.found)} peaks found, {fits.broad} broad features set aside; "
                f"fits: {fits.attempted} attempted, {fits.failed} failed, "
                f"{fits.skipped} skipped for want of a clear background, "
                f"{fits.runaway} that strayed and {fits.duplicate} that "
                f"repeated another dropped; "
                f"{len(self.peaks)} peaks fitted, ")
        if self.match.ok:
            text += f"{len(self.match.pairs)} identified in {source_name}"
            if self.match.suspect:
                text += (f", {len(self.match.suspect)} of them left out of the fit as "
                         f"suspect (area off the efficiency curve)")
            if self.match.extended:
                text += (f", {self.match.extended} of them reached by a quadratic "
                         f"beyond the straight line")
            if self.match.dropped:
                text += (f", {_plural(self.match.dropped, 'straight-line pair')} "
                         f"dropped as contradicted by the quadratic")
        else:
            text += f"none identified: {self.match.reason}"
        # Set aside is not the same as unidentified, and a user counting
        # rows against the source deserves to know which it was.
        if self.match.unusable:
            text += (f" ({self.match.unusable} set aside for an implausible "
                     f"width or area)")
        if existing_fits:
            text += f"; {_plural(existing_fits, 'fit')} already on the spectrum "
            text += "were kept." if existing_fits != 1 else "was kept."
        else:
            text += "; no fits were on the spectrum before."
        if self.compression > 1:
            text += (f"; peaks searched at {self.compression}x compression "
                     f"(they are too wide for a full-resolution search)")
        return text


def find_candidates(counts, sensitivity=peak_search.DEFAULT_SENSITIVITY,
                    variance=None, variance_floor=1.0):
    """(found, factor): the peaks the automatic calibration and the
    CalEnEff refit both start from.

    `variance` is the spectrum's propagated variance (None for raw
    counts) and `variance_floor` its one count in its own units; both go
    to every search made here, the compression choice's included, so a
    scaled spectrum finds what its raw counts do (audit 7.4.2, A5).

    The search only reports peaks 1.2-60 channels wide, so on a wide-peak
    (LaBr3) spectrum it is run at the compression the gain match would
    choose; `found` is in full-resolution channels either way, and the
    fits made from it stay at full resolution. A germanium spectrum
    chooses factor 1, which is the plain full-resolution search.
    """
    import gain_match

    counts = np.asarray(counts, dtype=float)
    factor = gain_match.best_compression(counts, sensitivity, variance, variance_floor)
    return peak_search.search_compressed(counts, factor, sensitivity,
                                         variance, variance_floor), factor


class CandidateCache:
    """find_candidates answers, kept per spectrum and sensitivity, so the
    dialog's live count, Run and the CalEnEff refit share one search
    (7.3.1, audit P1: each search fits every peak at four compressions,
    and the three used to run it two or three times over).

    The key is the spectrum's CONTENT -- its length and a digest of its
    counts as float64, and of its variance when it has one -- with the
    variance floor and the sensitivity: everything find_candidates
    depends on. An answer is therefore never handed out for counts it was
    not made from, whether the caller passes another array, a copy, or
    the same array changed in place since.
    """

    def __init__(self):
        self._answers = {}

    @staticmethod
    def _digest(values):
        values = np.ascontiguousarray(values, dtype=float)
        return values.shape, hashlib.blake2b(values.tobytes(), digest_size=16).digest()

    @classmethod
    def _key(cls, counts, sensitivity, variance, variance_floor):
        shape, digest = cls._digest(counts)
        if variance is None:
            noise = None
        else:
            # A scalar floor, or one value per channel: digested alike.
            noise = cls._digest(variance) + cls._digest(variance_floor)
        return shape, digest, noise, float(sensitivity)

    def get(self, counts, sensitivity=peak_search.DEFAULT_SENSITIVITY,
            variance=None, variance_floor=1.0):
        """find_candidates(counts, sensitivity, variance, variance_floor),
        searched at most once."""
        key = self._key(counts, sensitivity, variance, variance_floor)
        if key not in self._answers:
            self._answers[key] = find_candidates(counts, sensitivity,
                                                 variance, variance_floor)
        return self._answers[key]


def _search(counts, sensitivity, candidates, variance=None, variance_floor=1.0):
    """find_candidates, through the CandidateCache `candidates` when one
    is given."""
    if candidates is None:
        return find_candidates(counts, sensitivity, variance, variance_floor)
    return candidates.get(counts, sensitivity, variance, variance_floor)


def calibrate(x, counts, lines, sensitivity=peak_search.DEFAULT_SENSITIVITY,
              variance=None, link_widths=True, candidates=None, variance_floor=1.0):
    """search -> fit -> match, as the dialog runs it. `lines` are the
    SourceLines of the loaded .sou file. `candidates` is a CandidateCache
    to take the peak search from (the dialog's), or None to search.

    Total: every outcome, including finding nothing, comes back as an
    AutoCalibration whose match carries the reason, so the caller has one
    path and the status line one source of truth.
    """
    found, factor = _search(counts, sensitivity, candidates, variance, variance_floor)
    if not found:
        return AutoCalibration(found, AutoFitOutcome([], [], 0, 0, 0, 0), MatchResult(
            reason="no peaks were found at this sensitivity; lower it"), factor)
    fits = fit_found_peaks(x, counts, found, link_widths=link_widths,
                           variance=variance, variance_floor=variance_floor)
    peaks = [peak for _index, peak in fits.peaks]
    if not peaks:
        # Say which way they were lost. "Could not be fitted" reads as a
        # solver failure, and it usually is not: on a crowded spectrum
        # the fits succeed and are then dropped for landing somewhere
        # other than the peak they were seeded on.
        why = ", ".join(
            f"{count} {what}" for count, what in (
                (fits.broad, "set aside as broad features"),
                (fits.skipped, "with no clear background"),
                (fits.failed, "that would not fit"),
                (fits.runaway, "whose fit strayed"),
                (fits.duplicate, "repeating another fit"),
            ) if count
        )
        return AutoCalibration(found, fits, MatchResult(
            reason=(f"none of the {len(found)} peaks found could be fitted"
                    + (f": {why}" if why else ""))), factor)
    result = match([p.position for p in peaks], [p.fwhm for p in peaks],
                   [p.area for p in peaks],
                   [line.energy for line in lines],
                   [line.intensity for line in lines])
    return AutoCalibration(found, fits, result, factor)


# --------------------------------------------- the refit for CalEnEff


class RefitOutcome:
    """What refitting the source's lines produced, once the calibration
    is known.

    `results` are one FitResult per line fitted; `pairs` the matching
    [(fitted channel, energy)]. The line is always `result.peaks[0]`; any
    further peak in a result is either a found neighbour fitted with it
    (PeakResult.context) or a listed line fitted beside it (`alongside`);
    neither becomes an efficiency point. A blended line's share of its peak is
    not decided here but where every efficiency point is made,
    caleneff_export.share_blended_areas, so the automatic run and the
    hand-assigned dialog cannot disagree about it.

    The counts say what happened to every other line: `outside` the
    spectrum's range, `invisible` with no found peak where the
    calibration puts it, `alongside` with no found peak of its own but
    inside a stronger line's fit window, so fitted there as a second
    peak, `blended` into a stronger line that the same found peak
    already accounts for, `skipped` for want of a clear background,
    `failed` to converge, `runaway` when the fit converged on something
    other than the peak it was seeded on -- too wide, displaced, or with
    no positive area -- which is dropped rather than exported as a
    measurement of that line, and `excluded` when the user unticked it
    in the calibration dialog. `compression` is the factor the peaks
    were searched at (1 when none; see find_candidates).

    `steps` holds, for each of `results`, which background its fit used
    (refit_source_lines): 1 the local group, with the pinned lines beside
    it if any, 2 the group without them after that failed, 3 valley
    windows, 4 the old searched
    windows of `peak_search.regions`. `suspicious` are the energies (keV)
    of exported lines whose fit was flagged (off the width trend, a
    reduced chi-squared above SUSPICIOUS_CHI2, or windows from step 3 or
    4 far from the peaks); they are exported all the same.
    """

    __slots__ = ("results", "pairs", "outside", "invisible", "alongside",
                 "blended", "skipped", "failed", "runaway", "excluded", "compression",
                 "steps", "suspicious")

    def __init__(self):
        self.compression = 1
        self.results, self.pairs = [], []
        self.steps, self.suspicious = [], []
        self.outside = self.invisible = self.alongside = self.blended = 0
        self.skipped = self.failed = self.runaway = self.excluded = 0

    def summary(self, source_name):
        parts = [f"{_plural(len(self.results), 'line')} of {source_name} refitted for CalEnEff"]
        for count, what in ((self.outside, "outside the spectrum"),
                            (self.invisible, "with no visible peak"),
                            (self.alongside, "fitted beside a stronger neighbour"),
                            (self.blended, "blended into a stronger neighbour, "
                                           "the area shared by intensity"),
                            (self.skipped, "without a clear background"),
                            (self.failed, "that would not fit"),
                            (self.runaway, "whose fit ran onto a neighbour or the background"),
                            (self.excluded, "left unticked in the calibration")):
            if count:
                parts.append(f"{count} {what}")
        if self.suspicious:
            energies = ", ".join(f"{energy:.1f}" for energy in self.suspicious)
            parts.append(f"{_plural(len(self.suspicious), 'fit')} with a suspicious "
                         f"background ({energies} keV)")
        return "; ".join(parts) + "."


def _unticked(lines, excluded):
    """The energies of `lines` the user unticked, matched to the nearest
    line within EXCLUDED_MATCH_KEV. An excluded energy that matches no
    line is ignored rather than guessed at."""
    chosen = set()
    for value in excluded or ():
        nearest = min(lines, key=lambda line: abs(line.energy - value), default=None)
        if nearest is not None and abs(nearest.energy - value) <= EXCLUDED_MATCH_KEV:
            chosen.add(nearest.energy)
    return chosen


def _ran_away(peak, seed, expected):
    """Whether a fitted `peak` converged on something other than the found
    peak `seed` it was seeded on: not finite, no positive area, wider
    than WIDTH_OUTLIER_RATIO of `expected`, or moved by more than
    REFIT_MAX_SHIFT_FWHM of it. The one rule, used by _settle and by the
    refit's per-step check."""
    expected = float(expected)
    return (not math.isfinite(expected) or not math.isfinite(peak.fwhm)
            or not math.isfinite(peak.position) or not (peak.area > 0.0)
            or peak.fwhm > WIDTH_OUTLIER_RATIO * expected
            or abs(peak.position - seed.channel) > REFIT_MAX_SHIFT_FWHM * expected)


def _windows_near(result, limit=NEAR_WINDOW_FWHM):
    """Whether each background window's outer edge lies within `limit`
    fitted FWHM of the outermost peak of `result` on that side -- the
    peak beyond which the window sits. False when that peak's position or
    width is not finite."""
    peaks = [peak for peak in result.peaks if math.isfinite(peak.position)]
    if not peaks:
        return False
    left = min(peaks, key=lambda peak: peak.position)
    right = max(peaks, key=lambda peak: peak.position)
    if not (math.isfinite(left.fwhm) and math.isfinite(right.fwhm)):
        return False
    return (left.position - result.left_bg_region[0] <= limit * left.fwhm
            and result.right_bg_region[1] - right.position <= limit * right.fwhm)


def _width_ties(group, n_beside, expected_of):
    """(width_ties for fit_peaks, whether the target's width is free) for
    fitting `group` (target first, then its neighbours) followed by
    `n_beside` pinned lines.

    Neighbours' widths are free: they are nuisance parameters, and one of
    them may be an unresolved doublet. The target's width is tied to the
    strongest group peak (by found prominence) whose found width is
    within TIE_WIDTH_TOLERANCE of the found-width trend at its channel,
    when that peak is stronger than the target, scaled by the ratio of
    their expected widths: a weak line borrows its width from a strong
    neighbour along the resolution trend. Otherwise it is free. A pinned
    line's width is the target's (ratio 1): tied to the target, or to
    the target's own source with the target's ratio, since fit_peaks
    does not chain ties."""
    target = group[0]
    admissible = [i for i in range(1, len(group))
                  if abs(group[i].fwhm - expected_of(group[i]))
                  <= TIE_WIDTH_TOLERANCE * expected_of(group[i])]
    source = max(admissible, key=lambda i: group[i].prominence, default=None)
    if source is not None and not group[source].prominence > target.prominence:
        source = None
    first = len(group)
    if source is None:
        return {first + j: (0, 1.0) for j in range(n_beside)}, True
    ratio = expected_of(target) / expected_of(group[source])
    ties = {0: (source, ratio)}
    ties.update({first + j: (source, ratio) for j in range(n_beside)})
    return ties, False


def refit_source_lines(x, counts, lines, calibration,
                       sensitivity=peak_search.DEFAULT_SENSITIVITY, variance=None,
                       excluded=(), candidates=None, variance_floor=1.0):
    """Fit every source line that is visibly present, with its
    neighbours, against a background read beside them.

    The calibration says where each line should be; a found photopeak
    within REFIT_SEARCH_FWHM of that is fitted, seeded at the found
    centroid rather than the predicted one. Lines the calibration puts
    outside the spectrum, lines with nothing above the noise where they
    should be, and lines that land on a peak already claimed by a
    stronger line are counted, not exported -- an area fitted where there
    is no peak is a number, not a measurement, and it would sit on the
    efficiency curve as if it were one.

    The background (7.4.6). A line is fitted together with the found
    neighbours whose tails reach its background windows
    (`peak_search.group_regions`): each window is BG_WINDOW_FWHM wide,
    LOCAL_BG_INNER_FWHM found widths beyond the outermost peak of the
    group on its side, and the background is a straight line floating in
    the fit (fit_peaks' fit_background) over the region spanning both
    windows. An isolated line is a group of one, with the same windows.
    Until 7.4.6 the windows were searched outward for a stretch clear of
    every found peak (`peak_search.regions`) and the line through them
    was fixed: on a LaBr3 Eu-152 spectrum that read the background of
    867, 964 and 1408 keV 150-250 keV away and got their areas +9 %,
    -11 % and -14 % wrong. Each neighbour's width is free; the line's own
    width is free when it is the strongest peak of its group and
    otherwise borrowed from the strongest neighbour on the width trend
    (_width_ties). Neighbours are marked `context` on their PeakResult:
    they are drawn and logged with the fit, appear in fit exports marked
    as context, and never become efficiency or calibration points
    (caleneff_export.committed_peaks and Calibrate from Fitted Peaks
    leave them out). The first of
    these that gives a fit wins (`steps` on the outcome says which):

    1. the group, with the listed lines beside it (below) if any;
    2. the group without them, when there were some and 1 failed;
    3. valley windows (`peak_search.valley_regions`), the line alone
       (with the lines beside it, then without), when no group can be
       built or its fits fail;
    4. the old searched windows with the fixed line, as before 7.4.6 --
       so no line fitted then is skipped or failed now.

    A fit in steps 1-3 whose line, or any of its neighbours, ran away
    (_ran_away, against the found-width trend) counts as that step
    failing. When even `regions` finds no background the line is
    skipped, and when every fit raises it failed. A step 1-3 fit that
    passes that check but that _settle, against the trend through the
    fitted widths, then drops as a runaway is fitted again from the next
    step of its chain (at most three rounds).

    After all lines are fitted, a fit is flagged (`suspicious`) when its
    line's fitted FWHM is more than WIDTH_TREND_TOLERANCE off the trend
    through the fitted widths of the lines whose width was free, its
    reduced chi-squared is above SUSPICIOUS_CHI2, or it came from step 3
    or 4 with a window farther than NEAR_WINDOW_FWHM fitted widths out
    (_windows_near). Flagged fits are exported all the same.

    Two kinds of neighbour with no found peak of their own used to hand
    their counts to the line being fitted:

    - A weaker line close enough to land on the SAME found peak is part
      of that peak, unresolved, and its counts are in the fitted area.
      It is counted here as blended; the area is shared by intensity when
      the efficiency points are made, by caleneff_export.share_blended_areas
      -- the one place that does it for the hand-assigned route as well.
    - A listed line with no found peak of its own but inside this line's
      fit region is added to the fit as a further peak, its position held
      where the calibration puts it and its width the line's. It is
      modelled only so that its counts are not counted as the line's; it
      is not exported (nor marked context: blend sharing relies on it
      sitting on its line). On a real Eu-152 spectrum the 566.44 keV line
      put 18% on top of 563.99 keV this way, and on a real Ra-226 one the
      Bi-214 line at 386.77 keV put 80% on top of 388.89 keV.

    `excluded` are the energies the user unticked in the calibration
    dialog. They are not fitted and not exported: the reason a point is
    unticked in an automatic run is that its area does not sit on the
    efficiency curve the others trace, which is exactly the number
    CalEnEff would be fed. An unticked line still claims its peak, so a
    weaker line blended into it does not inherit the peak's whole area,
    and an unticked line blended into a stronger one still takes its
    share.

    `candidates` is a CandidateCache to take the peak search from, as in
    calibrate.
    """
    from peak_fit import FitError, fit_peaks

    outcome = RefitOutcome()
    unticked = _unticked(lines, excluded)
    counts = np.asarray(counts, dtype=float)
    found, outcome.compression = _search(counts, sensitivity, candidates,
                                         variance, variance_floor)
    photopeaks, _broad = peak_search.reject_broad(found)
    if not photopeaks:
        outcome.invisible = len(lines) - len(unticked)
        outcome.excluded = len(unticked)
        return outcome
    photopeaks.sort(key=lambda p: p.channel)
    centres = np.array([p.channel for p in photopeaks])
    widths = expected_widths(centres, [p.fwhm for p in photopeaks])
    trend_of = {id(p): float(w) for p, w in zip(photopeaks, widths)}

    def expected_of(peak):
        if id(peak) in trend_of:
            return trend_of[id(peak)]
        return float(np.interp(peak.channel, centres, widths))

    claims = {}
    unclaimed = []
    for line in lines:
        try:
            channel = float(calibration.invert(line.energy))
        except Exception:
            outcome.outside += 1
            continue
        if not math.isfinite(channel) or channel < 0 or channel > counts.size - 1:
            outcome.outside += 1
            continue
        k = int(np.argmin(np.abs(centres - channel)))
        if abs(centres[k] - channel) > REFIT_SEARCH_FWHM * widths[k]:
            unclaimed.append((line, channel))
            continue
        claims.setdefault(k, []).append(line)

    def beside_in(fit_region):
        return [(i, other, channel) for i, (other, channel) in enumerate(unclaimed)
                if fit_region[0] <= channel <= fit_region[1]]

    def local_fit(local, beside):
        """The fit of `local`'s group plus the pinned `beside` lines, with
        a floating background; (result, target width free), or None when
        it raised or a group peak ran away."""
        group = local.group
        first = len(group)
        ties, free = _width_ties(group, len(beside), expected_of)
        try:
            result = fit_peaks(
                x, counts, local.bg_left, local.bg_right, local.fit_region,
                [p.channel for p in group] + [channel for _i, _o, channel in beside],
                link_widths=False, fit_background=True, width_ties=ties or None,
                fixed_params={f"pos_{first + j}": channel
                              for j, (_i, _o, channel) in enumerate(beside)} or None,
                variance=variance, variance_floor=variance_floor,
            )
        except (FitError, ValueError, RuntimeError):
            return None
        if any(_ran_away(fitted, seed, expected_of(seed))
               for fitted, seed in zip(result.peaks, group)):
            return None
        for fitted in result.peaks[1:first]:
            fitted.context = True
        return result, free

    def chain(peak, after=0):
        """The first fit of `peak` down the chain of backgrounds, starting
        after step `after`: (result, step, target width free, indices of
        the unclaimed lines fitted beside it), or "skipped" / "failed"."""
        group = peak_search.group_regions(peak, counts, found, variance, variance_floor)
        if group is not None:
            beside = beside_in(group.fit_region)
            for step, with_lines in [(1, beside)] + ([(2, [])] if beside else []):
                if step > after:
                    done = local_fit(group, with_lines)
                    if done is not None:
                        return done + (step, {i for i, _o, _c in with_lines})
        if after < 3:
            valley = peak_search.valley_regions(peak, counts, found, variance, variance_floor)
            if valley is not None:
                beside = beside_in(valley.fit_region)
                for with_lines in ([beside] if beside else []) + [[]]:
                    done = local_fit(valley, with_lines)
                    if done is not None:
                        return done + (3, {i for i, _o, _c in with_lines})
        # The last resort is the refit as it was before 7.4.6, exactly.
        region = peak_search.regions(peak, counts, found, variance, variance_floor)
        if region is None:
            return "skipped"
        bg_left, bg_right, fit_region, positions = region
        beside = beside_in(fit_region)
        if beside:
            first = len(positions)
            try:
                return (fit_peaks(
                    x, counts, bg_left, bg_right, fit_region,
                    list(positions) + [channel for _i, _o, channel in beside],
                    variance=variance, variance_floor=variance_floor,
                    fixed_params={f"pos_{first + j}": channel
                                  for j, (_i, _o, channel) in enumerate(beside)},
                ), True, 4, {i for i, _o, _c in beside})
            except (FitError, ValueError, RuntimeError):
                pass
        try:
            return (fit_peaks(x, counts, bg_left, bg_right, fit_region, positions,
                              variance=variance, variance_floor=variance_floor),
                    True, 4, set())
        except (FitError, ValueError, RuntimeError):
            return "failed"

    fitted, how = [], {}
    for k in sorted(claims):
        candidates = claims[k]
        line = max(candidates, key=lambda l: l.intensity)
        outcome.blended += len(candidates) - 1
        if line.energy in unticked:
            outcome.excluded += 1
            continue
        done = chain(photopeaks[k])
        if isinstance(done, str):
            setattr(outcome, done, getattr(outcome, done) + 1)
            continue
        result, free, step, used = done
        how[id(result)] = (step, free, used)
        fitted.append((photopeaks[k], result, line))

    # The same judgement the identification pass applies before it trusts
    # a fit, applied here before a fit is EXPORTED -- and against the same
    # trend it uses, the one through the FITTED widths. Judging against
    # the search's widths instead, as this did, is 1.8 times looser: the
    # search reads a width off a smoothed copy, which on a real Eu-152
    # spectrum came out 5.03 channels where the fits say 2.83. Nothing
    # wrong had reached an export, but this is the more consequential of
    # the two paths and had the weaker gate.
    #
    # The per-step check in local_fit can only use the found widths (the
    # fitted trend exists once every line is fitted), so a local fit may
    # pass it and still be a runaway here. Such a line is fitted again
    # from the next step of its chain, and everything settled again; at
    # most three rounds, since each moves a line at least one step on. A
    # line whose chain has nothing further keeps its runaway fit, which
    # is then dropped and counted as before.
    for _round in range(3):
        runaways = []
        _settle([(seed, result) for seed, result, _l in fitted], runaways)
        dropped = {id(result) for _seed, result in runaways if how[id(result)][0] < 4}
        retried = False
        for index, (seed, result, line) in enumerate(fitted):
            if id(result) not in dropped:
                continue
            done = chain(seed, after=how[id(result)][0])
            if isinstance(done, str):
                continue
            again, free, step, used = done
            how[id(again)] = (step, free, used)
            fitted[index] = (seed, again, line)
            retried = True
        if not retried:
            break
    beside_a_fit = set().union(*(how[id(result)][2] for _s, result, _l in fitted))
    outcome.alongside = len(beside_a_fit)
    outcome.invisible = len(unclaimed) - outcome.alongside

    kept, runaway, _duplicate = _settle([(seed, result) for seed, result, _l in fitted])
    outcome.runaway += runaway
    by_id = {id(result): line for _seed, result, line in fitted}

    # The sanity gate: the trend through the widths the fits measured
    # freely (a borrowed width cannot vouch for itself), every line judged
    # against it. Fits whose width was not free carry NaN and are left
    # out of the trend but still get a value from it.
    free_width = [r.peaks[0].fwhm if how[id(r)][1] else np.nan for r in kept]
    trend = expected_widths([r.peaks[0].position for r in kept] * 2,
                            free_width + [np.nan] * len(kept))[len(kept):]
    for result, expected in zip(kept, trend):
        step = how[id(result)][0]
        one = result.peaks[0]
        flagged = (
            (math.isfinite(float(expected))
             and abs(one.fwhm - expected) > WIDTH_TREND_TOLERANCE * expected)
            or (result.reduced_chi2 is not None and result.reduced_chi2 > SUSPICIOUS_CHI2)
            or (step >= 3 and not _windows_near(result))
        )
        energy = by_id[id(result)].energy
        outcome.results.append(result)
        outcome.pairs.append((one.position, energy))
        outcome.steps.append(step)
        if flagged:
            outcome.suspicious.append(energy)
    return outcome
