"""The automatic refit reads its background beside the line (7.4.6).

refit_source_lines fits each claimed line together with the found
neighbours whose tails reach its background windows, against a straight
line floating in the fit over windows 2.5-4.0 found widths beyond the
outermost group peak (peak_search.group_regions). Before 7.4.6 it searched
outward for windows clear of every found peak and fixed a straight line
through them (peak_search.regions); on a LaBr3 Eu-152 spectrum that read
867, 964 and 1408 keV's background 150-250 keV away and got their areas
+9 %, -11 % and -14 % wrong.

Synthetic spectra with energy == channel, as in test_refit_neighbours.py,
so every line sits exactly where it is drawn and every area is known.
Where a scenario is meant to show the old method failing, the old fit is
made on the same counts as a CONTROL.
"""

import math

import numpy as np
import pytest

import auto_calibrate
import peak_fit
import peak_search
from calibration import Calibration
from peak_fit import FitError, channel_indices, fit_peaks
from sou_io import SourceLine

SIGMA = 2.0
FWHM = 2.0 * math.sqrt(2.0 * math.log(2.0)) * SIGMA
CHANNELS = 3000
#: energy == channel
IDENTITY = Calibration(kind="linear", a=0.0, b=1.0)
#: Well-separated peaks elsewhere, so the width trend has something to
#: stand on, as it would in a real spectrum.
ISOLATED = [(400.0, 80000.0), (700.0, 60000.0), (1500.0, 50000.0), (2400.0, 40000.0)]
TARGET = 1200.0


def _spectrum(peaks, seed, continuum=None):
    """Poisson counts of a flat 40-count continuum (or `continuum(x)`)
    plus Gaussians (centre, area[, sigma])."""
    x = np.arange(CHANNELS, dtype=float)
    mean = np.full(CHANNELS, 40.0) if continuum is None else continuum(x)
    for peak in ISOLATED + list(peaks):
        centre, area = peak[:2]
        sigma = peak[2] if len(peak) > 2 else SIGMA
        mean = mean + (area / (sigma * math.sqrt(2.0 * math.pi))
                       * np.exp(-0.5 * ((x - centre) / sigma) ** 2))
    return np.random.default_rng(seed).poisson(mean).astype(float)


def _line(energy, intensity):
    return SourceLine(energy, 0.01, intensity, 0.01 * intensity)


def _refit(counts, energies):
    """The refit with every ISOLATED line and `energies` [(energy, area)]
    listed, intensity proportional to area."""
    source = ([_line(centre, area / 200.0) for centre, area in ISOLATED]
              + [_line(energy, area / 200.0) for energy, area in energies])
    return auto_calibrate.refit_source_lines(channel_indices(CHANNELS), counts, source,
                                             IDENTITY)


def _fit_of(refit, energy):
    found = [(result, step) for result, (_c, e), step
             in zip(refit.results, refit.pairs, refit.steps) if e == energy]
    assert len(found) == 1, f"{energy} keV exported {len(found)} times"
    return found[0]


def _found(counts):
    """The found peaks and the found-width trend at each photopeak, as the
    refit has them."""
    found, _factor = auto_calibrate._search(counts, peak_search.DEFAULT_SENSITIVITY, None)
    photopeaks, _broad = peak_search.reject_broad(found)
    photopeaks.sort(key=lambda p: p.channel)
    widths = auto_calibrate.expected_widths([p.channel for p in photopeaks],
                                            [p.fwhm for p in photopeaks])
    return found, {p.channel: float(w) for p, w in zip(photopeaks, widths)}


def _nearest(found, channel):
    return min(found, key=lambda p: abs(p.channel - channel))


def _old_area(counts, channel):
    """The refit's fit before 7.4.6: regions' searched windows, fixed line."""
    found, _trend = _found(counts)
    markers = peak_search.regions(_nearest(found, channel), counts, found)
    return fit_peaks(channel_indices(CHANNELS), counts, *markers).peaks[0].area


# --- a line between two strong neighbours, on a curved continuum -------------


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_line_between_two_strong_neighbours_is_fitted_with_them(seed):
    def hump(x):    # a curved continuum: a broad bump under the triplet
        return 40.0 + 2000.0 * np.exp(-0.5 * ((x - TARGET) / 100.0) ** 2)

    left, right = TARGET - 5.0 * FWHM, TARGET + 5.0 * FWHM
    peaks = [(left, 200000.0), (TARGET, 50000.0), (right, 200000.0)]
    counts = _spectrum(peaks, seed, hump)
    refit = _refit(counts, peaks)

    result, step = _fit_of(refit, TARGET)
    assert step == 1
    assert [p.position for p in result.peaks[1:]] == pytest.approx([left, right], abs=1.0)
    assert all(p.context for p in result.peaks[1:])
    assert not result.peaks[0].context
    assert result.peaks[0].area == pytest.approx(50000.0, rel=0.03)

    # CONTROL: the old windows, read far out past the neighbours, put a
    # straight line under the bump that misses its curvature.
    assert abs(_old_area(counts, TARGET) / 50000.0 - 1.0) > 0.05


# --- the target's width -------------------------------------------------------


@pytest.mark.parametrize("seed", [1, 2])
def test_weak_target_borrows_its_width(seed):
    neighbour = TARGET + 3.0 * FWHM
    peaks = [(TARGET, 30000.0), (neighbour, 200000.0)]     # 15 %
    counts = _spectrum(peaks, seed)
    refit = _refit(counts, peaks)
    found, trend = _found(counts)

    result, step = _fit_of(refit, TARGET)
    assert step == 1
    line, other = result.peaks
    assert other.context
    ratio = (trend[_nearest(found, TARGET).channel]
             / trend[_nearest(found, neighbour).channel])
    assert line.fwhm == pytest.approx(other.fwhm * ratio, rel=1e-6)
    assert line.area == pytest.approx(30000.0, rel=0.03)


def test_a_pinned_line_takes_the_targets_width_without_a_chain():
    """A pinned "beside" line has the target's width (ratio 1). When the
    target borrows its width, the pinned line is tied to the same source
    with the same ratio, since fit_peaks does not chain ties."""
    from peak_search import FoundPeak

    def found(channel, fwhm, prominence):
        return FoundPeak(channel=channel, fwhm=fwhm, prominence=prominence,
                         significance=50.0, height=prominence)

    target, strong = found(100.0, 5.0, 100.0), found(120.0, 6.0, 1000.0)
    expected = {100.0: 5.0, 120.0: 6.0}.get
    ties, free = auto_calibrate._width_ties(
        [target, strong], 1, lambda p: expected(p.channel))
    assert not free
    assert ties == {0: (1, pytest.approx(5.0 / 6.0)), 2: (1, pytest.approx(5.0 / 6.0))}

    # The target the strongest: free, and the pinned line tied to it.
    ties, free = auto_calibrate._width_ties(
        [strong, target], 1, lambda p: expected(p.channel))
    assert free and ties == {2: (0, 1.0)}


def _ties_of_target_fit(monkeypatch, counts, peaks):
    """width_ties of the local fit whose first peak is the target."""
    calls = []
    original = peak_fit.fit_peaks

    def spy(*args, **kwargs):
        if kwargs.get("fit_background"):
            calls.append((list(args[5]), kwargs.get("width_ties")))
        return original(*args, **kwargs)

    monkeypatch.setattr(peak_fit, "fit_peaks", spy)
    _refit(counts, peaks)
    target_fits = [(positions, ties) for positions, ties in calls if positions[0] == TARGET]
    assert target_fits and len(target_fits[0][0]) == 2      # the group of two
    return target_fits[0][1] or {}


def test_off_trend_neighbour_is_not_a_tie_source(monkeypatch):
    """An unresolved doublet is found as one peak 1.4 times the trend
    width (LaBr3's "1464 keV", La-138 1436 + 1468 keV): its width says
    nothing about the line beside it, so the line's width stays free."""
    centre = TARGET + 3.0 * FWHM
    doublet = [(TARGET, 30000.0), (centre - 2.0, 100000.0), (centre + 2.0, 100000.0)]
    counts = _spectrum(doublet, 1)
    found, trend = _found(counts)
    seen = _nearest(found, centre)
    assert seen.fwhm > 1.3 * trend[seen.channel]      # the scenario: off the trend

    listed = [(TARGET, 30000.0), (centre, 200000.0)]
    assert 0 not in _ties_of_target_fit(monkeypatch, counts, listed)

    # CONTROL: one line of the same strength there, on the trend, is a source.
    single = _spectrum([(TARGET, 30000.0), (centre, 200000.0)], 1)
    assert 0 in _ties_of_target_fit(monkeypatch, single, listed)


# --- the fallback chain -------------------------------------------------------


def test_group_fit_failure_falls_back_to_valley_then_old_windows(monkeypatch):
    peaks = [(TARGET, 30000.0), (TARGET + 3.0 * FWHM, 200000.0)]
    counts = _spectrum(peaks, 1)
    original = peak_fit.fit_peaks
    attempted = []

    def local_fits_fail(*args, **kwargs):
        if kwargs.get("fit_background"):
            attempted.append(len(args[5]))
            raise FitError("forced")
        return original(*args, **kwargs)

    monkeypatch.setattr(peak_fit, "fit_peaks", local_fits_fail)
    refit = _refit(counts, peaks)
    monkeypatch.setattr(peak_fit, "fit_peaks", original)

    # Steps 1-3 were tried -- the target's group of two and its valley fit
    # of one -- before the old windows took over.
    assert 2 in attempted and 1 in attempted
    assert refit.steps == [4] * len(refit.results)
    assert refit.skipped == 0 and refit.failed == 0
    assert len(refit.results) == len(ISOLATED) + 2
    found, _trend = _found(counts)
    for result, (channel, _energy) in zip(refit.results, refit.pairs):
        markers = peak_search.regions(_nearest(found, channel), counts, found)
        old = fit_peaks(channel_indices(CHANNELS), counts, *markers)
        assert result.peaks[0].area == old.peaks[0].area
        assert result.left_bg_region == old.left_bg_region
        assert result.right_bg_region == old.right_bg_region

    # CONTROL: unforced, none of them needs the old windows.
    assert set(_refit(counts, peaks).steps) == {1}


def test_a_fit_settle_drops_is_fitted_again_further_down_the_chain(monkeypatch):
    """The per-step check judges against the found widths (the fitted
    trend only exists once every line is fitted). A step-1 fit that passes
    it but that _settle, against the fitted-width trend, drops as a
    runaway must fall through to a later step, not take the line with it."""
    peaks = [(TARGET, 100000.0)]
    counts = _spectrum(peaks, 1)
    original = peak_fit.fit_peaks
    tampered = []

    def first_group_fit_too_wide(*args, **kwargs):
        result = original(*args, **kwargs)
        if kwargs.get("fit_background") and list(args[5]) == [TARGET] and not tampered:
            result.peaks[0].fwhm *= 2.2         # 2.2 fitted widths: a runaway
            tampered.append(result)
        return result

    monkeypatch.setattr(peak_fit, "fit_peaks", first_group_fit_too_wide)
    refit = _refit(counts, peaks)
    monkeypatch.setattr(peak_fit, "fit_peaks", original)

    # The scenario: the tampered fit passes the per-step check (found
    # widths) but not _settle's (fitted widths).
    assert len(tampered) == 1
    found, trend = _found(counts)
    seed = _nearest(found, TARGET)
    assert not auto_calibrate._ran_away(tampered[0].peaks[0], seed, trend[seed.channel])
    _kept, dropped, _dup = auto_calibrate._settle(
        [(_nearest(found, c), r) for r, (c, _e) in zip(refit.results, refit.pairs)
         if _e != TARGET] + [(seed, tampered[0])])
    assert dropped == 1

    result, step = _fit_of(refit, TARGET)
    assert step > 1 and result is not tampered[0]
    assert refit.runaway == 0 and refit.skipped == 0 and refit.failed == 0
    assert result.peaks[0].area == pytest.approx(100000.0, rel=0.03)


# --- the sanity gate ----------------------------------------------------------


@pytest.mark.parametrize("seed", [1, 2])
def test_suspicious_fit_is_flagged_and_still_exported(seed):
    wide = (1000.0, 100000.0, 1.25 * SIGMA)     # 25 % wider than every other line
    counts = _spectrum([wide], seed)
    refit = _refit(counts, [wide[:2]])

    assert refit.suspicious == [1000.0]
    assert 1000.0 in [energy for _c, energy in refit.pairs]
    assert "1 fit with a suspicious background (1000.0 keV)" in refit.summary("test")

    # CONTROL: the same line at the common width is not flagged.
    plain = _refit(_spectrum([wide[:2]], seed), [wide[:2]])
    assert plain.suspicious == []
    assert "suspicious" not in plain.summary("test")


def test_windows_near_measures_from_the_outermost_peak_on_each_side():
    peak = peak_fit.PeakResult(position=100.0, position_err=0.0, fwhm=4.0, fwhm_err=0.0,
                               area=1.0, area_err=0.0, amplitude=1.0, sigma=1.7)
    far = peak_fit.PeakResult(position=130.0, position_err=0.0, fwhm=4.0, fwhm_err=0.0,
                              area=1.0, area_err=0.0, amplitude=1.0, sigma=1.7)
    result = peak_fit.FitResult(left_bg_region=(80.0, 85.0), right_bg_region=(140.0, 149.0),
                                fit_region=(80.0, 149.0), background_slope=0.0,
                                background_intercept=0.0, peaks=[peak, far])
    assert auto_calibrate._windows_near(result)           # 20 and 19 ch: within 5 x 4
    result.right_bg_region = (140.0, 151.0)               # 21 ch beyond 130
    assert not auto_calibrate._windows_near(result)


# --- one method for every line ------------------------------------------------


def test_isolated_line_uses_local_windows():
    counts = _spectrum([], 1)
    refit = _refit(counts, [])
    found, _trend = _found(counts)
    assert refit.steps == [1] * len(ISOLATED)
    for result, (channel, energy) in zip(refit.results, refit.pairs):
        seen = _nearest(found, channel)
        assert len(result.peaks) == 1
        assert result.left_bg_region == pytest.approx(
            (seen.channel - 4.0 * seen.fwhm, seen.channel - 2.5 * seen.fwhm))
        assert result.right_bg_region == pytest.approx(
            (seen.channel + 2.5 * seen.fwhm, seen.channel + 4.0 * seen.fwhm))
        assert result.fit_region == pytest.approx(
            (result.left_bg_region[0], result.right_bg_region[1]))
        assert result.fit_background
        assert result.peaks[0].area == pytest.approx(dict(ISOLATED)[energy], rel=0.03)
