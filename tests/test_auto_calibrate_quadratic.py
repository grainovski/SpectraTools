"""The quadratic extension of a confirmed pairing (auto_calibrate.match,
extend=True).

A LaBr3 detector is not linear: its high lines can sit several widths
off the best straight line, outside the window greedy_inliers allows
them. Once the straight-line pairing is accepted, match fits a quadratic
through it and pairs further lines -- only where the pairing is
unambiguous (gain_match._extend's rules: inside half an expected width,
runner-up line more than twice as far, mutual nearest).

The synthetic layout is Co-56 at 0.45 keV/channel, offset 0, with energy
= 0.45 * ch + QUADRATIC * ch**2.
"""

import os
import warnings

import numpy as np
import pytest

import auto_calibrate
import peak_search
from auto_calibrate import match
from peak_fit import channel_indices
from sou_io import load_sou
from spe_io import load_spe
from synthetic_calibration import (
    source_file,
    spectrum_from_source,
    wrong_assignments,
)
from test_labr_eu152_source import LABR_SOU, spectrum

OFFSET = 0.0
GAIN = 0.45
#: The strongest curvature at which the straight match is still sound on
#: every seed: a q scan over seeds 1-20 (5e-7 to 1.1e-6) found 20/20
#: accepted with no wrong straight pair up to 8e-7, and wrong straight
#: pairs from 8.5e-7 up (the 3253/3273 keV doublet; see the doublet test
#: below). Measured at 8e-7: the top line, 3548 keV, sits 0.24 to 0.77
#: FWHM off the straight line match() accepts, and the extension adds
#: 3 to 5 pairs per seed, 86 over the sweep.
QUADRATIC = 8e-7
#: Where the straight match itself goes wrong: it pairs the 3273 keV peak
#: with 3253.50 keV. The quadratic's re-check (auto_calibrate._recheck)
#: drops that pair; see the doublet test below.
STRONG_QUADRATIC = 1.6e-6

FIXTURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures")


def _peaks(sou, quadratic, seed=1):
    counts = spectrum_from_source(source_file(sou), OFFSET, GAIN, seed=seed,
                                  quadratic=quadratic)
    x = np.arange(len(counts), dtype=float)
    fitted = auto_calibrate.fit_found_peaks(x, counts, peak_search.search(counts))
    return [p for _i, p in fitted.peaks]


def _both_ways(peaks, lines):
    args = ([p.position for p in peaks], [p.fwhm for p in peaks],
            [p.area for p in peaks], [line.energy for line in lines],
            [line.intensity for line in lines])
    return match(*args, extend=False), match(*args, extend=True)


def test_the_extension_pairs_lines_the_straight_line_misses():
    peaks = _peaks("co56.sou", QUADRATIC, seed=1)
    straight, extended = _both_ways(peaks, load_sou(source_file("co56.sou")))
    assert straight.ok, straight.reason
    assert extended.ok, extended.reason
    # the must-fail control: without the extension, at least two fewer
    assert len(straight.pairs) + 2 <= len(extended.pairs)
    assert straight.extended == 0
    assert extended.extended >= 2
    assert extended.extended == len(extended.pairs) - len(straight.pairs)
    # the extension only adds: every straight pair is still there
    assert set(straight.pairs) <= set(extended.pairs)
    positions = [p.position for p in peaks]
    assert wrong_assignments(extended.pairs, positions, OFFSET, GAIN,
                             quadratic=QUADRATIC) == []


def test_the_extension_never_adds_a_wrong_pair():
    """Judged on the pairs the extension ADDED only: the straight pairs
    are the straight matcher's, which this does not change."""
    lines = load_sou(source_file("co56.sou"))
    accepted = added_total = 0
    for seed in range(1, 21):
        peaks = _peaks("co56.sou", QUADRATIC, seed=seed)
        straight, result = _both_ways(peaks, lines)
        if not result.ok:
            continue
        accepted += 1
        added = [pair for pair in result.pairs if pair not in straight.pairs]
        added_total += len(added)
        positions = [p.position for p in peaks]
        assert wrong_assignments(added, positions, OFFSET, GAIN,
                                 quadratic=QUADRATIC) == [], seed
    # a sweep that accepts or adds nothing proves nothing
    assert accepted >= 15
    assert added_total >= 20


# --- the quadratic re-checks the straight pairs (match, extend=True) -----


def test_the_quadratic_corrects_the_doublet_under_strong_curvature():
    """Seed 1 at q = 1.6e-6: the straight line puts the 3273 keV peak
    3.3 keV from 3253.50 and pairs them; the real 3253.50 peak, ~21 keV
    off the line, stays unpaired. A quadratic through the other pairs
    contradicts that pair, so it is dropped and both peaks are paired
    again on the right lines."""
    peaks = _peaks("co56.sou", STRONG_QUADRATIC, seed=1)
    straight, extended = _both_ways(peaks, load_sou(source_file("co56.sou")))
    positions = [p.position for p in peaks]
    # the must-fail control: the straight match alone has the mispair
    assert straight.ok, straight.reason
    wrong = wrong_assignments(straight.pairs, positions, OFFSET, GAIN,
                              quadratic=STRONG_QUADRATIC)
    assert [e for k, e in straight.pairs if k in wrong] == [3253.503]
    assert straight.dropped == 0
    assert extended.ok, extended.reason
    assert extended.dropped >= 1
    assert wrong_assignments(extended.pairs, positions, OFFSET, GAIN,
                             quadratic=STRONG_QUADRATIC) == []
    energies = [e for _k, e in extended.pairs]
    assert 3253.503 in energies
    assert 3273.079 in energies


def test_no_wrong_pair_across_curvatures():
    lines = load_sou(source_file("co56.sou"))
    accepted = dropped = added = 0
    wrong = []
    for quadratic in (8e-7, 1.0e-6, 1.2e-6, 1.4e-6, 1.6e-6):
        for seed in range(1, 21):
            peaks = _peaks("co56.sou", quadratic, seed=seed)
            _straight, result = _both_ways(peaks, lines)
            if not result.ok:
                continue
            accepted += 1
            dropped += result.dropped
            added += result.extended
            positions = [p.position for p in peaks]
            bad = wrong_assignments(result.pairs, positions, OFFSET, GAIN,
                                    quadratic=quadratic)
            if bad:
                wrong.append((quadratic, seed, bad))
    counts = f"accepted {accepted}/100, dropped {dropped}, extended {added}"
    assert wrong == [], counts
    # a sweep that accepts nothing proves nothing
    assert accepted >= 90, counts
    # and one where the re-check never fires proves nothing either
    assert dropped >= 20, counts


def test_a_straight_layout_drops_nothing():
    for name in ("eu152.sou", "co56.sou"):
        lines = load_sou(source_file(name))
        for seed in range(1, 21):
            _straight, result = _both_ways(_peaks(name, 0.0, seed=seed), lines)
            assert result.dropped == 0, (name, seed)


def test_germanium_drops_nothing():
    counts = np.asarray(load_spe(os.path.join(FIXTURES, "eu152_real.spe")), dtype=float)
    lines = load_sou(source_file("eu152.sou"))
    outcome = auto_calibrate.calibrate(channel_indices(len(counts)), counts, lines)
    assert outcome.match.ok, outcome.match.reason
    assert outcome.match.dropped == 0
    straight, _extended = _both_ways(outcome.peaks, lines)
    assert outcome.match.pairs == straight.pairs
    assert outcome.match.suspect == straight.suspect
    assert outcome.match.efficiency_scatter == straight.efficiency_scatter


@pytest.mark.parametrize("channel", ["ch0", "ch1"])
def test_the_labr_run_gains_nothing_and_loses_nothing(channel):
    y = spectrum(channel)
    lines = load_sou(LABR_SOU)
    outcome = auto_calibrate.calibrate(np.arange(y.size, dtype=float), y, lines)
    assert outcome.match.ok, outcome.match.reason
    straight, extended = _both_ways(outcome.peaks, lines)
    assert extended.extended == 0
    assert outcome.match.extended == 0
    assert extended.dropped == 0
    assert outcome.match.dropped == 0
    assert extended.pairs == straight.pairs == outcome.match.pairs


def test_the_summary_counts_the_dropped_pairs():
    fits = auto_calibrate.AutoFitOutcome([], [], 0, 0, 0, 0)
    pairs = [(k, 100.0 * (k + 1)) for k in range(6)]
    one = auto_calibrate.AutoCalibration(
        [], fits, auto_calibrate.MatchResult(pairs=pairs, dropped=1))
    assert ("1 straight-line pair dropped as contradicted by the quadratic"
            in one.summary(0, "co56.sou"))
    two = auto_calibrate.AutoCalibration(
        [], fits, auto_calibrate.MatchResult(pairs=pairs, dropped=2))
    assert ("2 straight-line pairs dropped as contradicted by the quadratic"
            in two.summary(0, "co56.sou"))
    none = auto_calibrate.AutoCalibration(
        [], fits, auto_calibrate.MatchResult(pairs=pairs))
    assert "dropped as contradicted" not in none.summary(0, "co56.sou")


# --- _recheck, on hand-built arrays ---------------------------------------


def _clean(c):
    return 0.5 * c + 1e-5 * c * c


def _recheck_with(pair_channels, offsets):
    """auto_calibrate._recheck on pairs at `pair_channels`, each `offsets`
    tolerances off the clean quadratic (expected width 10 channels)."""
    channels = np.asarray(pair_channels, dtype=float)
    expected = np.full(channels.size, 10.0)
    slope = 0.5 + 2e-5 * channels
    tolerance = auto_calibrate.INLIER_FWHM * expected * slope
    pairs = [(k, float(_clean(c) + o * t))
             for k, (c, o, t) in enumerate(zip(channels, offsets, tolerance))]
    return auto_calibrate._recheck(pairs, channels, expected,
                                   auto_calibrate.INLIER_FWHM), pairs


EIGHT = (500.0, 1000.0, 1500.0, 2000.0, 2500.0, 3000.0, 3500.0, 4000.0)


def test_a_pair_three_tolerances_off_the_quadratic_is_dropped():
    dropped, pairs = _recheck_with(EIGHT, [0, 0, 0, 3.0, 0, 0, 0, 0])
    assert dropped == [pairs[3]]


def test_pairs_on_the_quadratic_drop_nothing():
    dropped, _pairs = _recheck_with(EIGHT, [0] * 8)
    assert dropped == []


def test_a_pair_beyond_the_reach_is_kept():
    # the others span 500-2250; the reach (RECHECK_REACH) is that span
    # again, up to 4000, so 4500 is out of it and the pair there is not
    # judged however far off it is
    others = (500.0, 750.0, 1000.0, 1250.0, 1500.0, 1750.0, 2000.0, 2250.0)
    dropped, _pairs = _recheck_with(others + (4500.0,), [0] * 8 + [3.0])
    assert dropped == []
    # the within-reach control: the same miss at 3500 is judged and dropped
    dropped, pairs = _recheck_with(others + (3500.0,), [0] * 8 + [3.0])
    assert dropped == [pairs[8]]


def test_others_on_fewer_than_three_channels_judge_nothing():
    # seven pairs on two channels: no quadratic through the others, so
    # nothing is judged, nothing dropped, and polyfit is never asked
    channels = np.asarray([1000.0] * 4 + [2000.0] * 3)
    expected = np.full(channels.size, 10.0)
    pairs = [(k, float(_clean(c)) + 3.0 * k) for k, c in enumerate(channels)]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        dropped = auto_calibrate._recheck(pairs, channels, expected,
                                          auto_calibrate.INLIER_FWHM)
    assert dropped == []


def test_a_quadratic_contradicting_more_than_a_quarter_is_not_trusted():
    # twelve pairs allow three drops; four off means drop nothing.
    # Three tolerances off, not ten: three pairs ten tolerances off bend
    # every leave-one-out quadratic so far that no single removal leaves
    # the rest consistent, and the re-check (least-contradicted-rest
    # first) gives up on the cap and drops none -- safe, but no control.
    twelve = tuple(500.0 * (k + 1) for k in range(12))
    offsets = [0.0] * 12
    for k, sign in zip((1, 4, 7, 10), (1, -1, 1, -1)):
        offsets[k] = 3.0 * sign
    dropped, _pairs = _recheck_with(twelve, offsets)
    assert dropped == []
    # the must-fail control: three far off are within the bound, and dropped
    offsets[10] = 0.0
    dropped, pairs = _recheck_with(twelve, offsets)
    assert sorted(dropped) == sorted([pairs[1], pairs[4], pairs[7]])


def test_a_wrong_interior_pair_is_dropped_not_the_top_pair_it_bends():
    """A pair two tolerances off at 2500 bends the quadratic through the
    others enough that the correct top pair at 5500, far from the rest,
    misses THAT curve by more (2.2 tolerances) than the wrong one misses
    its own. Worst-first dropped the top pair and then the wrong one;
    removing the wrong one alone leaves every other pair on the curve,
    so only it is dropped."""
    channels = (500.0, 1000.0, 1500.0, 2000.0, 2500.0, 3000.0, 3500.0, 5500.0)
    offsets = [0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0]
    dropped, pairs = _recheck_with(channels, offsets)
    assert dropped == [pairs[4]]
    # the premise: the top pair is the worst on the first round
    ratios = auto_calibrate._recheck_ratios(
        pairs, np.asarray(channels), np.full(len(channels), 10.0),
        auto_calibrate.INLIER_FWHM)
    assert ratios[7] > ratios[4] > 1.0


#: The other run of the real LaBr3 Eu-152 acquisition the labr_eu152
#: fixtures come from (Eu152_112726, CH0, 20:01:24, raw energy spectrum,
#: verbatim).
LABR_RAW_CH0 = os.path.join(FIXTURES, "labr_eu152", "eu152_112726_ch0_raw.txt")


def test_the_labr_run_keeps_1408_and_drops_the_misplaced_1100():
    """The straight line pairs 1100.07 keV with a narrow fit on the
    ~1087 keV component, 13 keV off. That pair bends the others'
    quadratic so 1408.013 keV misses it by more than 1100 misses its
    own; the re-check must drop 1100 alone and keep 1408."""
    y = np.loadtxt(LABR_RAW_CH0)
    outcome = auto_calibrate.calibrate(np.arange(y.size, dtype=float), y,
                                       load_sou(LABR_SOU))
    assert outcome.match.ok, outcome.match.reason
    energies = [e for _k, e in outcome.match.pairs]
    assert any(abs(e - 1408.013) < 1e-3 for e in energies), energies
    assert not any(abs(e - 1100.07) < 0.01 for e in energies), energies
    assert outcome.match.dropped == 1
    # the must-fail control: the straight match alone has both
    straight, _extended = _both_ways(outcome.peaks, load_sou(LABR_SOU))
    straight_energies = [e for _k, e in straight.pairs]
    assert any(abs(e - 1100.07) < 0.01 for e in straight_energies)
    assert any(abs(e - 1408.013) < 1e-3 for e in straight_energies)


def test_a_straight_spectrum_is_unchanged():
    peaks = _peaks("eu152.sou", 0.0)
    straight, extended = _both_ways(peaks, load_sou(source_file("eu152.sou")))
    assert straight.ok, straight.reason
    assert extended.extended == 0
    assert extended.pairs == straight.pairs
    assert extended.suspect == straight.suspect


# --- the extension's guards, on hand-built arrays ------------------------


def _extend_with(pair_channels, curve, free_channel, other_lines=()):
    """auto_calibrate._extend on four pairs placed exactly on `curve`
    (energy as a function of channel) and one free peak at
    `free_channel` whose prediction lands exactly on an isolated line."""
    channels = np.asarray(list(pair_channels) + [free_channel], dtype=float)
    pairs = [(k, float(curve(c))) for k, c in enumerate(pair_channels)]
    target = float(curve(free_channel))
    energies = np.asarray(sorted([e for _k, e in pairs] + [target] + list(other_lines)),
                          dtype=float)
    expected = np.full(channels.size, 10.0)
    usable = np.ones(channels.size, dtype=bool)
    return auto_calibrate._extend(pairs, channels, expected, usable, energies,
                                  auto_calibrate.INLIER_FWHM), target


def test_no_pair_is_made_past_the_turning_point():
    # vertex at channel 1500, inside the paired range 1000-1900; channel
    # 2100 is past it, where the curve falls (slope -1.2 keV/ch), within
    # EXTEND_REACH of the paired range
    def falling(c):
        return 1000.0 - (c - 1500.0) ** 2 / 1000.0
    added, _target = _extend_with((1000.0, 1300.0, 1600.0, 1900.0), falling, 2100.0)
    assert added == []


def test_no_pair_is_made_far_beyond_the_paired_range():
    def rising(c):
        return 0.5 * c + 1e-5 * c * c
    far, _target = _extend_with((1000.0, 1300.0, 1700.0, 2000.0), rising, 4000.0)
    assert far == []
    near, target = _extend_with((1000.0, 1300.0, 1700.0, 2000.0), rising, 2200.0)
    assert near == [(4, pytest.approx(target))]


def test_a_dropped_pair_is_never_made_again():
    def rising(c):
        return 0.5 * c + 1e-5 * c * c
    channels = np.asarray([1000.0, 1300.0, 1700.0, 2000.0, 2200.0])
    pairs = [(k, float(rising(c))) for k, c in enumerate(channels[:4])]
    target = float(rising(2200.0))
    energies = np.asarray(sorted([e for _k, e in pairs] + [target]))
    expected = np.full(channels.size, 10.0)
    usable = np.ones(channels.size, dtype=bool)
    args = (pairs, channels, expected, usable, energies, auto_calibrate.INLIER_FWHM)
    # the must-fail control: without the drop the extension makes it
    assert auto_calibrate._extend(*args) == [(4, pytest.approx(target))]
    assert auto_calibrate._extend(*args, dropped=[(4, target)]) == []


def test_an_added_pair_off_the_efficiency_curve_is_flagged_without_touching_the_straight_pairs(
        monkeypatch):
    """Straight pairs keep the verdict of the straight-line curve alone;
    a badly wrong ADDED pair is itself flagged suspect."""
    energies = [100.0 + 100.0 * k for k in range(12) if k != 5] + [650.0]
    intensities = [1.0] * 12
    efficiency = [1000.0 * (e / 100.0) ** -0.8 for e in energies]
    channels = [e / 0.5 for e in energies]
    # a peak far off where the straight line puts 650 keV, so only the
    # (patched) extension pairs it
    channels[-1] = 3000.0
    areas = list(efficiency)
    areas[-1] *= 1e-3  # the added line's peak: three decades off the curve
    widths = [6.0] * 12
    base = match(channels, widths, areas, energies, intensities, extend=False)
    assert base.ok, base.reason
    assert (11, 650.0) not in base.pairs
    added = [(11, 650.0)]
    monkeypatch.setattr(auto_calibrate, "_extend", lambda *a, **k: added)
    result = match(channels, widths, areas, energies, intensities, extend=True)
    assert result.ok, result.reason
    assert result.extended == 1
    assert result.pairs[-1] == (11, 650.0)
    assert result.suspect == base.suspect + added
    assert result.efficiency_scatter == base.efficiency_scatter
