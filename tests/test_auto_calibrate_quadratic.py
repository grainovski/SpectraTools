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

import numpy as np
import pytest

import auto_calibrate
import peak_search
from auto_calibrate import match
from sou_io import load_sou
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
#: pairs from 8.5e-7 up (the 3253/3273 keV doublet; see the xfail test
#: below). Measured at 8e-7: the top line, 3548 keV, sits 0.24 to 0.77
#: FWHM off the straight line match() accepts, and the extension adds
#: 3 to 5 pairs per seed, 86 over the sweep.
QUADRATIC = 8e-7
#: Where the straight match itself goes wrong (pre-existing, out of scope).
STRONG_QUADRATIC = 1.6e-6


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


@pytest.mark.xfail(strict=True, reason=(
    "pre-existing: the straight-line matcher pairs the 3272 keV peak with "
    "3253.50 keV under strong curvature (q=1.6e-6)"))
def test_the_straight_match_under_strong_curvature():
    peaks = _peaks("co56.sou", STRONG_QUADRATIC, seed=1)
    straight, _extended = _both_ways(peaks, load_sou(source_file("co56.sou")))
    assert straight.ok, straight.reason
    positions = [p.position for p in peaks]
    assert wrong_assignments(straight.pairs, positions, OFFSET, GAIN,
                             quadratic=STRONG_QUADRATIC) == []


@pytest.mark.parametrize("channel", ["ch0", "ch1"])
def test_the_labr_run_gains_nothing_and_loses_nothing(channel):
    y = spectrum(channel)
    lines = load_sou(LABR_SOU)
    outcome = auto_calibrate.calibrate(np.arange(y.size, dtype=float), y, lines)
    assert outcome.match.ok, outcome.match.reason
    straight, extended = _both_ways(outcome.peaks, lines)
    assert extended.extended == 0
    assert outcome.match.extended == 0
    assert extended.pairs == straight.pairs == outcome.match.pairs


def test_a_straight_spectrum_is_unchanged():
    peaks = _peaks("eu152.sou", 0.0)
    straight, extended = _both_ways(peaks, load_sou(source_file("eu152.sou")))
    assert straight.ok, straight.reason
    assert extended.extended == 0
    assert extended.pairs == straight.pairs
    assert extended.suspect == straight.suspect
