"""Compression and the quadratic extension on one spectrum.

A LaBr3 detector is wide AND curved, and each of the two steps has its
own test; this is the spectrum that needs both at once: Co-56 on 16384
channels at 0.225 keV/channel, every line three times as wide as the
germanium model (FWHM 30 to 160 channels, so find_candidates must
compress to see the high ones), and energy = 0.225 * ch + Q * ch**2.
"""

import numpy as np

import auto_calibrate
from auto_calibrate import match
from sou_io import load_sou
from synthetic_calibration import (
    source_file,
    spectrum_from_source,
    wrong_assignments,
)

OFFSET = 0.0
GAIN = 0.225
CHANNELS = 16384
#: Three times the germanium widths: at full resolution the peak search
#: (which reports 1.2-60 channels) loses everything above ~2000 keV, and
#: find_candidates chooses 4x compression (measured, every seed 1-10).
WIDTH_SCALE = 3.0
#: Measured on seeds 1-10: the top line (3548 keV) sits 0.83 to 0.86 FWHM
#: off the straight line match() accepts, and the extension adds 4 pairs
#: per seed (40 over the sweep).
QUADRATIC = 6e-7
#: An unresolved doublet pulls a wide peak's centroid off either line by
#: a fraction of the width (2034.8/2015.2 keV: 0.2 FWHM at this width),
#: so a pair is judged against 0.25 FWHM, never less than the 3 keV of
#: wrong_assignments' default.
FWHM_FRACTION = 0.25


def _wrong(pairs, peaks, quadratic):
    """Indices of the pairs whose energy is not the line the peak truly
    is, to the tolerance above (per peak, in keV)."""
    positions = [p.position for p in peaks]
    wrong = []
    for k, energy in pairs:
        tolerance = max(3.0, FWHM_FRACTION * peaks[k].fwhm * GAIN)
        if wrong_assignments([(k, energy)], positions, OFFSET, GAIN,
                             tolerance_kev=tolerance, quadratic=quadratic):
            wrong.append(k)
    return wrong


def _run(seed):
    counts = spectrum_from_source(
        source_file("co56.sou"), OFFSET, GAIN, channels=CHANNELS, seed=seed,
        quadratic=QUADRATIC, width_scale=WIDTH_SCALE)
    lines = load_sou(source_file("co56.sou"))
    outcome = auto_calibrate.calibrate(
        np.arange(CHANNELS, dtype=float), counts, lines)
    peaks = outcome.peaks
    args = ([p.position for p in peaks], [p.fwhm for p in peaks],
            [p.area for p in peaks], [line.energy for line in lines],
            [line.intensity for line in lines])
    return outcome, match(*args, extend=False)


def test_a_wide_curved_spectrum_compresses_and_extends():
    outcome, straight = _run(1)
    assert outcome.match.ok, outcome.match.reason
    assert outcome.compression >= 2
    assert outcome.match.extended >= 1
    assert _wrong(outcome.match.pairs, outcome.peaks, QUADRATIC) == []
    summary = outcome.summary(0, "co56.sou")
    assert "x compression" in summary
    assert "reached by a quadratic" in summary
    # the must-fail control: the straight match alone on the same peaks
    # pairs fewer lines, by exactly the extension's
    assert straight.ok, straight.reason
    assert len(straight.pairs) < len(outcome.match.pairs)
    assert straight.extended == 0
    # (so long as the re-check drops nothing: on this layout it drops none)
    assert outcome.match.dropped == 0
    assert len(outcome.match.pairs) - len(straight.pairs) == outcome.match.extended
    # and the top line really is off the straight line, by a real fraction
    # of its width, not a rounding error
    k, energy = max(outcome.match.pairs, key=lambda pair: pair[1])
    top = outcome.peaks[k]
    deviation = (energy - (straight.offset + straight.gain * top.position)) / (
        top.fwhm * straight.gain)
    assert deviation > 0.5, deviation


def test_no_wrong_pair_across_seeds():
    accepted = extended = 0
    wrong = []
    for seed in range(1, 11):
        outcome, _straight = _run(seed)
        if not outcome.match.ok:
            continue
        accepted += 1
        extended += outcome.match.extended
        bad = _wrong(outcome.match.pairs, outcome.peaks, QUADRATIC)
        if bad:
            wrong.append((seed, bad))
    counts = f"accepted {accepted}/10, extended {extended}"
    assert wrong == [], counts
    # a sweep that accepts or extends nothing proves nothing
    assert accepted >= 8, counts
    assert extended >= 10, counts
