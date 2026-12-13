"""7.4.1 on real runs: a gain match made on an Eu-152 calibration run,
re-anchored to (and tracked through) a Co-60 run of the same two LaBr3
detectors (Ani_Stefan_*_031226, untracked; skipped when absent).

Measured 2026-12-13: the calibration-run map puts CH1's 1173/1332 keV
lines -33/-35 channels from CH0's (order 2, the default with 8 pairs;
-45/-58 at order 1). The Co-60 first file shows exactly those two lines in
each detector, so the re-anchoring line goes through both and the
residual there is zero up to rounding; what the test proves is that the
lines are found, paired the right way round and carried into the map.
"""

from pathlib import Path

import numpy as np
import pytest

import gain_match
import gain_shift
import listmode_io
import listmode_sort
from sou_io import load_sou

ROOT = Path(__file__).resolve().parent.parent
NCHAN = 16384
SENSITIVITY = 5.0
CUTOFF = 300.0                      # step 3's default low-channel cutoff
EU_RUN = ROOT / "Ani_Stefan_Eu152_031226" / "UNFILTERED" / "SData_Ani_Stefan_Eu152_021226.root"
CO_DIR = ROOT / "Ani_Stefan_Co60_031226_180" / "UNFILTERED"
CO_FIRST = CO_DIR / "SData_Ani_Stefan_Co60_021226_180.root"
CO_SECOND = CO_DIR / "SData_Ani_Stefan_Co60_021226_180_1.root"
LABR_SOU = ROOT / "sources" / "152Eu_LaBr.sou"


def _need(*paths):
    for path in paths:
        if not path.is_file():
            pytest.skip(f"untracked real run file absent: {path.relative_to(ROOT)}")


def _singles(path):
    sorted_ = listmode_sort.sort_singles(listmode_io.iter_events(str(path)), channels=(0, 1))
    out = {}
    for ch in (0, 1):
        values = np.asarray(sorted_[ch], dtype=float)[:NCHAN]
        counts = np.zeros(NCHAN)
        counts[:len(values)] = values
        out[ch] = counts
    return out


@pytest.fixture(scope="module")
def runs():
    _need(EU_RUN, CO_FIRST, CO_SECOND, LABR_SOU)
    return {"eu": _singles(EU_RUN), "co": _singles(CO_FIRST), "co1": _singles(CO_SECOND)}


def _calibration_gain(eu, order):
    peaks1 = [p for p in gain_match.find_peaks(eu[1], SENSITIVITY) if p.centroid > CUTOFF]
    peaks0 = [p for p in gain_match.find_peaks(eu[0], SENSITIVITY) if p.centroid > CUTOFF]
    paired = gain_match.pair_peaks(peaks1, peaks0, load_sou(str(LABR_SOU)))
    assert paired.ok, paired.reason
    assert len(paired.pairs) == 8
    return gain_match.fit_gain(paired.pairs, order=order, nchan=NCHAN)


def _co60_lines(spectrum):
    """The 1173 and 1332 keV centroids (both lines sit above channel 4500)."""
    lines = [p.centroid for p in gain_match.find_peaks(spectrum, SENSITIVITY)
             if p.centroid > 4500]
    assert len(lines) == 2, lines
    return lines


@pytest.mark.parametrize("order", [None, 1])
def test_eu152_calibration_run_anchors_co60_data(runs, order):
    gain = _calibration_gain(runs["eu"], order)
    ch1_lines = _co60_lines(runs["co"][1])
    ch0_lines = _co60_lines(runs["co"][0])
    before = [gain.map(c1) - c0 for c1, c0 in zip(ch1_lines, ch0_lines)]
    # Control: un-anchored, the calibration-run map misses by far more.
    assert all(abs(d) > 15 for d in before), before

    anchored, why = gain_match.anchor_to_data(gain, runs["co"][1], runs["co"][0],
                                              SENSITIVITY, CUTOFF, NCHAN)
    assert anchored is not None, why
    assert len(anchored.anchor.pairs) == 2
    after = [anchored.map(c1) - c0 for c1, c0 in zip(ch1_lines, ch0_lines)]
    assert all(abs(d) < 3 for d in after), (before, after)
    # The anchor pairs 1173 with 1173 and 1332 with 1332, not crossed.
    for pair, c1, c0 in zip(sorted(anchored.anchor.pairs, key=lambda p: p.ch0),
                            ch1_lines, ch0_lines):
        assert pair.ch1 == pytest.approx(c1) and pair.ch0 == pytest.approx(c0)


def test_eu152_calibration_run_tracks_co60_files(runs):
    gain = _calibration_gain(runs["eu"], None)
    reference = gain_shift.first_file_reference(str(CO_FIRST), runs["co"], gain,
                                                nchan=NCHAN, sensitivity=SENSITIVITY,
                                                cutoff=CUTOFF)
    assert reference.mode == gain_shift.FIRST_FILE
    shift = gain_shift.measure_file(str(CO_SECOND), runs["co1"], gain, nchan=NCHAN,
                                    sensitivity=SENSITIVITY, cutoff=CUTOFF,
                                    reference=reference)
    assert shift.x.ok and shift.y.ok, shift.status()
    assert shift.status() == "Corrected"
    assert shift.key == reference.key
    # Both lines are paired in each detector.
    assert len(shift.x.shifts_at_lines()) == 2
    assert len(shift.y.shifts_at_lines()) == 2
