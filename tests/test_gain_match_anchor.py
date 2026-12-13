"""Re-anchoring a calibration-run gain match to the data's own lines (7.4.1)."""

import numpy as np
import pytest

import gain_match as G
from test_gain_match_dialog import _spectrum

NCHAN = 16384
FWHM = 40.0


def _calibration(order=1):
    """P from a calibration source S1 (CH0 = P(CH1))."""
    c0 = np.array([1500.0, 2600.0, 4100.0, 6300.0, 8800.0])
    truth = [-20.0, 0.95] if order == 1 else [-20.0, 0.95, 2.0e-6]
    c1 = (c0 - truth[0]) / truth[1] if order == 1 else _invert(truth, c0)
    areas = [30000.0, 60000.0, 25000.0, 30000.0, 20000.0]
    rng = np.random.default_rng(1)
    f0 = np.full(5, FWHM)
    s0 = _spectrum(c0, f0, areas, rng)
    s1 = _spectrum(c1, f0 / 0.95, areas, rng)
    return G.gain_match(s1, s0, order=order, source="S1")


def _invert(coeffs, targets):
    x = (np.asarray(targets) - coeffs[0]) / coeffs[1]
    for _ in range(50):
        x = x - (np.polynomial.polynomial.polyval(x, coeffs) - targets) / \
            np.polynomial.polynomial.polyval(x, np.polynomial.polynomial.polyder(coeffs))
    return x


def _data(lines0, gain_factor=1.015, shift=20.0, areas=(40000.0, 55000.0)):
    """Data lines absent from S1: CH1 sits where P would put them, then
    moved by a 1.5 % gain change and +20 channels."""
    lines0 = np.asarray(lines0, dtype=float)
    p = _calibration()
    c1 = (_invert(p.coefficients, lines0) * gain_factor + shift)
    rng = np.random.default_rng(7)
    f0 = np.full(lines0.size, FWHM)
    return (_spectrum(c1, f0 / 0.95, list(areas)[:lines0.size], rng),
            _spectrum(lines0, f0, list(areas)[:lines0.size], rng), c1)


def test_anchor_moves_data_lines_onto_ch0():
    p = _calibration()
    lines0 = [3300.0, 7400.0]
    s1, s0, c1 = _data(lines0)
    before = np.abs(p.map(c1) - lines0)
    assert before.min() > 10
    anchored, why = G.anchor_to_data(p, s1, s0, 3.0, 300, NCHAN)
    assert why is None, why
    after = np.abs(anchored.map(c1) - lines0)
    assert after.max() < 0.2 * FWHM
    assert anchored.anchor is not None and len(anchored.anchor.pairs) == 2
    # the stored pairs carry the raw file-1 CH1 centroids
    for q in anchored.anchor.pairs:
        assert min(abs(q.ch1 - c) for c in c1) < 1.0
    assert anchored.source == "S1 re-anchored to file 1"
    assert anchored.pairs == p.pairs and anchored.pairs[0] is not p.pairs[0]
    anchored.pairs[0].included = not anchored.pairs[0].included
    assert anchored.pairs[0].included != p.pairs[0].included


def test_anchor_needs_two_common_lines():
    p = _calibration()
    s1, s0, _c1 = _data([3300.0], areas=(40000.0,))
    anchored, why = G.anchor_to_data(p, s1, s0, 3.0, 300, NCHAN)
    assert anchored is None and "at least 2" in why and "found 1 in CH1" in why


def test_anchor_round_trips_through_json():
    p = _calibration()
    s1, s0, _c1 = _data([3300.0, 7400.0])
    anchored, why = G.anchor_to_data(p, s1, s0, 3.0, 300, NCHAN)
    assert why is None, why
    back = G.GainMatch.from_dict(anchored.to_dict())
    assert back.anchor.coefficients == anchored.anchor.coefficients
    assert len(back.anchor.pairs) == len(anchored.anchor.pairs)
    assert G.GainMatch.from_dict(p.to_dict()).anchor is None
    d = p.to_dict()
    assert "anchor" not in d


def test_anchor_keeps_the_order():
    p = _calibration(order=2)
    assert p.order == 2
    s1, s0, _c1 = _data([3300.0, 7400.0])
    anchored, why = G.anchor_to_data(p, s1, s0, 3.0, 300, NCHAN)
    assert why is None, why
    a0, a1 = anchored.anchor.coefficients
    assert anchored.order == 2
    assert anchored.coefficients[2] == pytest.approx(a1 * p.coefficients[2])
    assert anchored.coefficients[1] == pytest.approx(a1 * p.coefficients[1])
    assert anchored.coefficients[0] == pytest.approx(a0 + a1 * p.coefficients[0])
