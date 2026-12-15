"""Aligning spectra to a peak: the gain stretch that re-bins a spectrum
by a factor g about channel 0, splitting each bin's content in proportion."""

import numpy as np
import pytest

from channel_axis import ChannelAxis
from spectrum_align import (AlignError, affine_rebin, find_line, gain_factor,
                            stretch)


def test_stretch_by_one_is_identity():
    d = np.array([1., 5., -2., 7.]); v = np.array([1., 5., 3., 7.])
    nd, nv, lost = stretch(d, v, None, 1.0)
    assert np.array_equal(nd, d) and np.array_equal(nv, v) and lost == 0


def test_stretch_by_two_splits_one_bin_quarter_half_quarter():
    d = np.zeros(10); d[3] = 8.0
    nd, nv, lost = stretch(d, None, None, 2.0)
    assert np.allclose(nd[5:8], [2., 4., 2.]) and np.isclose(nd.sum(), 8.0)
    # The variance is split linearly, like the counts (see the module).
    assert np.allclose(nv[5:8], [2., 4., 2.])


def test_stretch_keeps_a_poisson_spectrum_poisson():
    # 16k flat Poisson bins: with f**2 the summed variance would be about
    # a third short even for a stretch this close to 1.
    d = np.random.default_rng(7).poisson(100.0, 16384).astype(float)
    nd, nv, _ = stretch(d, None, None, 1.003)
    assert abs(nv.sum() / nd.sum() - 1.0) < 0.01


def test_stretch_rejects_a_variance_of_another_shape():
    with pytest.raises(AlignError, match="variance does not match the counts"):
        stretch(np.ones(5), np.ones(4), None, 1.01)


def test_stretch_conserves_content_plus_lost():
    rng = np.random.default_rng(1); d = rng.poisson(50, 300).astype(float)
    for g in (0.97, 1.013, 1.2):
        nd, _, lost = stretch(d, None, None, g)
        assert np.isclose(nd.sum() + lost, d.sum())
    assert stretch(d, None, None, 1.2)[2] > 0   # pushed off the top


def test_stretch_moves_a_peak_centroid_by_the_factor():
    x = np.arange(400.); d = 1000*np.exp(-(x-150)**2/(2*3**2))
    nd, _, _ = stretch(d, None, None, 1.02)
    assert abs((x*nd).sum()/nd.sum() - 153.0) < 0.02


def test_stretch_works_in_channels_on_a_coarse_axis():
    ax = ChannelAxis(8.0, 16.0); x = np.arange(100.)
    d = 1000*np.exp(-(x-10)**2/(2*1.0**2))          # channel 168
    nd, _, _ = stretch(d, None, ax, 1.1)               # -> channel 184.8 = bin 11.05
    assert abs((x*nd).sum()/nd.sum() - 11.05) < 0.02


def test_stretch_keeps_negative_counts_and_given_variance():
    d = np.array([0., -4., 0., 0., 0.]); v = np.array([1., 9., 1., 1., 1.])
    nd, nv, lost = stretch(d, v, None, 1.0 + 1e-3)
    assert np.isclose(nd.sum() + lost, -4.0) and nv[1] > 8.9


def test_stretch_rejects_bad_factor():
    for g in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(AlignError):
            stretch(np.ones(5), None, None, g)


def _spectrum(peaks, n=1000, bg=20, seed=0):
    rng = np.random.default_rng(seed)
    x = np.arange(n, dtype=float)
    mean = np.full(n, float(bg))
    for pos, sigma, height in peaks:
        mean += height * np.exp(-(x - pos) ** 2 / (2 * sigma ** 2))
    return rng.poisson(mean).astype(float)


def test_find_line_returns_subchannel_centroid_and_fwhm():
    line = find_line(_spectrum([(400.3, 3.0, 800)]), None, near=402)
    assert abs(line.centroid - 400.3) < 0.15 and abs(line.fwhm - 2.3548*3) < 0.6


def test_find_line_takes_the_peak_nearest_the_position_in_the_window():
    c = _spectrum([(380, 3, 800), (420, 3, 2000)])
    assert abs(find_line(c, None, near=385, window=(360, 440)).centroid - 380) < 0.3


def test_find_line_respects_the_window():
    c = _spectrum([(380, 3, 800)])
    with pytest.raises(AlignError, match="no peak"):
        find_line(c, None, near=500, window=(480, 520))


def test_find_line_without_window_needs_the_mark_on_the_peak():
    c = _spectrum([(380, 3, 800)])
    with pytest.raises(AlignError):
        find_line(c, None, near=600)


def test_gain_factor():
    assert gain_factor(1000.0, 980.0) == pytest.approx(1000/980)
    with pytest.raises(AlignError):
        gain_factor(1000.0, 0.0)


def test_find_line_near_the_spectrum_edge_has_no_background():
    c = _spectrum([(995, 3, 800)])
    with pytest.raises(AlignError, match="no background"):
        find_line(c, None, near=995)


def test_gain_factor_rejects_negative_and_nan():
    for bad in (-5.0, float("nan")):
        with pytest.raises(AlignError):
            gain_factor(1000.0, bad)


def test_find_line_with_supplied_variance_agrees():
    c = _spectrum([(400.3, 3.0, 800)])
    a = find_line(c, None, near=402)
    b = find_line(c, c.copy(), near=402)
    assert abs(a.centroid - b.centroid) < 0.01


def test_find_line_counts_the_other_candidates():
    lone = find_line(_spectrum([(400, 3, 800)]), None, near=400)
    assert lone.others == 0
    c = _spectrum([(380, 3, 800), (420, 3, 2000)])
    pair = find_line(c, None, near=385, window=(360, 440))
    assert pair.others == 1 and abs(pair.centroid - 380) < 0.3
    assert find_line(c, None, near=385, window=(360, 400)).others == 0


# ---- affine re-binning: x' = a + b*x -------------------------------------

def _gauss(n, mu, sig, amp=1000.0):
    x = np.arange(n, dtype=float)
    return amp * np.exp(-0.5 * ((x - mu) / sig) ** 2)


def _centroid(d, axis=None):
    from channel_axis import to_channel
    ch = to_channel(axis, np.arange(d.size, dtype=float))
    return float(np.sum(ch * d) / np.sum(d))


def test_affine_conserves_total_with_lost():
    rng = np.random.default_rng(3); d = rng.poisson(50, 400).astype(float)
    nd, nv, lost = affine_rebin(d, None, None, 37.5, 1.013)
    assert np.isclose(nd.sum() + lost, d.sum())


def test_affine_moves_centroid_exactly():
    d = _gauss(2000, 800.0, 80.0)  # wide: a narrow peak's centroid is only ~1e-3 exact (bin-centre sampling)
    nd, _, lost = affine_rebin(d, None, None, 37.5, 1.013)
    assert abs(_centroid(nd) - (37.5 + 1.013 * 800.0)) < 1e-6


def test_affine_counts_pushed_below_zero_are_lost():
    d = _gauss(300, 20.0, 2.0)
    nd, _, lost = affine_rebin(d, None, None, -60.0, 1.0)
    assert np.isclose(lost, d.sum(), rtol=1e-6)
    assert np.allclose(nd[:5], 0.0, atol=1e-9)


def test_affine_variance_split_is_linear():
    d = np.random.default_rng(5).poisson(80, 500).astype(float)
    nd, nv, lost = affine_rebin(d, None, None, 12.3, 0.987)
    # Poisson variance == counts, so the linear split keeps nv.sum() + var_lost == d.sum()
    assert np.isclose(nv.sum() + lost, d.sum())


def test_affine_with_zero_offset_equals_stretch():
    d = np.random.default_rng(9).poisson(30, 300).astype(float)
    v = d + 1.0
    for g in (0.97, 1.0, 1.013, 2.3):
        a = affine_rebin(d, v, None, 0.0, g)
        s = stretch(d, v, None, g)
        assert np.array_equal(a[0], s[0]) and np.array_equal(a[1], s[1]) and a[2] == s[2]


def test_affine_on_a_coarse_axis_maps_detector_channels():
    axis = ChannelAxis(8.006, 16.0147)
    n = 400
    d = _gauss(n, 150.0, 40.0)
    c0 = _centroid(d, axis)
    nd, _, _ = affine_rebin(d, None, axis, 40.0, 1.02)
    assert abs(_centroid(nd, axis) - (40.0 + 1.02 * c0)) < 1e-4  # bins are 16 channels wide


def test_affine_refuses_nonpositive_or_nan_b():
    d = np.ones(20)
    for b in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(AlignError):
            affine_rebin(d, None, None, 0.0, b)
    for a in (float("nan"), float("inf")):
        with pytest.raises(AlignError):
            affine_rebin(d, None, None, a, 1.0)
