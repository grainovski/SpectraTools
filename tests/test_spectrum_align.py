"""Aligning spectra to a peak: the gain stretch that re-bins a spectrum
by a factor g about channel 0, splitting each bin's content in proportion."""

import numpy as np
import pytest

from channel_axis import ChannelAxis
from spectrum_align import AlignError, stretch


def test_stretch_by_one_is_identity():
    d = np.array([1., 5., -2., 7.]); v = np.array([1., 5., 3., 7.])
    nd, nv, lost = stretch(d, v, None, 1.0)
    assert np.array_equal(nd, d) and np.array_equal(nv, v) and lost == 0


def test_stretch_by_two_splits_one_bin_quarter_half_quarter():
    d = np.zeros(10); d[3] = 8.0
    nd, nv, lost = stretch(d, None, None, 2.0)
    assert np.allclose(nd[5:8], [2., 4., 2.]) and np.isclose(nd.sum(), 8.0)
    assert np.allclose(nv[5:8], [0.0625*8, 0.25*8, 0.0625*8])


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
