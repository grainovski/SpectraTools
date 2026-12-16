"""Aligning spectra to a peak: the gain stretch that re-bins a spectrum
by a factor g about channel 0, splitting each bin's content in proportion
(and the affine generalisation a + b*c, which moves a line's centroid up to
the bin-sampling error, negligible for lines many bins wide)."""

import numpy as np
import pytest

from channel_axis import ChannelAxis
from spectrum_align import (AlignError, affine_rebin, find_line, gain_factor,
                            linear_map, quadratic_map, stretch)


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


def test_affine_moves_centroid_up_to_bin_sampling_error():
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
    v = 2.5 * d + 3.0                    # a variance unlike the counts
    nd, nv, lost = affine_rebin(d, v, None, 12.3, 0.987)
    # Content and variance take the same fractions: nv.sum() + var_lost == v.sum()
    _, _, var_lost = affine_rebin(v, v, None, 12.3, 0.987)
    assert np.isclose(nv.sum() + var_lost, v.sum())
    assert not np.allclose(nv, nd)


def test_stretch_matches_the_pre_744_implementation():
    # Golden values from the pre-7.4.4 `stretch` (commit 2b94db9), g = 1.37.
    d = np.array([3., 0, 5, -2, 7, 1, 4, 0, 6, 2, 9, 1]); v = d + 1.5
    nd, nv, lost = stretch(d, v, None, 1.37)
    assert np.allclose(nd, [2.18978102189781, 0.405109489051095, 1.6240875912408752,
        3.2664233576642348, -1.4598540145985406, 3.171532846715326, 3.642335766423359,
        0.7299270072992705, 2.843065693430655, 1.18248175182482, 0.9854014598540124,
        4.379562043795617], rtol=1e-14, atol=1e-14)
    assert np.allclose(nv, [3.2846715328467155, 1.5, 2.71897810218978, 4.36131386861314,
        -0.36496350364963515, 4.26642335766423, 4.7372262773722635, 1.8248175182481763,
        3.937956204379559, 2.277372262773725, 2.080291970802918, 5.474452554744522],
        rtol=1e-14, atol=1e-14)
    assert np.isclose(lost, 13.040145985401466, rtol=1e-14)


def test_affine_counts_pushed_past_the_top_are_lost():
    d = _gauss(300, 280.0, 2.0)
    nd, _, lost = affine_rebin(d, None, None, 60.0, 1.0)
    assert np.isclose(lost, d.sum(), rtol=1e-6)
    assert np.allclose(nd[-5:], 0.0, atol=1e-9)


def test_affine_pure_offset_shifts_the_line_through_the_loop():
    d = _gauss(600, 300.0, 25.0)
    nd, _, lost = affine_rebin(d, None, None, 7.3, 1.0)
    assert np.isclose(nd.sum() + lost, d.sum())
    assert abs(_centroid(nd) - (300.0 + 7.3)) < 1e-6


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


def test_linear_map_two_points_is_exact():
    m = linear_map([105., 1012.], [0.1, 0.1], [100., 1000.], [0.1, 0.1])
    b = 907.0 / 900.0
    assert m.b == pytest.approx(b, rel=1e-12)
    assert m.a == pytest.approx(105.0 - b * 100.0, rel=1e-9)
    assert np.isnan(m.chi2_ndf)


def test_linear_map_two_point_errors_by_hand():
    e1, e2 = 0.1, 0.2
    m = linear_map([105., 1012.], [0., 0.], [100., 1000.], [e1, e2])
    b = 907.0 / 900.0
    assert m.b_err == pytest.approx(b * np.hypot(e1, e2) / 900.0, rel=1e-9)
    # a = r1 - b*p1: da/dp1 = -b*p2/dp, da/dp2 = b*p1/dp.
    a_err = b / 900.0 * np.hypot(1000.0 * e1, 100.0 * e2)
    assert m.a_err == pytest.approx(a_err, rel=1e-9)


def test_linear_map_three_points_matches_numpy_weighted_fit():
    p = np.array([100., 500., 1000.]); r = np.array([104., 507.5, 1011.])
    er = np.array([0.05, 0.1, 0.05]); e = np.array([0.1, 0.2, 0.1])
    m = linear_map(r, er, p, e)
    sigma = np.sqrt(er ** 2 + m.b ** 2 * e ** 2)
    b, a = np.polyfit(p, r, 1, w=1.0 / sigma)
    assert m.b == pytest.approx(b, rel=1e-8) and m.a == pytest.approx(a, rel=1e-8)
    _, cov = np.polyfit(p, r, 1, w=1.0 / sigma, cov="unscaled")
    chi2_ndf = np.sum(((r - a - b * p) / sigma) ** 2)
    assert m.chi2_ndf == pytest.approx(chi2_ndf, rel=1e-6)
    infl = max(1.0, chi2_ndf)
    assert m.b_err == pytest.approx(np.sqrt(cov[0, 0] * infl), rel=1e-6)
    assert m.a_err == pytest.approx(np.sqrt(cov[1, 1] * infl), rel=1e-6)
    assert m.cov_ab == pytest.approx(cov[0, 1] * infl, rel=1e-6)


def _absolute_b_err(p, b, e):
    """b's absolute error at slope b: (X^T W X)^-1 with var = b**2 * e**2."""
    x = np.vander(p, 2, increasing=True)
    return np.sqrt(np.linalg.inv(x.T @ (x / ((b * e) ** 2)[:, None]))[1, 1])


def test_linear_map_inflates_only_up():
    p = np.array([100., 500., 1000.]); e = np.full(3, 0.1); er = np.zeros(3)
    r = 1.01 * p + 3.0
    tight = linear_map(r, er, p, e)
    assert tight.chi2_ndf < 1.0
    # Not shrunk: the error is the absolute one, whatever chi2 says.
    assert tight.b_err == pytest.approx(_absolute_b_err(p, tight.b, e), rel=1e-6)
    # Scatter the middle point so chi2/ndf is about 4 (chi2 goes as shift**2).
    unit = r.copy(); unit[1] += 1.0
    shift = np.sqrt(4.0 / linear_map(unit, er, p, e).chi2_ndf)
    r2 = r.copy(); r2[1] += shift
    m = linear_map(r2, er, p, e)
    assert m.chi2_ndf == pytest.approx(4.0, rel=0.1)
    assert m.b_err / _absolute_b_err(p, m.b, e) == pytest.approx(2.0, rel=0.1)


def test_linear_map_pulls_are_unit_width():
    rng = np.random.default_rng(744)
    p0 = np.array([200., 900., 1800.]); b_true, a_true = 1.004, 2.5
    sig = 0.15
    pulls = []
    for _ in range(2000):
        p = p0 + rng.normal(0.0, sig, 3)
        r = a_true + b_true * p0 + rng.normal(0.0, 0.05, 3)
        m = linear_map(r, np.full(3, 0.05), p, np.full(3, sig))
        pulls.append((m.b - b_true) / m.b_err)
    assert 0.9 < np.std(pulls) < 1.1


def test_linear_map_refuses_degenerate_input():
    with pytest.raises(AlignError):
        linear_map([5.], [0.1], [5.], [0.1])
    with pytest.raises(AlignError):
        linear_map([5., 6.], [0.1, 0.1], [7., 7.], [0.1, 0.1])
    with pytest.raises(AlignError):
        linear_map([6., 5.], [0.1, 0.1], [1., 2.], [0.1, 0.1])
    with pytest.raises(AlignError):
        linear_map([5., 6., 7.], [0.1, 0.1], [1., 2., 3.], [0.1, 0.1, 0.1])


def test_linear_map_nan_errors_two_points_give_nan_errors():
    m = linear_map([105., 1012.], [np.nan, 0.1], [100., 1000.], [0.1, 0.1])
    b = 907.0 / 900.0
    assert m.b == pytest.approx(b, rel=1e-12)
    assert m.a == pytest.approx(105.0 - b * 100.0, rel=1e-9)
    assert np.isnan(m.a_err) and np.isnan(m.b_err)
    assert np.isnan(m.cov_ab) and np.isnan(m.chi2_ndf)


def test_linear_map_nan_errors_three_points_use_residual_covariance():
    p = np.array([100., 500., 1000.]); r = np.array([104., 507.5, 1011.])
    m = linear_map(r, [0.1, np.nan, 0.1], p, [0.1, 0.1, 0.1])
    b, a = np.polyfit(p, r, 1)
    _, cov = np.polyfit(p, r, 1, cov=True)
    assert m.b == pytest.approx(b, rel=1e-9) and m.a == pytest.approx(a, rel=1e-9)
    assert m.b_err == pytest.approx(np.sqrt(cov[0, 0]), rel=1e-6)
    assert m.a_err == pytest.approx(np.sqrt(cov[1, 1]), rel=1e-6)
    assert np.isfinite(m.b_err) and np.isnan(m.chi2_ndf)


def test_linear_map_zero_total_variance_takes_the_fallback():
    p = np.array([100., 500., 1000.]); r = np.array([104., 507.5, 1011.])
    m = linear_map(r, [0.1, 0., 0.1], p, [0.1, 0., 0.1])
    b, a = np.polyfit(p, r, 1)
    assert m.b == pytest.approx(b, rel=1e-9) and m.a == pytest.approx(a, rel=1e-9)
    assert np.isnan(m.chi2_ndf) and np.isfinite(m.b_err)


# ---- 7.4.5: re-binning by an increasing polynomial channel map ----

def _line_data(n, centres, sig=4.0, amp=2000.0, bg=5.0):
    x = np.arange(n, dtype=float)
    d = np.full(n, bg)
    for c in centres:
        d += amp * np.exp(-0.5 * ((x - c) / sig) ** 2)
    return d


def test_poly_rebin_linear_equals_affine_bit_for_bit():
    from spectrum_align import poly_rebin
    rng = np.random.default_rng(3)
    data = rng.poisson(50, 1000).astype(float)
    for a, b in ((0.0, 1.0), (7.3, 1.0), (0.0, 0.9931), (12.5, 1.0137)):
        exp = affine_rebin(data, None, None, a, b)
        got = poly_rebin(data, None, None, (a, b))
        assert np.array_equal(got[0], exp[0]) and np.array_equal(got[1], exp[1]) and got[2] == exp[2]


def test_poly_rebin_quadratic_conserves_counts_and_moves_lines():
    from spectrum_align import poly_rebin
    data = _line_data(2000, (300.0, 1500.0))
    a, b, c = 5.0, 0.99, 4e-6
    new, _, lost = poly_rebin(data, None, None, (a, b, c))
    assert new.sum() + lost == pytest.approx(data.sum(), rel=1e-12)
    x = np.arange(2000, dtype=float)
    for p in (300.0, 1500.0):
        q = a + b * p + c * p ** 2
        m = (x > q - 25) & (x < q + 25)
        cen = np.sum(x[m] * (new[m] - 5.0)) / np.sum(new[m] - 5.0)
        assert abs(cen - q) < 0.05


def test_poly_rebin_quadratic_on_a_coarse_axis_maps_detector_channels():
    from spectrum_align import poly_rebin
    from channel_axis import to_channel
    axis = ChannelAxis(1.0, 2.0)
    n = 1000
    data = _line_data(n, (200.0, 700.0), sig=6.0)
    a, b, c = 3.0, 0.995, 2e-6
    new, _, lost = poly_rebin(data, None, axis, (a, b, c))
    assert new.sum() + lost == pytest.approx(data.sum(), rel=1e-12)
    ch = to_channel(axis, np.arange(n, dtype=float))
    for p in (200.0, 700.0):
        p_ch = float(to_channel(axis, p))
        q = a + b * p_ch + c * p_ch ** 2
        m = np.abs(ch - q) < 40
        cen = np.sum(ch[m] * (new[m] - 5.0)) / np.sum(new[m] - 5.0)
        assert abs(cen - q) < 0.1


def test_poly_rebin_refuses_a_map_that_turns_back():
    from spectrum_align import poly_rebin
    with pytest.raises(AlignError, match="turns back"):
        poly_rebin(np.ones(2000), None, None, (0.0, 1.0, -4e-4))   # vertex at 1250 < 1999.5


def test_poly_rebin_variance_split_linearly_and_floor_regridded():
    from spectrum_align import poly_rebin, poly_floor
    d = np.random.default_rng(5).poisson(80, 500).astype(float)
    v = 2.5 * d + 3.0
    co = (12.3, 0.987, 3e-6)
    nd, nv, lost = poly_rebin(d, v, None, co)
    _, _, var_lost = poly_rebin(v, v, None, co)
    assert np.isclose(nv.sum() + var_lost, v.sum())
    assert not np.allclose(nv, nd)
    fl = poly_floor(np.full(500, 3.0), None, co)
    assert np.allclose(fl[5:-5], 3.0)
    assert poly_floor(2.0, None, co) == 2.0


def test_quadratic_map_recovers_known_coefficients():
    p = np.array([200., 700., 1300., 1900.])
    r = 3.0 + 0.995 * p + 2e-6 * p ** 2
    m = quadratic_map(r, np.full(4, 0.05), p, np.full(4, 0.05))
    assert m.a == pytest.approx(3.0, rel=1e-6)
    assert m.b == pytest.approx(0.995, rel=1e-6)
    assert m.c == pytest.approx(2e-6, rel=1e-6)
    assert m.chi2_ndf == pytest.approx(0.0, abs=1e-9)
    assert len(m.cov) == 3 and all(len(row) == 3 for row in m.cov)
    assert m.cov[2][2] == pytest.approx(m.c_err ** 2)


def test_quadratic_map_on_straight_line_gives_c_near_zero():
    rng = np.random.default_rng(7)
    p = np.array([150., 500., 900., 1400., 1800., 2300.])
    r = 1.0 + 1.001 * p + rng.normal(0.0, 0.1, p.size)
    m = quadratic_map(r, np.full(6, 0.1), p, np.full(6, 0.1))
    assert abs(m.c) < 3 * m.c_err


def test_quadratic_map_pulls_are_about_one():
    rng = np.random.default_rng(11)
    p = np.array([200., 600., 1000., 1500., 1900., 2400.])
    c_true = 2e-6
    pulls = []
    for _ in range(400):
        r = 3.0 + 0.995 * p + c_true * p ** 2 + rng.normal(0.0, 0.1, p.size)
        m = quadratic_map(r, np.full(6, 0.1), p, np.zeros(6))
        pulls.append((m.c - c_true) / m.c_err)
    assert 0.8 < np.std(pulls) < 1.25


def test_quadratic_map_needs_four_lines():
    with pytest.raises(AlignError, match="at least four lines"):
        quadratic_map([1., 2., 3.], [.1] * 3, [1., 2., 3.5], [.1] * 3)


def test_quadratic_map_nan_errors_fall_back_unweighted():
    p = np.array([200., 700., 1300., 1900.])
    r = 3.0 + 0.995 * p + 2e-6 * p ** 2 + np.array([0.1, -0.1, 0.1, -0.1])
    m = quadratic_map(r, [0.1, np.nan, 0.1, 0.1], p, np.full(4, 0.1))
    assert np.isnan(m.chi2_ndf)
    assert np.isfinite([m.a_err, m.b_err, m.c_err]).all()
