"""Audit 7.3.0 fixes in peak_fit.py: S3 (background-anchor uncertainty in the
default-path area errors), C1 (negative fitted sigma and the per-peak area
error), S7 (sigma bounded to the fit region and away from a one-channel
collapse).

Every spectrum here is noiseless (the expected counts themselves), so the
fits are deterministic and the assertions do not depend on a random draw.
"""
import math

import numpy as np
import pytest

from peak_fit import FitError, fit_peaks

X = np.arange(400, dtype=float)
LEFT_BG = (114.0, 120.0)
RIGHT_BG = (180.0, 186.0)
FIT_REGION = (130.0, 170.0)


def _gaussian(area, mu, sigma):
    return area / (sigma * math.sqrt(2.0 * math.pi)) * np.exp(-((X - mu) ** 2) / (2 * sigma ** 2))


def _spectrum(background=400.0, slope=0.2, peaks=((3000.0, 150.0, 3.0),)):
    y = background + slope * (X - 150.0)
    for area, mu, sigma in peaks:
        y = y + _gaussian(area, mu, sigma)
    return y


def _no_anchor_variance(y):
    """The spectrum's own counts as its variance, except zero in the two
    background regions -- so the anchors carry no uncertainty while every
    channel the fit weighs keeps exactly its Poisson weight."""
    variance = y.copy()
    for lo, hi in (LEFT_BG, RIGHT_BG):
        variance[(X >= lo) & (X <= hi)] = 0.0
    return variance


def _region_variance(y, region):
    mask = (X >= region[0]) & (X <= region[1])
    return float(np.sum(y[mask])) / float(np.count_nonzero(mask)) ** 2, mask


# ---------------------------------------------------------------- C1


def test_negative_fitted_sigma_gives_the_same_area_error_as_positive():
    """The model depends on sigma**2, so a fit started at -sigma is the
    mirror image of one started at +sigma and must report the same area
    uncertainty -- and, for one peak, area_err must equal net_area_err.
    The per-peak error used to be propagated with |sigma| against the
    covariance of the SIGNED sigma, flipping the sign of the amp-sigma
    cross term (measured 214 vs 75 on the auditor's minimal case)."""
    y = _spectrum()
    plus = fit_peaks(X, y, LEFT_BG, RIGHT_BG, FIT_REGION, [150.0],
                     initial_guess_overrides={"sigma": 2.5})
    minus = fit_peaks(X, y, LEFT_BG, RIGHT_BG, FIT_REGION, [150.0],
                      initial_guess_overrides={"sigma": -2.5})
    # Sanity: both fits found the same peak.
    assert minus.peaks[0].sigma == pytest.approx(plus.peaks[0].sigma, rel=1e-6)
    assert minus.peaks[0].area == pytest.approx(plus.peaks[0].area, rel=1e-6)
    assert plus.peaks[0].area_err == pytest.approx(plus.net_area_err, rel=1e-6)
    assert minus.peaks[0].area_err == pytest.approx(minus.net_area_err, rel=1e-6)
    assert minus.peaks[0].area_err == pytest.approx(plus.peaks[0].area_err, rel=1e-5)


def test_negative_sigma_unlinked_doublet_errors_match_positive():
    y = _spectrum(peaks=((3000.0, 145.0, 2.5), (2000.0, 156.0, 2.5)))
    kwargs = dict(link_widths=False)
    plus = fit_peaks(X, y, LEFT_BG, RIGHT_BG, FIT_REGION, [145.0, 156.0],
                     initial_guess_overrides={"sigma_0": 2.0, "sigma_1": 2.0}, **kwargs)
    minus = fit_peaks(X, y, LEFT_BG, RIGHT_BG, FIT_REGION, [145.0, 156.0],
                      initial_guess_overrides={"sigma_0": -2.0, "sigma_1": 2.0}, **kwargs)
    for a, b in zip(plus.peaks, minus.peaks):
        assert b.area == pytest.approx(a.area, rel=1e-6)
        assert b.area_err == pytest.approx(a.area_err, rel=1e-5)
    assert minus.net_area_err == pytest.approx(plus.net_area_err, rel=1e-5)


# ---------------------------------------------------------------- S7


def test_flat_deficit_does_not_return_a_runaway_width():
    """No peak at all, just the fit region sitting below the anchor line:
    the fit used to turn the 'peak' into a negative pedestal with sigma
    ~5e6 channels and report it as a successful fit."""
    y = np.full(X.size, 100.0)
    y[130:171] = 90.0
    with pytest.raises(FitError, match="width"):
        fit_peaks(X, y, LEFT_BG, RIGHT_BG, FIT_REGION, [150.0])


def test_single_channel_spike_does_not_return_a_collapsed_width():
    """One hot channel on a flat background: the fit used to collapse onto
    it with sigma ~0.09 channel, a width no detector peak sampled at
    channel centres can have, and report it as a successful fit."""
    y = np.full(X.size, 100.0)
    y[147] = 160.0
    with pytest.raises(FitError, match="width"):
        fit_peaks(X, y, LEFT_BG, RIGHT_BG, (135.0, 165.0), [147.0])


def test_sigma_bounds_do_not_touch_a_narrow_real_peak():
    """sigma 0.6 channel (FWHM 1.4 ch) is narrow but sampled well enough to
    be a peak; it must still fit, and to its true width."""
    y = _spectrum(peaks=((5000.0, 150.2, 0.6),))
    result = fit_peaks(X, y, LEFT_BG, RIGHT_BG, (140.0, 160.0), [150.0])
    assert result.peaks[0].sigma == pytest.approx(0.6, rel=0.05)


def test_sigma_bounds_do_not_touch_a_broad_real_peak():
    """A broad peak in a region only +-2.5 sigma wide still fits."""
    y = _spectrum(peaks=((40000.0, 150.0, 8.0),))
    result = fit_peaks(X, y, LEFT_BG, RIGHT_BG, (130.0, 170.0), [150.0])
    assert result.peaks[0].sigma == pytest.approx(8.0, rel=0.02)


# ---------------------------------------------------------------- S3


def _finite_difference_sensitivity(y, fit, attribute, **kwargs):
    """d(attribute)/d(anchor level) for each background region, by
    refitting with that region's counts raised by delta -- the brute-force
    counterpart of the propagation peak_fit does through the Jacobian."""
    out = []
    for region in (LEFT_BG, RIGHT_BG):
        variance_k, mask = _region_variance(y, region)
        delta = 1.0
        shifted = y.copy()
        shifted[mask] += delta
        refit = fit_peaks(X, shifted, LEFT_BG, RIGHT_BG, FIT_REGION,
                          [p.position for p in fit.peaks],
                          variance=_no_anchor_variance(y), **kwargs)
        out.append(((attribute(refit) - attribute(fit)) / delta, variance_k))
    return out


@pytest.mark.parametrize("model_weights", [False, True])
def test_default_area_error_includes_the_background_anchor_uncertainty(model_weights):
    """area_err**2 = (covariance part)**2 + sum_k (dA/da_k)**2 var(a_k).
    The covariance part is measured by the same fit with the anchors made
    exact (zero variance in the two background regions); the sensitivity
    by refitting with each region raised."""
    y = _spectrum(background=2000.0, peaks=((3000.0, 150.0, 3.0),))
    kwargs = dict(model_weights=model_weights)
    exact = fit_peaks(X, y, LEFT_BG, RIGHT_BG, FIT_REGION, [150.0],
                      variance=_no_anchor_variance(y), **kwargs)
    real = fit_peaks(X, y, LEFT_BG, RIGHT_BG, FIT_REGION, [150.0], **kwargs)
    assert real.peaks[0].area == pytest.approx(exact.peaks[0].area, rel=1e-9)

    sens = _finite_difference_sensitivity(y, exact, lambda r: r.peaks[0].area, **kwargs)
    expected = math.sqrt(exact.peaks[0].area_err ** 2
                         + sum(d * d * v for d, v in sens))
    # The anchor term is not small here: it must matter for the test to bite.
    assert expected > 1.2 * exact.peaks[0].area_err
    assert real.peaks[0].area_err == pytest.approx(expected, rel=0.02)
    assert real.net_area_err == pytest.approx(real.peaks[0].area_err, rel=1e-6)


def test_doublet_net_area_error_includes_the_anchor_term():
    peaks = ((3000.0, 145.0, 2.5), (2000.0, 156.0, 2.5))
    y = _spectrum(background=2000.0, peaks=peaks)
    exact = fit_peaks(X, y, LEFT_BG, RIGHT_BG, FIT_REGION, [145.0, 156.0],
                      variance=_no_anchor_variance(y))
    real = fit_peaks(X, y, LEFT_BG, RIGHT_BG, FIT_REGION, [145.0, 156.0])
    sens_total = _finite_difference_sensitivity(y, exact, lambda r: r.net_area)
    expected_total = math.sqrt(exact.net_area_err ** 2
                               + sum(d * d * v for d, v in sens_total))
    assert real.net_area_err == pytest.approx(expected_total, rel=0.02)
    for i in range(2):
        sens = _finite_difference_sensitivity(y, exact, lambda r, i=i: r.peaks[i].area)
        expected = math.sqrt(exact.peaks[i].area_err ** 2 + sum(d * d * v for d, v in sens))
        assert real.peaks[i].area_err == pytest.approx(expected, rel=0.02)


def test_full_area_error_counts_the_background_once():
    """full_area = area + local background x FWHM. Both move with the
    anchors, in opposite directions (a higher background lowers the net
    area and raises the background under it), so their anchor terms add
    LINEARLY before squaring -- adding area_err (which now holds the anchor
    term) and the background term in quadrature would count the anchors
    twice."""
    y = _spectrum(background=2000.0, peaks=((3000.0, 150.0, 3.0),))
    exact = fit_peaks(X, y, LEFT_BG, RIGHT_BG, FIT_REGION, [150.0],
                      variance=_no_anchor_variance(y))
    real = fit_peaks(X, y, LEFT_BG, RIGHT_BG, FIT_REGION, [150.0])
    # With exact anchors only the covariance part is left (since 7.5.0 it
    # includes the FWHM's own uncertainty, times the background level).
    p = exact.peaks[0]
    fwhm = p.fwhm
    level = (p.full_area - p.area) / fwhm
    assert p.area_err < p.full_area_err < p.area_err + level * p.fwhm_err
    # Net area plus the level under the peak times the FWHM, the level
    # being that of the unshifted line: its direct move is added below.
    sens_area = _finite_difference_sensitivity(
        y, exact, lambda r: r.peaks[0].area + level * r.peaks[0].fwhm)
    (left_x, _), (right_x, _) = real.background_anchors
    t = (p.position - left_x) / (right_x - left_x)
    level_sens = (1.0 - t, t)
    expected = math.sqrt(p.full_area_err ** 2 + sum(
        (d + fwhm * dl) ** 2 * v for (d, v), dl in zip(sens_area, level_sens)
    ))
    assert real.peaks[0].full_area_err == pytest.approx(expected, rel=0.02)
    # The must-fail control: the anchors' two effects added in quadrature.
    in_quadrature = math.sqrt(p.full_area_err ** 2 + sum(
        (d ** 2 + (fwhm * dl) ** 2) * v for (d, v), dl in zip(sens_area, level_sens)
    ))
    assert abs(real.peaks[0].full_area_err - in_quadrature) > 5 * abs(
        real.peaks[0].full_area_err - expected)


def test_fit_background_path_is_unchanged_by_the_anchor_variance():
    """With 'Fit background' the anchors only seed the line, so their
    variance must not reach area_err or net_area_err at all."""
    y = _spectrum(background=2000.0, peaks=((3000.0, 150.0, 3.0),))
    exact = fit_peaks(X, y, LEFT_BG, RIGHT_BG, FIT_REGION, [150.0],
                      variance=_no_anchor_variance(y), fit_background=True)
    real = fit_peaks(X, y, LEFT_BG, RIGHT_BG, FIT_REGION, [150.0], fit_background=True)
    assert real.peaks[0].area_err == pytest.approx(exact.peaks[0].area_err, rel=1e-9)
    assert real.net_area_err == pytest.approx(exact.net_area_err, rel=1e-9)
    assert real.peaks[0].full_area_err == pytest.approx(exact.peaks[0].full_area_err, rel=1e-9)


def test_all_parameters_fixed_still_reports_zero_area_error():
    y = _spectrum()
    result = fit_peaks(
        X, y, LEFT_BG, RIGHT_BG, FIT_REGION, [150.0],
        fixed_params={"amp_0": 400.0, "pos_0": 150.0, "sigma": 3.0},
    )
    assert result.peaks[0].area_err == 0.0
    assert result.net_area_err == 0.0
    assert result.peaks[0].full_area_err > 0.0
