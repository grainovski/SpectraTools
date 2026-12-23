import math

import numpy as np
import pytest

from peak_fit import (
    FitError,
    FitResult,
    PeakResult,
    background_error,
    compute_background,
    hypermet_left_tail,
    hypermet_step,
)


def test_hypermet_left_tail_biases_left_not_right():
    x = np.array([-10.0, 10.0])  # dx values either side of position=0
    values = hypermet_left_tail(x, position=0.0, sigma=3.0, r=0.1, beta=5.0)
    left_value, right_value = values
    assert left_value > right_value
    # hand-derived: ~14.7x; generous margin so this isn't brittle to
    # floating-point/erfc implementation differences
    assert left_value / right_value > 5.0


def test_hypermet_left_tail_reduces_to_gaussian_when_r_is_zero():
    x = np.array([-6.0, -2.0, 0.0, 3.0])
    values = hypermet_left_tail(x, position=1.0, sigma=2.0, r=0.0, beta=5.0)
    expected = np.exp(-((x - 1.0) ** 2) / (2 * 2.0 ** 2))
    np.testing.assert_allclose(values, expected, rtol=1e-10)


def test_hypermet_left_tail_handles_large_offsets_without_overflow():
    x = np.array([1000.0])  # dx/beta = 200, far past the safety threshold
    values = hypermet_left_tail(x, position=0.0, sigma=3.0, r=0.1, beta=5.0)
    assert np.all(np.isfinite(values))
    assert values[0] < 1e-6


def test_hypermet_left_tail_handles_degenerate_erfc_underflow():
    # sigma vastly larger than beta drives y = sigma/(beta*sqrt(2)) so
    # high that erfc(y) underflows to exactly 0.0 -- must fall back to
    # the plain Gaussian core instead of dividing by (effectively) zero.
    x = np.array([0.0, -5.0, 5.0])
    values = hypermet_left_tail(x, position=0.0, sigma=1000.0, r=0.1, beta=0.1)
    assert np.all(np.isfinite(values))


def test_peak_result_holds_expected_fields():
    peak = PeakResult(
        position=100.0, position_err=0.1,
        fwhm=5.0, fwhm_err=0.2,
        area=1000.0, area_err=50.0,
        amplitude=200.0, sigma=2.0,
    )
    assert peak.position == 100.0
    assert peak.fwhm == 5.0
    assert peak.area == 1000.0


def test_fit_result_holds_expected_fields():
    peak = PeakResult(
        position=100.0, position_err=0.1,
        fwhm=5.0, fwhm_err=0.2,
        area=1000.0, area_err=50.0,
        amplitude=200.0, sigma=2.0,
    )
    result = FitResult(
        left_bg_region=(10.0, 20.0),
        right_bg_region=(180.0, 190.0),
        fit_region=(90.0, 110.0),
        background_slope=0.0,
        background_intercept=20.0,
        peaks=[peak],
    )
    assert result.fit_region == (90.0, 110.0)
    assert result.peaks == [peak]


def test_fit_result_new_fields_have_sensible_defaults():
    peak = PeakResult(
        position=100.0, position_err=0.1,
        fwhm=5.0, fwhm_err=0.2,
        area=1000.0, area_err=50.0,
        amplitude=200.0, sigma=2.0,
    )
    result = FitResult(
        left_bg_region=(10.0, 20.0),
        right_bg_region=(180.0, 190.0),
        fit_region=(90.0, 110.0),
        background_slope=0.0,
        background_intercept=20.0,
        peaks=[peak],
    )
    assert result.link_widths is True
    assert result.tail_fraction is None
    assert result.tail_fraction_err is None
    assert result.tail_beta is None
    assert result.tail_beta_err is None


def test_fit_result_accepts_explicit_tail_fields():
    peak = PeakResult(
        position=100.0, position_err=0.1,
        fwhm=5.0, fwhm_err=0.2,
        area=1000.0, area_err=50.0,
        amplitude=200.0, sigma=2.0,
    )
    result = FitResult(
        left_bg_region=(10.0, 20.0),
        right_bg_region=(180.0, 190.0),
        fit_region=(90.0, 110.0),
        background_slope=0.0,
        background_intercept=20.0,
        peaks=[peak],
        link_widths=False,
        tail_fraction=0.1, tail_fraction_err=0.02,
        tail_beta=3.0, tail_beta_err=0.5,
    )
    assert result.link_widths is False
    assert result.tail_fraction == 0.1
    assert result.tail_beta == 3.0


def test_peak_result_amplitude_and_sigma_err_default_to_zero():
    peak = PeakResult(
        position=100.0, position_err=0.1,
        fwhm=5.0, fwhm_err=0.2,
        area=1000.0, area_err=50.0,
        amplitude=200.0, sigma=2.0,
    )
    assert peak.amplitude_err == 0.0
    assert peak.sigma_err == 0.0


def test_fit_result_fixed_params_defaults_to_empty_dict():
    peak = PeakResult(
        position=100.0, position_err=0.1,
        fwhm=5.0, fwhm_err=0.2,
        area=1000.0, area_err=50.0,
        amplitude=200.0, sigma=2.0,
    )
    result = FitResult(
        left_bg_region=(10.0, 20.0),
        right_bg_region=(180.0, 190.0),
        fit_region=(90.0, 110.0),
        background_slope=0.0,
        background_intercept=20.0,
        peaks=[peak],
    )
    assert result.fixed_params == {}


def test_fit_result_visible_defaults_to_true():
    peak = PeakResult(
        position=100.0, position_err=0.1,
        fwhm=5.0, fwhm_err=0.2,
        area=1000.0, area_err=50.0,
        amplitude=200.0, sigma=2.0,
    )
    result = FitResult(
        left_bg_region=(10.0, 20.0),
        right_bg_region=(180.0, 190.0),
        fit_region=(90.0, 110.0),
        background_slope=0.0,
        background_intercept=20.0,
        peaks=[peak],
    )
    assert result.visible is True


def test_fit_result_timestamp_defaults_to_none():
    peak = PeakResult(
        position=100.0, position_err=0.1,
        fwhm=5.0, fwhm_err=0.2,
        area=1000.0, area_err=50.0,
        amplitude=200.0, sigma=2.0,
    )
    result = FitResult(
        left_bg_region=(10.0, 20.0),
        right_bg_region=(180.0, 190.0),
        fit_region=(90.0, 110.0),
        background_slope=0.0,
        background_intercept=20.0,
        peaks=[peak],
    )
    assert result.timestamp is None


def test_fit_error_is_an_exception():
    assert issubclass(FitError, Exception)


def test_compute_background_flat():
    x = np.arange(200, dtype=float)
    y = np.full(200, 15.0)
    slope, intercept = compute_background(x, y, (10.0, 20.0), (150.0, 160.0))
    assert slope == pytest.approx(0.0, abs=1e-9)
    assert intercept == pytest.approx(15.0, abs=1e-9)


def test_compute_background_sloped():
    x = np.arange(200, dtype=float)
    y = 0.5 * x + 3.0
    slope, intercept = compute_background(x, y, (10.0, 20.0), (150.0, 160.0))
    assert slope == pytest.approx(0.5, abs=1e-6)
    assert intercept == pytest.approx(3.0, abs=1e-4)


def test_compute_background_rejects_empty_region():
    x = np.arange(200, dtype=float)
    y = np.full(200, 15.0)
    with pytest.raises(FitError):
        compute_background(x, y, (500.0, 501.0), (150.0, 160.0))


def test_compute_background_rejects_identical_mean_x():
    x = np.arange(200, dtype=float)
    y = np.full(200, 15.0)
    with pytest.raises(FitError):
        compute_background(x, y, (10.0, 20.0), (10.0, 20.0))


from peak_fit import fit_peaks
from peak_fit import hypermet_area as _hypermet_area


def _make_spectrum(channels, peaks, slope, intercept, noise_seed=None):
    x = np.arange(channels, dtype=float)
    y = slope * x + intercept
    for amplitude, position, sigma in peaks:
        y = y + amplitude * np.exp(-((x - position) ** 2) / (2 * sigma ** 2))
    if noise_seed is not None:
        rng = np.random.default_rng(noise_seed)
        y = rng.poisson(np.maximum(y, 0)).astype(float)
    return x, y


def test_fit_single_peak_no_noise():
    x, y = _make_spectrum(
        channels=200, peaks=[(500.0, 100.0, 3.0)], slope=0.0, intercept=20.0,
    )
    result = fit_peaks(
        x, y,
        left_bg_region=(70.0, 85.0),
        right_bg_region=(115.0, 130.0),
        fit_region=(85.0, 115.0),
        peak_positions=[100.0],
    )
    assert len(result.peaks) == 1
    peak = result.peaks[0]
    assert peak.position == pytest.approx(100.0, abs=0.5)
    assert peak.amplitude == pytest.approx(500.0, rel=0.05)
    assert peak.sigma == pytest.approx(3.0, rel=0.1)
    assert peak.fwhm == pytest.approx(3.0 * 2.3548, rel=0.1)
    assert peak.area == pytest.approx(500.0 * 3.0 * np.sqrt(2 * np.pi), rel=0.1)
    assert result.background_slope == pytest.approx(0.0, abs=0.5)
    assert result.background_intercept == pytest.approx(20.0, abs=2.0)


def test_fit_peaks_reports_full_and_net_region_areas():
    """FitResult.gross_area is the raw (background-included) count total
    over the fit region, independent of how well the fit converges; for a
    single peak, net_area is just that peak's own (background-excluded)
    area, since it's the only fitted component."""
    x, y = _make_spectrum(
        channels=200, peaks=[(500.0, 100.0, 3.0)], slope=0.0, intercept=20.0,
    )
    result = fit_peaks(
        x, y,
        left_bg_region=(70.0, 85.0),
        right_bg_region=(115.0, 130.0),
        fit_region=(85.0, 115.0),
        peak_positions=[100.0],
    )
    mask = (x >= 85.0) & (x <= 115.0)
    expected_gross = float(np.sum(y[mask]))
    assert result.gross_area == pytest.approx(expected_gross)
    assert result.gross_area_err == pytest.approx(np.sqrt(expected_gross))
    assert len(result.peaks) == 1
    assert result.net_area == pytest.approx(result.peaks[0].area)
    assert result.net_area_err == pytest.approx(result.peaks[0].area_err)
    # The background under the peak is real, non-zero signal in the raw
    # counts, so the full (gross) total must exceed the net (peak-only)
    # total by roughly that background contribution.
    assert result.gross_area > result.net_area


def test_fit_peaks_gross_area_err_is_nan_not_crash_for_negative_region():
    """fit_peaks' own gross_area_err sibling to the integrate_region fix:
    gross_area is the raw (background-still-included) sum over the fit
    region. np.sqrt() on a negative scalar doesn't crash like math.sqrt
    does -- it silently produces NaN, matching TV's own lack of a guard
    here. Deliberately different resolution from integrate_region()'s
    FitError: gross_area_err is one auxiliary summary field on an
    otherwise-valid, already-successful fit (the fit itself doesn't
    care about the sign of y_sub), so this fit is allowed to succeed
    with a NaN in that one field rather than being rejected outright."""
    x, y = _make_spectrum(
        channels=200, peaks=[(500.0, 100.0, 3.0)], slope=0.0, intercept=-50.0,
    )
    result = fit_peaks(
        x, y,
        left_bg_region=(0.0, 5.0),
        right_bg_region=(195.0, 199.0),
        fit_region=(10.0, 190.0),
        peak_positions=[100.0],
    )
    assert result.gross_area < 0.0  # sanity: this really exercises the negative branch
    assert math.isnan(result.gross_area_err)
    # The rest of the fit is unaffected -- a real, well-defined peak was
    # still found and reported normally.
    assert len(result.peaks) == 1
    assert math.isfinite(result.peaks[0].area)


def test_fit_peaks_reports_full_area_per_peak():
    """Each peak's own full_area is its net area plus the local linear
    background (evaluated at the peak's own center) integrated over that
    peak's own FWHM -- the standard gamma-spectroscopy way to split a
    shared background back out per peak.

    full_area_err now COMBINES the fit's own area error with the
    background's. This test previously asserted the two were equal, on the
    grounds that a two-point background line is "a deterministic offset
    with no uncertainty of its own". That was wrong: both anchors are
    means of real counts and carry Poisson error. See background_error().

    7.3.x (audit S3): area_err itself now carries the anchors' effect on the
    fitted area, so full_area_err is no longer area_err and the background
    term in quadrature -- that would count the anchors twice. Each anchor's
    two effects (on the net area, through the fit, and on the background
    under the peak) add linearly first; the exact formula is checked in
    tests/test_audit730_peak_fit.py.

    7.5.0: the FWHM in level x FWHM carries its own uncertainty as well,
    so even with exact anchors full_area_err exceeds area_err.
    """
    x, y = _make_spectrum(
        channels=200, peaks=[(500.0, 100.0, 3.0)], slope=0.0, intercept=20.0,
    )
    regions = {"left_bg_region": (70.0, 85.0), "right_bg_region": (115.0, 130.0)}
    result = fit_peaks(
        x, y, fit_region=(85.0, 115.0), peak_positions=[100.0], **regions,
    )
    peak = result.peaks[0]
    background_under_peak = (
        result.background_slope * peak.position + result.background_intercept
    ) * peak.fwhm
    assert peak.full_area == pytest.approx(peak.area + background_under_peak)

    expected_bg_err = peak.fwhm * float(background_error(
        x, y, regions["left_bg_region"], regions["right_bg_region"], peak.position,
    ))
    assert expected_bg_err > 0, "the background must contribute a real uncertainty"
    # The same fit with the anchors made exact (zero variance in the two
    # background regions; the fit region keeps its Poisson weights).
    exact_variance = y.copy()
    for lo, hi in regions.values():
        exact_variance[(x >= lo) & (x <= hi)] = 0.0
    exact = fit_peaks(
        x, y, fit_region=(85.0, 115.0), peak_positions=[100.0],
        variance=exact_variance, **regions,
    )
    covariance_part = exact.peaks[0].area_err
    assert exact.peaks[0].full_area_err > covariance_part
    assert peak.full_area_err > exact.peaks[0].full_area_err
    # No larger than everything added with the worst sign.
    level = background_under_peak / peak.fwhm
    assert peak.full_area_err < (
        peak.area_err + expected_bg_err + level * peak.fwhm_err)


def test_fit_peaks_reports_reduced_chi2():
    """A noiseless single-peak fit should recover chi^2 essentially at
    zero (the model reproduces the data almost exactly); a Poisson-noisy
    fit of a well-specified model should land near reduced chi^2 ~ 1, the
    textbook signature of a good fit under correct weighting."""
    x, y = _make_spectrum(
        channels=200, peaks=[(500.0, 100.0, 3.0)], slope=0.0, intercept=20.0,
    )
    noiseless = fit_peaks(
        x, y,
        left_bg_region=(70.0, 85.0), right_bg_region=(115.0, 130.0),
        fit_region=(85.0, 115.0), peak_positions=[100.0],
    )
    assert noiseless.reduced_chi2 == pytest.approx(0.0, abs=1e-6)

    x2, y2 = _make_spectrum(
        channels=200, peaks=[(2000.0, 100.0, 4.0)], slope=0.0, intercept=50.0,
        noise_seed=42,
    )
    noisy = fit_peaks(
        x2, y2,
        left_bg_region=(70.0, 85.0), right_bg_region=(115.0, 130.0),
        fit_region=(85.0, 115.0), peak_positions=[100.0],
    )
    assert noisy.reduced_chi2 == pytest.approx(1.0, abs=0.5)


def test_fit_peaks_reduced_chi2_is_actually_divided_by_degrees_of_freedom():
    """Direct proof that FitResult.reduced_chi2 is really reduced (raw
    chi^2 / degrees of freedom), not just raw chi^2 under another name:
    independently reconstructs the model from the fitted peak's own
    values (no call into any peak_fit.py internals) and hand-computes
    both raw chi^2 and degrees of freedom (data points minus free
    parameters, matching TV's own CurFreedom convention) separately."""
    from peak_fit import parameter_names

    x, y = _make_spectrum(
        channels=200, peaks=[(2000.0, 100.0, 4.0)], slope=0.0, intercept=50.0,
        noise_seed=42,
    )
    result = fit_peaks(
        x, y,
        left_bg_region=(70.0, 85.0), right_bg_region=(115.0, 130.0),
        fit_region=(85.0, 115.0), peak_positions=[100.0],
    )
    peak = result.peaks[0]

    mask = (x >= 85.0) & (x <= 115.0)
    x_fit, y_fit = x[mask], y[mask]
    y_err = np.sqrt(np.maximum(y_fit, 1.0))
    model = (
        result.background_slope * x_fit + result.background_intercept
        + peak.amplitude * np.exp(-((x_fit - peak.position) ** 2) / (2 * peak.sigma ** 2))
    )
    raw_chi2 = float(np.sum(((y_fit - model) / y_err) ** 2))
    n_free_params = len(parameter_names(1, link_widths=True, enable_left_tail=False))
    dof = x_fit.size - n_free_params

    assert dof > 0
    assert raw_chi2 / dof != pytest.approx(raw_chi2)  # sanity: dof != 1 for this fixture
    assert result.reduced_chi2 == pytest.approx(raw_chi2 / dof)


def test_fit_peaks_reduced_chi2_is_none_at_zero_degrees_of_freedom():
    """When the fit region has exactly as many data points as free
    parameters, degrees of freedom is zero -- reduced_chi2 must be None
    (undefined), not a divide-by-zero crash or a silently wrong value.
    Fixing sigma leaves amp_0/pos_0 free (2 params); a 2-channel fit
    region gives exactly 2 data points."""
    x, y = _make_spectrum(
        channels=200, peaks=[(500.0, 100.0, 3.0)], slope=0.0, intercept=20.0,
    )
    result = fit_peaks(
        x, y,
        left_bg_region=(70.0, 85.0), right_bg_region=(115.0, 130.0),
        fit_region=(100.0, 101.0), peak_positions=[100.0],
        fixed_params={"sigma": 3.0},
    )
    assert result.reduced_chi2 is None


def test_fit_multiplet_two_peaks_no_noise():
    x, y = _make_spectrum(
        channels=200,
        peaks=[(400.0, 95.0, 3.0), (300.0, 108.0, 3.0)],
        slope=0.1, intercept=10.0,
    )
    result = fit_peaks(
        x, y,
        left_bg_region=(60.0, 75.0),
        right_bg_region=(130.0, 145.0),
        fit_region=(75.0, 130.0),
        peak_positions=[95.0, 108.0],
    )
    assert len(result.peaks) == 2
    positions = sorted(p.position for p in result.peaks)
    assert positions[0] == pytest.approx(95.0, abs=1.0)
    assert positions[1] == pytest.approx(108.0, abs=1.0)
    # net_area sums across both peaks, not just the first.
    assert result.net_area == pytest.approx(sum(p.area for p in result.peaks))
    # Its UNCERTAINTY is propagated through the covariance, not summed in
    # quadrature (v4.1.0 audit S1). These two peaks overlap, so their
    # amplitudes are anti-correlated and the total is better determined
    # than the quadrature sum claims.
    #
    # Compared on the COVARIANCE part alone, i.e. with the anchors made exact
    # (zero variance in the background regions). Since 7.3.x (audit S3)
    # each error also carries the background anchors' effect, and that part
    # is fully correlated between the two peaks -- a higher background
    # lowers both -- so on the full errors the total can exceed the
    # quadrature sum. That is correct, and not what this test is about.
    exact_variance = y.copy()
    for lo, hi in ((60.0, 75.0), (130.0, 145.0)):
        exact_variance[(x >= lo) & (x <= hi)] = 0.0
    exact = fit_peaks(
        x, y,
        left_bg_region=(60.0, 75.0),
        right_bg_region=(130.0, 145.0),
        fit_region=(75.0, 130.0),
        peak_positions=[95.0, 108.0],
        variance=exact_variance,
    )
    quadrature = np.sqrt(sum(p.area_err ** 2 for p in exact.peaks))
    assert math.isfinite(exact.net_area_err)
    assert 0.0 < exact.net_area_err < quadrature
    assert math.isfinite(result.net_area_err)
    assert result.net_area_err > exact.net_area_err


def test_fit_single_peak_with_poisson_noise():
    x, y = _make_spectrum(
        channels=200, peaks=[(2000.0, 100.0, 4.0)], slope=0.0, intercept=50.0,
        noise_seed=42,
    )
    result = fit_peaks(
        x, y,
        left_bg_region=(70.0, 85.0),
        right_bg_region=(115.0, 130.0),
        fit_region=(85.0, 115.0),
        peak_positions=[100.0],
    )
    peak = result.peaks[0]
    assert peak.position == pytest.approx(100.0, abs=1.0)
    assert peak.fwhm == pytest.approx(4.0 * 2.3548, rel=0.15)


def test_fit_single_peak_reports_amplitude_and_sigma_uncertainties():
    x, y = _make_spectrum(
        channels=200, peaks=[(500.0, 100.0, 3.0)], slope=0.0, intercept=20.0,
    )
    result = fit_peaks(
        x, y,
        left_bg_region=(70.0, 85.0),
        right_bg_region=(115.0, 130.0),
        fit_region=(85.0, 115.0),
        peak_positions=[100.0],
    )
    peak = result.peaks[0]
    assert peak.amplitude_err > 0
    assert peak.sigma_err > 0


def test_fit_independent_widths_recovers_different_sigmas():
    x, y = _make_spectrum(
        channels=200,
        peaks=[(400.0, 95.0, 2.0), (300.0, 108.0, 5.0)],
        slope=0.0, intercept=20.0,
    )
    result = fit_peaks(
        x, y,
        left_bg_region=(60.0, 75.0),
        right_bg_region=(130.0, 145.0),
        fit_region=(75.0, 130.0),
        peak_positions=[95.0, 108.0],
        link_widths=False,
    )
    assert result.link_widths is False
    sigmas = {round(p.position): p.sigma for p in result.peaks}
    assert sigmas[95] == pytest.approx(2.0, rel=0.2)
    assert sigmas[108] == pytest.approx(5.0, rel=0.2)


def test_fit_linked_widths_forces_equal_sigma_even_with_different_true_widths():
    x, y = _make_spectrum(
        channels=200,
        peaks=[(400.0, 95.0, 2.0), (300.0, 108.0, 5.0)],
        slope=0.0, intercept=20.0,
    )
    result = fit_peaks(
        x, y,
        left_bg_region=(60.0, 75.0),
        right_bg_region=(130.0, 145.0),
        fit_region=(75.0, 130.0),
        peak_positions=[95.0, 108.0],
        link_widths=True,
    )
    assert result.link_widths is True
    assert result.peaks[0].sigma == result.peaks[1].sigma
    assert result.peaks[0].fwhm == result.peaks[1].fwhm


def test_fit_default_link_widths_is_true():
    x, y = _make_spectrum(
        channels=200, peaks=[(500.0, 100.0, 3.0)], slope=0.0, intercept=20.0,
    )
    result = fit_peaks(
        x, y,
        left_bg_region=(70.0, 85.0),
        right_bg_region=(115.0, 130.0),
        fit_region=(85.0, 115.0),
        peak_positions=[100.0],
    )
    assert result.link_widths is True


def test_fit_without_left_tail_leaves_tail_fields_none():
    x, y = _make_spectrum(channels=200, peaks=[(500.0, 100.0, 3.0)], slope=0.0, intercept=20.0)
    result = fit_peaks(
        x, y,
        left_bg_region=(70.0, 85.0),
        right_bg_region=(115.0, 130.0),
        fit_region=(85.0, 115.0),
        peak_positions=[100.0],
    )
    assert result.tail_fraction is None
    assert result.tail_beta is None


def test_fit_with_left_tail_enabled_recovers_known_tail_parameters():
    # Synthetic data WITH a real left tail baked in via the same
    # hypermet_left_tail() the fitter itself uses, so this verifies
    # fit_peaks() can recover known tail parameters, not just that the
    # option runs without crashing.
    x = np.arange(200, dtype=float)
    true_r, true_beta = 0.1, 4.0
    y = 20.0 + 500.0 * hypermet_left_tail(x, position=100.0, sigma=3.0, r=true_r, beta=true_beta)
    result = fit_peaks(
        x, y,
        left_bg_region=(70.0, 85.0),
        right_bg_region=(115.0, 130.0),
        fit_region=(80.0, 120.0),
        peak_positions=[100.0],
        enable_left_tail=True,
    )
    assert result.tail_fraction == pytest.approx(true_r, abs=0.05)
    assert result.tail_beta == pytest.approx(true_beta, rel=0.3)
    assert result.tail_fraction_err is not None
    assert result.tail_beta_err is not None


def test_fit_independent_widths_with_left_tail_both_enabled():
    # Exercises the 4th (3n+2) parameter-count combination.
    x = np.arange(200, dtype=float)
    y = (
        20.0
        + 400.0 * hypermet_left_tail(x, position=95.0, sigma=2.0, r=0.1, beta=4.0)
        + 300.0 * hypermet_left_tail(x, position=115.0, sigma=4.0, r=0.1, beta=4.0)
    )
    result = fit_peaks(
        x, y,
        left_bg_region=(60.0, 75.0),
        right_bg_region=(140.0, 155.0),
        fit_region=(80.0, 130.0),
        peak_positions=[95.0, 115.0],
        link_widths=False,
        enable_left_tail=True,
    )
    assert len(result.peaks) == 2
    assert result.link_widths is False
    assert result.tail_fraction is not None
    sigmas = {round(p.position): p.sigma for p in result.peaks}
    assert sigmas[95] == pytest.approx(2.0, rel=0.3)
    assert sigmas[115] == pytest.approx(4.0, rel=0.3)


def test_fit_with_fixed_sigma_holds_it_constant():
    x, y = _make_spectrum(
        channels=200, peaks=[(500.0, 100.0, 3.0)], slope=0.0, intercept=20.0,
    )
    result = fit_peaks(
        x, y,
        left_bg_region=(70.0, 85.0),
        right_bg_region=(115.0, 130.0),
        fit_region=(85.0, 115.0),
        peak_positions=[100.0],
        fixed_params={"sigma": 3.0},
    )
    peak = result.peaks[0]
    assert peak.sigma == 3.0
    assert peak.sigma_err == 0.0
    assert result.fixed_params == {"sigma": 3.0}


def test_fit_with_fixed_position_holds_it_constant():
    x, y = _make_spectrum(
        channels=200, peaks=[(500.0, 100.0, 3.0)], slope=0.0, intercept=20.0,
    )
    result = fit_peaks(
        x, y,
        left_bg_region=(70.0, 85.0),
        right_bg_region=(115.0, 130.0),
        fit_region=(85.0, 115.0),
        peak_positions=[100.0],
        fixed_params={"pos_0": 100.0},
    )
    peak = result.peaks[0]
    assert peak.position == 100.0
    assert peak.position_err == 0.0


def test_fit_with_fixed_amplitude_reduces_area_uncertainty():
    x, y = _make_spectrum(
        channels=200, peaks=[(500.0, 100.0, 3.0)], slope=0.0, intercept=20.0,
    )
    free_result = fit_peaks(
        x, y,
        left_bg_region=(70.0, 85.0),
        right_bg_region=(115.0, 130.0),
        fit_region=(85.0, 115.0),
        peak_positions=[100.0],
    )
    fixed_result = fit_peaks(
        x, y,
        left_bg_region=(70.0, 85.0),
        right_bg_region=(115.0, 130.0),
        fit_region=(85.0, 115.0),
        peak_positions=[100.0],
        fixed_params={"amp_0": free_result.peaks[0].amplitude},
    )
    assert fixed_result.peaks[0].amplitude_err == 0.0
    # Only sigma's uncertainty contributes now, so area_err must shrink.
    assert fixed_result.peaks[0].area_err < free_result.peaks[0].area_err


def test_fit_with_fixed_tail_fraction_and_beta():
    x = np.arange(200, dtype=float)
    y = 20.0 + 500.0 * hypermet_left_tail(x, position=100.0, sigma=3.0, r=0.1, beta=4.0)
    result = fit_peaks(
        x, y,
        left_bg_region=(70.0, 85.0),
        right_bg_region=(115.0, 130.0),
        fit_region=(80.0, 120.0),
        peak_positions=[100.0],
        enable_left_tail=True,
        fixed_params={"tail_fraction": 0.1, "tail_beta": 4.0},
    )
    assert result.tail_fraction == 0.1
    assert result.tail_fraction_err == 0.0
    assert result.tail_beta == 4.0
    assert result.tail_beta_err == 0.0


def test_fit_rejects_unknown_fixed_parameter_name():
    x, y = _make_spectrum(channels=200, peaks=[(500.0, 100.0, 3.0)], slope=0.0, intercept=20.0)
    with pytest.raises(FitError):
        fit_peaks(
            x, y,
            left_bg_region=(70.0, 85.0),
            right_bg_region=(115.0, 130.0),
            fit_region=(85.0, 115.0),
            peak_positions=[100.0],
            fixed_params={"not_a_real_param": 1.0},
        )


def test_fit_with_all_parameters_fixed_skips_optimization():
    x, y = _make_spectrum(
        channels=200, peaks=[(500.0, 100.0, 3.0)], slope=0.0, intercept=20.0,
    )
    result = fit_peaks(
        x, y,
        left_bg_region=(70.0, 85.0),
        right_bg_region=(115.0, 130.0),
        fit_region=(85.0, 115.0),
        peak_positions=[100.0],
        fixed_params={"amp_0": 500.0, "pos_0": 100.0, "sigma": 3.0},
    )
    peak = result.peaks[0]
    assert peak.amplitude == 500.0
    assert peak.position == 100.0
    assert peak.sigma == 3.0
    assert peak.amplitude_err == 0.0
    assert peak.position_err == 0.0
    assert peak.sigma_err == 0.0
    assert peak.area_err == 0.0


from peak_fit import _initial_guess


def test_initial_guess_overrides_replace_only_the_named_parameters():
    x, y = _make_spectrum(
        channels=200, peaks=[(500.0, 100.0, 3.0)], slope=0.0, intercept=20.0,
    )
    lo, hi = 85.0, 115.0
    mask = (x >= lo) & (x <= hi)
    x_fit = x[mask]
    y_sub = y[mask] - 20.0
    free_names = ["amp_0", "pos_0", "sigma"]

    p0_default = _initial_guess(
        free_names, x_fit, y_sub, (lo, hi), [100.0], link_widths=True, enable_left_tail=False,
    )
    p0_overridden = _initial_guess(
        free_names, x_fit, y_sub, (lo, hi), [100.0], link_widths=True, enable_left_tail=False,
        initial_guess_overrides={"sigma": 7.5},
    )

    assert p0_overridden[free_names.index("sigma")] == 7.5
    assert p0_overridden[free_names.index("amp_0")] == p0_default[free_names.index("amp_0")]
    assert p0_overridden[free_names.index("pos_0")] == p0_default[free_names.index("pos_0")]


def test_fit_peaks_accepts_initial_guess_overrides_without_disturbing_a_fixed_value():
    x, y = _make_spectrum(
        channels=200, peaks=[(500.0, 100.0, 3.0)], slope=0.0, intercept=20.0,
    )
    result = fit_peaks(
        x, y,
        left_bg_region=(70.0, 85.0),
        right_bg_region=(115.0, 130.0),
        fit_region=(85.0, 115.0),
        peak_positions=[100.0],
        fixed_params={"pos_0": 100.0},
        initial_guess_overrides={"pos_0": 999.0, "sigma": 6.0},
    )
    peak = result.peaks[0]
    # pos_0 is fixed, so its override is never consulted -- the fixed
    # value wins.
    assert peak.position == 100.0
    # sigma is free and started far (6.0) from its true value (3.0) via
    # the override -- it must still converge to the true value, proving
    # the override is only a *starting point*, not a held constant.
    assert peak.sigma == pytest.approx(3.0, rel=0.2)


def test_fit_recovers_from_a_deliberately_bad_initial_width_guess():
    """End-to-end version of the Task 1 adversarial scenario, through
    the real fit_peaks() entry point -- with a fit_region wide relative
    to peak count (the scenario that produces a too-wide sigma0 under
    the old region_width/(4*n_peaks) heuristic), all three peaks must
    still land near their true positions with positive amplitude."""
    x, y = _make_spectrum(
        channels=300,
        peaks=[(500.0, 100.0, 3.0), (350.0, 108.0, 3.0), (420.0, 117.0, 3.0)],
        slope=0.0, intercept=20.0,
    )
    result = fit_peaks(
        x, y,
        left_bg_region=(60.0, 75.0),
        right_bg_region=(145.0, 160.0),
        fit_region=(80.0, 140.0),
        peak_positions=[100.0, 108.0, 117.0],
    )
    positions = sorted(p.position for p in result.peaks)
    assert positions[0] == pytest.approx(100.0, abs=2.0)
    assert positions[1] == pytest.approx(108.0, abs=2.0)
    assert positions[2] == pytest.approx(117.0, abs=2.0)
    assert all(p.amplitude > 0 for p in result.peaks)


def test_fit_rejects_no_peaks():
    x, y = _make_spectrum(channels=200, peaks=[(500.0, 100.0, 3.0)], slope=0.0, intercept=20.0)
    with pytest.raises(FitError):
        fit_peaks(x, y, (70.0, 85.0), (115.0, 130.0), (85.0, 115.0), [])


def test_fit_rejects_empty_fit_region():
    x, y = _make_spectrum(channels=200, peaks=[(500.0, 100.0, 3.0)], slope=0.0, intercept=20.0)
    with pytest.raises(FitError):
        fit_peaks(x, y, (70.0, 85.0), (115.0, 130.0), (500.0, 501.0), [100.0])


def test_fit_rejects_too_few_points_for_peak_count():
    x, y = _make_spectrum(channels=200, peaks=[(500.0, 100.0, 3.0)], slope=0.0, intercept=20.0)
    with pytest.raises(FitError):
        fit_peaks(x, y, (70.0, 85.0), (115.0, 130.0), (99.5, 100.5), [100.0, 101.0])


def test_fit_raises_on_non_convergence():
    # Four peaks requested at the exact same position, each with its own
    # independent sigma (link_widths=False), start with four identical
    # parameter quadruplets, so their Jacobian columns are numerically
    # identical at every iteration (a perfectly singular Jacobian). The
    # damped Marquardt solver still "converges" to a stationary point --
    # it doesn't raise on its own the way MINPACK's curve_fit used to --
    # but that point's curvature matrix is too ill-conditioned to invert
    # into a physically valid covariance, so fit_peaks()'s explicit
    # `not np.all(np.isfinite(pcov)) or np.any(np.diag(pcov) < 0)` check
    # catches it and converts it to FitError.
    #
    # This needs four duplicate peaks, not three: with Task 3's
    # data-measured initial width (_measure_width), the solver starts
    # from a near-exact sigma and settles at a numerically "clean" (if
    # still physically indeterminate, since any amplitude split across
    # identical peaks fits equally well) point for three duplicates,
    # which keeps the covariance inversion just barely finite/positive.
    # A fourth duplicate adds enough extra degeneracy to reliably push
    # the curvature matrix back over the edge into non-invertibility.
    x, y = _make_spectrum(channels=200, peaks=[(500.0, 100.0, 3.0)], slope=0.0, intercept=20.0)
    with pytest.raises(FitError):
        fit_peaks(
            x, y,
            left_bg_region=(20.0, 35.0),
            right_bg_region=(160.0, 175.0),
            fit_region=(93.0, 107.0),
            peak_positions=[100.0, 100.0, 100.0, 100.0],
            link_widths=False,
        )


from peak_fit import _ParamDamping, _marquardt_fit


def test_marquardt_fit_recovers_a_single_gaussian():
    def model(x, p):
        amp, pos, sigma = p
        return amp * np.exp(-((x - pos) ** 2) / (2 * sigma ** 2))

    rng = np.random.default_rng(1)
    x = np.arange(200, dtype=float)
    true = [500.0, 100.0, 3.0]
    y_clean = model(x, true)
    y = rng.poisson(np.maximum(y_clean, 0)).astype(float)
    y_err = np.sqrt(np.maximum(y, 1.0))

    damping = [_ParamDamping("amp"), _ParamDamping("pos", sigma_index=2), _ParamDamping("sigma")]
    p0 = [400.0, 98.0, 5.0]
    popt, pcov = _marquardt_fit(model, x, y, y_err, p0, damping)

    assert popt[1] == pytest.approx(100.0, abs=1.0)
    assert popt[2] == pytest.approx(3.0, abs=1.0)
    assert np.all(np.isfinite(pcov))


def test_marquardt_fit_position_step_is_damped_by_current_sigma():
    """A raw Newton step larger than the peak's own sigma must be capped
    to +-sigma for that single iteration -- the mechanism that prevents
    a peak from jumping straight past its neighbors in one step.

    The starting offset here (10 channels, ~3.3x the true sigma of 3.0)
    is deliberately chosen to stay within the region where the Gaussian
    still has meaningful gradient overlap with the data -- empirically,
    offsets beyond roughly 6x sigma leave essentially zero position
    gradient at the starting point, so amplitude collapses toward zero
    before position ever gets a chance to move (a real, well-known
    Gaussian-least-squares local-minimum trap that no amount of step
    damping can fix, since there's no gradient signal to damp in the
    first place -- confirmed by direct iteration count sweep: offsets of
    4-13 channels all converge correctly, offsets of 20+ don't). This
    test's job is to confirm damping doesn't cause problems within the
    regime where the fit is expected to work, not to prove convergence
    from an arbitrarily bad starting guess."""
    def model(x, p):
        amp, pos, sigma = p
        return amp * np.exp(-((x - pos) ** 2) / (2 * sigma ** 2))

    x = np.arange(200, dtype=float)
    y = model(x, [500.0, 100.0, 3.0])
    y_err = np.sqrt(np.maximum(y, 1.0))

    # Starting 10 channels away from the true position (~3.3x the true
    # sigma) -- the raw Newton step early on will exceed the current
    # sigma guess and need capping, without leaving the convergence
    # basin entirely.
    damping = [_ParamDamping("amp"), _ParamDamping("pos", sigma_index=2), _ParamDamping("sigma")]
    p0 = [500.0, 90.0, 3.0]
    popt, pcov = _marquardt_fit(model, x, y, y_err, p0, damping)
    # Damped or not, it should still eventually converge close to truth --
    # this test is about the mechanism not causing divergence, not about
    # inspecting individual iterations.
    assert popt[1] == pytest.approx(100.0, abs=2.0)


def test_marquardt_fit_bad_initial_width_does_not_produce_negative_amplitude():
    """Reproduces the investigation's adversarial scenario: three peaks
    with a deliberately too-wide initial sigma guess. Plain curve_fit on
    this exact data produces a peak with negative amplitude and wrong
    positions; the damped solver must not."""
    def model(x, p, n_peaks=3):
        sigma = p[-1]
        total = np.zeros_like(x)
        for i in range(n_peaks):
            total = total + p[2 * i] * np.exp(-((x - p[2 * i + 1]) ** 2) / (2 * sigma ** 2))
        return total

    rng = np.random.default_rng(0)
    x = np.arange(300, dtype=float)
    true_peaks = [(100.0, 500.0, 3.0), (108.0, 350.0, 3.0), (117.0, 420.0, 3.0)]
    y_clean = 20.0 + sum(
        amp * np.exp(-((x - pos) ** 2) / (2 * sigma ** 2)) for pos, amp, sigma in true_peaks
    )
    y = rng.poisson(np.maximum(y_clean, 0)).astype(float)
    lo, hi = 80, 140
    mask = (x >= lo) & (x <= hi)
    x_fit, y_fit = x[mask], y[mask]
    y_sub = y_fit - 20.0
    y_err = np.sqrt(np.maximum(y_fit, 1.0))

    marked = [100.0, 108.0, 117.0]
    bad_sigma0 = (hi - lo) / (2 * 3)  # deliberately too wide
    p0 = []
    for pos in marked:
        idx = int(np.argmin(np.abs(x_fit - pos)))
        p0 += [float(y_sub[idx]), pos]
    p0.append(bad_sigma0)

    sigma_index = 2 * 3
    damping = []
    for _ in marked:
        damping += [_ParamDamping("amp"), _ParamDamping("pos", sigma_index=sigma_index)]
    damping.append(_ParamDamping("sigma"))

    popt, pcov = _marquardt_fit(
        lambda xx, pp: model(xx, pp), x_fit, y_sub, y_err, p0, damping,
        fit_region_bounds=(lo, hi),
    )
    amplitudes = [popt[0], popt[2], popt[4]]
    assert all(a > 0 for a in amplitudes)


def test_marquardt_fit_clamps_tail_fraction_and_beta_to_bounds():
    from peak_fit import hypermet_left_tail, TAIL_FRACTION_MAX, TAIL_BETA_MIN

    def model(x, p):
        amp, pos, sigma, r, beta = p
        return amp * hypermet_left_tail(x, pos, sigma, r, beta)

    x = np.arange(200, dtype=float)
    y = 500.0 * hypermet_left_tail(x, 100.0, 3.0, 0.1, 4.0)
    y_err = np.sqrt(np.maximum(y, 1.0))

    damping = [
        _ParamDamping("amp"), _ParamDamping("pos", sigma_index=2), _ParamDamping("sigma"),
        _ParamDamping("tail_fraction"), _ParamDamping("tail_beta"),
    ]
    p0 = [500.0, 100.0, 3.0, 0.05, 3.0]
    popt, pcov = _marquardt_fit(model, x, y, y_err, p0, damping)

    assert 0.0 <= popt[3] <= TAIL_FRACTION_MAX
    assert popt[4] >= TAIL_BETA_MIN


def test_marquardt_keeps_iterating_after_a_successful_half_step_back(monkeypatch):
    """vsCurFit.c:128-140: once lambda passes CUR_MAXLAMBDA, CurFit tries
    a reversed half step. If that improves the measure ("Aha case ii")
    the fit carries on iterating; only a half step that does NOT improve
    ends the fit. This port used to stop in both cases.

    Rigged so the branch is reached deterministically: the first
    Jacobian has its sign flipped, so every forward step of the first
    iteration goes uphill until lambda runs away, and every step is held
    to at least one unit so the half step back is not lost in rounding.
    Chi-square is 3**2 at the start, 2**2 after the half step back, and
    0 at the true minimum, which only further iterations can reach."""
    import peak_fit as pf

    real_jacobian = pf._numeric_jacobian
    calls = {"n": 0}

    def first_jacobian_flipped(model, x, p):
        calls["n"] += 1
        J = real_jacobian(model, x, p)
        return -J if calls["n"] == 1 else J

    def at_least_one_unit(p, delta, damping, fit_region_bounds):
        return np.where(np.abs(delta) < 1.0, np.sign(delta), delta)

    monkeypatch.setattr(pf, "_numeric_jacobian", first_jacobian_flipped)
    monkeypatch.setattr(pf, "_apply_step_damping", at_least_one_unit)

    def model(x, p):
        return np.full_like(x, p[0])

    x = np.zeros(1)
    y = np.zeros(1)
    y_err = np.ones(1)
    popt, _pcov = _marquardt_fit(model, x, y, y_err, [3.0], [_ParamDamping("amp")])

    assert popt[0] == pytest.approx(0.0, abs=1e-9)


def test_marquardt_does_not_recompute_jacobian_for_rejected_trials():
    """Task 7 (Important 2) regression guard for the audit's measured
    12.4x evaluation blowup on multi-peak fits: the full numeric
    central-difference Jacobian costs 2*n_params model evaluations, but
    a rejected trial only ever needs the scalar measure for its
    accept/reject test -- a rejected trial's Jacobian is thrown away
    immediately and never feeds the next iteration, so computing it is
    pure waste. An 8-peak, independent-width (24 free parameter)
    overlapping multiplet with a modestly-off initial guess forces many
    lambda-growth (rejected-trial) rounds -- this exact fixture produces
    68 evaluation-events (1 initial + 16 accepted + 50 rejected + 1
    give-up half-step) before the fix, i.e. 68 * (2*24 + 1) = 3332 model
    calls. The ceiling below is a generous 60% of that measured pre-fix
    count -- comfortably clears if
    rejected trials stop paying for a Jacobian, comfortably fails if they
    don't."""
    n_peaks = 8

    def raw_model(x, p):
        total = np.zeros_like(x)
        for i in range(n_peaks):
            amp, pos, sigma = p[3 * i], p[3 * i + 1], p[3 * i + 2]
            total = total + amp * np.exp(-((x - pos) ** 2) / (2 * sigma ** 2))
        return total

    call_count = {"n": 0}

    def counting_model(xx, p):
        call_count["n"] += 1
        return raw_model(xx, p)

    x = np.linspace(0.0, 100.0, 400)
    true_sigma = 3.0
    spacing = 2.9 * true_sigma  # overlapping, not fully resolved peaks
    true_positions = [50.0 + (i - (n_peaks - 1) / 2.0) * spacing for i in range(n_peaks)]
    true_p = []
    for pos in true_positions:
        true_p += [500.0, pos, true_sigma]
    y = raw_model(x, true_p)
    y_err = np.sqrt(np.maximum(y, 1.0))

    # A modestly (not wildly) bad initial guess -- close enough to
    # converge in 17 outer iterations, well under _CUR_MAX_ITERATIONS,
    # but off enough that many individual steps need lambda-growth
    # rounds first. Found by direct sweep against this exact fixture,
    # not guessed.
    p0 = []
    for pos in true_positions:
        p0 += [450.0, pos + 1.3, true_sigma * 1.2]

    damping = []
    for i in range(n_peaks):
        sigma_index = 3 * i + 2
        damping += [
            _ParamDamping("amp"),
            _ParamDamping("pos", sigma_index=sigma_index),
            _ParamDamping("sigma"),
        ]

    popt, pcov = _marquardt_fit(
        counting_model, x, y, y_err, p0, damping, fit_region_bounds=(0.0, 100.0)
    )

    assert np.all(np.isfinite(popt))  # sanity: this really is a working fit, not a crash
    assert call_count["n"] < 3332 * 0.6


from peak_fit import _measure_width


def test_measure_width_recovers_true_sigma_from_a_single_peak():
    x, y = _make_spectrum(channels=200, peaks=[(500.0, 100.0, 3.5)], slope=0.0, intercept=20.0)
    lo, hi = 80, 120
    mask = (x >= lo) & (x <= hi)
    x_fit = x[mask]
    y_sub = y[mask] - 20.0
    sigma = _measure_width(x_fit, y_sub, [100.0], fallback=10.0)
    assert sigma == pytest.approx(3.5, abs=0.5)


def test_measure_width_uses_the_largest_marked_peak_for_three_peaks():
    x, y = _make_spectrum(
        channels=200,
        peaks=[(500.0, 90.0, 3.0), (350.0, 108.0, 3.0), (420.0, 117.0, 3.0)],
        slope=0.0, intercept=20.0,
    )
    lo, hi = 70, 135
    mask = (x >= lo) & (x <= hi)
    x_fit = x[mask]
    y_sub = y[mask] - 20.0
    sigma = _measure_width(x_fit, y_sub, [88.0, 110.0, 119.0], fallback=5.42)
    assert sigma == pytest.approx(3.0, abs=0.7)


def test_measure_width_falls_back_when_no_clear_peak_is_found():
    x = np.arange(80, 121, dtype=float)
    y_sub = np.zeros_like(x)  # perfectly flat, background-subtracted to zero
    sigma = _measure_width(x, y_sub, [100.0], fallback=7.0)
    assert sigma == 7.0


def test_measure_width_uses_the_one_side_that_does_not_hit_the_data_edge():
    # Peak center sits at the very first fit-region channel, so only the
    # right side can cross half-max before running off the edge -- must
    # still measure a good width from that one side rather than falling
    # back just because the other side had nowhere to go.
    x = np.arange(100, 140, dtype=float)
    y_sub = 500.0 * np.exp(-((x - 100.0) ** 2) / (2 * 3.0 ** 2))
    sigma = _measure_width(x, y_sub, [100.0], fallback=99.0)
    assert sigma == pytest.approx(3.0, abs=0.5)


from peak_fit import FWHM_FACTOR, IntegrationResult, integrate_region


def test_integration_result_holds_expected_fields():
    result = IntegrationResult(
        left_bg_region=(10.0, 20.0), right_bg_region=(180.0, 190.0),
        fit_region=(90.0, 110.0), background_density=5.0,
        gross_area=100.0, gross_area_err=10.0,
        gross_centroid=100.0, gross_centroid_err=1.0,
        gross_fwhm=5.0, gross_fwhm_err=0.5,
        gross_skewness=0.1, gross_skewness_err=0.05,
        background_area=20.0, background_area_err=4.0,
        background_centroid=100.0, background_centroid_err=2.0,
        background_fwhm=3.0, background_fwhm_err=0.3,
        background_skewness=0.0, background_skewness_err=0.02,
        net_area=80.0, net_area_err=11.0,
        net_centroid=100.0, net_centroid_err=1.2,
        net_fwhm=5.0, net_fwhm_err=0.6,
        net_skewness=0.1, net_skewness_err=0.06,
    )
    assert result.net_area == 80.0
    assert result.timestamp is None
    assert result.visible is True


def test_integration_result_has_background_true_when_bg_regions_set():
    result = IntegrationResult(
        left_bg_region=(10.0, 20.0), right_bg_region=(180.0, 190.0),
        fit_region=(90.0, 110.0), background_density=5.0,
        gross_area=100.0, gross_area_err=10.0,
        gross_centroid=100.0, gross_centroid_err=1.0,
        gross_fwhm=5.0, gross_fwhm_err=0.5,
        gross_skewness=0.1, gross_skewness_err=0.05,
        background_area=20.0, background_area_err=4.0,
        background_centroid=100.0, background_centroid_err=2.0,
        background_fwhm=3.0, background_fwhm_err=0.3,
        background_skewness=0.0, background_skewness_err=0.02,
        net_area=80.0, net_area_err=11.0,
        net_centroid=100.0, net_centroid_err=1.2,
        net_fwhm=5.0, net_fwhm_err=0.6,
        net_skewness=0.1, net_skewness_err=0.06,
    )
    assert result.has_background is True


def test_integration_result_has_background_false_when_bg_regions_none():
    result = IntegrationResult(
        left_bg_region=None, right_bg_region=None,
        fit_region=(90.0, 110.0), background_density=0.0,
        gross_area=100.0, gross_area_err=10.0,
        gross_centroid=100.0, gross_centroid_err=1.0,
        gross_fwhm=5.0, gross_fwhm_err=0.5,
        gross_skewness=0.1, gross_skewness_err=0.05,
        background_area=0.0, background_area_err=0.0,
        background_centroid=0.0, background_centroid_err=0.0,
        background_fwhm=0.0, background_fwhm_err=0.0,
        background_skewness=0.0, background_skewness_err=0.0,
        net_area=100.0, net_area_err=10.0,
        net_centroid=100.0, net_centroid_err=1.0,
        net_fwhm=5.0, net_fwhm_err=0.5,
        net_skewness=0.1, net_skewness_err=0.05,
    )
    assert result.has_background is False


def test_integrate_region_flat_background_gives_near_zero_net_area():
    x = np.arange(200, dtype=float)
    y = np.full(200, 20.0)
    result = integrate_region(
        x, y, left_bg_region=(10.0, 30.0), right_bg_region=(170.0, 190.0),
        fit_region=(85.0, 115.0),
    )
    assert result.net_area == pytest.approx(0.0, abs=1e-6)
    assert result.background_centroid == pytest.approx(100.0, abs=0.6)


def test_integrate_region_recovers_analytic_peak_area():
    x, y = _make_spectrum(
        channels=200, peaks=[(5000.0, 100.0, 4.0)], slope=0.0, intercept=50.0,
    )
    result = integrate_region(
        x, y, left_bg_region=(70.0, 85.0), right_bg_region=(115.0, 130.0),
        fit_region=(85.0, 115.0),
    )
    analytic_area = 5000.0 * 4.0 * np.sqrt(2 * np.pi)
    assert result.net_area == pytest.approx(analytic_area, rel=0.05)
    assert result.net_centroid == pytest.approx(100.0, abs=1.0)
    assert result.net_fwhm == pytest.approx(FWHM_FACTOR * 4.0, abs=1.0)


def test_integrate_region_matches_hand_computed_moments():
    x = np.arange(10, dtype=float)
    y = np.array([0., 0., 10., 20., 10., 0., 0., 0., 0., 0.])
    result = integrate_region(
        x, y, left_bg_region=(8.0, 8.0), right_bg_region=(9.0, 9.0),
        fit_region=(2.0, 4.0),
    )
    # s=[10,20,10] at i=[2,3,4]: gross_area=40, centroid=(20+60+40)/40=3.0,
    # mom2=((2-3)^2*10+(3-3)^2*20+(4-3)^2*10)/40=20/40=0.5
    assert result.gross_area == 40.0
    assert result.gross_centroid == pytest.approx(3.0)
    assert result.gross_fwhm == pytest.approx(np.sqrt(0.5) * FWHM_FACTOR)
    # Both bg regions are exactly 0, so net == gross exactly.
    assert result.net_area == 40.0
    assert result.net_centroid == pytest.approx(3.0)


def test_integrate_region_without_background_omits_bg_regions_and_zeroes_density():
    x, y = _make_spectrum(
        channels=200, peaks=[(5000.0, 100.0, 4.0)], slope=0.0, intercept=50.0,
    )
    result = integrate_region(
        x, y, left_bg_region=None, right_bg_region=None,
        fit_region=(85.0, 115.0),
    )
    assert result.left_bg_region is None
    assert result.right_bg_region is None
    assert result.background_density == 0.0
    assert result.background_area == 0.0
    assert result.has_background is False


def test_integrate_region_without_background_makes_net_equal_gross():
    x, y = _make_spectrum(
        channels=200, peaks=[(5000.0, 100.0, 4.0)], slope=0.0, intercept=50.0,
    )
    result = integrate_region(
        x, y, left_bg_region=None, right_bg_region=None,
        fit_region=(85.0, 115.0),
    )
    # No background to subtract -- net reduces to gross exactly (both the
    # sum and, for this fixture's positive gross sum, every moment too).
    assert result.net_area == result.gross_area
    assert result.net_centroid == result.gross_centroid
    assert result.net_fwhm == result.gross_fwhm


def test_integrate_region_all_zero_does_not_raise():
    x = np.arange(50, dtype=float)
    y = np.zeros(50)
    result = integrate_region(
        x, y, left_bg_region=(5.0, 8.0), right_bg_region=(40.0, 43.0),
        fit_region=(20.0, 25.0),
    )
    assert result.gross_area == 0.0
    assert result.net_area == 0.0


def test_integrate_region_rejects_empty_fit_region():
    x = np.arange(200, dtype=float)
    y = np.full(200, 20.0)
    with pytest.raises(FitError):
        integrate_region(
            x, y, left_bg_region=(10.0, 30.0), right_bg_region=(170.0, 190.0),
            fit_region=(500.0, 501.0),
        )


def test_integrate_region_background_uncertainty_scales_quadratically_with_region_width():
    """7.1.0 deliberately departs from TV here. TV scales the background
    area's variance LINEARLY with the region width (n * var(density));
    the background under the peak is one density times n, so the correct
    variance is n**2 * var(density). This test used to pin TV's linear
    form (sqrt(150) below); the pull test
    test_integrate_region_net_area_pulls_have_unit_width is what showed
    the linear form understating the net-area error (pull std 1.37).

    Since the 7.3.0 audit (S6) the background is a straight line fitted
    through both regions, not TV's pooled flat density, and its area
    variance is the line's covariance summed over the region,
    sum_ij v_i^T C v_j. Here the line is flat at 100, so the AREA is
    unchanged; the variance gains the slope term: with the reference at
    the region's mean channel 9, v = [3, sum(x-9)=0] for the level, but
    the two anchors sit at 2 and 17 (mean 9.5), so the level at 9 carries
    0.5 channel of slope uncertainty: C = 100 * inv([[2, 1], [1, 113]]),
    C[0,0] = 100 * 113/225, and 9 * C[0,0] = 452 (TV's pooled n**2 form
    gave 450)."""
    x = np.arange(20, dtype=float)
    y = np.full(20, 5.0)
    y[2] = 100.0
    y[17] = 100.0
    result = integrate_region(
        x, y, left_bg_region=(2.0, 2.0), right_bg_region=(17.0, 17.0),
        fit_region=(8.0, 10.0),
    )
    # Line flat at 100 through the two single-channel regions;
    # n_region=3 channels (8,9,10) -> background_area=300,
    # background_area_err^2 = 452 (pooled n**2 form 450, TV's linear 150)
    assert result.background_area == pytest.approx(300.0)
    assert result.background_area_err == pytest.approx(np.sqrt(452.0))
    # net = gross (3 * 5 = 15 counts, variance 15) plus the background's
    assert result.net_area_err == pytest.approx(np.sqrt(15.0 + 452.0))


def _integration_pulls(nseeds, area=2000.0, sigma=3.0, bg=100.0, half=15, bgw=10, linear=False):
    """Net-area pulls of integrate_region on a flat background with a known
    peak, the audit's h_integrate_pulls harness. `linear=True` rebuilds the
    error with TV's old n * var(density) term -- the must-fail control."""
    from scipy.special import ndtr
    x = np.arange(400, dtype=float)
    edges = np.arange(401) - 0.5
    n = 2 * half + 1
    truth = area * (ndtr((half + 0.5) / sigma) - ndtr(-(half + 0.5) / sigma))
    pulls = []
    for seed in range(nseeds):
        rng = np.random.default_rng(seed)
        y = rng.poisson(bg + area * np.diff(ndtr((edges - 200) / sigma))).astype(float)
        r = integrate_region(
            x, y, (200 - half - bgw, 200 - half - 1), (200 + half + 1, 200 + half + bgw),
            (200 - half, 200 + half),
        )
        err = r.net_area_err
        if linear:
            density_var = r.background_area_err ** 2 / (n * n)
            err = np.sqrt(r.gross_area_err ** 2 + n * density_var)
        pulls.append((r.net_area - truth) / err)
    return np.array(pulls)


def test_integrate_region_net_area_pulls_have_unit_width():
    pulls = _integration_pulls(600)
    assert abs(pulls.mean()) < 0.12, pulls.mean()
    assert 0.92 < pulls.std() < 1.08, pulls.std()
    # Must-fail control: TV's linear background term on the same seeds.
    control = _integration_pulls(600, linear=True)
    assert control.std() > 1.2, control.std()


def test_integrate_region_background_moment_uncertainty_reuses_net_second_moment():
    """Deliberately verifies another TV quirk: the background layer's own
    FWHM uncertainty term (background_fwhm_err) reuses the *net*
    distribution's 2nd moment rather than the background's own --
    confirmed against TV's source (vsFitInt.c:281) and cross-checked
    numerically against an independently-coded "corrected" alternative
    during design (the two differ by more than 30% for this fixture;
    this test pins the exact TV-parity value so a future "fix" would
    fail loudly). NOT the same quirk as background_skewness_err, a
    DIFFERENT term (vsFitInt.c:303) that turned out to use the
    background's own 2nd moment after all -- see
    test_background_skewness_err_uses_backgrounds_own_m2_not_nets.

    The pinned number moved with S6 (audit 7.3.0): the background is now
    a line fitted through both regions, so `b` and `db` are that line's
    per-channel level and variance rather than one pooled density. The
    quirk itself is kept. 0.34706903627976 was derived independently with
    _hand_background_line (TV's formula, net M2, over the line's b/db);
    the pooled density gave 0.3305131157646951.

    Since 7.5.0 it is derived in the test itself: the line's share of the
    error is that of ONE line, and sigma's error is that of M2 over
    2 sigma (TV leaves the 2 out). Still the net M2."""
    x = np.arange(60, dtype=float)
    y = np.full(60, 30.0)
    y[5] = 40.0
    y[6] = 20.0
    y[50] = 25.0
    y[51] = 35.0
    y[25:31] += np.array([50, 150, 300, 300, 150, 50])
    result = integrate_region(
        x, y, left_bg_region=(5.0, 6.0), right_bg_region=(50.0, 51.0),
        fit_region=(20.0, 36.0),
    )
    idx = np.arange(20.0, 37.0)
    b, line_variance = _hand_background_line(x, y, ((5.0, 6.0), (50.0, 51.0)), idx)
    net = y[20:37] - b
    net_m1 = np.sum(idx * net) / np.sum(net)
    net_m2 = np.sum((idx - net_m1) ** 2 * net) / np.sum(net)
    bg_m1 = np.sum(idx * b) / np.sum(b)
    bg_m2 = np.sum((idx - bg_m1) ** 2 * b) / np.sum(b)

    def fwhm_err(m2_in_weights):
        dm2 = math.sqrt(line_variance((idx - bg_m1) ** 2 - m2_in_weights)) / np.sum(b)
        return FWHM_FACTOR * dm2 / (2.0 * math.sqrt(bg_m2))

    assert result.background_fwhm_err == pytest.approx(fwhm_err(net_m2), rel=1e-9)
    assert fwhm_err(bg_m2) != pytest.approx(fwhm_err(net_m2), rel=0.1)


def _hand_background_line(x, y, regions, idx):
    """Independent re-derivation of integrate_region()'s background line
    (S6, audit 7.3.0) as a LINEAR MAP of the background channels' counts:
    each unit vector is pushed through np.polyfit with the weights held
    fixed (1/variance, the variance smoothed by its own straight line and
    floored at 1), giving H with level = H @ counts. Returns the level `b`
    in each channel of `idx` and a function giving the variance of
    sum_i w_i * b_i for weights w: ((w @ H)**2) @ var, the channels being
    correlated because one line gives them all (audit 7.5.0) -- no
    covariance matrix involved, unlike the production code."""
    bm = np.zeros(x.shape, dtype=bool)
    for lo, hi in regions:
        bm |= (x >= lo) & (x <= hi)
    bx, by = x[bm], y[bm]
    smooth = np.polyval(np.polyfit(bx, by, 1), bx)
    w = np.sqrt(1.0 / np.maximum(smooth, 1.0))
    H = np.array([np.polyval(np.polyfit(bx, e, 1, w=w), idx) for e in np.eye(bx.size)]).T
    return H @ by, lambda weights: float(((weights @ H) ** 2) @ by)


def _hand_compute_background_skewness_err(x, y, left_bg_region, right_bg_region, fit_region):
    """Independent re-derivation of integrate_region()'s background
    3rd-moment uncertainty (background_skewness_err), NOT a call into
    integrate_region() itself. Mirrors that function's own mask
    construction, bg_density/bg_M1/dltb/dltb2 machinery exactly, but
    deliberately uses the background's OWN 2nd moment (bg_M2) in the
    `termb` line -- matching tv-1.9.13/lib/tv/vsFitInt.c:303 (`dltb =
    dltb * (dltb2 - 3.0 * bgMom2) - bgMom3;`), unlike the net-reusing
    `n_M2` the pre-fix production code used there. If this helper's
    result matches integrate_region()'s, the production code must
    really be using bg_M2 (not n_M2) in that term."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    lo, hi = fit_region
    mask = (x >= lo) & (x <= hi)
    idx = x[mask]
    s = y[mask]

    # Since S6 (audit 7.3.0) the background is a fitted line; the M2 choice
    # this helper exists to check is unchanged.
    b, line_variance = _hand_background_line(x, y, (left_bg_region, right_bg_region), idx)
    bg_sum = float(np.sum(b))

    bgmom1_raw = float(np.sum(idx * b))
    bg_M1 = bgmom1_raw / abs(bg_sum)

    dltb = idx - bg_M1
    dltb2 = dltb ** 2
    bgmom2_raw = float(np.sum(dltb2 * b))
    bg_M2 = bgmom2_raw / abs(bg_sum)  # background's OWN 2nd moment
    bgmom3_raw = float(np.sum((dltb2 * dltb) * b))
    bg_M3 = bgmom3_raw / abs(bg_sum)

    termb = dltb * (dltb2 - 3.0 * bg_M2) - bg_M3  # bg_M2, not n_M2 -- the fix
    bg_DM3 = math.sqrt(line_variance(termb)) / abs(bg_sum)
    return bg_DM3  # == background_skewness_err (DM3 passes through _to_reported unchanged)


def test_background_skewness_err_uses_backgrounds_own_m2_not_nets():
    # Constructed so bg_M2 and n_M2 are numerically different -- an
    # asymmetric background window vs. a peak-dominated net region --
    # so the bug (using n_M2 in termb) produces a different, wrong
    # background_skewness_err than the fix (using bg_M2). Verified
    # numerically before writing this test: bg_M2=850.0 vs n_M2=33.25
    # for this exact fixture (a 96% relative difference), producing a
    # ~29% difference in the final background_skewness_err between the
    # buggy and fixed formula -- comfortably far from a coincidental
    # match.
    x = np.arange(300, dtype=float)
    y = np.full(300, 3.0)
    y[140:160] += 100.0  # a sharp peak, skews the NET moments a lot
    result = integrate_region(x, y, (10, 15), (280, 295), (100, 200))
    expected = _hand_compute_background_skewness_err(x, y, (10, 15), (280, 295), (100, 200))
    assert result.background_skewness_err == pytest.approx(expected, rel=1e-9)


def test_integrate_region_net_second_moment_uses_abs_net_area():
    """Regression test for a real port bug (found and fixed 2026-07-17):
    TV's own source (vsFitInt.c:264) normalizes the net layer's second
    moment by ABS(sum), not plain sum, like every other bg/net moment in
    that block -- only the gross layer's M1/M2 use a plain (non-abs) sum
    (vsFitInt.c:54,62). A prior version of this port copied the gross
    layer's plain-sum convention into the net layer's M2 by mistake. That
    only diverges from TV when net_area goes negative (background
    estimate exceeding gross counts -- a normal outcome for a weak or
    absent peak), where it silently flips the *sign* of the reported
    net_fwhm. This fixture forces net_area negative and pins the
    TV-correct (negative) net_fwhm/net_fwhm_err, so a regression back to
    the plain-sum formula fails loudly instead of silently reporting the
    wrong sign."""
    x = np.arange(30, dtype=float)
    y = np.full(30, 5.0)
    y[2] = 100.0
    y[27] = 100.0
    result = integrate_region(
        x, y, left_bg_region=(2.0, 2.0), right_bg_region=(27.0, 27.0),
        fit_region=(13.0, 16.0),
    )
    # The background line is flat at 100 through the two single-channel
    # bg regions, far above the flat 5.0/channel in the fit region ->
    # net_area = gross_area(20) - background_area(100*4=400) = -380
    # (negative, the case that exercises the abs-vs-plain divergence).
    assert result.net_area == pytest.approx(-380.0)
    assert result.net_fwhm == pytest.approx(-68.34051289398487)
    # Moved with S6 (audit 7.3.0) from 5.338971539536898: db is now the
    # fitted line's per-channel variance (50.72, 50.08, 50.08, 50.72 --
    # the slope's uncertainty grows away from the centre) instead of the
    # pooled density's flat 50. Re-derived independently with
    # _hand_background_line; the sign, which is what this test is about,
    # does not depend on it. Since 7.5.0 derived here: one line, and the
    # factor 2 of d(sqrt(M2)).
    idx = np.arange(13.0, 17.0)
    b, line_variance = _hand_background_line(x, y, ((2.0, 2.0), (27.0, 27.0)), idx)
    net = y[13:17] - b
    m1 = np.sum(idx * net) / 380.0
    m2 = np.sum((idx - m1) ** 2 * net) / 380.0
    w = (idx - m1) ** 2 - m2
    dm2 = math.sqrt(np.sum(w ** 2 * y[13:17]) + line_variance(w)) / 380.0
    assert m2 < 0
    assert result.net_fwhm_err == pytest.approx(
        FWHM_FACTOR * dm2 / (2.0 * math.sqrt(-m2)), rel=1e-9)


def test_integrate_region_raises_clear_error_on_negative_counts_in_fit_region():
    # Simulates a Subtract-Spectra-derived spectrum: unclamped negative
    # counts in the fit region itself. TV's own uncertainty formulas have
    # no guard for this case (confirmed directly against vsFitInt.c --
    # ABS() there wraps only the sum/divisor, never the sqrt argument),
    # so rather than manufacturing a number TV was never designed to
    # produce, this is rejected outright with a clear, actionable message
    # -- matching this file's own existing precedent of raising FitError
    # for an analogous negative-covariance case (see the pcov check
    # above in fit_peaks).
    #
    # Background regions are kept entirely positive here (unlike the fit
    # region) so this test genuinely isolates the fit-region check from
    # its sibling test below -- a regression that dropped the fit-region
    # check but kept the background one must NOT be able to pass this
    # test by accident.
    x = np.arange(200, dtype=float)
    y = np.full(200, 5.0)  # positive baseline everywhere...
    y[60:140] = -5.0  # ...except made negative specifically inside the fit region...
    y[90:110] += 40.0  # ...with a "peak" sitting on top of that negative background
    with pytest.raises(FitError, match="negative counts"):
        integrate_region(x, y, (150, 155), (160, 165), (60, 140))


def test_integrate_region_raises_clear_error_on_negative_counts_in_background_region():
    # Same rejection, but triggered by a background region alone -- the
    # fit region itself is entirely non-negative here, proving the check
    # on the background data path is independent of the one on the fit
    # region.
    x = np.arange(200, dtype=float)
    y = np.full(200, 5.0)
    y[90:110] += 40.0
    y[150:155] = -3.0  # only the left background region goes negative
    with pytest.raises(FitError, match="negative counts"):
        integrate_region(x, y, (150, 155), (170, 175), (60, 140))


def test_integrate_region_positive_counts_unaffected_by_negative_count_guard():
    # Regression guard: for ordinary non-negative data (the overwhelming
    # majority of real usage), the new negative-count check must never
    # fire -- same result as before this fix existed.
    x = np.linspace(0, 200, 201)
    y = np.zeros(201)
    y[90:110] = 40.0
    y += 5.0
    result = integrate_region(x, y, (10, 30), (150, 170), (60, 140))
    assert result.gross_area_err == pytest.approx(math.sqrt(sum(y[(x >= 60) & (x <= 140)])))


# --- channel_indices caching (v3.1.0 audit, Minor) ---------------------


def test_channel_indices_returns_the_channel_axis():
    from peak_fit import channel_indices

    assert list(channel_indices(5)) == [0.0, 1.0, 2.0, 3.0, 4.0]


def test_channel_indices_reuses_one_array_per_length():
    from peak_fit import channel_indices

    assert channel_indices(4096) is channel_indices(4096)
    assert channel_indices(4096) is not channel_indices(2048)


def test_channel_indices_is_read_only():
    # The array is shared between every caller of the same length, so a
    # caller mutating it would corrupt the axis for all the others. Must
    # fail loudly rather than silently.
    import numpy as np
    import pytest as _pytest

    from peak_fit import channel_indices

    axis = channel_indices(16)
    with _pytest.raises(ValueError):
        axis[0] = 99.0
    assert axis[0] == 0.0
    assert np.array_equal(channel_indices(16), np.arange(16, dtype=float))


def test_channel_indices_is_unaffected_by_in_place_data_mutation():
    # The reason caching is safe at all: the channel axis depends only on
    # the channel count, so mutating a spectrum's counts in place (what
    # Multiply and Add/Subtract do) cannot make a cached axis stale.
    import numpy as np

    from peak_fit import channel_indices

    data = np.array([1, 2, 3, 4], dtype=np.int64)
    before = list(channel_indices(len(data)))
    data *= 1000
    assert list(channel_indices(len(data))) == before


# --- TV parity: initial width seed (v3.1.0 audit, M1) ------------------


def _negative_volume_region():
    """A region whose counts cannot support the integral width estimate --
    a positive peak on a baseline so negative that the region sums below
    zero, as an over-subtracted spectrum can produce -- so _integral_sigma
    returns None and the measured-width fallback is exercised.

    The baseline has to be deep enough to outweigh the peak's own volume:
    at -60 the region still sums to +1927 and the integral estimate
    succeeds, which is why this uses -200 (sum -3813)."""
    x = np.arange(200, dtype=float)
    y_sub = np.full(200, -200.0)
    y_sub = y_sub + 500.0 * np.exp(-((x - 100.0) ** 2) / (2.0 * 3.5 ** 2))
    mask = (x >= 80) & (x <= 120)
    return x[mask], y_sub[mask]


def test_initial_sigma_seed_comes_from_the_region_integral():
    """The width seed is HDTV's integral estimate,
    sum(volume)/(sum(amplitude)*sqrt(2*pi)), not a measured width.

    Adopted on measurement, which is what the v4.0.0 plan required: over
    1200 randomised hard multiplets, convergence failures fell from 41 to
    12 (33 cases converged only with this seed against 4 only with the
    old one, two-sided p < 0.0001) with accuracy unchanged. See
    _integral_sigma.
    """
    from peak_fit import _initial_guess, _integral_sigma, parameter_names

    x, y = _make_spectrum(channels=200, peaks=[(500.0, 100.0, 3.5)], slope=0.0, intercept=20.0)
    lo, hi = 80, 120
    mask = (x >= lo) & (x <= hi)
    x_fit, y_sub = x[mask], y[mask] - 20.0

    names = parameter_names(1, link_widths=True, enable_left_tail=False)
    guess = _initial_guess(names, x_fit, y_sub, (lo, hi), [100.0],
                           link_widths=True, enable_left_tail=False)

    expected = _integral_sigma(x_fit, y_sub, [100.0])
    assert expected is not None
    assert guess[names.index("sigma")] == pytest.approx(expected)
    # For a clean single peak the integral estimate IS the real width --
    # it is only under overlap that the two diverge.
    assert expected == pytest.approx(3.5, abs=0.2)


def test_integral_sigma_recovers_the_true_width_for_resolved_peaks():
    """The actual reason for the change, which is NOT what I first assumed.

    The old seed was TV's measured width halved, which is a systematic
    factor of two too narrow however clean the data is. The integral
    estimate is simply correct once the peaks are resolved. Under overlap
    both err narrow and land in much the same place, so overlap robustness
    is not where the win comes from -- resolved peaks are.
    """
    from peak_fit import _integral_sigma, _measure_width

    sigma = 4.0

    def seeds(separation_in_sigma):
        positions = [180.0, 180.0 + separation_in_sigma * sigma]
        x = np.arange(400, dtype=float)
        y = np.zeros(400)
        for pos in positions:
            y = y + 900.0 * np.exp(-((x - pos) ** 2) / (2.0 * sigma ** 2))
        mask = (x >= positions[0] - 8 * sigma) & (x <= positions[-1] + 8 * sigma)
        measured = _measure_width(x[mask], y[mask], positions, fallback=None)
        return measured / 2.0, _integral_sigma(x[mask], y[mask], positions)

    # Well resolved: the integral estimate is the true width; the old seed
    # is half of it.
    old, new = seeds(6.0)
    assert new == pytest.approx(sigma, rel=0.01)
    assert old == pytest.approx(sigma / 2.0, rel=0.02)

    old, new = seeds(3.0)
    assert new == pytest.approx(sigma, rel=0.02)
    assert old < sigma * 0.55

    # Heavily overlapped: both err NARROW, within ~0.1 sigma of each other.
    # Erring narrow is the forgiving direction -- see _integral_sigma.
    old, new = seeds(0.5)
    assert new < sigma
    assert old < sigma
    assert abs(new - old) < 0.1 * sigma

    # And a width MEASUREMENT is biased the other way, inflated by the
    # blend, which is what makes it the worse thing to build a seed on.
    positions = [180.0, 180.0 + 2.0 * sigma]
    x = np.arange(400, dtype=float)
    y = np.zeros(400)
    for pos in positions:
        y = y + 900.0 * np.exp(-((x - pos) ** 2) / (2.0 * sigma ** 2))
    mask = (x >= positions[0] - 8 * sigma) & (x <= positions[-1] + 8 * sigma)
    assert _measure_width(x[mask], y[mask], positions, fallback=None) > sigma * 1.5


def test_initial_sigma_falls_back_to_tvs_halved_measurement():
    """TV's FSInitWidth (vsFitSetup.c:384) sets width = w * FWHM_TO_SIGMA
    with w a HALF-width, so its seed is half the sigma the measured FWHM
    implies. That path is still the fallback when the region's counts
    cannot support the integral estimate, and it must stay halved -- this
    port originally seeded the full sigma (2x TV) and measurably suffered
    for it (v3.1.0, M1).
    """
    from peak_fit import _initial_guess, _integral_sigma, _measure_width, parameter_names

    x_fit, y_sub = _negative_volume_region()
    assert _integral_sigma(x_fit, y_sub, [100.0]) is None, "precondition"

    measured = _measure_width(x_fit, y_sub, [100.0], fallback=10.0)
    names = parameter_names(1, link_widths=True, enable_left_tail=False)
    guess = _initial_guess(names, x_fit, y_sub, (80, 120), [100.0],
                           link_widths=True, enable_left_tail=False)
    assert guess[names.index("sigma")] == pytest.approx(measured / 2.0)


def test_tail_beta_seed_uses_a_full_width_estimate_never_a_halved_one():
    """TV's halving is specific to its width parameter; nothing in
    vsFitSetup.c propagates it to the tail decay length, which is a decay
    length rather than a width.
    """
    from peak_fit import (
        TAIL_BETA_MIN, _initial_guess, _integral_sigma, _measure_width, parameter_names,
    )

    x, y = _make_spectrum(channels=200, peaks=[(500.0, 100.0, 3.5)], slope=0.0, intercept=20.0)
    lo, hi = 80, 120
    mask = (x >= lo) & (x <= hi)
    x_fit, y_sub = x[mask], y[mask] - 20.0

    names = parameter_names(1, link_widths=True, enable_left_tail=True)
    guess = _initial_guess(names, x_fit, y_sub, (lo, hi), [100.0],
                           link_widths=True, enable_left_tail=True)
    integral = _integral_sigma(x_fit, y_sub, [100.0])
    assert guess[names.index("tail_beta")] == pytest.approx(max(integral, TAIL_BETA_MIN))

    # And on the fallback path, where the width seed IS halved, tail_beta
    # takes the unhalved measurement -- so the two remain distinct there.
    x_fb, y_fb = _negative_volume_region()
    measured = _measure_width(x_fb, y_fb, [100.0], fallback=10.0)
    fallback_guess = _initial_guess(names, x_fb, y_fb, (80, 120), [100.0],
                                    link_widths=True, enable_left_tail=True)
    assert fallback_guess[names.index("tail_beta")] == pytest.approx(
        max(measured, TAIL_BETA_MIN)
    )
    assert fallback_guess[names.index("sigma")] == pytest.approx(measured / 2.0)


def test_initial_guess_falls_back_without_halving_when_width_cannot_be_measured():
    # The fallback heuristic is this port's own, not TV's, so the
    # halving must not be applied to it.
    from peak_fit import _initial_guess, parameter_names

    x_fit = np.arange(80, 121, dtype=float)
    y_sub = np.zeros_like(x_fit)  # perfectly flat -> no measurable peak
    names = parameter_names(1, link_widths=True, enable_left_tail=False)
    guess = _initial_guess(names, x_fit, y_sub, (80, 120), [100.0],
                           link_widths=True, enable_left_tail=False)

    expected_fallback = max((120 - 80) / 4.0, 1e-6)
    assert guess[names.index("sigma")] == pytest.approx(expected_fallback)


# --- TV parity: Marquardt half-step fallback (v3.1.0 audit, M2) --------


def test_reversed_half_step_is_re_damped_and_stays_inside_the_fit_region():
    # TV's lambda-runaway fallback (vsCurFit.c:130-134) negates and
    # halves the step and then pushes it back through the SAME
    # CurChangeTry damping pass the forward step used. This port applied
    # the reversed step raw. Halving alone can only shrink a step, but
    # NEGATING it can break a constraint the forward step honoured: the
    # position rule keeps a peak inside the marked region, and
    # _clamp_trial does not cover positions at all -- only sigma and the
    # tail parameters.
    from peak_fit import _apply_step_damping, _build_param_damping, _clamp_trial

    names = ["amp_0", "pos_0", "sigma"]
    damping = _build_param_damping(names, {}, link_widths=True)
    region = (10.0, 60.0)
    p = np.array([100.0, 10.5, 3.0])  # position just inside the low edge

    forward = _apply_step_damping(p, np.array([0.0, 2.0, 0.0]), damping, region)

    # What the old code did: reverse the damped step, value-clamp only.
    undamped = _clamp_trial(p - 0.5 * forward, damping)
    assert undamped[1] < region[0], "precondition: the raw reversal leaves the region"

    # What TV does, and what the fix does: re-damp the reversed step.
    back = _apply_step_damping(p, -0.5 * forward, damping, region)
    redamped = _clamp_trial(p + back, damping)
    assert region[0] <= redamped[1] <= region[1]


def test_fits_never_place_a_peak_outside_the_marked_region():
    # End-to-end guard for the same property: whichever path the solver
    # exits through, including the give-up fallback, a fitted position
    # must lie inside the region the user marked.
    rng = np.random.default_rng(11)
    for trial in range(25):
        sigma = float(rng.uniform(1.5, 6.0))
        pos = float(rng.uniform(95.0, 105.0))
        x = np.arange(200, dtype=float)
        y = 30.0 + 400.0 * np.exp(-((x - pos) ** 2) / (2 * sigma ** 2))
        y = rng.poisson(np.maximum(y, 0)).astype(np.int64)
        lo, hi = 80.0, 120.0
        try:
            result = fit_peaks(x, y, (60, 78), (122, 140), (lo, hi), [pos], link_widths=True)
        except FitError:
            continue
        for peak in result.peaks:
            assert lo <= peak.position <= hi, (
                f"trial {trial}: fitted position {peak.position} escaped region ({lo}, {hi})"
            )


# --- deliberate divergence from gf3: the tail is never disabled -------


def test_tail_stays_active_where_gf3_would_disable_it():
    """gf3 switches to a pure Gaussian once y = sigma/(beta*sqrt(2)) > 4
    (its `notail` flag, gf3_subs.c:2896-2898) -- a float32-era numerical
    safeguard. This port keeps computing the true Hypermet function
    there, which is a DELIBERATE, user-confirmed divergence (2026-08-16),
    not an oversight. Locked in by this test so a future parity pass
    cannot quietly "restore" gf3's behaviour and change fitted results.
    """
    sigma, beta, r = 3.0, 0.2, 0.3
    y = sigma / (beta * np.sqrt(2))
    assert y > 4.0, "precondition: this is the regime gf3 would disable the tail in"

    x = np.linspace(-40.0, 40.0, 2001)
    shape = hypermet_left_tail(x, 0.0, sigma, r, beta)
    pure_gaussian = np.exp(-((x / (sigma * np.sqrt(2))) ** 2))

    # Asserted through ASYMMETRY rather than a deviation threshold. gf3's
    # notail switch collapses the shape to (1-r)*gaussian + r*gaussian,
    # i.e. exactly the pure Gaussian, which is perfectly symmetric -- so
    # any measurable left/right imbalance proves the tail is still live,
    # whatever its magnitude.
    #
    # This test previously asserted max|shape - gaussian| > 0.05, and that
    # threshold was calibrated against a BUG. The old evaluation zeroed
    # the tail wherever |dx/beta| > 12, which for beta=0.2 is |dx| > 2.4,
    # leaving a bare 0.7*gaussian out in the flanks -- a deviation of
    # ~0.22 that came from the cutoff, not from the tail. With the cutoff
    # gone (see hypermet_left_tail) the true deviation here is 0.0129,
    # because at large y the Hypermet tail genuinely does approach the
    # Gaussian. The old assertion was passing for the wrong reason.
    assert np.max(np.abs(shape - pure_gaussian)) > 1e-3

    # Split strictly either side of the centroid, excluding x == 0 from
    # both -- an off-by-one that puts the peak channel in one half skews
    # the ratio on its own and has nothing to do with the tail.
    left = float(np.trapezoid(shape[x < 0], x[x < 0]))
    right = float(np.trapezoid(shape[x > 0], x[x > 0]))
    assert left > right
    assert left / right == pytest.approx(1.0327, abs=5e-3), (
        "the tail must still bias weight to the left; a notail collapse "
        "would make this ratio exactly 1"
    )

    # And it must still lean left -- the physical point of the tail.
    left = shape[x < 0].sum()
    right = shape[x > 0].sum()
    assert left > right


def test_tail_and_gaussian_agree_when_gf3_would_also_keep_the_tail():
    """Guard from the other side: for a long tail (y well under 4, where
    gf3 keeps its tail too) the shape must still be a real tail, so the
    test above is checking the regime and not just any old difference."""
    sigma, beta, r = 3.0, 10.0, 0.3
    assert sigma / (beta * np.sqrt(2)) < 4.0

    x = np.linspace(-40.0, 40.0, 2001)
    shape = hypermet_left_tail(x, 0.0, sigma, r, beta)
    assert shape[x < 0].sum() > shape[x > 0].sum()


# --- undetermined parameters are reported as NaN, not fatal (2026-08-16)


def test_undetermined_tail_reports_the_fit_with_nan_tail_uncertainty(monkeypatch):
    """An undetermined tail parameter must be reported as NaN with the rest
    of the fit intact, rather than sinking the ENTIRE fit as it once did.

    The condition is now INJECTED rather than provoked with real data,
    because real data no longer reaches it. It used to be reached by
    fitting a nearly-tailless peak: tail_fraction went to ~0, tail_beta
    stopped affecting the model, and its Jacobian column vanished. Since
    the |dx/beta| > 12 cutoff was removed from hypermet_left_tail the tail
    term contributes over the whole fit region instead of a narrow window,
    so tail_beta stays constrained -- a sweep over sigma 1.5-8 and
    amplitude 200-5000 on tailless data produced no undetermined tail at
    all, where it previously did.

    That makes the fitter more robust, but it leaves the REPORTING path
    with no natural test case, and that path is what protects a real user
    from losing a whole fit to an unconstrained nuisance parameter. So the
    covariance is corrupted directly, which tests the reporting rather
    than the numerical accident that used to trigger it.
    """
    import peak_fit as pf

    real_marquardt = pf._marquardt_fit

    def blind_tail(*args, **kwargs):
        popt, pcov = real_marquardt(*args, **kwargs)
        # Names for one peak, linked widths, tail on:
        # amp_0, pos_0, sigma, tail_fraction, tail_beta -> tail is 3 and 4.
        pcov = np.array(pcov, dtype=float)
        pcov[4, :] = np.nan
        pcov[:, 4] = np.nan
        return popt, pcov

    monkeypatch.setattr(pf, "_marquardt_fit", blind_tail)

    x = np.arange(300, dtype=float)
    y = 30.0 + 800.0 * hypermet_left_tail(x, 150.0, 3.0, 0.2, 1.0)
    y = np.random.default_rng(5).poisson(np.maximum(y, 0)).astype(np.int64)

    result = fit_peaks(x, y, (100, 120), (180, 200), (120, 180), [150.0],
                       link_widths=True, enable_left_tail=True)

    # The undetermined parameter alone comes back NaN...
    assert math.isnan(result.tail_beta_err)
    # ... and the fit is still reported, with everything the data does
    # constrain keeping a real uncertainty.
    peak = result.peaks[0]
    assert math.isfinite(peak.position_err) and peak.position_err > 0
    assert math.isfinite(peak.fwhm_err) and peak.fwhm_err > 0
    assert 140.0 < peak.position < 160.0
    # Including the area: it is derived from the same covariance block as
    # position and width, so it must not be the one quantity that degrades
    # to n/a because a nuisance parameter went blind.
    assert math.isfinite(peak.area_err) and peak.area_err > 0


def test_a_wholly_degenerate_fit_still_fails():
    """The other side of that change: reporting values is only worthwhile
    when SOMETHING was determined. Four identical peaks at one position
    leave every parameter undetermined -- any split of amplitude between
    them fits equally well -- so there is nothing meaningful to report and
    the fit must still fail rather than look successful.
    """
    x, y = _make_spectrum(channels=200, peaks=[(500.0, 100.0, 3.0)], slope=0.0, intercept=20.0)
    with pytest.raises(FitError, match="degenerate") as excinfo:
        fit_peaks(x, y, (20.0, 35.0), (160.0, 175.0), (93.0, 107.0),
                  [100.0, 100.0, 100.0, 100.0], link_widths=False)

    # The message must name the peaks the user marked, not the solver's
    # internal parameter names -- it used to read "could not determine
    # amp_0, amp_1, ... sigma_3", which is jargon for "peaks 1-4".
    message = str(excinfo.value)
    assert "peaks 1, 2, 3, 4" in message
    for internal in ("amp_", "pos_", "sigma_"):
        assert internal not in message, f"internal parameter name {internal!r} leaked to the user"
def test_optional_parameters_are_dropped_only_when_the_full_inversion_fails():
    """_covariance_from must be conservative: a healthy curvature matrix
    is inverted whole, so fits that already produced uncertainties keep
    exactly the ones they had. Only when that fails are the `optional`
    (tail) parameters dropped, and then they alone come back NaN."""
    from peak_fit import _covariance_from

    healthy = np.diag([4.0, 9.0, 16.0])
    pcov = _covariance_from(healthy, 3, optional=[2])
    assert np.allclose(np.diag(pcov), [0.25, 1 / 9, 1 / 16]), "optional param dropped needlessly"

    # Now a matrix that is singular *because* of the optional parameter.
    singular = np.diag([4.0, 9.0, 0.0])
    pcov = _covariance_from(singular, 3, optional=[2])
    assert np.allclose(np.diag(pcov)[:2], [0.25, 1 / 9]), "good parameters must survive"
    assert np.isnan(pcov[2, 2]), "the undetermined parameter must be NaN, never a number"

    # Singular for a reason dropping the optional parameter cannot fix.
    hopeless = np.array([[1.0, 1.0, 0.0], [1.0, 1.0, 0.0], [0.0, 0.0, 4.0]])
    assert np.all(np.isnan(_covariance_from(hopeless, 3, optional=[2])))


def test_pseudo_inverse_is_not_used_for_undetermined_parameters():
    """A pinv would report a near-ZERO variance for an undetermined
    parameter -- i.e. "measured perfectly", the most misleading possible
    answer. NaN is required instead."""
    from peak_fit import _covariance_from

    pcov = _covariance_from(np.diag([4.0, 0.0]), 2, optional=[1])
    assert np.isnan(pcov[1, 1])
    assert not np.isclose(np.nan_to_num(pcov[1, 1]), 0.0) or np.isnan(pcov[1, 1])


# --- F3: peak area includes the tail (v4.0.0) --------------------------


def test_hypermet_area_reduces_to_the_gaussian_integral_without_a_tail():
    from peak_fit import SQRT_2PI, hypermet_area

    for amplitude, sigma in ((1.0, 1.0), (800.0, 3.0), (12.5, 0.7)):
        # beta is irrelevant at r=0 and only has to keep erfcx(y) finite.
        for beta in (0.1, 1.0, 40.0):
            assert hypermet_area(amplitude, sigma, 0.0, beta) == pytest.approx(
                amplitude * sigma * SQRT_2PI
            )


def test_hypermet_area_matches_numeric_integration_of_the_fitted_shape():
    """The closed form must integrate the function the fitter actually
    evaluates -- otherwise the reported area describes a different curve
    from the one drawn. Dense fixed grid rather than adaptive quadrature:
    for a short tail the shape has a narrow feature on a wide domain,
    which quad silently steps over (it did, during development, and
    produced a fictitious 100% discrepancy).
    """
    from peak_fit import hypermet_area, hypermet_left_tail

    for sigma in (1.2, 3.0, 8.0):
        for beta in (0.3, 1.0, 3.0, 10.0):
            for r in (0.05, 0.3):
                step = min(sigma, beta) / 400.0
                reach = max(40.0 * sigma, 60.0 * beta)
                x = np.arange(-reach, reach + step, step)
                numeric = float(np.trapezoid(
                    900.0 * hypermet_left_tail(x, 0.0, sigma, r, beta), x
                ))
                closed = hypermet_area(900.0, sigma, r, beta)
                assert closed == pytest.approx(numeric, rel=2e-5), (
                    f"sigma={sigma} beta={beta} r={r}"
                )


def test_hypermet_area_tends_to_the_gaussian_area_for_a_very_short_tail():
    """As y grows the tail degenerates toward the core, so the total
    approaches sigma*sqrt(2*pi) FROM ABOVE rather than diverging. Worth
    pinning because the closed form divides by erfcx(y), and getting that
    limit wrong would show up as a runaway area exactly where the old
    |dx/beta| cutoff used to bite hardest.
    """
    from peak_fit import SQRT_2PI, hypermet_area

    gaussian = 1000.0 * 8.0 * SQRT_2PI
    previous = None
    for beta in (2.0, 1.0, 0.5, 0.2, 0.1):
        area = hypermet_area(1000.0, 8.0, 1.0, beta)
        assert area > gaussian
        if previous is not None:
            assert area < previous, "shorter tail must mean less area, monotonically"
        previous = area
    assert hypermet_area(1000.0, 8.0, 1.0, 0.1) == pytest.approx(gaussian, rel=1e-3)


def test_reported_area_now_includes_the_tail_contribution():
    """The regression this fixes: the reported area was the Gaussian core
    alone, so every tailed peak read low by whatever the tail held.
    """
    from peak_fit import SQRT_2PI, hypermet_area

    x = np.arange(400, dtype=float)
    sigma, beta, r, amplitude = 3.0, 3.0, 0.3, 900.0
    y = 20.0 + amplitude * hypermet_left_tail(x, 200.0, sigma, r, beta)

    result = fit_peaks(x, y, (100, 140), (260, 300), (160, 240), [200.0],
                       link_widths=True, enable_left_tail=True)
    peak = result.peaks[0]

    core_only = peak.amplitude * peak.sigma * SQRT_2PI
    assert peak.area > core_only, "the tail's counts must be included"
    # The understatement is large, not a rounding difference: ~13.6% at
    # r=0.3 with beta=sigma.
    assert core_only / peak.area == pytest.approx(0.864, abs=0.02)
    # And the reported figure is the closed form for the fitted parameters.
    assert peak.area == pytest.approx(
        hypermet_area(peak.amplitude, peak.sigma, result.tail_fraction, result.tail_beta),
        rel=1e-9,
    )


def test_untailed_fits_report_exactly_the_gaussian_area():
    """No existing untailed result may move -- r=0 must recover the old
    formula bit for bit."""
    from peak_fit import SQRT_2PI

    x, y = _make_spectrum(channels=300, peaks=[(1000.0, 150.0, 4.0)],
                          slope=0.0, intercept=25.0)
    result = fit_peaks(x, y, (40, 70), (230, 260), (120, 180), [150.0],
                       enable_left_tail=False)
    peak = result.peaks[0]
    assert peak.area == pytest.approx(peak.amplitude * peak.sigma * SQRT_2PI, rel=1e-12)


# --- F2: area uncertainty via the covariance (v4.0.0) ------------------


def test_area_error_uses_the_covariance_including_off_diagonals():
    """Propagating g^T C g over a KNOWN covariance, checked against the
    value worked out by hand.

    For a pure Gaussian, area = A*sigma*sqrt(2*pi), so
      g = (sigma*S, A*S)  with S = sqrt(2*pi)
      var = (sigma*S)^2 Caa + 2 (sigma*S)(A*S) Cas + (A*S)^2 Css
    The middle term is the one the old quadrature-of-relative-errors
    formula dropped, and with the negative Cas of a real peak fit it makes
    the true error SMALLER than that formula reported.
    """
    from peak_fit import SQRT_2PI, _area_param_names, _area_with_error

    amplitude, sigma = 500.0, 4.0
    free_names = ["amp_0", "pos_0", "sigma"]
    params = _area_param_names(0, link_widths=True, enable_left_tail=False)

    caa, css, cas = 25.0, 0.04, -0.6
    pcov = np.array([
        [caa, 0.0, cas],
        [0.0, 1.0, 0.0],
        [cas, 0.0, css],
    ])

    area, area_err = _area_with_error(amplitude, sigma, 0.0, 1.0, params, free_names, pcov)

    ga, gs = sigma * SQRT_2PI, amplitude * SQRT_2PI
    expected = math.sqrt(ga * ga * caa + 2.0 * ga * gs * cas + gs * gs * css)
    assert area == pytest.approx(amplitude * sigma * SQRT_2PI)
    assert area_err == pytest.approx(expected, rel=1e-6)

    # The old formula ignored Cas; with Cas < 0 it overstates the error.
    quadrature = area * math.sqrt((math.sqrt(caa) / amplitude) ** 2
                                  + (math.sqrt(css) / sigma) ** 2)
    assert area_err < quadrature
    # A correlation coefficient of -0.6 between amplitude and sigma makes
    # the old formula overstate the error by 14%.
    assert cas / math.sqrt(caa * css) == pytest.approx(-0.6)
    assert quadrature / area_err == pytest.approx(1.14, abs=0.02)


def test_area_error_ignores_parameters_that_were_held_fixed():
    """A fixed parameter has no uncertainty to contribute, and no column
    in the covariance either -- it must be skipped rather than
    mis-indexed against the free-parameter ordering."""
    from peak_fit import SQRT_2PI, _area_param_names, _area_with_error

    amplitude, sigma = 500.0, 4.0
    # sigma held fixed: only amp_0 is free among the area's parameters.
    free_names = ["amp_0", "pos_0"]
    params = _area_param_names(0, link_widths=True, enable_left_tail=False)
    pcov = np.array([[25.0, 0.0], [0.0, 1.0]])

    _, area_err = _area_with_error(amplitude, sigma, 0.0, 1.0, params, free_names, pcov)
    assert area_err == pytest.approx(sigma * SQRT_2PI * 5.0, rel=1e-6)


def test_area_error_is_zero_when_nothing_was_fitted():
    """Every parameter fixed means no fit and therefore no uncertainty --
    zero, not NaN, matching how the other parameters report it."""
    from peak_fit import _area_param_names, _area_with_error

    params = _area_param_names(0, link_widths=True, enable_left_tail=False)
    area, area_err = _area_with_error(500.0, 4.0, 0.0, 1.0, params, [], None)
    assert area > 0
    assert area_err == 0.0


def test_area_error_is_nan_when_the_covariance_is_unusable():
    from peak_fit import _area_param_names, _area_with_error

    params = _area_param_names(0, link_widths=True, enable_left_tail=False)
    free_names = ["amp_0", "sigma"]
    # A negative variance means undetermined; with BOTH of the area's
    # parameters undetermined there is nothing left to propagate.
    pcov = np.array([[-1.0, 0.0], [0.0, -1.0]])
    _, area_err = _area_with_error(500.0, 4.0, 0.0, 1.0, params, free_names, pcov)
    assert math.isnan(area_err)


def test_area_error_includes_the_tail_parameters_when_they_are_free():
    """With a tail fitted, tail_fraction and tail_beta genuinely move the
    area, so they must enter the propagation -- otherwise a peak whose
    area is largely tail reports an error that ignores where most of that
    area came from.
    """
    from peak_fit import _area_param_names, _area_with_error

    amplitude, sigma, r, beta = 500.0, 3.0, 0.3, 6.0
    free_names = ["amp_0", "pos_0", "sigma", "tail_fraction", "tail_beta"]
    params = _area_param_names(0, link_widths=True, enable_left_tail=True)

    base = np.diag([25.0, 1.0, 0.04, 1e-4, 0.25])
    _, with_tail = _area_with_error(amplitude, sigma, r, beta, params, free_names, base)

    # Same covariance but the tail declared undetermined: the remaining
    # error must be strictly smaller, since two positive variance
    # contributions were removed.
    blinded = base.copy()
    blinded[3, 3] = np.nan
    blinded[4, 4] = np.nan
    _, without_tail = _area_with_error(amplitude, sigma, r, beta, params, free_names, blinded)

    assert with_tail > without_tail
    assert math.isfinite(without_tail)


# --- F6: the background carries its own uncertainty (v4.0.0) -----------


def test_background_error_matches_the_hand_derived_two_point_formula():
    """bg(x) = (1-t)*y1 + t*y2 over two INDEPENDENT region means, so
    var = (1-t)^2 var(y1) + t^2 var(y2) with no covariance term.
    """
    x = np.arange(200, dtype=float)
    y = np.full(200, 100.0)
    left, right = (10.0, 29.0), (170.0, 189.0)

    # 20 channels of 100 counts each: var(mean) = 20*100/20^2 = 5.
    var_mean = 5.0
    left_x, right_x = 19.5, 179.5  # region centroids

    for at in (19.5, 100.0, 179.5, 250.0, -30.0):
        t = (at - left_x) / (right_x - left_x)
        expected = math.sqrt((1.0 - t) ** 2 * var_mean + t ** 2 * var_mean)
        assert float(background_error(x, y, left, right, at)) == pytest.approx(expected)


def test_background_error_is_smallest_between_the_regions_and_grows_outside():
    """The shape that makes this worth showing a user: interpolating
    between the two marked regions is the well-determined case, and
    extrapolating past them is where the background is least known.
    """
    x = np.arange(300, dtype=float)
    y = np.full(300, 80.0)
    left, right = (20.0, 39.0), (200.0, 219.0)

    inside = float(background_error(x, y, left, right, 120.0))
    at_left = float(background_error(x, y, left, right, 29.5))
    far_right = float(background_error(x, y, left, right, 290.0))
    far_left = float(background_error(x, y, left, right, 0.0))

    assert inside < at_left
    assert far_right > at_left
    assert far_left > at_left


def test_background_error_uses_a_supplied_variance_when_given_one():
    """A cut spectrum's background regions are not Poisson either, so the
    propagated variance has to be honoured here as well as in the fit
    weights."""
    x = np.arange(200, dtype=float)
    y = np.full(200, 100.0)
    left, right = (10.0, 29.0), (170.0, 189.0)

    poisson = float(background_error(x, y, left, right, 100.0))
    inflated = float(background_error(x, y, left, right, 100.0,
                                      variance=np.full(200, 400.0)))
    # 4x the per-channel variance is 2x the error on the mean.
    assert inflated == pytest.approx(2.0 * poisson, rel=1e-9)


def test_background_error_ignores_negative_counts_rather_than_taking_a_root_of_them():
    x = np.arange(120, dtype=float)
    y = np.full(120, -50.0)
    err = float(background_error(x, y, (10.0, 29.0), (90.0, 109.0), 60.0))
    assert err == 0.0
    assert math.isfinite(err)


def test_a_fit_result_can_reproduce_its_own_background_band():
    """The anchors travel on the result so a redraw -- or a fit restored
    from disk later -- can draw the band without the spectrum."""
    x, y = _make_spectrum(channels=200, peaks=[(500.0, 100.0, 3.0)],
                          slope=0.0, intercept=20.0)
    result = fit_peaks(x, y, (70.0, 85.0), (115.0, 130.0), (85.0, 115.0), [100.0])

    assert len(result.background_anchors) == 2
    at = np.array([80.0, 100.0, 125.0])
    from_result = np.asarray(result.background_level_error(at), dtype=float)
    from_data = np.asarray(
        background_error(x, y, (70.0, 85.0), (115.0, 130.0), at), dtype=float
    )
    assert from_result == pytest.approx(from_data)
    assert np.all(from_result > 0)


def test_a_fit_result_without_anchors_reports_zero_background_error():
    """Hand-built and pre-existing results have no anchors; they must
    report no band rather than raising."""
    result = FitResult(
        left_bg_region=(0.0, 10.0), right_bg_region=(90.0, 100.0),
        fit_region=(40.0, 60.0), background_slope=0.0,
        background_intercept=5.0, peaks=[],
    )
    assert result.background_anchors == ()
    errs = np.asarray(result.background_level_error(np.array([10.0, 50.0])), dtype=float)
    assert errs == pytest.approx([0.0, 0.0])


# --- F5: background fitted jointly with the peaks (v4.0.0) -------------


def _joint_case(channels=300, centre=150.0, sigma=4.0, amplitude=900.0,
                slope=0.06, intercept=30.0, seed=17):
    """A peak on a genuinely SLOPED background, which is where fitting the
    two together differs from subtracting first."""
    x = np.arange(channels, dtype=float)
    clean = intercept + slope * x + amplitude * np.exp(
        -((x - centre) ** 2) / (2.0 * sigma ** 2))
    y = np.random.default_rng(seed).poisson(clean).astype(float)
    return x, y, dict(left_bg_region=(60.0, 100.0), right_bg_region=(200.0, 240.0),
                      fit_region=(120.0, 180.0), peak_positions=[centre])


def test_fitting_the_background_recovers_the_peak_and_the_line():
    x, y, kwargs = _joint_case()
    result = fit_peaks(x, y, **kwargs, fit_background=True)

    assert result.fit_background is True
    assert result.peaks[0].position == pytest.approx(150.0, abs=0.5)
    assert result.peaks[0].sigma == pytest.approx(4.0, rel=0.15)
    # The line itself is recovered, in the un-centred form every caller
    # that draws it expects.
    assert result.background_slope == pytest.approx(0.06, abs=0.05)
    assert result.background_intercept == pytest.approx(30.0, abs=8.0)


def test_fitting_the_background_grows_the_peak_uncertainties():
    """The whole point of F5. Subtracting a background and then fitting as
    though it were exact discards the peak-background correlation, so peak
    uncertainties come out too small. Fitting the two together restores it,
    and the honest errors are LARGER.
    """
    x, y, kwargs = _joint_case()
    subtracted = fit_peaks(x, y, **kwargs)
    joint = fit_peaks(x, y, **kwargs, fit_background=True)

    assert joint.peaks[0].area_err > subtracted.peaks[0].area_err
    assert joint.peaks[0].amplitude_err > subtracted.peaks[0].amplitude_err
    # The VALUES should stay close -- this is about how well they are known,
    # not about moving them somewhere else.
    assert joint.peaks[0].area == pytest.approx(subtracted.peaks[0].area, rel=0.15)
    assert joint.peaks[0].position == pytest.approx(subtracted.peaks[0].position, abs=0.5)


def test_fitting_the_background_uses_its_covariance_for_the_error_band():
    """In joint mode the band comes from the fitted covariance -- HDTV's
    sqrt(v C v) -- not from the two marked regions, which only seeded it."""
    x, y, kwargs = _joint_case()
    joint = fit_peaks(x, y, **kwargs, fit_background=True)

    assert joint.background_covariance, "the fitted covariance must be recorded"
    assert len(joint.background_covariance) == 4
    reference, var_c0, cov, var_c1 = joint.background_covariance
    assert reference == pytest.approx(0.5 * (kwargs["fit_region"][0] + kwargs["fit_region"][1]))
    assert var_c0 > 0 and var_c1 > 0

    # Matches the hand-written quadratic form at a few positions.
    for at in (120.0, 150.0, 180.0):
        dx = at - reference
        expected = math.sqrt(var_c0 + 2.0 * cov * dx + var_c1 * dx * dx)
        assert float(joint.background_level_error(at)) == pytest.approx(expected)

    # Narrowest at the reference channel, since that is where the constant
    # term is measured.
    assert (float(joint.background_level_error(reference))
            < float(joint.background_level_error(reference + 60.0)))


def test_the_fitted_covariance_takes_precedence_over_the_anchors():
    """Both error models can be present on one result; the fitted one wins,
    because in joint mode the regions only supplied a starting guess."""
    x, y, kwargs = _joint_case()
    joint = fit_peaks(x, y, **kwargs, fit_background=True)
    assert joint.background_anchors, "anchors are still recorded"
    assert joint.background_covariance

    from peak_fit import anchor_error

    from_covariance = float(joint.background_level_error(150.0))
    from_anchors = float(anchor_error(joint.background_anchors, 150.0))
    assert from_covariance != pytest.approx(from_anchors)


def test_the_default_fit_is_unchanged_and_has_no_background_parameters():
    """Off by default: two extra free parameters cost degrees of freedom,
    can go degenerate against a peak width on a short region, and TV -- which
    this app ports -- has no such mode."""
    from peak_fit import parameter_names

    assert "bg_c0" not in parameter_names(1, True, False)
    assert "bg_c0" in parameter_names(1, True, False, fit_background=True)
    assert parameter_names(1, True, False, fit_background=True)[-2:] == ["bg_c0", "bg_c1"]

    x, y, kwargs = _joint_case()
    result = fit_peaks(x, y, **kwargs)
    assert result.fit_background is False
    assert result.background_covariance == ()


def test_joint_background_parameters_round_trip_through_the_panel_mapping():
    """fit_result_values_by_name must return the CENTRED coefficients the
    fit actually used, or a Fix checkbox on a background row would hold it
    at a wildly different line."""
    from peak_fit import fit_result_values_by_name

    x, y, kwargs = _joint_case()
    joint = fit_peaks(x, y, **kwargs, fit_background=True)
    values = fit_result_values_by_name(joint)

    assert "bg_c0" in values and "bg_c1" in values
    reference = joint.background_covariance[0]
    # Evaluating the centred form must reproduce the un-centred line.
    for at in (120.0, 150.0, 180.0):
        centred = values["bg_c0"] + values["bg_c1"] * (at - reference)
        plain = joint.background_slope * at + joint.background_intercept
        assert centred == pytest.approx(plain)


def test_every_free_parameter_has_a_damping_rule():
    """_apply_step_damping walks the damping list and the parameter vector
    by the same index, so a name with no rule would not merely go undamped
    -- it would shift every later parameter's rule onto the wrong
    parameter, silently. Adding bg_c0/bg_c1 was exactly such an
    opportunity.
    """
    from peak_fit import _build_param_damping, parameter_names

    for link_widths in (True, False):
        for tail in (True, False):
            for bg in (True, False):
                names = parameter_names(3, link_widths, tail, bg)
                damping = _build_param_damping(names, {}, link_widths)
                assert len(damping) == len(names), (
                    f"link_widths={link_widths} tail={tail} bg={bg}"
                )

    with pytest.raises(FitError, match="No damping rule"):
        _build_param_damping(["amp_0", "not_a_parameter"], {}, True)


def test_background_error_accepts_an_array_of_positions():
    x = np.arange(200, dtype=float)
    y = np.full(200, 100.0)
    at = np.array([50.0, 100.0, 150.0])
    errs = background_error(x, y, (10.0, 29.0), (170.0, 189.0), at)
    assert errs.shape == at.shape
    assert np.all(errs > 0)


# ---------------------------------------------------------------------------
# v4.1.0 audit S1: a multiplet's total area uncertainty must be propagated
# through the whole covariance matrix, not summed in quadrature.
# ---------------------------------------------------------------------------


def test_total_area_error_keeps_the_off_diagonal_covariance():
    """Two peaks whose amplitudes are strongly ANTI-correlated have a
    total area that is far better determined than either component.

    Hand-checkable: with a common sigma held fixed, area_i is linear in
    amp_i, so g = (k, k) with k = sigma*sqrt(2*pi), and
    var = k**2 * (C00 + 2*C01 + C11). A quadrature sum would drop the
    2*C01 term, which is exactly the one that matters here.
    """
    from peak_fit import _total_area_error

    sigma = 4.0
    values = {"amp_0": 1000.0, "pos_0": 50.0,
              "amp_1": 800.0, "pos_1": 62.0, "sigma": sigma}
    free_names = ["amp_0", "amp_1"]
    C = np.array([[100.0, -90.0], [-90.0, 100.0]])

    err = _total_area_error(
        values, n_peaks=2, link_widths=True, enable_left_tail=False,
        free_names=free_names, pcov=C,
    )

    k = sigma * math.sqrt(2.0 * math.pi)
    expected = math.sqrt(k ** 2 * (100.0 - 180.0 + 100.0))
    assert err == pytest.approx(expected, rel=1e-6)

    quadrature = math.sqrt((k ** 2 * 100.0) + (k ** 2 * 100.0))
    assert err < 0.5 * quadrature, (
        "the anti-correlation must reduce the total's uncertainty well "
        "below the quadrature sum"
    )


def test_total_area_error_matches_quadrature_when_uncorrelated():
    """The old formula was not wrong, only incomplete: with a diagonal
    covariance the two agree exactly."""
    from peak_fit import _total_area_error

    sigma = 3.0
    values = {"amp_0": 500.0, "pos_0": 40.0,
              "amp_1": 700.0, "pos_1": 55.0, "sigma": sigma}
    C = np.diag([64.0, 36.0])
    err = _total_area_error(
        values, n_peaks=2, link_widths=True, enable_left_tail=False,
        free_names=["amp_0", "amp_1"], pcov=C,
    )
    k = sigma * math.sqrt(2.0 * math.pi)
    assert err == pytest.approx(math.sqrt(k ** 2 * 64.0 + k ** 2 * 36.0), rel=1e-6)


def test_net_area_err_barely_moves_with_peak_separation():
    """The physical property the quadrature sum violated.

    A doublet's TOTAL area is well determined however the fit divides it
    between the two peaks, so the reported uncertainty should be close to
    the same number whether the peaks are 1 sigma or 3 sigma apart. Under
    quadrature it exploded as they merged -- measured at 10x the true
    spread (400-realisation Monte Carlo) at 1 sigma separation against
    1.06x at 3 sigma.
    """
    sigma = 4.0
    errors = {}
    quadratures = {}
    for separation in (1.0, 3.0):
        positions = [200.0, 200.0 + separation * sigma]
        x, y = _make_spectrum(
            channels=400,
            peaks=[(3000.0, positions[0], sigma), (2500.0, positions[1], sigma)],
            slope=0.02, intercept=50.0, noise_seed=11,
        )
        result = fit_peaks(
            x, y, left_bg_region=(20.0, 80.0), right_bg_region=(330.0, 390.0),
            fit_region=(150.0, 260.0), peak_positions=positions,
            link_widths=True,
        )
        errors[separation] = result.net_area_err
        quadratures[separation] = math.sqrt(
            sum(p.area_err ** 2 for p in result.peaks)
        )

    assert errors[1.0] == pytest.approx(errors[3.0], rel=0.25), (
        f"total-area uncertainty should be nearly separation-independent, "
        f"got {errors[1.0]:.1f} at 1 sigma vs {errors[3.0]:.1f} at 3 sigma"
    )
    # And the old formula genuinely did explode, so this test would have
    # failed loudly before the fix rather than passing by luck.
    assert quadratures[1.0] > 3.0 * quadratures[3.0]


def test_net_area_err_still_equals_the_single_peak_error():
    """One peak means one term, so nothing about the covariance change
    should move a single-peak fit's reported total."""
    x, y = _make_spectrum(
        channels=200, peaks=[(2000.0, 100.0, 4.0)], slope=0.0, intercept=50.0,
        noise_seed=42,
    )
    result = fit_peaks(
        x, y, left_bg_region=(20.0, 40.0), right_bg_region=(160.0, 180.0),
        fit_region=(70.0, 130.0), peak_positions=[100.0],
    )
    assert result.net_area_err == pytest.approx(result.peaks[0].area_err, rel=1e-9)


# ---------------------------------------------------------------------------
# v4.1.0 audit S2: gross_area_err must honour a supplied variance.
# ---------------------------------------------------------------------------


def test_gross_area_err_uses_supplied_variance_not_sqrt_n():
    x, y = _make_spectrum(
        channels=400, peaks=[(3000.0, 200.0, 4.0)], slope=0.02, intercept=50.0,
        noise_seed=3,
    )
    variance = np.maximum(y, 0.0) * 4.0
    result = fit_peaks(
        x, y, left_bg_region=(20.0, 80.0), right_bg_region=(330.0, 390.0),
        fit_region=(150.0, 260.0), peak_positions=[200.0], variance=variance,
    )
    mask = (x >= 150.0) & (x <= 260.0)
    assert result.gross_area_err == pytest.approx(math.sqrt(np.sum(variance[mask])))
    # Emphatically NOT the Poisson figure, which is half of it here.
    assert result.gross_area_err > 1.9 * math.sqrt(np.sum(y[mask]))


def test_gross_area_err_stays_poisson_without_a_supplied_variance():
    x, y = _make_spectrum(
        channels=400, peaks=[(3000.0, 200.0, 4.0)], slope=0.02, intercept=50.0,
        noise_seed=3,
    )
    result = fit_peaks(
        x, y, left_bg_region=(20.0, 80.0), right_bg_region=(330.0, 390.0),
        fit_region=(150.0, 260.0), peak_positions=[200.0],
    )
    mask = (x >= 150.0) & (x <= 260.0)
    assert result.gross_area_err == pytest.approx(math.sqrt(np.sum(y[mask])))


# ---------------------------------------------------------------------------
# v4.1.0 audit S5: Integration must be able to use a propagated variance.
# ---------------------------------------------------------------------------


def _flat_integration_inputs(counts=100.0, channels=300):
    x = np.arange(channels, dtype=float)
    y = np.full(channels, counts)
    return x, y


def test_integrate_region_uses_supplied_variance_for_the_gross_error():
    from peak_fit import integrate_region

    x, y = _flat_integration_inputs()
    variance = y * 4.0
    plain = integrate_region(x, y, (10.0, 40.0), (250.0, 280.0), (100.0, 160.0))
    weighted = integrate_region(
        x, y, (10.0, 40.0), (250.0, 280.0), (100.0, 160.0), variance=variance
    )
    # Same counts, so the areas themselves are identical...
    assert weighted.gross_area == pytest.approx(plain.gross_area)
    assert weighted.net_area == pytest.approx(plain.net_area)
    # ...but the uncertainty doubles, because the variance is 4x the counts.
    assert weighted.gross_area_err == pytest.approx(2.0 * plain.gross_area_err)


def test_integrate_region_uses_supplied_variance_for_the_background_error():
    from peak_fit import integrate_region

    x, y = _flat_integration_inputs()
    variance = y * 4.0
    plain = integrate_region(x, y, (10.0, 40.0), (250.0, 280.0), (100.0, 160.0))
    weighted = integrate_region(
        x, y, (10.0, 40.0), (250.0, 280.0), (100.0, 160.0), variance=variance
    )
    assert weighted.background_area == pytest.approx(plain.background_area)
    assert weighted.background_area_err == pytest.approx(
        2.0 * plain.background_area_err
    )
    assert weighted.net_area_err > plain.net_area_err


def test_integrate_region_without_variance_is_byte_for_byte_unchanged():
    """The Poisson path is a line-by-line TV port and must not move."""
    from peak_fit import integrate_region

    x, y = _make_spectrum(
        channels=300, peaks=[(2000.0, 150.0, 5.0)], slope=0.05, intercept=30.0,
        noise_seed=17,
    )
    result = integrate_region(x, y, (10.0, 40.0), (250.0, 280.0), (120.0, 180.0))
    mask = (x >= 120.0) & (x <= 180.0)
    assert result.gross_area == pytest.approx(np.sum(y[mask]))
    assert result.gross_area_err == pytest.approx(math.sqrt(np.sum(y[mask])))


def test_integrate_region_accepts_negative_counts_when_given_a_variance():
    """The negative-count refusal exists because the Poisson path reads a
    variance off the counts. Supplying a real variance removes the reason
    for it -- and a background-subtracted cut, which is exactly what
    carries a variance, legitimately goes negative."""
    from peak_fit import integrate_region

    x = np.arange(300, dtype=float)
    y = np.full(300, 100.0)
    y[130] = -5.0
    variance = np.full(300, 400.0)

    with pytest.raises(FitError):
        integrate_region(x, y, (10.0, 40.0), (250.0, 280.0), (100.0, 160.0))

    result = integrate_region(
        x, y, (10.0, 40.0), (250.0, 280.0), (100.0, 160.0), variance=variance
    )
    assert math.isfinite(result.net_area)
    assert math.isfinite(result.net_area_err)


def test_integrate_region_still_refuses_negative_counts_without_a_variance():
    from peak_fit import integrate_region

    x = np.arange(300, dtype=float)
    y = np.full(300, 100.0)
    y[130] = -5.0
    with pytest.raises(FitError, match="negative counts"):
        integrate_region(x, y, (10.0, 40.0), (250.0, 280.0), (100.0, 160.0))


def test_integrate_region_rejects_a_wrong_length_variance():
    from peak_fit import integrate_region

    x, y = _flat_integration_inputs()
    with pytest.raises(FitError, match="variance has length"):
        integrate_region(
            x, y, (10.0, 40.0), (250.0, 280.0), (100.0, 160.0),
            variance=np.full(17, 1.0),
        )


# ---------------------------------------------------------------------------
# v4.1.0 S7: tail_beta must be bounded ABOVE as well as below.
#
# Found while measuring P1, not by the audit's own reading. With no upper
# bound, a fit on data with no real tail drives tail_fraction to ~0, at
# which point d(model)/d(tail_beta) vanishes and beta wanders freely -- to
# 1e18 in the worst observed case. The model SHAPE stays fine (reduced
# chi-square 0.88-1.12 throughout), so nothing looks wrong; but
# hypermet_area's tail term is 2*r*beta/erfcx(y), which tends to 2*r*beta
# as beta grows, and the product is enormous even for a negligible r. The
# reported area came out 6e18 counts for a peak of amplitude 3800.
# ---------------------------------------------------------------------------


def test_clamp_trial_bounds_tail_beta_above_by_the_peak_width():
    from peak_fit import TAIL_BETA_MAX_SIGMA, _ParamDamping, _clamp_trial

    damping = [
        _ParamDamping("amp"),
        _ParamDamping("sigma"),
        _ParamDamping("tail_beta", sigma_indices=(1,)),
    ]
    p = np.array([1000.0, 4.0, 1e18])
    clamped = _clamp_trial(p, damping)
    assert clamped[2] == pytest.approx(TAIL_BETA_MAX_SIGMA * 4.0)
    # The lower bound is untouched.
    assert _clamp_trial(np.array([1000.0, 4.0, 1e-9]), damping)[2] == \
        pytest.approx(0.1)


def test_clamp_trial_uses_the_widest_sigma_when_widths_are_unlinked():
    """tail_beta is shared by every peak, so the permissive choice is the
    widest peak's sigma -- capping against the narrowest would bind on a
    genuine tail belonging to a broad one."""
    from peak_fit import TAIL_BETA_MAX_SIGMA, _ParamDamping, _clamp_trial

    damping = [
        _ParamDamping("sigma"), _ParamDamping("sigma"),
        _ParamDamping("tail_beta", sigma_indices=(0, 1)),
    ]
    p = np.array([2.0, 9.0, 1e12])
    assert _clamp_trial(p, damping)[2] == pytest.approx(TAIL_BETA_MAX_SIGMA * 9.0)


def test_clamp_trial_can_bound_tail_beta_against_a_fixed_sigma():
    """A held-fixed width is not in the parameter vector at all, so the
    bound has to travel on the damping metadata instead."""
    from peak_fit import TAIL_BETA_MAX_SIGMA, _ParamDamping, _clamp_trial

    damping = [_ParamDamping("amp"),
               _ParamDamping("tail_beta", sigma_values=(5.0,))]
    p = np.array([1000.0, 1e15])
    assert _clamp_trial(p, damping)[1] == pytest.approx(TAIL_BETA_MAX_SIGMA * 5.0)


def test_a_tailless_doublet_no_longer_reports_an_absurd_area():
    """The regression this bound exists for. Two clean Gaussians, no tail
    in the data, fitted WITH the tail enabled -- an entirely ordinary thing
    to do when you are not sure whether a peak tails."""
    rng = np.random.default_rng(39)
    x = np.arange(400, dtype=float)
    truth = (50.0
             + 3000.0 * np.exp(-((x - 150.0) ** 2) / (2 * 4.0 ** 2))
             + 2500.0 * np.exp(-((x - 190.0) ** 2) / (2 * 4.0 ** 2)))
    y = rng.poisson(truth).astype(float)
    result = fit_peaks(
        x, y, left_bg_region=(20.0, 90.0), right_bg_region=(300.0, 380.0),
        fit_region=(110.0, 230.0), peak_positions=[150.0, 190.0],
        link_widths=False, enable_left_tail=True,
    )
    for peak in result.peaks:
        core = peak.amplitude * peak.sigma * math.sqrt(2.0 * math.pi)
        assert core > 0
        # Before the bound this ratio reached 1.3e5 on exactly this seed.
        assert peak.area / core < 3.0, (
            f"area {peak.area:.4g} against a Gaussian core of {core:.4g}"
        )
    assert result.net_area < 3.0 * sum(
        p.amplitude * p.sigma * math.sqrt(2.0 * math.pi) for p in result.peaks
    )


def test_the_bound_does_not_bind_on_a_genuinely_long_tail():
    """Data generated FROM the hypermet shape, so the true beta is known.
    The bound must leave a real tail alone -- it exists to stop an
    unconstrained parameter running away, not to reshape the model."""
    for true_beta in (4.0, 8.0, 16.0):
        sigma = 4.0
        rng = np.random.default_rng(5)
        x = np.arange(600, dtype=float)
        shape = hypermet_left_tail(x, 300.0, sigma, 0.25, true_beta)
        y = rng.poisson(60.0 + 4000.0 * shape).astype(float)
        true_area = float(_hypermet_area(4000.0, sigma, 0.25, true_beta))
        result = fit_peaks(
            x, y, left_bg_region=(20.0, 90.0), right_bg_region=(520.0, 580.0),
            fit_region=(200.0, 420.0), peak_positions=[300.0],
            enable_left_tail=True,
        )
        assert result.tail_beta == pytest.approx(true_beta, rel=0.35)
        assert result.peaks[0].area == pytest.approx(true_area, rel=0.05)



# --- the step under a peak ----------------------------------------------
#
# gf3's STEP: "the relative height (in % of the peak height) of a smoothed
# step function which increases the background below each peak", evaluated
# in eval() as h * pars[5] * erfc(w) / 200. Ported here as a fraction
# rather than a percent, so the /200 becomes /2.


def test_the_step_is_the_full_fraction_below_and_nothing_above():
    values = hypermet_step(np.array([-1e6, 0.0, 1e6]), 0.0, 2.0, 0.01)
    assert values[0] == pytest.approx(0.01)      # the shelf, far below
    assert values[1] == pytest.approx(0.005)     # half of it, at the centre
    assert values[2] == pytest.approx(0.0)       # nothing above


def test_the_step_scales_with_the_width_of_the_peak_it_belongs_to():
    """It is smoothed by the same resolution that smears the peak, so the
    crossing takes a sigma either side, not a fixed number of channels."""
    narrow = hypermet_step(np.array([-3.0]), 0.0, 1.0, 0.01)[0]
    wide = hypermet_step(np.array([-3.0]), 0.0, 5.0, 0.01)[0]
    assert narrow > wide                          # narrower peak, sharper step
    assert 0.005 < narrow <= 0.01
    assert 0.005 < wide < 0.01


def test_a_zero_step_contributes_nothing():
    values = hypermet_step(np.array([-10.0, 0.0, 10.0]), 0.0, 2.0, 0.0)
    np.testing.assert_allclose(values, 0.0)


def _stepped_spectrum(step_fraction=0.02, amplitude=20000.0, sigma=3.0,
                      centre=100.0, channels=200, level=300.0, seed=3):
    """Background + one Gaussian + that Gaussian's step, Poisson noise."""
    x = np.arange(channels, dtype=float)
    clean = np.full(channels, level)
    clean = clean + amplitude * np.exp(-((x - centre) ** 2) / (2 * sigma ** 2))
    clean = clean + amplitude * np.asarray(
        hypermet_step(x, centre, sigma, step_fraction))
    return x, np.random.default_rng(seed).poisson(clean).astype(float)


def test_the_step_is_recovered_when_the_background_is_fitted_with_it():
    """A step and a background line are the same thing to a fit that sees
    only the region around one peak: both raise the low side. They are
    separable only when they are fitted together, which is how gf3 does
    it -- gf3 has no pre-subtracted background at all."""
    from peak_fit import fit_peaks

    x, y = _stepped_spectrum(step_fraction=0.01)
    joint = fit_peaks(x, y, (20.0, 60.0), (140.0, 180.0), (70.0, 130.0), [100.0],
                      enable_step=True, fit_background=True)
    assert joint.step_fraction == pytest.approx(0.01, rel=0.25)
    assert joint.step_fraction_err is not None and joint.step_fraction_err > 0.0


def test_a_pre_subtracted_background_line_takes_most_of_the_step():
    """The other half of the test above, and the reason the Step box is
    worth little on its own: the line through the two marked regions is
    fitted to data that already contains the shelf, so it absorbs the
    shelf, and the step term is left with a fraction of what is there."""
    from peak_fit import fit_peaks

    x, y = _stepped_spectrum(step_fraction=0.01)
    subtracted = fit_peaks(x, y, (20.0, 60.0), (140.0, 180.0), (70.0, 130.0), [100.0],
                           enable_step=True)
    assert 0.0 <= subtracted.step_fraction < 0.006, "the line left the step to fit"


def test_the_step_is_not_counted_in_the_peak_area():
    """gf3 evaluates the step in its background-only branch, so it is
    background however it is drawn. A peak sitting on a 1% step must
    report the volume of the gaussian alone."""
    from peak_fit import fit_peaks

    truth = 20000.0 * 3.0 * math.sqrt(2 * math.pi)
    x, y = _stepped_spectrum(step_fraction=0.01)
    with_step = fit_peaks(x, y, (20.0, 60.0), (140.0, 180.0), (70.0, 130.0), [100.0],
                          enable_step=True, fit_background=True)
    assert with_step.peaks[0].area == pytest.approx(truth, rel=0.02)


def test_the_step_is_what_stops_a_tail_swallowing_the_shelf():
    """The reason the step earns its place. A peak with both a tail and a
    step, fitted with the tail alone, hands the shelf to the tail -- and
    the tail IS counted in the volume, so the volume runs away. Adding
    the step gives the shelf somewhere honest to go.

    Both fitted with the background, since that is the only mode in which
    a step can be told from a background at all."""
    from peak_fit import fit_peaks, hypermet_area, hypermet_left_tail

    amp, sigma, centre, r, beta = 20000.0, 3.0, 100.0, 0.02, 4.5
    x = np.arange(200, dtype=float)
    clean = (300.0
             + amp * np.asarray(hypermet_left_tail(x, centre, sigma, r, beta))
             + amp * np.asarray(hypermet_step(x, centre, sigma, 0.03)))
    y = np.random.default_rng(5).poisson(clean).astype(float)
    truth = hypermet_area(amp, sigma, r, beta)

    def volume_error(step):
        result = fit_peaks(x, y, (20.0, 60.0), (140.0, 180.0), (70.0, 130.0), [centre],
                           enable_left_tail=True, enable_step=step, fit_background=True)
        return 100.0 * (result.peaks[0].area - truth) / truth

    assert abs(volume_error(True)) < 3.0
    assert volume_error(False) > 10.0, "the tail was supposed to run away without it"


def test_no_step_asked_for_means_no_step_reported():
    from peak_fit import fit_peaks

    x, y = _stepped_spectrum(step_fraction=0.0)
    result = fit_peaks(x, y, (20.0, 60.0), (140.0, 180.0), (70.0, 130.0), [100.0])
    assert result.step_fraction is None
    assert result.step_fraction_err is None


def test_the_step_appears_in_the_parameter_names_only_when_enabled():
    from peak_fit import parameter_names

    assert "step_fraction" not in parameter_names(2, True, False, False)
    names = parameter_names(2, True, False, False, True)
    assert names[-1] == "step_fraction"
    both = parameter_names(2, True, True, False, True)
    assert both.index("tail_beta") < both.index("step_fraction")


def test_a_fixed_step_is_held_exactly():
    from peak_fit import fit_peaks

    x, y = _stepped_spectrum(step_fraction=0.02)
    result = fit_peaks(x, y, (20.0, 60.0), (140.0, 180.0), (70.0, 130.0), [100.0],
                       enable_step=True, fixed_params={"step_fraction": 0.01})
    assert result.step_fraction == pytest.approx(0.01)
    assert result.step_fraction_err == pytest.approx(0.0)


def test_the_step_is_bounded_and_cannot_run_away():
    """A weak peak cannot constrain a step, and an unbounded one would
    swallow the background under it."""
    from peak_fit import STEP_FRACTION_MAX, fit_peaks

    x, y = _stepped_spectrum(step_fraction=0.0, amplitude=40.0, level=500.0)
    result = fit_peaks(x, y, (20.0, 60.0), (140.0, 180.0), (70.0, 130.0), [100.0],
                       enable_step=True)
    assert 0.0 <= result.step_fraction <= STEP_FRACTION_MAX


def test_the_step_counts_as_background_in_the_full_area():
    """`area` excludes the step because gf3 calls it background; the
    background-included `full_area` must therefore INCLUDE it, or the
    step would fall out of both and be counted nowhere."""
    from peak_fit import fit_peaks

    x, y = _stepped_spectrum(step_fraction=0.01)
    r = fit_peaks(x, y, (20.0, 60.0), (140.0, 180.0), (70.0, 130.0), [100.0],
                  enable_step=True, fit_background=True)
    peak = r.peaks[0]
    line_only = (r.background_slope * peak.position + r.background_intercept) * peak.fwhm
    # half the step's asymptote, sampled at the centroid, times the FWHM
    step_part = peak.amplitude * r.step_fraction / 2.0 * peak.fwhm
    assert peak.full_area == pytest.approx(peak.area + line_only + step_part, rel=1e-9)
    assert step_part > 0.0, "nothing was being tested"


def test_without_a_step_the_full_area_is_the_line_alone():
    """CONTROL: the new term must be inert when no step was fitted."""
    from peak_fit import fit_peaks

    x, y = _stepped_spectrum(step_fraction=0.0)
    r = fit_peaks(x, y, (20.0, 60.0), (140.0, 180.0), (70.0, 130.0), [100.0])
    peak = r.peaks[0]
    line_only = (r.background_slope * peak.position + r.background_intercept) * peak.fwhm
    assert peak.full_area == pytest.approx(peak.area + line_only, rel=1e-9)
