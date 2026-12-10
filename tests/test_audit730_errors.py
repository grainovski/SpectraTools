"""v7.3.0 audit, findings S1, S4 and S5: uncertainties that went missing or
came out wrong.

S1  An efficiency-corrected spectrum must carry a variance even when the
    spectrum it came from had none (loaded from a file, so Poisson).
S5  Calibration coefficient errors come from the centroid errors (absolute
    covariance), inflated by max(1, Birge) -- never shrunk by a fit that
    happens to pass close to its few points.
S4  A peak's energy uncertainty includes the calibration's own, v^T C v
    with v = (1, x, x^2), on every route that turns a channel into keV.
"""

import math
import types

import numpy as np
import pytest

import calibration as calibration_module
import fit_export
import fit_mode
from calibration import Calibration
from channel_axis import ChannelAxis
from efficiency_apply import apply_efficiency
from peak_fit import FitResult, PeakResult


# --- S1: efficiency correction of a variance-less spectrum ----------------

class _UnitCalibration:
    def apply(self, channel):
        return np.asarray(channel, dtype=float) + 100.0


class _FlatCurve:
    def __init__(self, values):
        self._values = np.asarray(values, dtype=float)

    def curve(self, energies, model=None):
        return self._values[: len(np.atleast_1d(energies))]


def test_a_spectrum_without_variance_gets_poisson_over_eff_squared():
    """counts N / eps has variance N / eps**2, not N / eps -- which is what
    every later fit assumed when the corrected spectrum carried None."""
    counts = np.array([100.0, 400.0, 900.0])
    out = apply_efficiency(counts, _UnitCalibration(), _FlatCurve([0.5, 0.25, 0.1]))
    assert out.variance is not None
    assert out.variance == pytest.approx([400.0, 6400.0, 90000.0])


def test_materialized_variance_floors_negative_counts_and_zeroes_dropped_bins():
    """Negative counts (a subtracted spectrum) have no Poisson variance to
    give -- floored at zero, as scaled_variance does -- and a zeroed bin
    keeps a zero variance to match its zero count."""
    counts = np.array([-50.0, 100.0, 100.0])
    out = apply_efficiency(counts, _UnitCalibration(), _FlatCurve([0.5, -1.0, 0.5]))
    assert out.variance == pytest.approx([0.0, 0.0, 400.0])


def test_the_window_route_gives_the_corrected_spectrum_a_variance(qapp):
    """The only route that applies an efficiency is MainWindow.apply_efficiency
    (Apply and Apply to all both call it): the new spectrum must have one."""
    from efficiency import EfficiencyResult, fit_efficiency, run_monte_carlo
    from main_window import MainWindow
    from spectrum import LoadedSpectrum
    import os

    fixtures = os.path.join(os.path.dirname(__file__), "fixtures", "caleneff")
    data = np.loadtxt(os.path.join(fixtures, "demo1.txt"), ndmin=2)
    N, dN, E, I, dI = data[:, 2], data[:, 3], data[:, 4], data[:, 5], data[:, 6]
    fit = fit_efficiency(E, N, dN, I, dI)
    result = EfficiencyResult(
        fit=fit, mc=run_monte_carlo(fit, N, dN, I, dI, iterations=50),
        model="krf", calibration=Calibration("linear", 50.0, 0.65))

    window = MainWindow()
    try:
        window._calibration = Calibration("linear", 50.0, 0.65)
        window._calibration_active = True
        spectrum = LoadedSpectrum("source.txt", np.full(512, 1000.0), "#FF0000")
        spectrum.active = True
        window.spectra.append(spectrum)
        assert getattr(spectrum, "variance", None) is None
        window.apply_efficiency(spectrum, result)
        corrected = window.spectra[-1]
        assert corrected.variance is not None
        kept = corrected.data > 0
        # N/eps**2 == (N/eps)**2 / N
        assert corrected.variance[kept] == pytest.approx(corrected.data[kept] ** 2 / 1000.0)
    finally:
        window.close()


# --- S5: coefficient errors from the centroid errors ----------------------

def _absolute_covariance(channels, sigma_ch, slope_of, degree):
    """Independent reference: the covariance of the 1/sigma_ch-weighted
    estimator given energy errors |dE/dch| * sigma_ch, lowest power first."""
    x = np.asarray(channels, float)
    s = np.asarray(sigma_ch, float)
    X = np.vander(x, degree + 1, increasing=True)
    W = np.diag(1.0 / s ** 2)
    A = np.linalg.solve(X.T @ W @ X, X.T @ W)
    sigma_e = np.abs(slope_of(x)) * s
    return A @ np.diag(sigma_e ** 2) @ A.T


def test_linear_errors_are_absolute_when_the_points_fit_better_than_their_errors():
    """Three points exactly on a line: the residual-scaled estimate is ~0
    (a perfect-looking calibration), the honest one is set by the
    centroids' own errors. Birge = 0 < 1, so no shrinking."""
    channels = [200.0, 1500.0, 3200.0]
    sigma = [0.05, 0.2, 0.02]
    energies = [5.0 + 0.7 * c for c in channels]
    cal = calibration_module.from_points(channels, energies, channel_errors=sigma)
    ref = _absolute_covariance(channels, sigma, lambda x: 0.7 + 0 * x, 1)
    assert cal.coefficient_errors == pytest.approx(np.sqrt(np.diag(ref)), rel=1e-6)
    assert np.asarray(cal.covariance) == pytest.approx(ref, rel=1e-6, abs=1e-18)


def test_errors_are_inflated_by_the_birge_ratio_when_it_exceeds_one():
    channels = np.array([200.0, 900.0, 1500.0, 2400.0, 3200.0])
    sigma = np.full(5, 0.05)
    energies = 5.0 + 0.7 * channels + np.array([0.3, -0.4, 0.2, 0.5, -0.3])
    cal = calibration_module.from_points(channels, energies, channel_errors=sigma)
    ref = _absolute_covariance(channels, sigma, lambda x: cal.b + 0 * x, 1)
    chi2 = np.sum(((energies - cal.apply(channels)) / (cal.b * sigma)) ** 2)
    factor = chi2 / (5 - 2)
    assert factor > 1.0
    assert cal.coefficient_errors == pytest.approx(np.sqrt(np.diag(ref) * factor), rel=1e-6)


def test_quadratic_errors_use_the_local_slope_at_each_point():
    channels = np.array([150.0, 700.0, 1600.0, 2500.0, 3400.0])
    sigma = np.array([0.02, 0.1, 0.05, 0.3, 0.04])
    a, b, c = 3.0, 0.5, 2e-5
    energies = a + b * channels + c * channels ** 2
    cal = calibration_module.from_points(channels, energies, quadratic=True,
                                         channel_errors=sigma)
    ref = _absolute_covariance(channels, sigma, lambda x: cal.b + 2 * cal.c * x, 2)
    assert cal.coefficient_errors == pytest.approx(np.sqrt(np.diag(ref)), rel=1e-5)
    cov = np.asarray(cal.covariance)
    assert cov.shape == (3, 3)
    assert cov == pytest.approx(cov.T)


def test_a_weighted_fit_at_the_minimum_points_still_has_errors():
    """Two centroids with known errors fix a line to a known precision even
    though there is no scatter left to judge it by."""
    cal = calibration_module.from_points([100.0, 500.0], [60.0, 260.0],
                                         channel_errors=[0.1, 0.1])
    ref = _absolute_covariance([100.0, 500.0], [0.1, 0.1], lambda x: 0.5 + 0 * x, 1)
    assert cal.coefficient_errors == pytest.approx(np.sqrt(np.diag(ref)), rel=1e-9)


def test_an_unweighted_fit_keeps_the_residual_based_estimate():
    """With any unusable centroid error the fit is unweighted, and there is
    no absolute error to start from: the residual scatter is all there is."""
    channels = [100.0, 200.0, 300.0, 400.0, 500.0]
    energies = [10.0 + 0.5 * ch for ch in channels]
    energies[1] += 0.4
    cal = calibration_module.from_points(channels, energies,
                                         channel_errors=[0.1, 0.0, 0.1, 0.1, 0.1])
    _, cov = np.polyfit(channels, energies, 1, cov=True)
    cov = cov[::-1, ::-1]
    assert cal.coefficient_errors == pytest.approx(np.sqrt(np.diag(cov)))
    assert np.asarray(cal.covariance) == pytest.approx(cov)


def test_the_minimum_unweighted_fit_still_reports_nothing():
    cal = calibration_module.from_points([100.0, 500.0], [60.0, 260.0])
    assert cal.coefficient_errors == ()
    assert cal.covariance == ()


def test_slope_pull_is_near_one_with_three_points():
    """The audit's headline: linear, n=3, pull std of b was 71."""
    rng = np.random.default_rng(730)
    pulls = []
    for _ in range(600):
        b = rng.uniform(0.3, 3.0)
        ch = np.sort(rng.uniform(100, 3500, 3))
        s = 10 ** rng.uniform(np.log10(0.005), np.log10(0.5), 3)
        cal = calibration_module.from_points(ch + rng.normal(0, s), 2.0 + b * ch,
                                             channel_errors=s)
        pulls.append((cal.b - b) / cal.coefficient_errors[1])
    assert 0.8 < np.std(pulls) < 1.15


# --- S4: the calibration's own uncertainty in every keV error -------------

def _fitted_quadratic():
    channels = np.array([150.0, 700.0, 1600.0, 2500.0, 3400.0])
    sigma = np.array([0.5, 0.5, 0.5, 0.5, 0.5])
    return calibration_module.from_points(
        channels, 3.0 + 0.5 * channels + 2e-5 * channels ** 2,
        quadratic=True, channel_errors=sigma)


def _expected_error(cal, channel, channel_err):
    v = np.array([channel ** p for p in range(len(cal.covariance))])
    cal_var = v @ np.asarray(cal.covariance) @ v
    return math.sqrt((cal.derivative(channel) * channel_err) ** 2 + cal_var)


def test_energy_error_adds_v_c_v_to_the_centroid_term():
    cal = _fitted_quadratic()
    got = cal.energy_error(3000.0, 0.02)
    assert got == pytest.approx(_expected_error(cal, 3000.0, 0.02))
    assert got > abs(cal.derivative(3000.0)) * 0.02 * 1.5


def test_a_calibration_without_covariance_falls_back_to_the_centroid_term():
    """Typed in, read from a .cal/.n42/saved-efficiency file: no covariance,
    so the energy error is the centroid's alone -- the pre-7.3.1 number."""
    cal = Calibration("quadratic", 3.0, 0.5, 2e-5)
    assert cal.energy_error(3000.0, 0.02) == pytest.approx(
        abs(cal.derivative(3000.0)) * 0.02)


def test_an_undetermined_centroid_error_stays_undetermined():
    cal = _fitted_quadratic()
    assert math.isnan(cal.energy_error(3000.0, float("nan")))


def test_the_covariance_is_not_written_into_the_repr():
    """The saved-efficiency header is the dataclass repr; keep it as it was."""
    cal = _fitted_quadratic()
    assert "covariance" not in repr(cal)


def test_rebinning_carries_the_calibration_uncertainty_along():
    """rescaled() is a reparametrisation: the energy, and the calibration's
    uncertainty at it, must not move when the same point is named in new
    channels."""
    cal = _fitted_quadratic()
    factor = 4
    new = cal.rescaled(factor)
    old_channel = 2203.5
    new_channel = (old_channel - (factor - 1) / 2.0) / factor
    assert new.apply(new_channel) == pytest.approx(cal.apply(old_channel))
    assert new.energy_error(new_channel, 0.0) == pytest.approx(
        cal.energy_error(old_channel, 0.0), rel=1e-9)
    assert len(new.coefficient_errors) == 3


def _peak(position=3000.0, position_err=0.02):
    return PeakResult(
        position=position, position_err=position_err, fwhm=3.0, fwhm_err=0.1,
        area=1000.0, area_err=40.0, amplitude=300.0, sigma=1.27,
        amplitude_err=5.0, sigma_err=0.04, full_area=1100.0, full_area_err=40.0)


def _result(peak):
    return FitResult(
        left_bg_region=(2980.0, 2985.0), right_bg_region=(3015.0, 3020.0),
        fit_region=(2985.0, 3015.0), background_slope=0.0,
        background_intercept=10.0, peaks=[peak], fixed_params={},
        timestamp="2026-12-10T00:00:00", gross_area=1100.0, gross_area_err=40.0,
        net_area=1000.0, net_area_err=40.0, reduced_chi2=1.0)


def test_the_fit_log_reports_the_full_energy_error():
    cal = _fitted_quadratic()
    record = fit_export._peak_record(_peak(), cal)
    assert record["position_err_keV"] == pytest.approx(_expected_error(cal, 3000.0, 0.02))
    # A width carries no offset; its error is the centroid-scaled one, as before.
    assert record["fwhm_err_keV"] == pytest.approx(abs(cal.derivative(3000.0)) * 0.1)


def test_the_text_report_reports_the_full_energy_error():
    cal = _fitted_quadratic()
    text = fit_export._format_dual(3000.0, 0.02, cal, is_width=False)
    expected = fit_export._format_err(cal.apply(3000.0), _expected_error(cal, 3000.0, 0.02))
    assert expected in text


def test_the_csv_and_latex_tables_report_the_full_energy_error():
    cal = _fitted_quadratic()
    _, rows = fit_export._table_rows([(1, _result(_peak()))], cal)
    assert rows[0][3] == pytest.approx(_expected_error(cal, 3000.0, 0.02))


def test_the_integration_record_reports_the_full_energy_error():
    cal = _fitted_quadratic()
    result = types.SimpleNamespace(**{
        f"gross_{k}": v for k, v in dict(
            area=1.0, area_err=1.0, centroid=3000.0, centroid_err=0.02,
            fwhm=3.0, fwhm_err=0.1, skewness=0.0, skewness_err=0.0).items()})
    record = fit_export._integration_layer_record(result, "gross", cal)
    assert record["centroid_err_keV"] == pytest.approx(_expected_error(cal, 3000.0, 0.02))


def _window(cal, axis=None):
    return types.SimpleNamespace(
        _calibration_active=True, _calibration=cal, _active_axis=lambda: axis)


def test_the_results_panel_reports_the_full_energy_error():
    cal = _fitted_quadratic()
    energy, err = fit_mode._to_energy(_window(cal), 3000.0, 0.02, is_width=False)
    assert energy == pytest.approx(cal.apply(3000.0))
    assert err == pytest.approx(_expected_error(cal, 3000.0, 0.02))


def test_the_results_panel_on_a_rebinned_axis_uses_the_detector_channel():
    """On a binned spectrum the panel works in bins through a composed
    calibration; the calibration's uncertainty is a property of the
    detector channel, so it must be evaluated there."""
    cal = _fitted_quadratic()
    axis = ChannelAxis(1.5, 4.0)
    bin_value, bin_err = 500.0, 0.01
    channel = axis.to_channel(bin_value)
    energy, err = fit_mode._to_energy(_window(cal, axis), bin_value, bin_err, is_width=False)
    assert energy == pytest.approx(cal.apply(channel))
    assert err == pytest.approx(_expected_error(cal, channel, bin_err * 4.0))


def test_a_width_in_the_results_panel_is_unchanged():
    cal = _fitted_quadratic()
    _, err = fit_mode._to_energy(_window(cal), 3.0, 0.1, is_width=True,
                                 reference_position=3000.0)
    assert err == pytest.approx(abs(cal.derivative(3000.0)) * 0.1)
