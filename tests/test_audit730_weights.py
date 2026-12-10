"""from_points weights by the TOTAL energy uncertainty ("weight by total").

With literature energy errors the weight of each point is
1/sqrt((dE/dch * sigma_ch)**2 + dE_lit**2), iterated because dE/dch comes
from the fit. Before this change the literature errors entered the
covariance only: a line quoted to a keV kept the full weight of its
centroid, pulled the fit, and the Birge ratio stayed in the hundreds.
Without literature errors nothing may change, to the last bit.
"""

import numpy as np
import pytest

import calibration as C


def _fixed_point(channels, energies, degree, sigma_ch, literature, passes=60):
    """The self-consistent total-weighted fit, computed independently."""
    coef = np.polyfit(channels, energies, degree, w=1.0 / sigma_ch)
    for _ in range(passes):
        slope = np.polyval(np.polyder(coef), channels)
        total = np.sqrt((slope * sigma_ch) ** 2 + literature ** 2)
        coef = np.polyfit(channels, energies, degree, w=1.0 / total)
    return coef[::-1], total


def test_a_line_quoted_to_a_kev_no_longer_pulls_the_fit():
    channels = np.array([200.0, 800.0, 1500.0, 2600.0])
    energies = 100.0 + 0.5 * channels
    energies[2] += 2.0
    errors = [0.01, 0.01, 3.0, 0.01]
    cal = C.from_points(channels, energies, channel_errors=[0.05] * 4,
                        energy_errors=errors)
    # Centroid-only weighting gave a = 100.32, b = 0.500141.
    assert cal.a == pytest.approx(100.0, abs=1e-3)
    assert cal.b == pytest.approx(0.5, abs=1e-6)
    variance = (cal.b * 0.05) ** 2 + np.square(errors)
    birge = np.sum((energies - cal.apply(channels)) ** 2 / variance) / 2
    assert birge < 1.0  # was 539 with dE in the covariance only


@pytest.mark.parametrize("quadratic", [False, True])
def test_coefficients_and_covariance_are_the_total_weighted_ones(quadratic):
    rng = np.random.default_rng(11)
    channels = np.sort(rng.uniform(100, 3500, 8))
    sigma = 10 ** rng.uniform(-2, -0.5, 8)
    literature = np.array([0.001, 1.0, 0.001, 0.5, 0.001, 1.0, 0.002, 0.001])
    energies = 2.0 + 0.4 * channels + (3e-6 * channels ** 2 if quadratic else 0)
    energies = energies + rng.normal(0, literature)
    degree = 2 if quadratic else 1
    cal = C.from_points(channels, energies, quadratic, channel_errors=sigma,
                        energy_errors=literature)
    coef, total = _fixed_point(channels, energies, degree, sigma, literature)
    got = np.array([cal.a, cal.b, cal.c][:degree + 1])
    assert got == pytest.approx(coef, rel=1e-9, abs=1e-12)

    X = np.vander(channels, degree + 1, increasing=True)
    cov = np.linalg.inv(X.T @ np.diag(1 / total ** 2) @ X)
    chi2 = np.sum((energies - np.polyval(coef[::-1], channels)) ** 2 / total ** 2)
    cov = cov * max(1.0, chi2 / (channels.size - degree - 1))
    assert np.asarray(cal.covariance) == pytest.approx(cov, rel=1e-6, abs=1e-30)


def test_the_iteration_has_converged_within_its_cap(monkeypatch):
    channels = np.array([150.0, 700.0, 1600.0, 2500.0, 3400.0])
    energies = 3.0 + 0.5 * channels + 2e-5 * channels ** 2 + [0.0, 0.8, 0.0, -0.6, 0.0]
    kwargs = dict(quadratic=True, channel_errors=[0.02, 0.1, 0.05, 0.3, 0.04],
                  energy_errors=[0.001, 1.0, 0.001, 1.0, 0.001])
    capped = C.from_points(channels, energies, **kwargs)
    monkeypatch.setattr(C, "_TOTAL_WEIGHT_ITERATIONS", 100)
    monkeypatch.setattr(C, "_TOTAL_WEIGHT_TOLERANCE", 0.0)
    free = C.from_points(channels, energies, **kwargs)
    assert (capped.a, capped.b, capped.c) == pytest.approx((free.a, free.b, free.c),
                                                         rel=1e-12)
    assert np.asarray(capped.covariance) == pytest.approx(np.asarray(free.covariance),
                                                         rel=1e-9)


@pytest.mark.parametrize("energy_errors", [None, [0.0] * 5, [0.0, -1.0, np.nan, 0.0, 0.0],
                                           [1.0, 1.0]])
def test_without_usable_literature_errors_the_result_is_bit_identical(energy_errors):
    """All zero / unusable / wrong length: exactly the 1/sigma_ch fit."""
    channels = [150.0, 700.0, 1600.0, 2500.0, 3400.0]
    energies = [78.0, 353.4, 803.1, 1253.0, 1703.3]
    sigma = [0.02, 0.1, 0.05, 0.3, 0.04]
    for quadratic in (False, True):
        plain = C.from_points(channels, energies, quadratic, channel_errors=sigma)
        other = C.from_points(channels, energies, quadratic, channel_errors=sigma,
                              energy_errors=energy_errors)
        assert other == plain
        assert other.coefficient_errors == plain.coefficient_errors
        assert other.covariance == plain.covariance


def test_the_unweighted_fallback_still_ignores_literature_errors():
    channels = [100.0, 200.0, 300.0, 400.0, 500.0]
    energies = [60.0, 110.4, 160.0, 210.0, 260.0]
    bad = [0.1, 0.0, 0.1, 0.1, 0.1]
    plain = C.from_points(channels, energies, channel_errors=bad)
    other = C.from_points(channels, energies, channel_errors=bad,
                          energy_errors=[0.001, 1.0, 0.001, 1.0, 0.001])
    assert other == plain and other.covariance == plain.covariance


def _trial(rng):
    a, b = rng.uniform(-5, 5), rng.uniform(0.3, 1.0)
    ch = np.sort(rng.uniform(100, 3500, 6))
    s = 10 ** rng.uniform(np.log10(0.005), np.log10(0.5), 6)
    dE = np.where(rng.random(6) < 0.5, 0.001, 1.0)
    dE[rng.permutation(6)[:2]] = 0.001
    return a, b, ch + rng.normal(0, s), a + b * ch + rng.normal(0, dE), s, dE


def test_pulls_with_mixed_literature_errors_are_near_one():
    """N = 600 lines of six points, half the lines quoted to 1 keV, half
    to 1 eV. Pull std of b and of E(1800) must be ~1 (just under: the
    covariance is only ever inflated by Birge). Before: 0.41. Must-fail
    control: the same data scored with the centroid-only covariance
    (no literature, no Birge) gives a pull std far above 1."""
    rng = np.random.default_rng(730)
    pulls_b, pulls_e, control = [], [], []
    for _ in range(600):
        a, b, ch, lit, s, dE = _trial(rng)
        cal = C.from_points(ch, lit, channel_errors=s, energy_errors=dE)
        cov = np.asarray(cal.covariance)
        pulls_b.append((cal.b - b) / np.sqrt(cov[1, 1]))
        v = np.array([1.0, 1800.0])
        pulls_e.append((cal.apply(1800.0) - (a + b * 1800.0)) / np.sqrt(v @ cov @ v))
        X = np.vander(ch, 2, increasing=True)
        naive = np.linalg.inv(X.T @ np.diag(1 / s ** 2) @ X) * cal.b ** 2
        control.append((cal.b - b) / np.sqrt(naive[1, 1]))
    assert len(pulls_b) == 600
    assert 0.85 < np.std(pulls_b) < 1.1
    assert 0.85 < np.std(pulls_e) < 1.1
    assert np.std(control) > 3.0
