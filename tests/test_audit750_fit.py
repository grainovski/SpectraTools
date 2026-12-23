"""The fit-engine findings of the 7.5.0 audit: one model for +sigma and
-sigma, honest uncertainties for FWHM, full area and Integration's moments,
fixed background coefficients, parameters on their limits, and the
remembered peak shapes."""

import math

import numpy as np
import pytest
from scipy.special import ndtr

import peak_fit
from peak_fit import (
    STEP_FRACTION_MAX, TAIL_FRACTION_MAX, FitError, fit_peaks, hypermet_left_tail,
    hypermet_step, integrate_region,
)

N = 300
X = np.arange(float(N))
EDGES = np.arange(N + 1) - 0.5


def _mean(background, peaks, sigma=3.0):
    out = np.full(N, float(background))
    for centre, area in peaks:
        out = out + area * np.diff(ndtr((EDGES - centre) / sigma))
    return out


def _redrawn_chi2(y, result, regions):
    """Reduced chi2 of the REPORTED parameters, worked out here."""
    lo, hi = regions[2]
    mask = (X >= lo) & (X <= hi)
    x = X[mask]
    line = result.background_slope * x + result.background_intercept
    curve = line.copy()
    for p in result.peaks:
        if result.tail_fraction is None:
            curve += p.amplitude * np.exp(-0.5 * ((x - p.position) / p.sigma) ** 2)
        else:
            curve += p.amplitude * hypermet_left_tail(
                x, p.position, p.sigma, result.tail_fraction, result.tail_beta)
        if result.step_fraction is not None:
            curve += p.amplitude * hypermet_step(x, p.position, p.sigma, result.step_fraction)
    return float(np.sum((y[mask] - curve) ** 2 / np.maximum(y[mask], 1.0)))


# ---------------------------------------------------------------- the model

@pytest.mark.parametrize("tail, step", [(False, False), (True, False), (False, True),
                                        (True, True)])
def test_the_model_does_not_depend_on_the_sign_of_sigma(tail, step):
    names = peak_fit.parameter_names(1, False, tail, enable_step=step)
    values = {"amp_0": 100.0, "pos_0": 150.0, "sigma_0": 3.0, "tail_fraction": 0.2,
              "tail_beta": 4.0, "step_fraction": 0.02}
    model = peak_fit._make_model(names, {}, 1, False, tail, enable_step=step)
    plus = model(X, *(values[n] for n in names))
    minus = model(X, *(-values[n] if n == "sigma_0" else values[n] for n in names))
    assert np.array_equal(plus, minus)
    if tail:        # the shape itself does care, so the model must see to it
        assert not np.allclose(hypermet_left_tail(X, 150.0, 3.0, 0.2, 4.0),
                               hypermet_left_tail(X, 150.0, -3.0, 0.2, 4.0))


def test_the_reported_parameters_reproduce_the_reported_chi2():
    """Hard tailed and stepped multiplets with independent widths: some of
    these used to end at a negative sigma, i.e. on another curve than the
    one reported."""
    rng = np.random.default_rng(3)
    checked = 0
    for _ in range(120):
        count = int(rng.integers(2, 4))
        centres = 150.0 + np.cumsum(rng.uniform(3.0, 9.0, count)) - 10.0
        peaks = [(c, 10 ** rng.uniform(2.5, 5.5)) for c in centres]
        y = rng.poisson(_mean(rng.uniform(5, 200), peaks)).astype(float)
        regions = ((100.0, 118.0), (185.0, 203.0), (120.0, 183.0))
        kind = {"enable_left_tail": bool(rng.integers(2)), "enable_step": True}
        try:
            result = fit_peaks(X, y, *regions, list(centres), link_widths=False, **kind)
        except FitError:
            continue
        free = 3 * count + 1 + 2 * kind["enable_left_tail"]
        assert _redrawn_chi2(y, result, regions) / (64 - free) == pytest.approx(
            result.reduced_chi2, rel=1e-6)
        checked += 1
    assert checked >= 80


@pytest.mark.parametrize("kwargs", [
    {"enable_left_tail": True}, {"enable_left_tail": True, "enable_step": True},
    {"enable_step": True, "link_widths": False},
    {"enable_left_tail": True, "link_widths": False, "width_ties": {1: (0, 1.1)}},
    {"enable_left_tail": True, "fit_background": True, "model_weights": True},
])
def test_remembering_shapes_changes_no_bit(monkeypatch, kwargs):
    y = np.random.default_rng(5).poisson(
        _mean(30, [(140, 20000), (150, 8000), (158, 3000)])).astype(float)
    args = (X, y, (100.0, 118.0), (180.0, 198.0), (120.0, 178.0), [140.0, 150.0, 158.0])
    fast = fit_peaks(*args, **kwargs)

    calls = []
    real = peak_fit._make_model

    def forgetful(*a, **k):
        # A new model for every evaluation has nothing to remember.
        def model(x, *values):
            calls.append(1)
            return real(*a, **k)(x, *values)
        return model

    monkeypatch.setattr(peak_fit, "_make_model", forgetful)
    slow = fit_peaks(*args, **kwargs)
    assert calls and repr(slow) == repr(fast)


def test_remembered_shapes_belong_to_their_own_channels():
    names = peak_fit.parameter_names(1, True, True)
    model = peak_fit._make_model(names, {}, 1, True, True)
    values = (100.0, 150.0, 3.0, 0.2, 4.0)
    a, b = X[100:200], X[120:220].copy()
    first, other = model(a, *values), model(b, *values)
    assert np.array_equal(model(a, *values), first)
    assert np.array_equal(first[20:], other[:80])
    assert not np.array_equal(first, other)


# ----------------------------------------------- parameters on their limits

def test_a_tail_on_its_limit_does_not_stop_the_other_parameters():
    """The tail fraction of these peaks lies beyond what the fit allows.
    The other parameters must still reach the best values for a fraction
    held AT the limit."""
    x = X[100:200]
    checked = 0
    for seed in range(12):
        rng = np.random.default_rng(seed)
        mean = 50.0 + sum(
            a * hypermet_left_tail(X, c, 3.0, 0.45, 6.0)
            for c, a in ((150.0, 10 ** rng.uniform(3, 4.5)), (159.0, 10 ** rng.uniform(3, 4.5))))
        y = rng.poisson(mean).astype(float)
        regions = ((90.0, 108.0), (180.0, 198.0), (110.0, 178.0))
        result = fit_peaks(X, y, *regions, [150.0, 159.0], enable_left_tail=True)
        if result.tail_fraction != TAIL_FRACTION_MAX:
            continue
        held = fit_peaks(X, y, *regions, [150.0, 159.0], enable_left_tail=True,
                         fixed_params={"tail_fraction": TAIL_FRACTION_MAX})
        dof = 69 - 6
        assert (result.reduced_chi2 * dof - held.reduced_chi2 * (dof + 1)) < 0.5
        checked += 1
    assert checked >= 6 and x.size


def test_only_an_outward_push_pins_a_fraction():
    damping = [peak_fit._ParamDamping(k) for k in
               ("amp", "tail_fraction", "step_fraction", "tail_beta")]
    at_top = np.array([1.0, TAIL_FRACTION_MAX, STEP_FRACTION_MAX, 1.0])
    outward, inward = np.ones(4), -np.ones(4)
    assert peak_fit._pinned_at_limit(at_top, outward, damping) == [1, 2]
    assert peak_fit._pinned_at_limit(at_top, inward, damping) == []
    at_zero = np.zeros(4)
    assert peak_fit._pinned_at_limit(at_zero, inward, damping) == [1, 2]
    assert peak_fit._pinned_at_limit(at_zero, outward, damping) == []


# ------------------------------------------------------------ uncertainties

def _pull_spread(function, mean, names, replicas, seed):
    """Standard deviation of (value - expected) / error over Poisson
    replicas of `mean`, for each attribute in `names`."""
    rng = np.random.default_rng(seed)
    expected = function(mean)
    pulls = []
    for _ in range(replicas):
        got = function(rng.poisson(mean).astype(float))
        pulls.append([(getattr(got, n) - getattr(expected, n)) / getattr(got, n + "_err")
                      for n in names])
    return dict(zip(names, np.std(pulls, axis=0)))


@pytest.mark.parametrize("area, width, fit_background", [
    (20000, 16, False), (4000, 3, False), (4000, 16, True),
])
def test_fit_errors_match_the_real_scatter(area, width, fit_background):
    """300 replicas: the spread of a pull is known to 4%. Before 7.5.0 the
    full area's was 1.2 to 5 here and the FWHM's up to 1.4."""
    regions = ((133.0 - width, 133.0), (168.0, 168.0 + width), (134.0, 167.0))

    def fit(y):
        return fit_peaks(X, y, *regions, [150.0], model_weights=True,
                         fit_background=fit_background).peaks[0]

    spread = _pull_spread(fit, _mean(1000, [(150.3, area)]),
                          ("position", "fwhm", "area", "full_area"), 300, seed=1)
    for name, value in spread.items():
        assert value == pytest.approx(1.0, abs=0.14), (name, spread)


@pytest.mark.parametrize("background, area, width", [(20, 2000, 5), (100, 20000, 15)])
def test_integration_errors_match_the_real_scatter(background, area, width):
    regions = ((130.0 - width, 130.0), (170.0, 170.0 + width), (138.0, 162.0))
    spread = _pull_spread(
        lambda y: integrate_region(X, y, *regions), _mean(background, [(150.3, area)]),
        ("gross_centroid", "gross_fwhm", "gross_skewness", "background_centroid",
         "net_centroid", "net_fwhm", "net_skewness", "net_area"), 800, seed=2)
    for name, value in spread.items():
        assert value == pytest.approx(1.0, abs=0.1), (name, spread)


def test_a_tied_width_carries_the_same_relative_error():
    y = _mean(200, [(140, 20000), (160, 5000)])
    result = fit_peaks(X, y, (100.0, 118.0), (182.0, 200.0), (120.0, 180.0), [140.0, 160.0],
                       link_widths=False, width_ties={1: (0, 1.0)})
    strong, weak = result.peaks
    assert weak.fwhm_err == pytest.approx(strong.fwhm_err)
    # Not smaller than what the width alone does to level x FWHM.
    assert weak.full_area_err > 200 * weak.fwhm_err * 0.5


@pytest.mark.parametrize("held", [(), ("bg_c1",), ("bg_c0",), ("bg_c0", "bg_c1")])
def test_a_fixed_background_coefficient_is_exact(held):
    regions = ((110.0, 126.0), (174.0, 190.0), (130.0, 170.0))
    y = _mean(1000, [(150, 2000)])
    free = fit_peaks(X, y, *regions, [150.0], fit_background=True)
    values = {"bg_c0": 1000.0, "bg_c1": 0.0}
    result = fit_peaks(X, y, *regions, [150.0], fit_background=True,
                       fixed_params={n: values[n] for n in held})
    reference, var_c0, cov, var_c1 = result.background_covariance
    assert reference == 150.0
    assert (var_c0 == 0.0) == ("bg_c0" in held)
    assert (var_c1 == 0.0) == ("bg_c1" in held)
    if held:
        assert cov == 0.0
        assert result.background_level_error(100.0) < free.background_level_error(100.0)
        # (the slope plays no part at the centre of the region)
        assert result.peaks[0].full_area_err <= free.peaks[0].full_area_err * (1 + 1e-9)
    if len(held) == 2:
        assert result.background_level_error(100.0) == 0.0


def test_with_everything_fixed_nothing_has_an_error():
    y = _mean(1000, [(150, 2000)])
    fixed = {"amp_0": 266.0, "pos_0": 150.0, "sigma": 3.0, "bg_c0": 1000.0, "bg_c1": 0.0}
    regions = ((110.0, 126.0), (174.0, 190.0), (130.0, 170.0))
    peak = fit_peaks(X, y, *regions, [150.0], fit_background=True, fixed_params=fixed).peaks[0]
    assert peak.area_err == peak.full_area_err == peak.fwhm_err == 0.0
    # Without Fit background the two regions still set the level.
    del fixed["bg_c0"], fixed["bg_c1"]
    peak = fit_peaks(X, y, *regions, [150.0], fixed_params=fixed).peaks[0]
    assert peak.area_err == 0.0
    level_err = math.sqrt(1000.0 / 17 / 2)
    assert peak.full_area_err == pytest.approx(peak.fwhm * level_err, rel=1e-6)
