"""7.4.6: fit_peaks(width_ties={i: (j, ratio)}) -- sigma_i = ratio * sigma_j,
sigma_i not a free parameter. Seeded Poisson spectra."""

import dataclasses
import math

import numpy as np
import pytest

from peak_fit import fit_peaks

X = np.arange(0.0, 200.0)
LEFT, RIGHT, REGION = (10.0, 40.0), (160.0, 190.0), (50.0, 150.0)


def _spectrum(peaks, seed, bg=50.0):
    """peaks: [(area, position, sigma)] on a flat background, Poisson counts."""
    mean = np.full_like(X, bg)
    for area, pos, sigma in peaks:
        mean = mean + area / (sigma * math.sqrt(2 * math.pi)) * np.exp(
            -((X - pos) ** 2) / (2 * sigma ** 2))
    return np.random.default_rng(seed).poisson(mean).astype(float)


def _fit(y, positions, **kwargs):
    return fit_peaks(X, y, LEFT, RIGHT, REGION, positions, link_widths=False, **kwargs)


def test_no_ties_is_bit_identical_to_today():
    y = _spectrum([(20000, 90.0, 3.0), (20000, 110.0, 3.6)], seed=1)
    plain = _fit(y, [90.0, 110.0])
    for ties in (None, {}):
        other = _fit(y, [90.0, 110.0], width_ties=ties)
        assert dataclasses.asdict(plain) == dataclasses.asdict(other)


@pytest.mark.parametrize("fit_background", [False, True])
def test_tied_width_holds_the_ratio(fit_background):
    # fit_background=True is test_ties_work_with_a_floating_background
    y = _spectrum([(20000, 90.0, 3.0), (20000, 110.0, 3.6)], seed=2)
    r = _fit(y, [90.0, 110.0], width_ties={1: (0, 1.2)}, fit_background=fit_background)
    assert abs(r.peaks[1].sigma / r.peaks[0].sigma - 1.2) < 1e-9
    assert abs(r.peaks[1].fwhm / r.peaks[0].fwhm - 1.2) < 1e-9
    assert abs(r.peaks[1].fwhm_err / r.peaks[0].fwhm_err - 1.2) < 1e-9
    assert abs(r.peaks[1].sigma_err / r.peaks[0].sigma_err - 1.2) < 1e-9
    assert abs(r.peaks[0].sigma - 3.0) < 0.1
    assert abs(r.peaks[1].area - 20000) < 5 * r.peaks[1].area_err
    assert math.isfinite(r.net_area_err) and r.net_area_err > 0


def test_tie_rescues_a_weak_peak():
    # weak peak (2 % of the strong one's area) 10 channels = 3.3 sigma away;
    # seed 17 is one where the free width drifts (area 15 % high)
    true_area = 1200.0
    y = _spectrum([(60000, 90.0, 3.0), (true_area, 100.0, 3.0)], seed=17, bg=20.0)
    free = _fit(y, [90.0, 100.0])
    tied = _fit(y, [90.0, 100.0], width_ties={1: (0, 1.0)})
    free_off = (free.peaks[1].fwhm > 1.5 * 2.3548 * 3.0
                or abs(free.peaks[1].area / true_area - 1) > 0.10)
    assert free_off
    assert abs(tied.peaks[1].area / true_area - 1) < 0.05


def test_ties_need_unlinked_widths():
    y = _spectrum([(20000, 90.0, 3.0), (20000, 110.0, 3.0)], seed=4)
    with pytest.raises(ValueError):
        fit_peaks(X, y, LEFT, RIGHT, REGION, [90.0, 110.0], link_widths=True,
                  width_ties={1: (0, 1.0)})


@pytest.mark.parametrize("ties", [{1: (1, 1.0)}, {1: (0, 0.0)}, {1: (0, -1.0)},
                                  {2: (0, 1.0)}, {0: (1, 1.0), 1: (0, 1.0)}])
def test_bad_ties_are_rejected(ties):
    y = _spectrum([(20000, 90.0, 3.0), (20000, 110.0, 3.0)], seed=4)
    with pytest.raises(ValueError):
        _fit(y, [90.0, 110.0], width_ties=ties)
