"""7.4.2 audit, A1 and A6: Align refuses a fit that does not describe the
peak it was seeded on, a line whose width does not match the reference's,
and a factor outside a band; and it reports each factor with its error."""

import glob
import math
import os
import re
import tempfile

import numpy as np
import pytest

from main_window import ALIGN_FACTOR_BAND, ALIGN_WIDTH_MATCH, MainWindow
from spectrum import LoadedSpectrum
from spectrum_align import (
    CENTROID_SHIFT_FWHM, NARROW_WIDTH_RATIO, RUNAWAY_WIDTH_RATIO, AlignError, Line,
    find_line, gain_factor_with_error, stretch,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _labr_path():
    found = sorted(glob.glob(os.path.join(
        ROOT, "Ani_Stefan_Eu152_031226", "UNFILTERED", "CH0@*Espectrum*.txt")))
    return found[0] if found else None


def _load(path):
    from spectrum_files import load_spectrum_file
    return np.asarray(load_spectrum_file(path)[0], dtype=float)


def _gauss(x, centroid, fwhm, area):
    sigma = fwhm / 2.3548
    return area / (sigma * math.sqrt(2 * math.pi)) * np.exp(-0.5 * ((x - centroid) / sigma) ** 2)


def _line_on_broad_bump(broad_fwhm, offset, ratio, seed=0):
    """A line of FWHM 20 at 1000 with a broader bump `offset` channels
    above it, which peak_search finds as one peak with the line."""
    x = np.arange(2000.0)
    mean = 50.0 + _gauss(x, 1000.0, 20.0, 100000.0) + _gauss(
        x, 1000.0 + offset, broad_fwhm, 100000.0 * ratio)
    return np.random.default_rng(seed).poisson(mean).astype(float)


def test_constants_are_the_specified_values():
    assert RUNAWAY_WIDTH_RATIO == 2.0
    assert NARROW_WIDTH_RATIO == 0.5
    assert CENTROID_SHIFT_FWHM == 0.5
    assert ALIGN_WIDTH_MATCH == (0.67, 1.5)
    assert ALIGN_FACTOR_BAND == (0.8, 1.25)


def test_line_carries_a_centroid_error():
    assert math.isnan(Line(10.0, 2.0).centroid_err)
    assert Line(10.0, 2.0, 0, 0.1).centroid_err == 0.1


def test_runaway_reference_is_refused():
    # Found as one peak at 1000 (found FWHM ~25); the single fit is pulled
    # ~17 channels (0.7 found FWHM) towards the bump.
    data = _line_on_broad_bump(40.0, 30.0, 1.0)
    with pytest.raises(AlignError, match="fit does not describe the peak"):
        find_line(data, None, 1000.0)


def test_too_wide_fit_is_refused():
    # Found FWHM ~27; the fit comes back ~2.4x as wide, 0.44 FWHM away.
    data = _line_on_broad_bump(80.0, 20.0, 2.0)
    with pytest.raises(AlignError, match="fit does not describe the peak"):
        find_line(data, None, 1000.0)


def test_find_line_gives_the_centroid_error():
    x = np.arange(2000.0)
    data = np.random.default_rng(1).poisson(20.0 + _gauss(x, 1000.3, 7.0, 20000.0))
    line = find_line(data.astype(float), None, 1000.0)
    assert 0.0 < line.centroid_err < 0.2


def test_narrow_hpge_lines_are_not_refused():
    # peak_search finds a line of true FWHM 2 channels at ~5 (its smoothing
    # sets the width), so the fit is 0.4x the found FWHM and still right.
    x = np.arange(2000.0)
    data = np.random.default_rng(2).poisson(20.0 + _gauss(x, 1000.3, 2.0, 20000.0))
    line = find_line(data.astype(float), None, 1000.0)
    assert abs(line.centroid - 1000.3) < 0.1


def test_real_labr_2858_is_skipped_or_flagged():
    path = _labr_path()
    if path is None:
        pytest.skip("LaBr Eu-152 spectrum not present")
    with pytest.raises(AlignError):
        find_line(_load(path), None, 2858)


# The strongest 10 found peaks of each spectrum that find_line accepted in
# 7.4.2, by found channel. In 7.4.3 they all still align, except the LaBr
# 2858 bump: its fit was 0.75 found FWHM off and 2.6x as wide (audit A1).
_ALIGNED_IN_742 = {
    "eu.spe": [195, 392, 551, 658, 711, 1246, 1543, 1738, 1779, 2253],
    "226Ra.n42": [524, 681, 831, 991, 1717, 2166, 3159, 3491, 4976],
    "demo.spk": [388, 669, 724, 738, 910, 931, 1021, 1261, 1522, 1826],
    "labr": [163, 526, 1059, 1490, 1927, 2858, 9768],
}
_NOW_REFUSED = {"labr": {2858: "fit 0.75 found FWHM off and 2.6x as wide"}}


@pytest.mark.parametrize("name", sorted(_ALIGNED_IN_742))
def test_good_lines_still_align(name):
    import peak_search
    path = _labr_path() if name == "labr" else os.path.join(ROOT, name)
    if path is None or not os.path.exists(path):
        pytest.skip(f"{name} not present")
    data = _load(path)
    strongest = sorted(peak_search.search(data), key=lambda p: -data[int(p.channel)])[:10]
    aligned = []
    for p in strongest:
        try:
            find_line(data, None, p.channel)
        except AlignError:
            continue
        aligned.append(round(p.channel))
    refused = _NOW_REFUSED.get(name, {})
    assert sorted(aligned) == sorted(c for c in _ALIGNED_IN_742[name] if c not in refused)


def test_gain_factor_with_error():
    g, err = gain_factor_with_error(1000.0, 0.1, 980.0, 0.2)
    assert g == pytest.approx(1000.0 / 980.0)
    assert err == pytest.approx(g * math.hypot(0.1 / 1000.0, 0.2 / 980.0))
    g, err = gain_factor_with_error(1000.0, float("nan"), 980.0, 0.2)
    assert g == pytest.approx(1000.0 / 980.0)
    assert math.isnan(err)
    with pytest.raises(AlignError):
        gain_factor_with_error(1000.0, 0.1, 0.0, 0.1)


# --- the window path ---------------------------------------------------------

def _counts(lines, seed, n=2000, background=20.0, sigma=3.0):
    x = np.arange(n, dtype=float)
    mean = np.full(n, background)
    for centroid, area, *s in lines:
        sg = s[0] if s else sigma
        mean += area / (sg * np.sqrt(2 * np.pi)) * np.exp(-0.5 * ((x - centroid) / sg) ** 2)
    return np.random.default_rng(seed).poisson(mean).astype(np.int64)


def _add(main_window, name, data, active=False):
    path = os.path.join(tempfile.mkdtemp(), name)
    spectrum = LoadedSpectrum(path, data, "#1f77b4")
    spectrum.active = active
    main_window.spectra.append(spectrum)
    main_window._plot_data()
    return spectrum


def _message(main_window):
    return main_window.statusBar().currentMessage()


def test_factor_out_of_band_skipped(qapp):
    main_window = MainWindow()
    _add(main_window, "active.txt", _counts([(700.0, 20000)], seed=1), active=True)
    # The same spectrum stretched by 1.4: its line is at 980.
    base = _counts([(700.0, 20000)], seed=2).astype(float)
    stretched = stretch(base, None, None, 1.4)[0]
    other = _add(main_window, "stretched.txt", stretched)
    before = other.data.copy()
    main_window.fit_controller.state.fit_region = (600.0, 1100.0)
    main_window.align_action.trigger()
    message = _message(main_window)
    assert "Skipped" in message
    assert re.search(r"stretched\.txt \([^)]*factor", message), message
    assert np.array_equal(other.data, before)
    assert main_window._alignment_undo == []


def test_width_mismatch_skipped(qapp):
    main_window = MainWindow()
    _add(main_window, "active.txt", _counts([(500.0, 20000, 3.0)], seed=1), active=True)
    # Same place, but twice as wide: not the same line on the same detector.
    other = _add(main_window, "wide.txt", _counts([(495.0, 20000, 6.0)], seed=2))
    before = other.data.copy()
    main_window.fit_controller.state.pending_fit_click = 500.0
    main_window.align_action.trigger()
    message = _message(main_window)
    assert "Skipped" in message
    assert re.search(r"wide\.txt \([^)]*width", message), message
    assert np.array_equal(other.data, before)


def test_message_shows_factor_error(qapp):
    main_window = MainWindow()
    _add(main_window, "active.txt", _counts([(500.0, 10000), (1000.0, 10000)], seed=1),
         active=True)
    _add(main_window, "other.txt", _counts([(490.0, 10000), (980.0, 10000)], seed=2))
    main_window.fit_controller.state.pending_fit_click = 500.0
    main_window.align_action.trigger()
    message = _message(main_window)
    assert re.search(r"other\.txt x1\.0\d+\(\d+\)", message), message
