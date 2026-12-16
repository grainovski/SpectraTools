"""Audit 7.4.2, findings of the final whole-change review: the per-channel
variance floor of an efficiency-corrected copy, the floor of a sum, what a
save and a refused Add/Subtract say about the channel scale, the UTF-8 BOM
of a text spectrum."""
import os

import numpy as np
import pytest
from PySide6.QtWidgets import QMessageBox

import auto_calibrate
import fit_persist
import gain_match
import peak_search
from calibration import Calibration
from channel_axis import ChannelAxis, axis_of
from efficiency_apply import apply_efficiency
from main_window import MainWindow
from peak_fit import FitError, fit_peaks, integrate_region, integration_background
from spectrum import LoadedSpectrum

KEV = Calibration(kind="linear", a=100.0, b=0.5)     # nothing below 50 keV
LEFT, RIGHT, FIT = (470.0, 490.0), (534.0, 554.0), (495.0, 529.0)


class _Curve:
    """eff(E) = scale * (E/500)**power, as a fitted efficiency is asked."""
    model = "krf"

    def __init__(self, scale=1.0, power=0.0):
        self.scale, self.power = scale, power

    def curve(self, energies, model=None):
        energies = np.asarray(energies, dtype=float)
        return self.scale * (energies / 500.0) ** self.power


def _sparse(seed=3, bg=0.3, n=1024, centres=(512.0,), area=600.0, sigma=3.0):
    x = np.arange(n, dtype=float)
    mean = np.full(n, float(bg))
    for c in centres:
        mean += area / (sigma * np.sqrt(2 * np.pi)) * np.exp(-0.5 * ((x - c) / sigma) ** 2)
    return np.random.default_rng(seed).poisson(mean).astype(np.int64)


def _x(y):
    return np.arange(len(y), dtype=float)


def _fit(y, **kw):
    return fit_peaks(_x(y), y, LEFT, RIGHT, FIT, [512.0], **kw)


@pytest.fixture
def boxes(monkeypatch):
    seen = []
    for kind in ("information", "warning"):
        monkeypatch.setattr(QMessageBox, kind,
                            staticmethod(lambda _p, title, text, *a, **k: seen.append(text)))
    return seen


def _window(*arrays, calibration=KEV, folder=""):
    window = MainWindow()
    for i, data in enumerate(arrays):
        window.spectra.append(LoadedSpectrum(os.path.join(folder, f"s{i}.txt"), data, "#000000"))
    window.spectra[0].active = True
    window._apply_calibration_change(calibration, True)
    return window


def _corrected(window, scale=0.1, power=0.0, source=0):
    window.apply_efficiency(window.spectra[source], _Curve(scale, power))
    return window.spectra[-1]


def _spectrum_fit(s, **kw):
    return _fit(s.data, variance=s.variance, variance_floor=s.variance_floor, **kw)


def _same_fit(got, raw, unit, rel=1e-9):
    a, b = got.peaks[0], raw.peaks[0]
    assert got.reduced_chi2 == pytest.approx(raw.reduced_chi2, rel=rel)
    assert a.area == pytest.approx(b.area * unit, rel=rel)
    assert a.area_err / a.area == pytest.approx(b.area_err / b.area, rel=rel)


# ------------------------------------------------ 3: one floor per channel


@pytest.mark.parametrize("eff", [0.1, 0.01])
def test_efficiency_copy_fits_like_the_raw_spectrum(qapp, boxes, eff):
    n = _sparse()
    raw = _fit(n)
    window = _window(n)
    copy = _corrected(window, eff)
    assert np.allclose(copy.variance_floor, 1.0 / eff ** 2, rtol=1e-12)
    assert len(copy.variance_floor) == len(n)
    _same_fit(_spectrum_fit(copy), raw, 1.0 / eff)


def test_the_floor_follows_the_efficiency_and_the_source_floor():
    n = _sparse()
    curve = _Curve(0.2, -0.9)
    eff = curve.curve(KEV.apply(_x(n)))
    out = apply_efficiency(n, KEV, curve, variance_floor=4.0)
    np.testing.assert_allclose(out.variance_floor, 4.0 / eff ** 2, rtol=1e-12)
    # A source that already has one floor per channel keeps its shape.
    again = apply_efficiency(out.counts, KEV, curve, variance=out.variance,
                             variance_floor=out.variance_floor)
    np.testing.assert_allclose(again.variance_floor, 4.0 / eff ** 4, rtol=1e-12)


def test_zeroed_channels_have_no_floor_and_take_no_part():
    """Below 50 keV (and where the curve is unusable) counts, variance and
    floor are all zero: nothing was measured there, so a fit, an
    integration or the search must neither divide by that zero nor read
    the zeros as measured background."""
    cal = Calibration(kind="linear", a=0.0, b=0.1)     # 50 keV is channel 500
    n = _sparse(bg=20.0, centres=(512.0,), area=5000.0)
    out = apply_efficiency(n, cal, _Curve(0.1))
    assert np.all(out.variance_floor[:500] == 0.0)
    assert np.all(out.variance_floor[500:] > 0.0)
    kw = dict(variance=out.variance, variance_floor=out.variance_floor)
    x = _x(n)
    # Fit region from 495: channels 495-499 hold nothing.
    with np.errstate(divide="raise", invalid="raise"):
        fit = fit_peaks(x, out.counts, (500.0, 503.0), RIGHT, FIT, [512.0], **kw)
    direct = fit_peaks(x, out.counts, (500.0, 503.0), RIGHT, (500.0, 529.0), [512.0], **kw)
    assert fit.peaks[0].area == pytest.approx(direct.peaks[0].area, rel=1e-6)
    assert fit.reduced_chi2 == pytest.approx(direct.reduced_chi2, rel=1e-6)
    # A background region reaching below 500 is read from what is above it.
    a = integrate_region(x, out.counts, (480.0, 503.0), RIGHT, FIT, **kw)
    b = integrate_region(x, out.counts, (500.0, 503.0), RIGHT, (500.0, 529.0), **kw)
    assert a.net_area == pytest.approx(b.net_area, rel=1e-9)
    with pytest.raises(FitError):
        fit_peaks(x, out.counts, (470.0, 490.0), RIGHT, FIT, [512.0], **kw)
    with pytest.raises(FitError):
        integration_background(x, out.counts, (400.0, 410.0), (420.0, 430.0), **kw)
    found = peak_search.search(out.counts, variance=out.variance,
                               variance_floor=out.variance_floor)
    assert found and all(np.isfinite(p.significance) and p.channel >= 500 for p in found)


def test_the_background_preview_is_the_line_the_fit_subtracts(qapp, boxes):
    """Ctrl+B over a background region that reaches into zeroed channels."""
    cal = Calibration(kind="linear", a=0.0, b=0.1)     # 50 keV is channel 500
    window = _window(_sparse(bg=20.0, area=5000.0), calibration=cal)
    copy = _corrected(window, 0.1)
    window._calibration_active = False
    state = window.fit_controller.state
    state.bg_regions, state.fit_region = [(490.0, 503.0), RIGHT], (505.0, 529.0)
    state.peak_positions = [512.0]
    window.fit_controller.toggle_background_preview()
    line = window.fit_controller._progress_artists[-1]
    fit = fit_peaks(_x(copy.data), copy.data, (490.0, 503.0), RIGHT, (505.0, 529.0), [512.0],
                    variance=copy.variance, variance_floor=copy.variance_floor)
    assert list(line.get_ydata()) == pytest.approx(
        [fit.background_slope * x + fit.background_intercept for x in (490.0, 554.0)])


def test_a_floor_of_the_wrong_length_is_a_fit_error():
    n = _sparse().astype(float)
    with pytest.raises(FitError):
        _fit(n, variance=n, variance_floor=np.ones(10))


def test_an_array_of_ones_is_the_scalar_one():
    n = _sparse().astype(float)
    ones = np.ones(len(n))
    _same_fit(_fit(n, variance=n, variance_floor=ones),
              _fit(n, variance=n, variance_floor=1.0), 1.0, rel=1e-15)
    a = integrate_region(_x(n), n, LEFT, RIGHT, FIT, variance=n, variance_floor=ones)
    b = integrate_region(_x(n), n, LEFT, RIGHT, FIT, variance=n, variance_floor=1.0)
    assert (a.net_area, a.net_area_err) == (b.net_area, b.net_area_err)


@pytest.mark.parametrize("compression", [1, 4])
def test_search_of_a_constant_efficiency_copy_is_the_raw_search(compression):
    n = _sparse(centres=(300.0, 512.0, 800.0))
    eff = 0.01
    out = apply_efficiency(n, KEV, _Curve(eff))
    raw = peak_search.search_compressed(n.astype(float), compression)
    got = peak_search.search_compressed(out.counts, compression, variance=out.variance,
                                        variance_floor=out.variance_floor)
    assert raw and [p.channel for p in got] == [p.channel for p in raw]
    assert [p.significance for p in got] == pytest.approx([p.significance for p in raw], rel=1e-6)


@pytest.mark.parametrize("scale", [1.0, 0.01])
def test_energy_dependent_efficiency_gives_no_flood_of_peaks(qapp, boxes, scale):
    centres = (600.0, 1200.0, 1800.0, 2400.0, 3000.0, 3500.0)
    n = _sparse(n=4096, centres=centres)
    window = _window(n)
    copy = _corrected(window, scale, -0.9)
    got = peak_search.search(copy.data, variance=copy.variance,
                             variance_floor=copy.variance_floor)
    raw = peak_search.search(n)
    assert len(raw) == len(got) == 6
    flood = peak_search.search(copy.data, variance=copy.variance, variance_floor=1.0)
    if scale == 0.01:
        assert len(flood) > 100           # the old inherited floor (control)


def test_every_route_takes_the_array(qapp, boxes):
    """auto_calibrate (search, cache, fits), gain_match's compression,
    Integration, its preview line, the saved-fit refit."""
    n = _sparse(centres=(300.0, 512.0, 800.0), area=3000.0)
    eff = 0.1
    copy = _corrected(_window(n), eff)
    kw = dict(variance=copy.variance, variance_floor=copy.variance_floor)
    x = _x(n)

    found, factor = auto_calibrate.find_candidates(copy.data, **kw)
    raw_found, raw_factor = auto_calibrate.find_candidates(n)
    assert factor == raw_factor == gain_match.best_compression(copy.data, **kw)
    assert [p.channel for p in found] == [p.channel for p in raw_found]

    cache = auto_calibrate.CandidateCache()
    first = cache.get(copy.data, **kw)
    assert cache.get(copy.data.copy(), variance=copy.variance.copy(),
                     variance_floor=copy.variance_floor.copy()) is first
    other = copy.variance_floor.copy()
    other[5] *= 2.0
    assert cache.get(copy.data, variance=copy.variance, variance_floor=other) is not first

    raw = integrate_region(x, n, LEFT, RIGHT, FIT)
    got = integrate_region(x, copy.data, LEFT, RIGHT, FIT, **kw)
    assert got.net_area == pytest.approx(raw.net_area / eff, rel=1e-9)
    assert got.net_area_err == pytest.approx(raw.net_area_err / eff, rel=1e-9)
    raw_line = integration_background(x, n, LEFT, RIGHT)
    got_line = integration_background(x, copy.data, LEFT, RIGHT, **kw)
    assert np.multiply(got_line, eff) == pytest.approx(raw_line, rel=1e-9)

    raw_fit = _fit(n)
    _same_fit(fit_persist.refit(raw_fit, x, copy.data, copy.variance,
                                variance_floor=copy.variance_floor),
              fit_persist.refit(raw_fit, x, n), 1.0 / eff)


def test_through_the_menu_the_dialog_and_the_fit_button(qapp, boxes):
    """Operations > Show Efficiency..., Apply, marks, Fit: the copy of
    a sparse spectrum fits as its raw counts do."""
    from efficiency import EfficiencyResult, fit_efficiency, run_monte_carlo

    data = np.loadtxt(os.path.join(os.path.dirname(__file__), "fixtures", "caleneff",
                                   "demo1.txt"), ndmin=2)
    energy, intensity, intensity_err = data[:, 4], data[:, 5], data[:, 6]
    fit = fit_efficiency(energy, data[:, 2], data[:, 3], intensity, intensity_err)
    result = EfficiencyResult(
        fit=fit, mc=run_monte_carlo(fit, data[:, 2], data[:, 3], intensity, intensity_err,
                                    iterations=50),
        model="krf", calibration=KEV)

    n = _sparse()
    window = _window(n)
    window.set_efficiency(result)
    window.show_efficiency_action.trigger()
    window._efficiency_dialog.apply_button.click()
    copy = window.spectra[-1]
    assert copy.active and len(window.spectra) == 2
    eff = result.curve(KEV.apply(_x(n)))
    np.testing.assert_allclose(copy.variance_floor, 1.0 / eff ** 2, rtol=1e-12)

    state = window.fit_controller.state
    state.bg_regions = [LEFT, RIGHT]
    state.fit_region = FIT
    state.peak_positions = [512.0]
    window.fit_button.setEnabled(True)      # as the marking clicks do
    window.fit_button.trigger()
    raw = _fit(n)
    got = copy.fits[-1]
    assert got.reduced_chi2 == pytest.approx(raw.reduced_chi2, rel=0.02)
    assert got.peaks[0].area * eff[512] == pytest.approx(raw.peaks[0].area, rel=0.02)
    assert got.peaks[0].area_err * eff[512] == pytest.approx(raw.peaks[0].area_err, rel=0.02)
    window._efficiency_dialog.close()


def test_multiply_and_normalize_scale_every_channels_floor(qapp, boxes):
    n = _sparse()
    raw = _fit(n)
    window = _window(n)
    copy = _corrected(window, 0.1)
    window._apply_multiply(copy, 0.5)
    assert np.allclose(copy.variance_floor, 25.0, rtol=1e-12)
    _same_fit(_spectrum_fit(copy), raw, 5.0)
    # Normalize: the raw spectrum is scaled up to the copy.
    window.fit_controller.state.fit_region = FIT
    window._normalize_spectra()
    source = window.spectra[0]
    assert source.variance_floor == pytest.approx(25.0)
    _same_fit(_spectrum_fit(source), raw, 5.0)


def test_rebin_takes_the_mean_floor_of_the_channels_it_sums(qapp, boxes):
    n = _sparse(n=1026)                  # not a multiple of 4: a short last bin
    raw_window = _window(n)
    window = _window(n)
    copy = _corrected(window, 0.1)
    raw_window._apply_rebin(raw_window.spectra[0], 4)
    window._apply_rebin(copy, 4)
    assert np.allclose(copy.variance_floor, 100.0, rtol=1e-12)
    assert len(copy.variance_floor) == len(copy.data) == 257
    marks = ((115.0, 122.0), (134.0, 140.0), (123.0, 133.0), [127.6])
    x = _x(copy.data)
    _same_fit(fit_peaks(x, copy.data, *marks, variance=copy.variance,
                        variance_floor=copy.variance_floor),
              fit_peaks(x, raw_window.spectra[0].data, *marks), 10.0)


def test_align_and_undo_carry_the_floor(qapp, boxes):
    def run(corrected):
        window = _window(_sparse(1, 5.0, centres=(512.0,), area=5000.0),
                         _sparse(2, 5.0, centres=(506.0,), area=5000.0))
        if corrected:
            target = _corrected(window, 0.1, source=1)
            window.spectra[1].visible = False
        else:
            target = window.spectra[1]
        for s in window.spectra:
            s.active = s is window.spectra[0]
        before = target.data, target.variance, target.variance_floor
        window.fit_controller.state.fit_region = (490.0, 530.0)
        window._align_spectra()
        assert target.data is not before[0]
        return window, target, before

    _w, raw, _b = run(False)
    window, copy, before = run(True)
    assert raw.variance_floor == 1.0
    assert len(copy.variance_floor) == len(copy.data)
    assert np.allclose(copy.variance_floor, 100.0, rtol=1e-9)
    _same_fit(_spectrum_fit(copy), _spectrum_fit(raw), 10.0, rel=1e-6)
    window._undo_alignment()
    assert all(a is b for a, b in zip(
        (copy.data, copy.variance, copy.variance_floor), before))


def test_align_moves_an_uneven_floor_with_the_counts():
    from spectrum_align import stretch, stretched_floor

    floor = np.linspace(1.0, 50.0, 1000)
    for g in (0.9, 1.01, 1.2):
        moved = stretched_floor(floor, None, g)
        j = np.arange(1000.0)
        inside = (j / g < 998.0) & (j > 1)
        np.testing.assert_allclose(moved[inside], np.interp(j / g, j, floor)[inside], rtol=2e-2)
        assert np.all(moved > 0.0)       # also past the stretched end
        assert len(moved) == len(stretch(floor, floor, None, g)[0])
    assert stretched_floor(3.0, None, 1.1) == 3.0


# ------------------------------------------------ 4: the floor of a sum


@pytest.mark.parametrize("op", ["add", "subtract"])
def test_the_sum_takes_the_larger_floor(qapp, boxes, op):
    n = _sparse()
    window = _window(n, _sparse(4))
    a, b = window.spectra
    window._apply_multiply(a, 0.01)
    window._combine(op, a, b, 1.0)
    assert window.spectra[-1].variance_floor == pytest.approx(1.0)
    window._combine(op, a, b, 0.001)
    assert window.spectra[-1].variance_floor == pytest.approx(1e-4)
    window._combine(op, b, a, 1.0)
    assert window.spectra[-1].variance_floor == 1.0
    window._combine(op, b, b, 3.0)
    assert window.spectra[-1].variance_floor == 9.0


def test_adding_to_an_efficiency_copy_is_elementwise(qapp, boxes):
    n = _sparse()
    window = _window(n)
    copy = _corrected(window, 1.0, 2.0)          # eff crosses 1 at 500 keV
    copy_floor = np.array(copy.variance_floor)
    assert copy_floor.min() < 1.0 < copy_floor.max()
    raw = window.spectra[0]
    for pair in ((copy, raw), (raw, copy)):
        window._combine("add", *pair, 1.0)
        np.testing.assert_allclose(window.spectra[-1].variance_floor,
                                   np.maximum(copy_floor, 1.0))
    _spectrum_fit(window.spectra[-1])


# ------------------------------------------------ 1: saving loses the scale


@pytest.mark.parametrize("extension", [".spe", ".spk", ".txt"])
def test_saving_a_rebinned_spectrum_says_the_scale_is_not_kept(qapp, boxes, tmp_path, extension):
    window = _window(_sparse(n=16384, centres=(8000.0,)))
    s = window.spectra[0]
    window._apply_rebin(s, 4)
    path = str(tmp_path / f"out{extension}")
    window._write_spectrum(s, path, "")
    assert len(boxes) == 1
    text = boxes[0]
    for part in ("one count per bin", "one channel per bin", "bin 0 is channel 1.5",
                 "4 channels wide", "calibration"):
        assert part in text
    assert "uncertainties" not in text
    assert "in use" not in text          # there may be no calibration at all
    # What it says is true.
    again, error, _cal = window._try_load_spectrum(path)
    assert not error and axis_of(again) is None and len(again.data) == 4096
    assert int(np.argmax(again.data)) == int(np.argmax(s.data))


def test_the_menu_save_says_it_too_and_with_a_variance_in_one_message(
        qapp, boxes, tmp_path, monkeypatch):
    window = _window(_sparse())
    s = window.spectra[0]
    window._apply_multiply(s, 2.0)
    window._apply_rebin(s, 2)
    monkeypatch.setattr("main_window.QFileDialog.getSaveFileName",
                        lambda *a, **k: (str(tmp_path / "m.spe"), "SPE files (*.spe)"))
    window.save_spectrum_action.setEnabled(True)
    window.save_spectrum_action.trigger()
    assert len(boxes) == 1
    assert "Saved counts only" in boxes[0] and "2 channels wide" in boxes[0]


def test_a_plain_axis_is_not_worth_a_message(qapp, boxes, tmp_path):
    window = _window(_sparse())
    s = window.spectra[0]
    window._write_spectrum(s, str(tmp_path / "a.spe"), "")
    s.axis = ChannelAxis(0.0, 1.0)
    window._write_spectrum(s, str(tmp_path / "b.spe"), "")
    assert boxes == []


# ------------------------------------------------ 2: Add/Subtract refused


def _rebinned_and_native():
    """A 16k run and a 4k run of one detector, the first rebinned x4."""
    window = _window(_sparse(n=16384, centres=(8000.0,), sigma=12.0),
                     _sparse(7, n=4096, centres=(2000.0,)))
    window._apply_rebin(window.spectra[0], 4)
    return window, *window.spectra


def test_the_refusal_says_why_and_how_to_go_on(qapp, boxes):
    window, a, b = _rebinned_and_native()
    window._apply_subtract(a, b, 1.0)
    assert len(window.spectra) == 2
    for part in ("binned differently", "4 channels wide", "one channel per bin",
                 "no channel scale", "same factor", "Save Spectrum"):
        assert part in boxes[-1], part


def test_way_out_one_rebin_the_full_resolution_run(qapp, boxes):
    window, a, _b = _rebinned_and_native()
    full = LoadedSpectrum("full.txt", _sparse(9, n=16384, centres=(8000.0,)), "#000000")
    window.spectra.append(full)
    window._apply_rebin(full, 4)
    window._apply_subtract(a, full, 1.0)
    assert boxes == [] and len(window.spectra) == 4
    np.testing.assert_allclose(window.spectra[-1].data, a.data - full.data)
    assert window.spectra[-1].axis == a.axis


def test_way_out_two_save_the_rebinned_spectrum_and_open_the_file(qapp, boxes, tmp_path):
    window, a, b = _rebinned_and_native()
    path = str(tmp_path / "x4.spe")
    window._write_spectrum(a, path, "")
    window._load_files([path])
    reopened = window.spectra[-1]
    boxes.clear()
    count = len(window.spectra)
    window._apply_subtract(reopened, b, 1.0)
    assert boxes == [] and len(window.spectra) == count + 1
    np.testing.assert_allclose(window.spectra[-1].data, np.asarray(a.data) - b.data)


# ------------------------------------------------ 5: the BOM


def test_a_bom_does_not_lose_the_first_count(tmp_path):
    from histogram_io import load_histogram_with_notes

    path = tmp_path / "bom.txt"
    path.write_bytes("7\r\n8\r\n9\r\n".encode("utf-8-sig"))
    data, skipped = load_histogram_with_notes(str(path))
    assert list(data[:4]) == [7, 8, 9, 0] and skipped == 0
    path.write_bytes("#: header\n7\n8\n".encode("utf-8-sig"))
    data, skipped = load_histogram_with_notes(str(path))
    assert list(data[:3]) == [7, 8, 0] and skipped == 0


# ------------------------------------------------ re-review: automatic windows

FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures")


def _auto_spectrum(name):
    if name == "synthetic":
        n = 4096
        x = np.arange(n, dtype=float)
        slope = 400.0 * np.exp(-x / 1500.0) + 60.0 * (x < 1500)      # a step too
        rng = np.random.default_rng(11)
        for c in (300, 420, 700, 1000, 1400, 1560, 1900, 2300, 2360, 2800, 3300, 3700):
            s = 2.0 + c / 2000.0
            slope += rng.uniform(300, 9000) / (s * 2.5066) * np.exp(-0.5 * ((x - c) / s) ** 2)
        return rng.poisson(slope).astype(float)
    from spectrum_files import load_spectrum_file
    return np.asarray(load_spectrum_file(os.path.join(FIXTURES, name))[0], dtype=float)


def _auto_fits(counts, found, variance=None, floor=1.0):
    """{channel: (windows, area, area error)} of every automatic fit."""
    x, out = _x(counts), {}
    for p in found:
        markers = peak_search.regions(p, counts, found, variance, floor)
        result, _reason = peak_search.fit_one(x, counts, p, found, variance, floor)
        one = result.peaks[0] if result is not None and result.peaks else None
        out[p.channel] = (markers, one and one.area, one and one.area_err)
    return out


def _compare(raw, copy, unit):
    """(peaks, windows moved, largest area difference in raw sigma);
    `unit(channel)` is what one count of the copy is worth."""
    assert raw.keys() == copy.keys()
    moved, pulls = 0, []
    for channel, (markers, area, err) in raw.items():
        other, area2, _err2 = copy[channel]
        moved += markers != other
        assert (area is None) == (area2 is None)
        if area is not None and np.isfinite(err) and err > 0:
            pulls.append(abs(area2 / unit(channel) - area) / err)
    return len(raw), moved, max(pulls)


@pytest.mark.parametrize("name", ["synthetic", "eu.spe"])
@pytest.mark.parametrize("factor", [0.01, 10.0])
def test_automatic_windows_and_areas_do_not_depend_on_the_scale(name, factor):
    from spectrum_operations import scaled_floor, scaled_variance

    n = _auto_spectrum(name)
    found = peak_search.search(n)
    raw = _auto_fits(n, found)
    copy = _auto_fits(n * factor, found, scaled_variance(None, factor, n),
                      scaled_floor(1.0, factor))
    peaks, moved, worst = _compare(raw, copy, lambda _c: factor)
    assert peaks >= 10 and moved == 0
    assert worst < 1e-3


@pytest.mark.parametrize("name,typical,largest", [("synthetic", 0.05, 0.2),
                                                  ("eu.spe", 0.1, 1.0)])
def test_automatic_areas_of_an_efficiency_copy_stay_close(name, typical, largest):
    """The same windows as on the raw spectrum, and areas within a small
    part of a sigma. Not exactly equal: the efficiency varies across each
    window. Measured with eff = 0.01 (E/500)^-0.9 at 0.5 keV/channel, in
    raw sigma, median and largest: 0.012 and 0.07 synthetic (12 peaks),
    0.026 and 0.27 on eu.spe (17 peaks). Only fits that describe the raw data (reduced chi2 < 2) are compared; a doublet
    or a runaway fitted as one peak has no definite area to preserve."""
    n = _auto_spectrum(name)
    cal, curve = Calibration(kind="linear", a=100.0, b=0.5), _Curve(0.01, -0.9)
    out = apply_efficiency(n, cal, curve)
    eff = curve.curve(cal.apply(_x(n)))
    kw = (out.variance, out.variance_floor)
    found = peak_search.search(n)
    pulls = []
    for p in peak_search.reject_broad(found)[0]:
        assert (peak_search.regions(p, n, found)
                == peak_search.regions(p, out.counts, found, *kw))
        raw, _reason = peak_search.fit_one(_x(n), n, p, found, None)
        got, _reason = peak_search.fit_one(_x(n), out.counts, p, found, *kw)
        if raw is None or raw.reduced_chi2 >= 2.0:
            continue
        a, b = raw.peaks[0], got.peaks[0]
        pulls.append(abs(b.area * eff[int(p.channel)] - a.area) / a.area_err)
    assert len(pulls) >= 10
    assert np.median(pulls) < typical and max(pulls) < largest


def test_the_caleneff_refit_and_align_choose_the_raw_windows(monkeypatch):
    from types import SimpleNamespace

    from spectrum_align import find_line
    from spectrum_operations import scaled_floor, scaled_variance

    n = _auto_spectrum("eu.spe")
    f = 10.0
    kw = dict(variance=scaled_variance(None, f, n), variance_floor=scaled_floor(1.0, f))
    cal = Calibration(kind="linear", a=0.0, b=1.0)
    strong = sorted(peak_search.reject_broad(peak_search.search(n))[0],
                    key=lambda p: -p.prominence)[:15]
    lines = [SimpleNamespace(energy=p.channel, intensity=1.0) for p in strong]
    x = _x(n)
    a = auto_calibrate.refit_source_lines(x, n, lines, cal).results
    b = auto_calibrate.refit_source_lines(x, n * f, lines, cal, **kw).results
    assert len(a) == len(b) >= 10
    for one, two in zip(a, b):
        assert (one.left_bg_region, one.right_bg_region) == (
            two.left_bg_region, two.right_bg_region)
    for p in strong[:8]:
        assert find_line(n * f, kw["variance"], p.channel,
                         variance_floor=kw["variance_floor"]).centroid == pytest.approx(
            find_line(n, None, p.channel).centroid, abs=1e-5)


def test_an_automatic_window_steps_over_zeroed_channels():
    n = _sparse(bg=20.0, area=5000.0)
    peak = max(peak_search.search(n), key=lambda p: p.prominence)
    out = apply_efficiency(n, KEV, _Curve(0.1))
    plain = peak_search.background_window(out.counts, peak, -1, [peak],
                                          out.variance, out.variance_floor)
    counts, variance, floor = out.counts.copy(), out.variance.copy(), out.variance_floor.copy()
    middle = int(round(0.5 * (plain[0] + plain[1])))
    for array in (counts, variance, floor):
        array[middle] = 0.0
    lo, hi = peak_search.background_window(counts, peak, -1, [peak], variance, floor)
    assert hi < middle
    floor[:middle] = 0.0
    assert peak_search.background_window(counts, peak, -1, [peak], variance, floor) is None


# ------------------------------------- re-review: regions in zeroed channels


def test_fit_integration_and_previews_refuse_a_zeroed_background_region_alike():
    cal = Calibration(kind="linear", a=0.0, b=0.1)      # 50 keV is channel 500
    out = apply_efficiency(_sparse(bg=20.0, area=5000.0), cal, _Curve(0.1))
    kw = dict(variance=out.variance, variance_floor=out.variance_floor)
    x, y, zeroed, also = _x(out.counts), out.counts, (440.0, 450.0), (470.0, 490.0)
    said = []
    for call in (lambda: fit_peaks(x, y, zeroed, RIGHT, (502.0, 529.0), [512.0], **kw),
                 lambda: integrate_region(x, y, zeroed, RIGHT, (502.0, 529.0), **kw),
                 lambda: integrate_region(x, y, zeroed, also, (502.0, 529.0), **kw),
                 lambda: integration_background(x, y, zeroed, RIGHT, **kw)):
        with pytest.raises(FitError) as caught:
            call()
        said.append(str(caught.value))
    assert len(set(said)) == 1
    assert "(440.0, 450.0)" in said[0] and "efficiency correction" in said[0]
    assert "50 keV" in said[0]
    # A region with nothing in it at all is still just that.
    with pytest.raises(FitError, match="contains no data"):
        fit_peaks(x, y, (-50.0, -40.0), RIGHT, (502.0, 529.0), [512.0], **kw)
    with pytest.raises(FitError, match="Fit region.*efficiency correction"):
        integrate_region(x, y, None, None, (400.0, 450.0), **kw)
    integrate_region(x, y, None, None, (502.0, 529.0), **kw)      # no background: allowed


def test_a_bin_made_partly_of_zeroed_channels_is_unusable():
    from spectrum_align import stretched_floor
    from spectrum_operations import rebinned_floor

    floor = np.array([0.0] * 6 + [4.0] * 6)
    np.testing.assert_array_equal(rebinned_floor(floor, 4), [0.0, 0.0, 4.0])
    np.testing.assert_array_equal(peak_search.compressed_floor(floor, 4), [0.0, 0.0, 4.0])
    moved = stretched_floor(np.array([0.0] * 100 + [4.0] * 100), None, 1.005)
    # Old channel 99 reaches to 99.5*1.005 = 99.9975, inside new bin 100.
    assert np.all(moved[:101] == 0.0) and np.allclose(moved[101:], 4.0)


def test_multiply_leaves_relative_fit_errors_alone_whatever_the_options():
    """What the Knowledge Database says of the default weights. A left tail
    the data does not call for is not determined, so the solver may stop at
    a slightly different one."""
    from spectrum_operations import scaled_floor, scaled_variance

    n = _sparse(bg=20.0, area=5000.0)
    for options in ({}, {"fit_background": True}, {"enable_left_tail": True},
                    {"enable_step": True}):
        raw = _fit(n, **options)
        for f in (0.01, 10.0):
            got = _fit(n * f, variance=scaled_variance(None, f, n),
                       variance_floor=scaled_floor(1.0, f), **options)
            a, b = got.peaks[0], raw.peaks[0]
            assert a.area_err / a.area == pytest.approx(
                b.area_err / b.area, rel=0.02 if "enable_left_tail" in options else 1e-3), options


# ------------------------------------------------ Help


def _plain(html):
    import re

    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", html)).replace("&sup2;", "²")


def test_help_says_what_the_program_does():
    import help_content

    howto = _plain(help_content.build_howto_html())
    # The clickable Contents list repeats every guide title before the guides
    # themselves; slice from the "Step-by-step guides" heading, not the list.
    howto = howto[howto.rindex("Step-by-step guides"):]
    kb = _plain(help_content.build_knowledge_database_html())
    saving = howto[howto.index("3. Saving a spectrum"):howto.index("4. Calibrating the energy")]
    rebin = howto[howto.index("5. Multiply, Rebin"):howto.index("6. Add and Subtract")]
    combine = howto[howto.index("6. Add and Subtract"):howto.index("7. Performing a fit")]
    assert "no channel scale" in saving and "one channel per bin" in saving
    assert "no channel scale" in rebin
    assert "the same channel scale" in combine and "same factor" in combine
    floor = kb[kb.index("A fit never lets a channel's variance"):]
    floor = floor[:floor.index("The practical effect")]
    assert "square of the efficiency" in floor and "larger of the two" in floor
    assert "a saved cut or rebinned spectrum reopens at one channel per bin" in kb
    align = kb[kb.index("Aligning spectra"):]
    assert "statistical only" in align and "narrower than about one bin" in align
