"""Audit 7.4.2, S1: the fit floors each channel's variance at ONE COUNT IN
THE SPECTRUM'S OWN UNITS, not at 1 raw count.

After Multiply or Normalize by f < 1 the variance is f**2 * N, below 1 in
most channels; a floor of 1 overwrote it, flattened the weights and
inflated the fit errors by up to 1/f. The spectrum now carries
`variance_floor` (f**2, either way) and every fit path passes it on.
"""
import os
import tempfile

import numpy as np
import pytest

import auto_calibrate
import fit_mode
import fit_persist
import peak_fit
import spectrum_align
from main_window import MainWindow
from peak_fit import fit_peaks
from spectrum import LoadedSpectrum
from spectrum_operations import scaled_floor, scaled_variance


def _poisson_peak(seed=1, area=5000.0, sigma=2.0, bg=20.0, n=1024, centre=512.0):
    x = np.arange(n, dtype=float)
    mean = bg + area / (sigma * np.sqrt(2 * np.pi)) * np.exp(-0.5 * ((x - centre) / sigma) ** 2)
    return np.random.default_rng(seed).poisson(mean).astype(np.int64)


_MARKS = dict(left_bg_region=(470.0, 490.0), right_bg_region=(534.0, 554.0),
              fit_region=(495.0, 529.0), peak_positions=[512.0])


def _fit(y, **kwargs):
    x = np.arange(len(y), dtype=float)
    return fit_peaks(x, y, _MARKS["left_bg_region"], _MARKS["right_bg_region"],
                     _MARKS["fit_region"], list(_MARKS["peak_positions"]), **kwargs)


def test_fit_errors_invariant_to_multiply():
    n = _poisson_peak()
    raw = _fit(n)
    f = 0.01
    scaled = _fit(n * f, variance=scaled_variance(None, f, n), variance_floor=1e-4)
    assert scaled.peaks[0].area_err == pytest.approx(f * raw.peaks[0].area_err, rel=1e-9)
    assert scaled.reduced_chi2 == pytest.approx(raw.reduced_chi2, rel=1e-9)
    assert scaled.peaks[0].position_err == pytest.approx(raw.peaks[0].position_err, rel=1e-9)


def test_fit_errors_invariant_to_multiply_up():
    """Scaling UP is exact too, now the floor is f**2 uncapped: on a x10
    spectrum one count is a variance of 100. A background of 0.5 leaves
    44 of the 85 marked channels empty, where the floor decides the
    weight; with a floor capped at 1 reduced chi2 came out 8.9x the raw
    one."""
    n = _poisson_peak(bg=0.5)
    raw = _fit(n)
    f = 10.0
    scaled = _fit(n * f, variance=scaled_variance(None, f, n),
                  variance_floor=scaled_floor(1, f))
    assert scaled_floor(1, f) == pytest.approx(100.0)
    assert scaled.peaks[0].area_err == pytest.approx(f * raw.peaks[0].area_err, rel=1e-9)
    assert scaled.reduced_chi2 == pytest.approx(raw.reduced_chi2, rel=1e-9)
    assert scaled.peaks[0].position_err == pytest.approx(raw.peaks[0].position_err, rel=1e-9)


def test_floor_default_is_bit_identical():
    n = _poisson_peak()
    default = _fit(n, variance=n.astype(float))
    explicit = _fit(n, variance=n.astype(float), variance_floor=1.0)
    assert default.peaks[0].area_err == explicit.peaks[0].area_err
    assert default.peaks[0].area == explicit.peaks[0].area
    assert default.reduced_chi2 == explicit.reduced_chi2


def test_scaled_floor_is_f_squared_both_ways():
    assert scaled_floor(1, 3) == pytest.approx(9.0)
    assert scaled_floor(1, 10) == pytest.approx(100.0)
    assert scaled_floor(1, 0.1) == pytest.approx(0.01)
    assert scaled_floor(scaled_floor(1, 0.01), 100) == pytest.approx(1.0)


def test_a_new_spectrum_has_a_floor_of_one():
    assert LoadedSpectrum("a.txt", np.zeros(4), "#000000").variance_floor == 1.0


def _add(main_window, name, data, active=False, variance=None):
    path = os.path.join(tempfile.mkdtemp(), name)
    spectrum = LoadedSpectrum(path, data, "#1f77b4", variance=variance)
    spectrum.active = active
    main_window.spectra.append(spectrum)
    main_window._plot_data()
    return spectrum


def test_multiply_sets_floor_on_spectrum(qapp):
    main_window = MainWindow()
    a = _add(main_window, "a.txt", _poisson_peak(), active=True)
    b = _add(main_window, "b.txt", _poisson_peak(seed=2))
    main_window._apply_multiply(a, 0.01)
    assert a.variance_floor == pytest.approx(1e-4)
    # Scaling up scales the floor up too: one count is now worth 9.
    main_window._apply_multiply(b, 3.0)
    assert b.variance_floor == pytest.approx(9.0)

    # A sum takes the larger of the two (final review of 7.4.3, 4).
    main_window._apply_add(a, b, 1.0)
    assert main_window.spectra[-1].variance_floor == pytest.approx(9.0)
    main_window._apply_subtract(b, a, 1.0)
    # A's floor: b, multiplied by 3, now weighs one count at 9.
    assert main_window.spectra[-1].variance_floor == pytest.approx(9.0)


def test_normalize_scales_the_floor(qapp):
    """Normalize scales each spectrum UP to the largest, through the same
    rule: a spectrum multiplied down to floor 1e-4 and then normalized up
    by 10 has floor 1e-2."""
    main_window = MainWindow()
    a = _add(main_window, "a.txt", np.full(1024, 1000.0), active=True)
    b = _add(main_window, "b.txt", np.full(1024, 1000.0))
    main_window._apply_multiply(a, 0.01)
    assert a.variance_floor == pytest.approx(1e-4)
    main_window._apply_multiply(a, 10.0)  # a now reads 100, b 1000
    assert a.variance_floor == pytest.approx(1e-2)
    main_window._apply_multiply(a, 0.1)  # back to 10 per channel
    assert a.variance_floor == pytest.approx(1e-4)
    main_window.fit_controller.state.pending_fit_click = 512.0
    main_window._normalize_spectra()  # a x100 to match b
    assert a.variance_floor == pytest.approx(1.0)
    assert b.variance_floor == 1.0
    main_window._apply_multiply(b, 0.1)  # b reads 100 now, a 1000
    main_window._apply_multiply(a, 0.01)  # a reads 10, floor 1e-4
    main_window.fit_controller.state.pending_fit_click = 512.0
    main_window._normalize_spectra()  # a x10: floor 1e-4 * 100
    assert a.variance_floor == pytest.approx(1e-2)
    assert b.variance_floor == pytest.approx(1e-2)


def _record_floors(monkeypatch):
    """The floor of every fit made WITH a variance. Fits made on the counts
    (variance None: gain_match.best_compression's compression choice) use
    one raw count by design and ignore the floor, so they are not
    recorded."""
    seen = []
    original = peak_fit.fit_peaks

    def spy(*args, **kwargs):
        if kwargs.get("variance") is not None:
            seen.append(kwargs.get("variance_floor", "missing"))
        return original(*args, **kwargs)

    for module in (peak_fit, fit_mode, fit_persist):
        monkeypatch.setattr(module, "fit_peaks", spy)
    return seen


def _scaled_spectrum(main_window):
    spectrum = _add(main_window, "s.txt", _poisson_peak(), active=True)
    main_window._apply_multiply(spectrum, 0.01)
    assert spectrum.variance_floor == pytest.approx(1e-4)
    return spectrum


def test_every_fit_route_passes_floor(qapp, monkeypatch, tmp_path):
    from PySide6.QtWidgets import QFileDialog, QMessageBox

    main_window = MainWindow()
    spectrum = _scaled_spectrum(main_window)
    seen = _record_floors(monkeypatch)

    # fit_mode (Ctrl+F).
    state = main_window.fit_controller.state
    state.bg_regions = [_MARKS["left_bg_region"], _MARKS["right_bg_region"]]
    state.fit_region = _MARKS["fit_region"]
    state.peak_positions = list(_MARKS["peak_positions"])
    main_window.fit_controller.run_fit()
    assert seen == [pytest.approx(1e-4)], seen
    assert len(spectrum.fits) == 1

    # fit_persist refit, through Load Fits -> No (re-run).
    target = tmp_path / "fits.json"
    fit_persist.save(target, spectrum.fits, spectrum.path)
    spectrum.fits.clear()
    seen.clear()
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **k: (str(target), ""))
    monkeypatch.setattr(QMessageBox, "question",
                        lambda *a, **k: QMessageBox.StandardButton.No)
    main_window._load_fits_dialog()
    assert seen == [pytest.approx(1e-4)], seen

    # auto_calibrate.fit_found_peaks.
    import peak_search
    seen.clear()
    x = np.arange(len(spectrum.data), dtype=float)
    found = peak_search.search(np.asarray(spectrum.data, dtype=float))
    auto_calibrate.fit_found_peaks(x, spectrum.data, found, variance=spectrum.variance,
                                   variance_floor=spectrum.variance_floor)
    assert seen and all(v == pytest.approx(1e-4) for v in seen), seen

    # spectrum_align.find_line.
    seen.clear()
    spectrum_align.find_line(spectrum.data, spectrum.variance, 512.0,
                             variance_floor=spectrum.variance_floor)
    assert seen and all(v == pytest.approx(1e-4) for v in seen), seen


def test_align_passes_the_spectrum_floor(qapp, monkeypatch):
    """Align Spectra (main window) hands each spectrum's own floor to
    find_line."""
    main_window = MainWindow()
    active = _add(main_window, "a.txt", _poisson_peak(), active=True)
    other = _add(main_window, "b.txt", _poisson_peak(seed=3, centre=515.0))
    main_window._apply_multiply(other, 0.01)
    floors = []
    original = spectrum_align.find_line

    def spy(counts, variance, near, window=None, *, variance_floor="missing", **kwargs):
        floors.append(variance_floor)
        return original(counts, variance, near, window, variance_floor=variance_floor,
                        **kwargs)

    monkeypatch.setattr("main_window.find_line", spy)
    main_window.fit_controller.state.pending_fit_click = 512.0
    main_window.align_action.trigger()
    assert floors == [1.0, pytest.approx(1e-4)], floors
    assert other.variance_floor == pytest.approx(1e-4)  # Align leaves it alone


def test_auto_calibrate_routes_pass_the_floor(qapp, monkeypatch):
    """Main window -> dialog -> calibrate() -> fit_found_peaks all carry
    the spectrum's floor."""
    import auto_calibrate_dialog
    from PySide6.QtWidgets import QDialog

    main_window = MainWindow()
    spectrum = _scaled_spectrum(main_window)
    real_dialog = auto_calibrate_dialog.AutoCalibrateDialog
    captured = {}

    class FakeDialog:
        def __init__(self, *args, **kwargs):
            captured.update(kwargs)

        def exec(self):
            return QDialog.DialogCode.Rejected

    monkeypatch.setattr(auto_calibrate_dialog, "AutoCalibrateDialog", FakeDialog)
    main_window._open_auto_calibrate_dialog()
    assert captured["variance_floor"] == pytest.approx(1e-4)

    calls = {}
    real_calibrate = auto_calibrate.calibrate

    def calibrate_spy(*args, **kwargs):
        calls.update(kwargs)
        return real_calibrate(*args, **kwargs)

    monkeypatch.setattr(auto_calibrate, "calibrate", calibrate_spy)
    seen = _record_floors(monkeypatch)
    dialog = real_dialog(main_window, spectrum.data, variance=spectrum.variance,
                         variance_floor=spectrum.variance_floor)
    try:
        from sou_io import SourceLine
        dialog.source_lines = [SourceLine(512.0, 0.0, 1.0, 0.0),
                               SourceLine(1000.0, 0.0, 1.0, 0.0)]
        dialog._on_run()
    finally:
        dialog.close()
    assert calls["variance_floor"] == pytest.approx(1e-4)
    assert seen and all(v == pytest.approx(1e-4) for v in seen), seen


def test_refit_source_lines_passes_the_floor(monkeypatch):
    from calibration import from_points
    from sou_io import SourceLine

    n = _poisson_peak()
    lines = [SourceLine(512.0, 0.0, 1.0, 0.0)]
    cal = from_points([0.0, 1000.0], [0.0, 1000.0], False)
    seen = _record_floors(monkeypatch)
    auto_calibrate.refit_source_lines(np.arange(len(n), dtype=float), n * 0.01, lines, cal,
                                      variance=scaled_variance(None, 0.01, n),
                                      variance_floor=1e-4)
    assert seen and all(v == pytest.approx(1e-4) for v in seen), seen


def test_efficiency_copy_takes_the_floor_of_the_correction(qapp, monkeypatch):
    import efficiency_apply

    main_window = MainWindow()
    s = _scaled_spectrum(main_window)

    class Out:
        counts = np.asarray(s.data, dtype=float) * 2.0
        variance = None
        variance_floor = np.full(len(s.data), 4e-4)     # s's 1e-4 / 0.5**2
        zeroed_nonpositive = 0
        zeroed_nonfinite = 0

    given = {}
    monkeypatch.setattr(efficiency_apply, "apply_efficiency",
                        lambda *a, **k: given.update(k) or Out())
    monkeypatch.setattr(type(main_window), "efficiency_label",
                        staticmethod(lambda spectrum, result: spectrum.path + " eff"))
    main_window.apply_efficiency(s, object())
    assert main_window.spectra[-1] is not s
    assert given["variance_floor"] == pytest.approx(1e-4)     # the source's own
    assert main_window.spectra[-1].variance_floor is Out.variance_floor


def test_reload_resets_the_floor(qapp, tmp_path):
    path = tmp_path / "r.txt"
    np.savetxt(path, _poisson_peak(), fmt="%d")
    main_window = MainWindow()
    spectrum, error, _cal = main_window._try_load_spectrum(str(path))
    assert error is None or not error
    spectrum.active = True
    main_window.spectra.append(spectrum)
    main_window._apply_multiply(spectrum, 0.01)
    assert spectrum.variance_floor == pytest.approx(1e-4)
    main_window._reload_active_spectrum()
    assert spectrum.variance_floor == 1.0
    assert spectrum.variance is None


def test_integration_background_follows_the_floor():
    """Integration's background line is weighted by a smoothed variance
    floored the same way; with the spectrum's floor a scaled spectrum
    integrates exactly like the raw one, up to the factor."""
    from peak_fit import integrate_region, integration_background

    # A steep background, so the smoothed variance (and the weights) vary
    # across the background regions, and regions of unequal width: on a
    # flat background, or with regions placed symmetrically, the level
    # under the peak comes out the same whatever the weights.
    x = np.arange(1024, dtype=float)
    mean = 5.0 + 0.5 * np.clip(x - 430.0, 0.0, None) + 5000 / (2 * np.sqrt(2 * np.pi)) * np.exp(
        -0.5 * ((x - 512.0) / 2.0) ** 2)
    n = np.random.default_rng(1).poisson(mean).astype(np.int64)
    marks = ((440.0, 490.0), (534.0, 544.0), _MARKS["fit_region"])
    f = 0.01
    raw = integrate_region(x, n, *marks, variance=n.astype(float))
    scaled = integrate_region(x, n * f, *marks, variance=scaled_variance(None, f, n),
                              variance_floor=f * f)
    assert scaled.net_area == pytest.approx(f * raw.net_area, rel=1e-9)
    assert scaled.net_area_err == pytest.approx(f * raw.net_area_err, rel=1e-9)
    # Must-fail control: the old floor of one raw count changes the answer.
    old = integrate_region(x, n * f, *marks, variance=scaled_variance(None, f, n))
    assert old.net_area != pytest.approx(f * raw.net_area, rel=1e-4)
    slope_raw, icpt_raw = integration_background(x, n, *marks[:2], variance=n.astype(float))
    slope_s, icpt_s = integration_background(x, n * f, *marks[:2],
                                             variance=scaled_variance(None, f, n),
                                             variance_floor=f * f)
    assert slope_s == pytest.approx(f * slope_raw, rel=1e-9, abs=1e-15)
    assert icpt_s == pytest.approx(f * icpt_raw, rel=1e-9)


def test_integration_and_its_preview_pass_the_floor(qapp, monkeypatch):
    """Ctrl+I and the Ctrl+B preview of Integration's line both get the
    spectrum's floor, so the preview draws the line Integration uses."""
    import peak_fit as pf

    main_window = MainWindow()
    _scaled_spectrum(main_window)
    floors = {}
    real_bg, real_int = pf.integration_background, pf.integrate_region

    def bg_spy(*args, **kwargs):
        floors["preview"] = kwargs.get("variance_floor", "missing")
        return real_bg(*args, **kwargs)

    def int_spy(*args, **kwargs):
        floors["integrate"] = kwargs.get("variance_floor", "missing")
        return real_int(*args, **kwargs)

    monkeypatch.setattr(fit_mode, "integration_background", bg_spy)
    monkeypatch.setattr(fit_mode, "integrate_region", int_spy)
    controller = main_window.fit_controller
    controller.state.bg_regions = [_MARKS["left_bg_region"], _MARKS["right_bg_region"]]
    controller.state.fit_region = _MARKS["fit_region"]
    controller.toggle_background_preview()
    controller.run_integration()
    assert floors == {"preview": pytest.approx(1e-4), "integrate": pytest.approx(1e-4)}
