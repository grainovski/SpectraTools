"""7.1.0: the "Model weights" checkbox in the Fit Parameters dock reaches
the fit, in the main window AND the matrix panel (fit-panel parity), and
is restored, saved and exported like "Fit background".

Computation tests (test_peak_fit_model_weights.py) prove the option works;
these prove the UI actually gets there: each test drives the real checkbox
and the real run_fit, then compares against direct fit_peaks calls.
"""

import functools
import os

import numpy as np
import pytest
from matplotlib.backend_bases import MouseEvent
from scipy.special import ndtr

import fit_export
import fit_mode
import fit_persist
import matrix_panel
from main_window import MainWindow
from matrix_panel import MatrixPanel
from peak_fit import fit_peaks
from spectrum import LoadedSpectrum

FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures")
_cached_load_mtx = functools.lru_cache(maxsize=None)(matrix_panel.load_mtx)

# Marks, in channels, around a weak peak at 200.
LEFT_BG, RIGHT_BG, FIT_REGION, PEAK = (168.0, 182.0), (218.0, 232.0), (184.0, 216.0), 200.0


@pytest.fixture(autouse=True)
def _no_side_effects(monkeypatch):
    monkeypatch.setattr(matrix_panel, "load_mtx", _cached_load_mtx)
    monkeypatch.setattr(fit_mode.fit_export, "append_auto_log", lambda *a, **k: None)


def _weak_peak(length, seed=7):
    """A weak (150-count) peak on 0.5 counts/channel: where counts weights
    and model weights give clearly different areas."""
    x = np.arange(length, dtype=float)
    edges = np.arange(length + 1) - 0.5
    mu = 0.5 + 150.0 * np.diff(ndtr((edges - 200.0) / 2.0))
    return np.random.default_rng(seed).poisson(mu).astype(float), x


def _click(target, xdata, ydata=1.0):
    ax = target.axes
    px, py = ax.transData.transform((xdata, ydata))
    event = MouseEvent("button_press_event", target.canvas, px, py, button=1)
    target.canvas.callbacks.process("button_press_event", event)


def _mark(target):
    controller = target.fit_controller
    controller._held_key = "b"
    for x in (*LEFT_BG, *RIGHT_BG):
        _click(target, x)
    controller._held_key = "r"
    for x in FIT_REGION:
        _click(target, x)
    controller._held_key = "p"
    _click(target, PEAK)
    controller._held_key = None
    assert controller.state.ready_to_fit()


def _direct(y, model_weights, state, overrides):
    """fit_peaks called directly with what run_fit reads from the window:
    the marks, and the Fit Parameters panel's values, which seed every
    fit after the first (initial_guess_overrides)."""
    left, right = state.ordered_bg_regions()
    return fit_peaks(np.arange(len(y), dtype=float), y, left, right, state.fit_region,
                     list(state.peak_positions), model_weights=model_weights,
                     initial_guess_overrides=overrides)


def _main_window_with_weak_peak(tmp_path):
    main_window = MainWindow()
    y, _ = _weak_peak(400)
    spectrum = LoadedSpectrum(str(tmp_path / "weak.txt"), y, "#1f77b4")
    spectrum.active = True
    main_window.spectra.append(spectrum)
    main_window._plot_data()
    return main_window, spectrum


def _matrix_panel_with_weak_peak():
    main_window = MainWindow()
    panel = MatrixPanel(main_window, os.path.join(FIXTURES, "gg.mtx"))
    y, _ = _weak_peak(len(panel.projections[panel.working_axis]))
    # The projection replaced by the synthetic weak peak, with no
    # propagated variance (a Poisson spectrum), through the panel's own
    # rebuild so it is the spectrum the panel's FitModeController fits.
    panel.projections[panel.working_axis] = y
    panel.projection_variances = {}
    panel._rebuild_spectra()
    panel.spectra[0].axis = None
    panel._plot_data()
    return panel, panel.spectra[0]


def _check_checkbox_reaches_the_fit(target, spectrum):
    controller = target.fit_controller
    box = target.model_weights_action
    # It lives in the Fit Parameters dock with the other four, off by default.
    assert box.text() == "Model weights"
    assert box.isChecked() is False
    assert box.parentWidget() is controller.parameters_dock.widget()
    assert target.fit_background_action.parentWidget() is box.parentWidget()
    assert "TV" in box.toolTip() and "default" in box.toolTip()

    _mark(target)
    seeds_unchecked = controller.initial_guess_overrides_from_panel()
    controller.run_fit()
    unchecked = spectrum.fits[-1]
    box.setChecked(True)
    seeds_checked = controller.initial_guess_overrides_from_panel()
    controller.run_fit()
    checked = spectrum.fits[-1]

    old = _direct(spectrum.data, False, controller.state, seeds_unchecked)
    new = _direct(spectrum.data, True, controller.state, seeds_checked)
    # Unchecked gives the old numbers exactly; checked gives the model-
    # weights numbers exactly.
    assert unchecked.peaks[0].area == old.peaks[0].area
    assert unchecked.peaks[0].area_err == old.peaks[0].area_err
    assert unchecked.weighting == "counts" and unchecked.model_weights is False
    assert checked.peaks[0].area == new.peaks[0].area
    assert checked.weighting == "model" and checked.model_weights is True
    # Must-fail control: the two really differ on this weak peak (by
    # several percent), so the equalities above cannot pass by accident.
    assert abs(checked.peaks[0].area / unchecked.peaks[0].area - 1) > 0.02

    # The Fit Results tooltip says which weighting was used.
    controller.update_results_list()
    last_row = controller.results_table.rowCount() - 1
    assert "model weights" in controller.results_table.item(last_row, 0).toolTip()
    first = controller.results_table.item(0, 0).toolTip()
    assert "model weights" not in first

    # Double-clicking a result restores the checkbox like Fit background.
    box.setChecked(False)
    controller._on_result_double_clicked(controller.results_table.item(last_row, 0))
    assert box.isChecked() is True
    controller._on_result_double_clicked(controller.results_table.item(0, 0))
    assert box.isChecked() is False
    return unchecked, checked


def test_model_weights_checkbox_reaches_the_fit_in_the_main_window(qapp, tmp_path):
    main_window, spectrum = _main_window_with_weak_peak(tmp_path)
    _check_checkbox_reaches_the_fit(main_window, spectrum)


def test_model_weights_checkbox_reaches_the_fit_in_the_matrix_panel(qapp):
    panel, spectrum = _matrix_panel_with_weak_peak()
    _check_checkbox_reaches_the_fit(panel, spectrum)


def test_main_window_and_matrix_panel_give_the_same_model_weights_fit(qapp, tmp_path):
    main_window, mw_spectrum = _main_window_with_weak_peak(tmp_path)
    panel, panel_spectrum = _matrix_panel_with_weak_peak()
    results = []
    for target, spectrum in ((main_window, mw_spectrum), (panel, panel_spectrum)):
        _mark(target)
        target.model_weights_action.setChecked(True)
        target.fit_controller.run_fit()
        results.append(spectrum.fits[-1])
    a, b = results
    assert a.weighting == b.weighting == "model"
    # Click positions round-trip through each canvas's own transform, so
    # the marks agree to ~1e-4 channel, not bit for bit.
    assert a.peaks[0].area == pytest.approx(b.peaks[0].area, rel=2e-3)
    assert a.peaks[0].area_err == pytest.approx(b.peaks[0].area_err, rel=2e-3)


def test_model_weights_on_a_derived_spectrum_keeps_its_variance_and_says_so(qapp, tmp_path):
    main_window, spectrum = _main_window_with_weak_peak(tmp_path)
    spectrum.variance = 2.0 * np.maximum(spectrum.data, 0.0) + 1.0
    _mark(main_window)
    main_window.model_weights_action.setChecked(True)
    main_window.fit_controller.run_fit()
    result = spectrum.fits[-1]
    assert result.model_weights is True and result.weighting == "variance"
    main_window.fit_controller.update_results_list()
    assert "not applied" in main_window.fit_controller.results_table.item(0, 0).toolTip()


def test_model_weights_survive_save_load_refit_and_export(qapp, tmp_path):
    main_window, spectrum = _main_window_with_weak_peak(tmp_path)
    _mark(main_window)
    main_window.model_weights_action.setChecked(True)
    main_window.fit_controller.run_fit()
    result = spectrum.fits[-1]

    path = tmp_path / "fits.json"
    fit_persist.save(str(path), [result], spectrum.path)
    (restored,), _ = fit_persist.load(str(path))
    assert restored.model_weights is True and restored.weighting == "model"
    assert restored.peaks[0].area == result.peaks[0].area
    refitted = fit_persist.refit(restored, np.arange(len(spectrum.data), dtype=float), spectrum.data)
    assert refitted.weighting == "model"
    # Seeded from the stored fitted positions rather than the clicks.
    assert refitted.peaks[0].area == pytest.approx(result.peaks[0].area, rel=1e-6)

    record = fit_export.fit_result_to_json_record(result, spectrum.path)
    assert record["weighting"] == "model" and record["model_weights"] is True
    report = fit_export.fit_result_to_text_report(result, spectrum.path)
    assert "Weighting: model" in report


def test_a_pre_7_1_fit_file_restores_without_claiming_a_weighting(qapp, tmp_path):
    # A pre-7.1 record says nothing about whether the fit used the counts
    # or a propagated variance (a cut, an Add/Subtract result), so the
    # restore must not label it "counts" (7.1.0 fact-check).
    import json
    main_window, spectrum = _main_window_with_weak_peak(tmp_path)
    _mark(main_window)
    main_window.fit_controller.run_fit()
    path = tmp_path / "fits.json"
    fit_persist.save(str(path), spectrum.fits, spectrum.path)
    document = json.loads(path.read_text(encoding="utf-8"))
    for record in document["fits"]:
        del record["model_weights"]
        del record["weighting"]
    path.write_text(json.dumps(document), encoding="utf-8")
    (restored,), _ = fit_persist.load(str(path))
    assert restored.model_weights is False and restored.weighting == "unrecorded"
    report = fit_export.fit_result_to_text_report(restored, spectrum.path)
    assert "Weighting: not recorded (fit saved before 7.1.0" in report
    assert "Weighting: counts" not in report          # the old mislabel
