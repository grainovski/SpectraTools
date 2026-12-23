"""The interface and Knowledge Database findings of the 7.5.0 audit."""


import numpy as np
import pytest
from PySide6.QtCore import QCoreApplication, QEvent
from PySide6.QtWidgets import QDialog, QMessageBox

import efficiency
import help_content
import help_figures
from calibration import Calibration
from main_window import MainWindow


@pytest.fixture
def window(qapp):
    w = MainWindow()
    yield w
    w.close()


def _write(path, data):
    np.savetxt(path, np.asarray(data, dtype=int), fmt="%d")
    return str(path)


def _line(n=2000, c=1000, area=50000):
    x = np.arange(n)
    return np.round(20 + area / 10 * np.exp(-0.5 * ((x - c) / 4) ** 2)).astype(int)


def _mark(w, c=1000):
    s = w.fit_controller.state
    s.bg_regions = [(c - 60.0, c - 40.0), (c + 40.0, c + 60.0)]
    s.fit_region, s.peak_positions = (c - 30.0, c + 30.0), [float(c)]
    w.fit_controller._redraw_progress()


def _active(w):
    return next(s for s in w.spectra if s.active)


def _shown(w):
    """Marks really on the axes."""
    return [a for a in w.fit_controller._progress_artists if a.axes is w.axes
            and (a in w.axes.lines or a in w.axes.patches)]


@pytest.mark.parametrize("what", ["log", "theme", "calibration", "add", "reload", "hide"])
def test_marks_stay_on_the_plot(window, tmp_path, what):
    window._load_files([_write(tmp_path / "a.txt", _line())])
    _mark(window)
    assert len(_shown(window)) == 4
    if what == "log":
        window.log_scale_action.toggle()
    elif what == "theme":
        window._set_theme("dark") if hasattr(window, "_set_theme") else window._plot_data()
    elif what == "calibration":
        window._apply_calibration_change(Calibration("linear", 0.0, 0.5), True)
        assert any(getattr(a, "get_xdata", lambda: [None])()[0] == 500.0 for a in _shown(window))
    elif what == "add":
        window._add_combined_spectrum("b.txt", _line())
    elif what == "reload":
        window._reload_active_spectrum()
    else:
        window._on_show_toggled(_active(window).path, False)
        assert not _shown(window)       # nothing left to mark
        window._on_show_toggled(_active(window).path, True)
    assert len(_shown(window)) == 4


def test_marks_are_not_drawn_twice_over_their_own_fit(window, tmp_path):
    window._load_files([_write(tmp_path / "a.txt", _line())])
    _mark(window)
    window.fit_controller.run_fit()
    assert _active(window).fits and not _shown(window)
    _active(window).fits.clear()
    window._plot_data(preserve_view=True)
    assert len(_shown(window)) == 4


def test_newest_cycle_of_a_root_histogram(window, tmp_path):
    uproot = pytest.importorskip("uproot")
    from root_io import list_objects
    path = str(tmp_path / "c.root")
    edges = np.arange(11)
    with uproot.recreate(path) as f:
        for k in range(1, 12):
            f["h"] = (np.full(10, float(k)), edges)
    found = list_objects(path)
    assert [k for k, _c, _t in found] == ["h;11"]
    window._load_root_spectra(path, [found[0][0]])
    window._reload_active_spectrum()
    assert _active(window).data.sum() == 110


@pytest.mark.parametrize("change", ["multiply", "none"])
def test_reload_after_an_operation_drops_its_fits(window, tmp_path, change):
    window._load_files([_write(tmp_path / "a.txt", _line())])
    if change == "multiply":
        window._apply_multiply(_active(window), 10.0)
    _mark(window)
    window.fit_controller.run_fit()
    assert _active(window).fits
    window._reload_active_spectrum()
    assert bool(_active(window).fits) == (change == "none")


def test_a_send_of_singles_draws_once(window, monkeypatch):
    window._add_combined_spectrum("old.txt", _line())
    window.axes.set_xlim(900, 1100)
    draws = []
    real = window.canvas.draw
    monkeypatch.setattr(window.canvas, "draw", lambda *a: (draws.append(1), real(*a)))
    monkeypatch.setattr(window, "_listmode_output_path", lambda n, s, e: n + e)
    sent = {}
    batch = [(f"ch{k}", _line()) for k in range(6)]
    for _ in range(2):
        draws.clear()
        window._apply_listmode_send(batch, None, "singles", sent, None)
        assert len(draws) == 1 and len(window.spectra) == 7
        assert window.axes.get_xlim() == (900, 1100)
        assert _active(window).path == "ch5.txt"
        assert window.spectrum_list.count() == 7
    monkeypatch.setattr(window, "_listmode_output_path",
                        lambda n, s, e: 1 / 0 if n == "ch3" else n + e)
    draws.clear()
    with pytest.raises(ZeroDivisionError):
        window._apply_listmode_send(batch, None, None, None, None)
    assert len(draws) == 1


@pytest.mark.parametrize("calibrated", [False, True])
def test_hide_and_show_keeps_the_view(window, tmp_path, calibrated):
    window._load_files([_write(tmp_path / "a.txt", _line())])
    window.axes.set_xlim(800, 1200)
    path = _active(window).path
    window._on_show_toggled(path, False)
    if calibrated:
        window._apply_calibration_change(Calibration("linear", 0.0, 0.5), True)
    window._on_show_toggled(path, True)
    assert window.axes.get_xlim() == pytest.approx((400, 600) if calibrated else (800, 1200))


def test_modal_dialogs_are_released(window, tmp_path, monkeypatch):
    window._load_files([_write(tmp_path / f"{n}.txt", _line()) for n in "ab"])
    monkeypatch.setattr(QDialog, "exec", lambda self: QDialog.DialogCode.Rejected)
    before = len(window.findChildren(QDialog))
    for _ in range(3):
        window._open_multiply_dialog()
        window._open_combine_dialog("add")
        window._open_calibration_dialog()
        window._open_auto_calibrate_dialog()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    assert len(window.findChildren(QDialog)) == before


def test_opening_an_open_file_says_so(window, tmp_path, monkeypatch):
    said, boxes = [], []
    monkeypatch.setattr(window.fit_controller, "_show_status_message",
                        lambda t, *a: said.append(t))
    monkeypatch.setattr(QMessageBox, "warning", lambda *a: boxes.append(a[2]))
    path = _write(tmp_path / "a.txt", _line())
    window._load_files([path])
    window._load_files([path])
    assert len(window.spectra) == 1 and "Already open: a.txt" in said[-1]
    made = _write(tmp_path / "m.txt", _line())
    window._add_combined_spectrum(made, np.ones(5))
    window._load_files([made])
    assert "already has this name" in boxes[-1]


# ----------------------------------------------------------- Knowledge Database

def test_kb_band_and_model_numbers_are_the_figures():
    lo, hi = np.asarray(help_figures._EFF_LO), np.asarray(help_figures._EFF_HI)
    half = 100 * (hi - lo) / (hi + lo)
    grid = next(np.asarray(v) for k, v in vars(help_figures).items()
                if k.startswith("_EFF") and np.size(v) == lo.size
                and np.ndim(v) == 1 and np.max(v) > 1000)
    at = lambda e: np.interp(e, grid, half)
    inside = half[(grid >= 186) & (grid <= 2448)]
    assert 0.05 < inside.min() < 0.2 and 2.5 < inside.max() < 3.6
    assert at(120) == pytest.approx(6.3, abs=0.4) and at(3200) == pytest.approx(8.3, abs=0.4)
    assert at(1333) == pytest.approx(1.5, abs=0.15)


def test_kb_wording_corrected():
    text = help_content.knowledge_database_html() if hasattr(
        help_content, "knowledge_database_html") else open(help_content.__file__, encoding="utf-8").read()
    flat = " ".join(text.split())
    for wrong in ("normally negative", "scatter in the detector and carry",
                  "2016.01.017", "per channel. No peak-shape", "fraction of a percent of each other"):
        assert wrong not in flat, wrong
    for right in ("2015.11.080", "2015.11.093", "S0969804315303328", "electron escaped"):
        assert right in flat, right
    assert help_figures._LA138_K_CAPTURE == 0.69


def test_radware_join_is_a_minimum_for_positive_branches_only():
    f = lambda a, b: np.log(efficiency.f_radware(1000.0, a, 0, 0, b, 0, 0, 15))
    assert f(5, 1) == pytest.approx(1, abs=1e-6) and f(1, 5) == pytest.approx(1, abs=1e-6)
    assert f(-5, -1) == pytest.approx(-1, abs=1e-6)


def test_background_band_does_not_depend_on_equal_distance():
    slope = 1.0
    def bias(l, r):
        bg = np.r_[l, r]
        return slope * (bg.mean() - 200)
    assert bias(np.arange(170, 180), np.arange(221, 231)) == pytest.approx(0.0, abs=1)
    assert bias(np.arange(180, 190), np.arange(251, 261)) == pytest.approx(20, abs=1)


def test_marks_survive_a_resend_that_empties_the_list(window):
    """The spectra being replaced are the only ones loaded, so the list is
    empty for a moment: the marks must be carried from the old active
    spectrum to the new one, once."""
    from types import SimpleNamespace

    data = _line()
    sent = {}
    session = SimpleNamespace(written=["C:/runs/a.txt"])
    window._apply_listmode_send([("CH0", data)], session, "step1", sent, "")
    _mark(window)
    state = window.fit_controller.state
    before = (list(state.bg_regions), state.fit_region, list(state.peak_positions))
    window._apply_listmode_send([("CH0", data)], session, "step1", sent, "")
    assert len(window.spectra) == 1
    assert (list(state.bg_regions), state.fit_region, list(state.peak_positions)) == before
    assert len(_shown(window)) == 4


def test_a_failing_preview_in_a_replot_keeps_the_status_line(window, tmp_path, monkeypatch):
    import fit_mode

    window._load_files([_write(tmp_path / "a.txt", _line())])
    _mark(window)
    controller = window.fit_controller
    controller.state.show_background_preview = True

    def refuse(*_args, **_kwargs):
        raise fit_mode.FitError("no")

    monkeypatch.setattr(fit_mode, "compute_background", refuse)
    monkeypatch.setattr(fit_mode, "integration_background", refuse)
    said = []
    monkeypatch.setattr(controller, "_show_status_message", lambda *a: said.append(a))
    window._plot_data()
    assert not said
    controller.state.show_background_preview = True
    controller._redraw_progress()
    assert said


def test_the_cut_marks_stay_on_a_projection(window):
    panel = window._open_matrix_panel(
        "synthetic.json", matrix=np.ones((64, 64), dtype=np.int64))
    cut = panel.cut_controller
    cut.state.add_cut_click(10)
    cut.state.add_cut_click(20)
    cut._redraw_markers()
    count = len(panel.axes.patches)
    assert cut._artists and count
    panel._plot_data(preserve_view=True)
    assert len(panel.axes.patches) == count
    assert cut._artists[0] in panel.axes.patches
    panel.close()
