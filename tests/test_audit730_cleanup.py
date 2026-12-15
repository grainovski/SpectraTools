"""v7.3.0 audit, Minor > Code cleanups (C4-C9) and their follow-ups.

Most of these are pure refactors pinned by the existing suites; the
tests here cover what changed in behaviour or what a merge must keep.
"""

from types import SimpleNamespace

import pytest
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import QApplication

from fit_mode import HeldKeyFilter
from main_window import MainWindow
from matrix_panel import MatrixCutController
from time_window_dialog import _HeldKeyFilter as TimeWindowKeys


# ------------------------------------------------------------- C4 held keys


def _key(kind, key):
    return QKeyEvent(kind, key, Qt.KeyboardModifier.NoModifier)


def _press(canvas, key):
    QApplication.sendEvent(canvas, _key(QEvent.Type.KeyPress, key))


def _release(canvas, key):
    QApplication.sendEvent(canvas, _key(QEvent.Type.KeyRelease, key))


@pytest.fixture(autouse=True)
def _reset_keyboard_modifiers(qapp):
    """Qt keeps the application's modifier state from the last key PRESS
    it delivered (a Shift or Ctrl press leaves it set; no release clears
    it). Left set, every later test in the run sees Shift/Ctrl held -- a
    table click then extends or toggles the selection instead of
    replacing it. One modifier-free press and release puts it back."""
    yield
    canvas = FigureCanvasQTAgg(Figure())
    _press(canvas, Qt.Key.Key_X)
    _release(canvas, Qt.Key.Key_X)
    assert QApplication.keyboardModifiers() == Qt.KeyboardModifier.NoModifier
    canvas.deleteLater()


def _fit_mode():
    window = MainWindow()
    return window.canvas, window.fit_controller


def _matrix_cut():
    canvas = FigureCanvasQTAgg(Figure())
    return canvas, MatrixCutController(SimpleNamespace(canvas=canvas))


def _time_window():
    canvas = FigureCanvasQTAgg(Figure())
    return canvas, TimeWindowKeys(canvas)


@pytest.mark.parametrize("make,held_key,armed,unrelated", [
    (_fit_mode, Qt.Key.Key_B, "b", Qt.Key.Key_X),
    (_fit_mode, Qt.Key.Key_B, "b", Qt.Key.Key_Shift),
    (_matrix_cut, Qt.Key.Key_C, "cut", Qt.Key.Key_X),
    (_matrix_cut, Qt.Key.Key_G, "gate_bg", Qt.Key.Key_Shift),
    (_time_window, Qt.Key.Key_P, "prompt", Qt.Key.Key_X),
    (_time_window, Qt.Key.Key_R, "random", Qt.Key.Key_Shift),
])
def test_releasing_an_unrelated_key_keeps_the_held_key(qapp, make, held_key, armed,
                                                       unrelated):
    """One rule on every marking canvas: only releasing the held key itself
    disarms it. The matrix C/G and time-window P/R filters used to clear on
    ANY release, so tapping another key while holding C dropped the cut."""
    canvas, keys = make()
    assert isinstance(keys, HeldKeyFilter)
    _press(canvas, held_key)
    assert keys._held_key == armed
    _press(canvas, unrelated)
    _release(canvas, unrelated)
    assert keys._held_key == armed
    _release(canvas, held_key)
    assert keys._held_key is None


def test_releasing_the_other_marking_key_keeps_the_newer_one(qapp):
    canvas, keys = _matrix_cut()
    _press(canvas, Qt.Key.Key_C)
    _press(canvas, Qt.Key.Key_G)
    _release(canvas, Qt.Key.Key_C)
    assert keys._held_key == "gate_bg"
    _release(canvas, Qt.Key.Key_G)
    assert keys._held_key is None


def test_ctrl_press_does_not_arm_any_held_key(qapp):
    for make, key in ((_matrix_cut, Qt.Key.Key_C), (_time_window, Qt.Key.Key_P)):
        canvas, keys = make()
        QApplication.sendEvent(canvas, QKeyEvent(
            QEvent.Type.KeyPress, key, Qt.KeyboardModifier.ControlModifier))
        assert keys.held is None


# ---------------------------------------------- C5 one Load Source dialog


class _SourceSettings:
    def __init__(self, folder=""):
        self.folder = folder

    def last_source_folder(self):
        return self.folder

    def set_last_source_folder(self, folder):
        self.folder = folder


def test_step3_load_source_opens_on_and_remembers_the_source_folder(
        qapp, monkeypatch, tmp_path):
    """List-mode step 3's Browse used to open next to the previous source
    (or the bundled ones) and never touch last_source_folder, unlike the
    two calibration dialogs. It now shares their dialog and their memory."""
    import os

    import dialog_utils
    import gain_match_dialog as D
    from listmode_session import ListModeSession
    from settings import Settings

    remembered = tmp_path / "remembered"
    remembered.mkdir()
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    sou = elsewhere / "eu152.sou"
    sou.write_text("121.7817 0.0003 10000.0 56.1\n344.2785 0.0012 2000.0 26.6\n")

    dlg = D.GainMatchDialog(ListModeSession())
    assert isinstance(dlg._settings, Settings)
    dlg._settings = _SourceSettings(str(remembered))
    opened = []

    def fake_open(parent, caption, directory, filters):
        opened.append(directory)
        return str(sou), ""

    monkeypatch.setattr(dialog_utils.QFileDialog, "getOpenFileName",
                        staticmethod(fake_open))
    dlg._on_source_activated(dlg.source_combo.findData("browse"))
    assert opened == [str(remembered)]
    assert dlg.source_path == str(sou)
    assert dlg._settings.folder == os.path.dirname(str(sou))


def test_a_source_that_fails_to_load_does_not_move_the_folder(qapp, tmp_path):
    import gain_match_dialog as D
    from listmode_session import ListModeSession

    bad = tmp_path / "bad.sou"
    bad.write_text("not a source\n")
    dlg = D.GainMatchDialog(ListModeSession())
    dlg._settings = _SourceSettings("C:/kept")
    assert dlg.load_source(str(bad)) is False
    assert dlg._settings.folder == "C:/kept"


# ------------------------------------------- C6 one Add/Subtract (_combine)


@pytest.mark.parametrize("action,title,expected,name", [
    ("add_action", "Add Spectra", [13, 26], "a.txt + 3.0xb.txt"),
    ("subtract_action", "Subtract Spectra", [7, 14], "a.txt - 3.0xb.txt"),
])
def test_the_menu_actions_reach_the_merged_combine(qapp, monkeypatch, tmp_path, action,
                                                   title, expected, name):
    """Through the real QAction (which passes `checked`), not the method."""
    import numpy as np
    from PySide6.QtWidgets import QDialog

    from combine_dialog import CombineDialog
    from spectrum import LoadedSpectrum

    window = MainWindow()
    a = LoadedSpectrum(str(tmp_path / "a.txt"), np.array([10, 20], dtype=np.int64), "#1f77b4")
    b = LoadedSpectrum(str(tmp_path / "b.txt"), np.array([1, 2], dtype=np.int64), "#ff7f0e")
    a.active = True
    window.spectra += [a, b]
    window._plot_data()
    titles = []

    def fake_exec(self):
        titles.append(self.windowTitle())
        self.result_spectrum_a, self.result_spectrum_b, self.result_factor = a, b, 3.0
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(CombineDialog, "exec", fake_exec)
    getattr(window, action).trigger()
    assert titles == [title]
    assert list(window.spectra[-1].data) == expected
    assert window.spectra[-1].path == str(tmp_path / name)


@pytest.mark.parametrize("op,message", [
    ("_apply_add", "Could not add:"), ("_apply_subtract", "Could not subtract:"),
])
def test_combine_keeps_each_operations_own_error_wording(qapp, monkeypatch, op, message):
    import numpy as np
    from PySide6.QtWidgets import QMessageBox

    from spectrum import LoadedSpectrum

    window = MainWindow()
    a = LoadedSpectrum("a.txt", np.array([1e308]), "#1f77b4")
    b = LoadedSpectrum("b.txt", np.array([1e308]), "#ff7f0e")
    shown = []
    monkeypatch.setattr(QMessageBox, "warning",
                        staticmethod(lambda parent, t, text: shown.append((t, text))))
    getattr(window, op)(a, b, 1e308)
    assert len(shown) == 1 and shown[0][1].startswith(message)
    assert shown[0][0] == ("Add Spectra" if op == "_apply_add" else "Subtract Spectra")


# --------------------- follow-up A: literature dE reaches the calibration


def _birge(cal, channels, energies, sigma_ch, energy_errors=None):
    import numpy as np
    channels = np.asarray(channels, dtype=float)
    variance = (np.asarray(cal.derivative(channels)) * sigma_ch) ** 2
    if energy_errors is not None:
        variance = variance + np.asarray(energy_errors) ** 2
    resid = np.asarray(energies) - cal.apply(channels)
    return float(np.sum(resid ** 2 / variance)) / (len(channels) - 2)


def test_a_line_with_a_large_literature_error_no_longer_inflates_the_birge(qapp, tmp_path):
    """Four centroids known to 0.05 channel on a 0.5 keV/channel line; the
    third line's energy is 2 keV off the line but its literature
    uncertainty is 3 keV. The dialog used to pass only the centroid
    errors, so that 2 keV read as a Birge ratio in the thousands and
    inflated the whole covariance; it now passes each line's literature
    error from the loaded source, and the line is consistent."""
    import numpy as np

    import calibration
    from energy_assign_dialog import EnergyAssignDialog

    channels = [200.0, 800.0, 1500.0, 2600.0]
    energies = [100.0 + 0.5 * ch for ch in channels]
    energies[2] += 2.0
    errors = [0.01, 0.01, 3.0, 0.01]
    sou = tmp_path / "lines.sou"
    sou.write_text("".join(f"{e!r} {de} 1000. 10.\n" for e, de in zip(energies, errors)),
                   encoding="utf-8")
    peaks = [(f"peak {i + 1}", ch, 0.05) for i, ch in enumerate(channels)]
    dialog = EnergyAssignDialog(None, peaks)
    assert dialog.load_source(str(sou))
    for row, energy in enumerate(energies):
        dialog.table.item(row, EnergyAssignDialog.ENERGY_COLUMN).setText(repr(energy))

    fitted, reason = dialog._compute_calibration()
    assert reason is None
    honest = calibration.from_points(channels, energies, channel_errors=[0.05] * 4,
                                     energy_errors=errors)
    np.testing.assert_allclose(fitted.covariance, honest.covariance, rtol=1e-12)
    # Since the "weight by total" change the literature errors are fit
    # WEIGHTS too (1/sqrt((b*sigma_ch)**2 + dE**2)), so the 3 keV line no
    # longer pulls the fit: the coefficients are the other three lines'
    # (a = 100, b = 0.5 to within their errors) and the Birge ratio the
    # covariance would be inflated by falls from 2349 to 0.22 -- below 1,
    # so no inflation at all. (Before, with dE in the covariance only, it
    # fell just to 539 and the coefficient errors stayed ~50x too big.)
    assert fitted.a == pytest.approx(100.0, abs=1e-3)
    assert fitted.b == pytest.approx(0.5, abs=1e-6)
    inflated = calibration.from_points(channels, energies, channel_errors=[0.05] * 4)
    assert _birge(inflated, channels, energies, 0.05) > 1000.0
    assert _birge(fitted, channels, energies, 0.05, errors) < 1.0
    assert fitted.coefficient_errors[1] < inflated.coefficient_errors[1] / 10
    assert not np.allclose(fitted.covariance, inflated.covariance)


def test_without_a_source_the_calibration_is_unchanged(qapp):
    import numpy as np

    import calibration
    from energy_assign_dialog import EnergyAssignDialog

    channels = [200.0, 800.0, 1500.0]
    energies = [200.0, 500.5, 850.0]
    dialog = EnergyAssignDialog(None, [(f"p{i}", ch, 0.1) for i, ch in enumerate(channels)])
    for row, energy in enumerate(energies):
        dialog.table.item(row, EnergyAssignDialog.ENERGY_COLUMN).setText(repr(energy))
    fitted, _ = dialog._compute_calibration()
    plain = calibration.from_points(channels, energies, channel_errors=[0.1] * 3)
    np.testing.assert_allclose(fitted.covariance, plain.covariance, rtol=1e-12)


# ------------- follow-up B: decompose carries the errors and covariance


@pytest.mark.parametrize("kind,cov", [
    ("linear", ((0.04, -2e-5), (-2e-5, 1.6e-8))),
    ("quadratic", ((0.09, -3e-5, 2e-9), (-3e-5, 2.5e-8, -1.5e-12), (2e-9, -1.5e-12, 1e-16))),
])
def test_decompose_transforms_errors_and_covariance(kind, cov):
    """Rebinning by n is compose onto the axis (offset (n-1)/2, width n);
    the bin-space covariance is then J C J^T, written out here. decompose,
    its inverse, used to copy the bin-space coefficient_errors unchanged and
    drop the covariance; it must hand back the channel-space ones."""
    import numpy as np

    from calibration import Calibration
    from channel_axis import ChannelAxis, compose, decompose

    c = 2e-7 if kind == "quadratic" else 0.0
    errors = tuple(float(np.sqrt(cov[i][i])) for i in range(len(cov)))
    raw = Calibration(kind=kind, a=1.2, b=0.33, c=c,
                      coefficient_errors=errors, covariance=cov)
    n = 8
    axis = ChannelAxis((n - 1) / 2.0, float(n))
    composed = compose(raw, axis)
    d, size = (n - 1) / 2.0, len(cov)
    jacobian = np.array([[1.0, d, d * d], [0.0, n, 2.0 * n * d],
                         [0.0, 0.0, float(n * n)]])[:size, :size]
    carried = jacobian @ np.array(cov) @ jacobian.T
    in_bins = Calibration(
        kind=kind, a=composed.a, b=composed.b, c=composed.c,
        coefficient_errors=tuple(np.sqrt(np.diag(carried))),
        covariance=tuple(map(tuple, carried)))
    assert in_bins.covariance != raw.covariance        # the transform is not trivial

    back = decompose(in_bins, axis)
    assert (back.a, back.b, back.c) == pytest.approx((raw.a, raw.b, raw.c), rel=1e-9)
    np.testing.assert_allclose(back.covariance, cov, rtol=1e-9, atol=1e-30)
    assert back.coefficient_errors == pytest.approx(errors, rel=1e-9)
    for ch in (10.0, 1000.0, 8000.0):
        assert back.energy_error(ch, 0.1) == pytest.approx(raw.energy_error(ch, 0.1), rel=1e-9)


def test_decompose_without_covariance_scales_the_errors():
    """Errors alone (no covariance): propagated as uncorrelated, so at
    least they are in channel units -- b's error divides by the width."""
    from calibration import Calibration
    from channel_axis import ChannelAxis, decompose

    in_bins = Calibration(kind="linear", a=5.0, b=4.0, coefficient_errors=(0.0, 0.08))
    back = decompose(in_bins, ChannelAxis(0.0, 4.0))
    assert back.b == pytest.approx(1.0)
    assert back.coefficient_errors == pytest.approx((0.0, 0.02))
    assert back.covariance == ()


def test_decompose_of_a_plain_calibration_has_no_errors():
    from calibration import Calibration
    from channel_axis import ChannelAxis, decompose

    back = decompose(Calibration(kind="linear", a=1.0, b=2.0), ChannelAxis(3.5, 8.0))
    assert back.coefficient_errors == () and back.covariance == ()
