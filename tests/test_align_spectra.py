"""End-to-end tests of Operations > Align Spectra to Peak and Undo Alignment,
driven through the real window's menu actions."""

import os
import re
import tempfile

import numpy as np
from PySide6.QtGui import QKeySequence
from PySide6.QtWidgets import QMenu, QMessageBox

from channel_axis import ChannelAxis, to_channel
from main_window import MainWindow
from spectrum import LoadedSpectrum
from spectrum_align import find_line


class _FakeFit:
    """A placeholder fit; `visible = False` makes the redraw skip it (see
    tests/test_operations_menu.py)."""
    visible = False


def _counts(lines, seed, n=2000, background=20.0, sigma=3.0):
    """Poisson counts: a flat background plus Gaussian lines given as
    (centroid in bins, area)."""
    x = np.arange(n, dtype=float)
    mean = np.full(n, background)
    for centroid, area in lines:
        mean += area / (sigma * np.sqrt(2 * np.pi)) * np.exp(-0.5 * ((x - centroid) / sigma) ** 2)
    return np.random.default_rng(seed).poisson(mean).astype(np.int64)


def _add(main_window, name, data, active=False, axis=None, variance=None):
    path = os.path.join(tempfile.mkdtemp(), name)
    spectrum = LoadedSpectrum(path, data, "#1f77b4", variance=variance)
    spectrum.axis = axis
    spectrum.active = active
    main_window.spectra.append(spectrum)
    main_window._plot_data()
    return spectrum


def _message(main_window):
    return main_window.statusBar().currentMessage()


def _menu_named(main_window, title):
    for menu in main_window.findChildren(QMenu):
        if menu.title() == title:
            return menu
    return None


def _two(main_window, other_lines=((490.0, 10000), (980.0, 10000))):
    active = _add(main_window, "active.txt",
                  _counts([(500.0, 10000), (1000.0, 10000)], seed=1), active=True)
    other = _add(main_window, "other.txt", _counts(other_lines, seed=2))
    return active, other


def test_align_actions_in_operations_menu_with_shortcuts(qapp):
    main_window = MainWindow()
    menu = _menu_named(main_window, "&Operations")
    texts = [a.text() for a in menu.actions() if not a.isSeparator()]
    assert "Align Spectra to Peak" in texts
    assert "Undo Alignment" in texts
    assert texts.index("Align Spectra to Peak") == texts.index("Normalize Spectra") + 1
    assert main_window.align_action.shortcut() == QKeySequence("Ctrl+J")
    assert main_window.undo_alignment_action.shortcut() == QKeySequence("Ctrl+Shift+J")
    assert main_window.undo_alignment_action.isEnabled() is False
    assert main_window._alignment_undo == []


def test_align_disabled_with_fewer_than_two_visible_spectra(qapp):
    main_window = MainWindow()
    assert main_window.align_action.isEnabled() is False
    active = _add(main_window, "a.txt", _counts([(500.0, 10000)], seed=1), active=True)
    assert main_window.align_action.isEnabled() is False
    other = _add(main_window, "b.txt", _counts([(490.0, 10000)], seed=2))
    # The user can reach it: enabled, and it is the menu's own action.
    assert main_window.align_action.isEnabled() is True
    assert main_window.align_action in _menu_named(main_window, "&Operations").actions()
    other.visible = False
    main_window._plot_data()
    assert main_window.align_action.isEnabled() is False


def test_align_without_marks_shows_message_and_changes_nothing(qapp):
    main_window = MainWindow()
    active, other = _two(main_window)
    before = other.data.copy()
    main_window.align_action.trigger()
    assert "Mark the line" in _message(main_window)
    assert np.array_equal(other.data, before)
    assert main_window.undo_alignment_action.isEnabled() is False


def test_align_moves_the_other_spectrum_line_onto_the_active_one(qapp):
    main_window = MainWindow()
    active, other = _two(main_window)
    active_before = active.data.copy()
    other.fits = [_FakeFit()]
    main_window.fit_controller.state.pending_fit_click = 500.0
    main_window.align_action.trigger()

    ref = find_line(active.data, None, 500.0).centroid
    assert abs(find_line(other.data, other.variance, 500.0).centroid - ref) < 0.1
    assert abs(find_line(other.data, other.variance, 1000.0).centroid - 1000.0) < 0.3
    assert other.fits == []
    assert np.array_equal(active.data, active_before)
    message = _message(main_window)
    assert message.startswith("Aligned 1 spectra to channel ")
    assert "x1.02" in message
    assert main_window.undo_alignment_action.isEnabled() is True
    assert main_window.fit_controller.state.pending_fit_click is None


def test_align_with_region_uses_region_as_window(qapp):
    main_window = MainWindow()
    active = _add(main_window, "active.txt",
                  _counts([(470.0, 30000), (500.0, 10000)], seed=1), active=True)
    other = _add(main_window, "other.txt",
                 _counts([(465.0, 30000), (490.0, 10000)], seed=2))
    main_window.fit_controller.state.fit_region = (485.0, 510.0)
    main_window.align_action.trigger()
    ref = find_line(active.data, None, 500.0, window=(485.0, 510.0)).centroid
    assert abs(ref - 500.0) < 0.3
    # Aligning on the stronger 470 line (465 in the other: g = 1.011)
    # would put the other's 490 line at 495, not 500.
    assert abs(find_line(other.data, other.variance, 500.0,
                         window=(485.0, 510.0)).centroid - ref) < 0.1


def test_align_skips_a_spectrum_without_the_line_and_names_it(qapp):
    main_window = MainWindow()
    active, other = _two(main_window)
    flat = _add(main_window, "flat_one.txt", _counts([], seed=3))
    flat_before = flat.data.copy()
    main_window.fit_controller.state.pending_fit_click = 500.0
    main_window.align_action.trigger()
    message = _message(main_window)
    assert np.array_equal(flat.data, flat_before)
    assert "Skipped" in message
    assert "flat_one.txt" in message
    assert message.startswith("Aligned 1 spectra")


def test_align_leaves_hidden_spectra_alone(qapp):
    main_window = MainWindow()
    active, other = _two(main_window)
    hidden = _add(main_window, "hidden.txt", _counts([(490.0, 10000)], seed=4))
    hidden.visible = False
    main_window._plot_data()
    hidden_before = hidden.data.copy()
    main_window.fit_controller.state.pending_fit_click = 500.0
    main_window.align_action.trigger()
    assert np.array_equal(hidden.data, hidden_before)
    assert not np.array_equal(other.data, _counts([(490.0, 10000), (980.0, 10000)], seed=2))


def test_align_mixed_axes_uses_detector_channels(qapp):
    main_window = MainWindow()
    # The active: one bin per channel, a line at channel 8000 that is 24
    # channels wide (sigma). The other: 16-channel bins with an offset, its
    # line 2% low in channels. A region (active bins) around the line: 2%
    # of 8000 is about 3 FWHM, the edge of the single-mark search.
    active = _add(main_window, "fine.txt",
                  _counts([(8000.0, 200000)], seed=5, n=16384, sigma=24.0), active=True)
    axis = ChannelAxis(8.006, 16.0147)
    other_line = axis.to_index(8000.0 * 0.98)
    other = _add(main_window, "coarse.txt",
                 _counts([(other_line, 200000)], seed=6, n=1024, sigma=24.0 * 0.98 / 16.0147),
                 axis=axis)
    main_window.fit_controller.state.fit_region = (7750.0, 8100.0)
    main_window.align_action.trigger()
    assert main_window._alignment_undo, _message(main_window)
    ref = find_line(active.data, None, 7925.0, window=(7750.0, 8100.0)).centroid
    got = to_channel(axis, find_line(other.data, other.variance, axis.to_index(ref)).centroid)
    assert abs(got - ref) < 0.5   # detector channels, not coarse bins


def test_align_when_active_line_cannot_be_fitted_changes_nothing(qapp):
    main_window = MainWindow()
    active, other = _two(main_window)
    other_before = other.data.copy()
    main_window.fit_controller.state.pending_fit_click = 1500.0   # nothing there
    main_window.align_action.trigger()
    message = _message(main_window)
    assert message.startswith(
        "Align: the marked line could not be fitted in the active spectrum (")
    assert np.array_equal(other.data, other_before)
    assert main_window._alignment_undo == []


def test_undo_alignment_restores_data_variance_and_fits(qapp):
    main_window = MainWindow()
    active = _add(main_window, "active.txt",
                  _counts([(500.0, 10000)], seed=1), active=True)
    data = _counts([(490.0, 10000)], seed=2)
    variance = data.astype(float) * 1.5
    other = _add(main_window, "other.txt", data, variance=variance)
    fake = _FakeFit()
    other.fits = [fake]
    old_fits = other.fits
    main_window.fit_controller.state.pending_fit_click = 500.0
    main_window.align_action.trigger()
    assert other.data is not data
    assert main_window.undo_alignment_action.isEnabled() is True

    main_window.undo_alignment_action.trigger()
    assert other.data is data
    assert other.variance is variance
    assert other.fits is old_fits and other.fits == [fake]
    assert main_window.undo_alignment_action.isEnabled() is False
    assert _message(main_window) == "Alignment undone for 1 spectra."


def test_undo_alignment_skips_a_spectrum_changed_since(qapp):
    main_window = MainWindow()
    active = _add(main_window, "active.txt",
                  _counts([(500.0, 10000)], seed=1), active=True)
    first_data = _counts([(490.0, 10000)], seed=2)
    second_data = _counts([(495.0, 10000)], seed=3)
    first = _add(main_window, "first.txt", first_data)
    second = _add(main_window, "second.txt", second_data)
    main_window.fit_controller.state.pending_fit_click = 500.0
    main_window.align_action.trigger()
    assert len(main_window._alignment_undo) == 2

    main_window._apply_multiply(second, 2.0)
    multiplied = second.data
    main_window.undo_alignment_action.trigger()
    assert first.data is first_data
    assert second.data is multiplied
    message = _message(main_window)
    assert message.startswith("Alignment undone for 1 spectra.")
    assert "Not restored" in message
    assert "second.txt" in message


def test_aligned_spectra_can_be_added(qapp, monkeypatch):
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: warnings.append(a))
    main_window = MainWindow()
    active, other = _two(main_window)
    main_window.fit_controller.state.pending_fit_click = 500.0
    main_window.align_action.trigger()
    count = len(main_window.spectra)
    main_window._combine("add", active, other, 1)
    assert warnings == []
    assert len(main_window.spectra) == count + 1


def test_align_message_gives_energy_when_calibrated(qapp):
    from calibration import Calibration
    main_window = MainWindow()
    main_window._apply_calibration_change(Calibration(kind="linear", a=0.0, b=2.0), True)
    active, other = _two(main_window)
    main_window.fit_controller.state.pending_fit_click = 500.0
    main_window.align_action.trigger()
    message = _message(main_window)
    # The channel and its energy (E = 2 * channel), then the factor.
    found = re.match(r"Aligned 1 spectra to channel (\d+\.\d\d) \((\d+\.\d\d) keV\) \(x1\.02",
                     message)
    assert found, message
    channel, energy = map(float, found.groups())
    assert abs(channel - 500.0) < 0.1 and abs(energy - 2 * channel) < 0.02
    assert "Lost off the end: " in message and "counts in other.txt" in message
