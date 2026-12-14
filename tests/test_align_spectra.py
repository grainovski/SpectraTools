"""End-to-end tests of Operations > Align Spectra to Peak and Undo Alignment,
driven through the real window's menu actions."""

import math
import os
import re
import tempfile

import numpy as np
from PySide6.QtGui import QKeySequence
from PySide6.QtWidgets import QMenu, QMessageBox

from channel_axis import ChannelAxis, to_channel
from main_window import MainWindow
from spectrum import LoadedSpectrum
from histogram_io import load_histogram
from spectrum_align import find_line, stretch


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
    assert message.startswith("Aligned 1 spectrum to channel ")
    assert ": other.txt x1.02" in message
    assert "two lines" not in message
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
    assert message.startswith("Aligned 1 spectrum to")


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
    assert _message(main_window) == "Alignment undone for 1 spectrum."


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
    assert message.startswith("Alignment undone for 1 spectrum.")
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
    found = re.match(r"Aligned 1 spectrum to channel (\d+\.\d\d) \((\d+\.\d\d) keV\): other\.txt x1\.02",
                     message)
    assert found, message
    channel, energy = map(float, found.groups())
    assert abs(channel - 500.0) < 0.1 and abs(energy - 2 * channel) < 0.02
    assert "Lost off the end: " in message and "counts in other.txt" in message


def test_reload_after_align_takes_the_file_variance_not_the_stretched_one(qapp):
    main_window = MainWindow()
    active = _add(main_window, "active.txt",
                  _counts([(500.0, 10000)], seed=1), active=True)
    path = os.path.join(tempfile.mkdtemp(), "run2.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(str(int(v)) for v in _counts([(490.0, 10000)], seed=2)))
    other = LoadedSpectrum(path, load_histogram(path), "#ff7f0e")
    main_window.spectra.append(other)
    main_window._plot_data()
    main_window.fit_controller.state.pending_fit_click = 500.0
    main_window.align_action.trigger()
    assert other.variance is not None          # the stretch's variance

    active.active, other.active = False, True
    main_window._plot_data()
    assert main_window.reload_spectrum_action.isEnabled()
    main_window.reload_spectrum_action.trigger()
    assert other.variance is None
    assert np.array_equal(other.data, load_histogram(path))


def test_small_loss_off_the_end_is_not_reported(qapp):
    main_window = MainWindow()
    # g = 1.002: about 4 background bins (80 counts of ~60000) fall off.
    _two(main_window, other_lines=((499.0, 10000), (998.0, 10000)))
    main_window.fit_controller.state.pending_fit_click = 500.0
    main_window.align_action.trigger()
    message = _message(main_window)
    assert message.startswith("Aligned 1 spectrum"), message
    assert "Lost off the end" not in message


def test_long_lists_in_the_message_are_capped(qapp):
    main_window = MainWindow()
    _add(main_window, "active.txt", _counts([(500.0, 10000)], seed=1), active=True)
    for k in range(4):
        _add(main_window, f"run{k}.txt", _counts([(490.0 + k, 10000)], seed=10 + k))
    for k in range(4):
        _add(main_window, f"flat{k}.txt", _counts([], seed=20 + k))
    main_window.fit_controller.state.pending_fit_click = 500.0
    main_window.align_action.trigger()
    message = _message(main_window)
    assert message.startswith("Aligned 4 spectra to channel "), message
    assert "run0.txt x1.0" in message and "run2.txt x1.0" in message
    assert "run3.txt" not in message
    assert "flat0.txt (" in message and "flat3.txt" not in message
    # Factors, skipped and lost-off-the-end each show 3 of 4.
    assert message.count("and 1 more") == 3


def test_two_lines_in_the_search_window_are_pointed_out(qapp):
    main_window = MainWindow()
    _two(main_window, other_lines=((490.0, 10000), (515.0, 10000)))
    main_window.fit_controller.state.pending_fit_click = 500.0
    main_window.align_action.trigger()
    message = _message(main_window)
    assert "other.txt: two lines in the search window, check it or mark a region" in message
    assert "active.txt: two lines" not in message


def test_undo_after_closing_one_aligned_spectrum_restores_the_other(qapp):
    main_window = MainWindow()
    _add(main_window, "active.txt", _counts([(500.0, 10000)], seed=1), active=True)
    first_data = _counts([(490.0, 10000)], seed=2)
    first = _add(main_window, "first.txt", first_data)
    second = _add(main_window, "second.txt", _counts([(495.0, 10000)], seed=3))
    main_window.fit_controller.state.pending_fit_click = 500.0
    main_window.align_action.trigger()
    main_window._remove_spectrum(second.path)
    assert main_window.undo_alignment_action.isEnabled() is True
    main_window.undo_alignment_action.trigger()
    assert first.data is first_data
    assert _message(main_window) == "Alignment undone for 1 spectrum."


def test_undo_is_disabled_when_every_aligned_spectrum_is_closed(qapp):
    main_window = MainWindow()
    active, other = _two(main_window)
    third = _add(main_window, "third.txt", _counts([(500.0, 3000)], seed=7))
    main_window.fit_controller.state.pending_fit_click = 500.0
    main_window.align_action.trigger()
    assert main_window.undo_alignment_action.isEnabled() is True
    main_window._remove_spectrum(other.path)
    assert len(main_window._alignment_undo) == 1      # the third remains
    assert main_window.undo_alignment_action.isEnabled() is True
    main_window._remove_spectrum(third.path)
    assert main_window._alignment_undo == []
    assert main_window.undo_alignment_action.isEnabled() is False


def test_align_with_a_coarse_active_axis_and_a_single_mark(qapp):
    main_window = MainWindow()
    active_axis = ChannelAxis(8.006, 16.0147)
    active = _add(main_window, "coarse.txt",
                  _counts([(500.0, 200000)], seed=8, n=1024), active=True, axis=active_axis)
    other_axis = ChannelAxis(4.0, 8.0)
    target = active_axis.to_channel(500.0)
    other = _add(main_window, "finer.txt",
                 _counts([(other_axis.to_index(0.99 * target), 200000)], seed=9, n=2048,
                         sigma=3.0 * 16.0147 * 0.99 / 8.0),
                 axis=other_axis)
    main_window.fit_controller.state.pending_fit_click = 500.0   # active BINS
    main_window.align_action.trigger()
    assert main_window._alignment_undo, _message(main_window)
    ref = active_axis.to_channel(find_line(active.data, None, 500.0).centroid)
    got = other_axis.to_channel(
        find_line(other.data, other.variance, other_axis.to_index(ref)).centroid)
    assert abs(got - ref) < 0.5


def test_a_line_far_from_the_expected_position_is_aligned_but_pointed_out(qapp):
    main_window = MainWindow()
    # The active line: FWHM about 7 channels. The other's is 17 channels
    # low, more than ALIGN_FAR_LINE_FWHM (2) FWHM but inside the +-3 FWHM
    # search window.
    _, other = _two(main_window, other_lines=((483.0, 10000), (966.0, 10000)))
    main_window.fit_controller.state.pending_fit_click = 500.0
    main_window.align_action.trigger()
    message = _message(main_window)
    assert main_window._alignment_undo, message
    assert "other.txt x1.03" in message
    assert re.search(r"other\.txt: line found 1[67]\.\d channels from the expected "
                     r"position, check it or mark a region\.", message), message


def test_a_line_near_the_expected_position_is_not_pointed_out(qapp):
    main_window = MainWindow()
    _two(main_window)     # 10 channels low: under 2 FWHM
    main_window.fit_controller.state.pending_fit_click = 500.0
    main_window.align_action.trigger()
    assert "line found" not in _message(main_window)


def test_search_window_is_at_least_two_bins_of_a_coarse_spectrum(qapp, monkeypatch):
    import main_window as main_window_module

    # The coarse line is 1.5 coarse bins (24 channels) sigma against the
    # active line's 2 channels: a line that narrow cannot be fitted in
    # 16-channel bins, and only the window is tested here, so the width
    # match (tests/test_audit742_align.py) is turned off.
    monkeypatch.setattr(main_window_module, "ALIGN_WIDTH_MATCH", (0.0, math.inf))

    def run():
        main_window = MainWindow()
        _add(main_window, "fine.txt",
             _counts([(8000.0, 50000)], seed=5, n=16384, sigma=2.0), active=True)
        axis = ChannelAxis(8.006, 16.0147)
        # 24 channels (1.5 coarse bins) low; the active line's +-3 FWHM is
        # +-14 channels, under one coarse bin either side.
        other = _add(main_window, "coarse.txt",
                     _counts([(axis.to_index(8000.0 * 0.997), 200000)],
                             seed=6, n=1024, sigma=1.5), axis=axis)
        main_window.fit_controller.state.pending_fit_click = 8000.0
        main_window.align_action.trigger()
        return main_window, other

    main_window, _ = run()
    message = _message(main_window)
    assert main_window._alignment_undo, message
    assert "coarse.txt x1.003" in message
    # Without the widening the line is outside the window.
    monkeypatch.setattr(main_window_module, "ALIGN_MIN_WINDOW_BINS", 0.0)
    main_window, _ = run()
    assert main_window._alignment_undo == []
    assert "Skipped: coarse.txt (" in _message(main_window)


def test_lost_counts_of_a_subtracted_spectrum_are_measured_against_its_counts(qapp):
    main_window = MainWindow()
    _add(main_window, "active.txt",
         _counts([(500.0, 10000), (1000.0, 10000)], seed=1), active=True)
    raw = _counts([(499.0, 10000), (998.0, 10000)], seed=2).astype(float)
    data = raw - raw.mean()       # nets to about zero
    _add(main_window, "sub.txt", data, variance=raw.copy())
    # What falls off is small against the counts but not against the net.
    lost = stretch(data, raw, None, 500.0 / 499.0)[2]
    assert abs(lost) > 0.005 * abs(data.sum())
    assert abs(lost) < 0.005 * np.abs(data).sum()
    main_window.fit_controller.state.pending_fit_click = 500.0
    main_window.align_action.trigger()
    message = _message(main_window)
    assert message.startswith("Aligned 1 spectrum"), message
    assert "Lost off the end" not in message
