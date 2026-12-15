"""Stored alignment regions: Operations > Add / Clear Alignment Region(s),
driven through the real window's actions."""

import os
import tempfile

import numpy as np
from matplotlib.colors import to_rgb
from PySide6.QtGui import QKeySequence
from PySide6.QtWidgets import QMenu

from calibration import Calibration
from channel_axis import ChannelAxis, axis_of, to_channel, to_index
from fit_mode import ALIGN_REGION_COLOR
from main_window import MainWindow
from spectrum import LoadedSpectrum


def _add(main_window, name, n=2000, active=False, axis=None):
    path = os.path.join(tempfile.mkdtemp(), name)
    spectrum = LoadedSpectrum(path, np.full(n, 20, dtype=np.int64), "#1f77b4")
    spectrum.axis = axis
    spectrum.active = active
    main_window.spectra.append(spectrum)
    main_window._plot_data()
    return spectrum


def _window(axis=None):
    main_window = MainWindow()
    active = _add(main_window, "active.txt", active=True, axis=axis)
    return main_window, active


def _message(main_window):
    return main_window.statusBar().currentMessage()


def _mark(main_window, lo, hi, bg=None):
    state = main_window.fit_controller.state
    state.fit_region = (lo, hi)
    state.bg_regions = list(bg or [])


def _menu_named(main_window, title):
    for menu in main_window.findChildren(QMenu):
        if menu.title() == title:
            return menu
    return None


def test_actions_in_operations_menu_with_shortcuts(qapp):
    main_window = MainWindow()
    menu = _menu_named(main_window, "&Operations")
    texts = [a.text() for a in menu.actions() if not a.isSeparator()]
    i = texts.index("Align Spectra to Peak")
    assert texts[i:i + 4] == ["Align Spectra to Peak", "Add Alignment Region",
                              "Clear Alignment Regions", "Undo Alignment"]
    assert main_window.add_alignment_region_action.shortcut() == QKeySequence("Ctrl+K")
    assert main_window.clear_alignment_regions_action.shortcut() == QKeySequence("Ctrl+Shift+K")
    assert main_window.rebin_action.shortcut() == QKeySequence("Ctrl+R")
    assert main_window._alignment_regions == []


def test_add_without_r_region_says_so_and_stores_nothing(qapp):
    main_window, _ = _window()
    main_window.add_alignment_region_action.trigger()
    assert _message(main_window) == "Mark a region (hold R, click twice) first."
    assert main_window._alignment_regions == []


def test_add_stores_region_in_detector_channels_and_clears_marks(qapp):
    axis = ChannelAxis(8.0, 4.0)
    main_window, active = _window(axis=axis)
    _mark(main_window, 100.0, 120.0)
    main_window.add_alignment_region_action.trigger()
    (region,) = main_window._alignment_regions
    assert region.lo == to_channel(axis_of(active), 100.0)
    assert region.hi == to_channel(axis_of(active), 120.0)
    assert region.background is None
    state = main_window.fit_controller.state
    assert state.fit_region is None and state.bg_regions == []
    assert _message(main_window) == (
        f"Alignment region 1 added (channels {region.lo:.1f}-{region.hi:.1f}). "
        "Mark another, or Ctrl+J to align.")


def test_add_keeps_both_b_regions_with_the_region(qapp):
    axis = ChannelAxis(8.0, 4.0)
    main_window, active = _window(axis=axis)
    _mark(main_window, 100.0, 120.0, bg=[(130.0, 140.0), (80.0, 90.0)])
    main_window.add_alignment_region_action.trigger()
    (region,) = main_window._alignment_regions
    ax = axis_of(active)
    assert region.background == (
        (to_channel(ax, 80.0), to_channel(ax, 90.0)),
        (to_channel(ax, 130.0), to_channel(ax, 140.0)))


def test_add_refuses_an_overlapping_region(qapp):
    main_window, _ = _window()
    _mark(main_window, 100.0, 120.0)
    main_window.add_alignment_region_action.trigger()
    _mark(main_window, 110.0, 130.0)
    main_window.add_alignment_region_action.trigger()
    assert len(main_window._alignment_regions) == 1
    assert "overlap" in _message(main_window)
    assert main_window.fit_controller.state.fit_region == (110.0, 130.0)


def test_stored_regions_are_drawn_as_numbered_bands(qapp):
    main_window, _ = _window()
    for lo, hi in ((100.0, 120.0), (500.0, 520.0)):
        _mark(main_window, lo, hi)
        main_window.add_alignment_region_action.trigger()
    main_window._plot_data()
    assert sorted(t.get_text() for t in main_window.axes.texts) == ["1", "2"]
    spans = [p for p in main_window.axes.patches
             if p.get_facecolor()[:3] == to_rgb(ALIGN_REGION_COLOR)]
    assert len(spans) == 2


def test_clear_empties_and_disables(qapp):
    main_window, _ = _window()
    assert main_window.clear_alignment_regions_action.isEnabled() is False
    assert main_window.add_alignment_region_action.isEnabled() is True
    _mark(main_window, 100.0, 120.0)
    main_window.add_alignment_region_action.trigger()
    assert main_window.clear_alignment_regions_action.isEnabled() is True
    main_window.clear_alignment_regions_action.trigger()
    assert main_window._alignment_regions == []
    assert main_window.clear_alignment_regions_action.isEnabled() is False
    assert _message(main_window) == "Alignment regions cleared."
    assert len(main_window.axes.texts) == 0


def test_current_r_region_already_stored_is_not_counted_twice(qapp):
    main_window, _ = _window()
    _mark(main_window, 100.0, 120.0)
    main_window.add_alignment_region_action.trigger()
    assert len(main_window._regions_for_alignment()) == 1
    _mark(main_window, 100.0, 120.0)
    assert len(main_window._regions_for_alignment()) == 1
    _mark(main_window, 500.0, 520.0)
    regions = main_window._regions_for_alignment()
    assert len(regions) == 2
    assert (regions[1].lo, regions[1].hi) == (500.0, 520.0)
    assert len(main_window._alignment_regions) == 1


def _bands(main_window):
    return [p for p in main_window.axes.patches
            if p.get_facecolor()[:3] == to_rgb(ALIGN_REGION_COLOR)]


def test_stored_regions_survive_reset_marks_and_closing_a_spectrum(qapp):
    main_window, active = _window()
    other = _add(main_window, "other.txt")
    _mark(main_window, 100.0, 120.0)
    main_window.add_alignment_region_action.trigger()
    before = list(main_window._alignment_regions)
    main_window.fit_controller.reset_marks()
    main_window._remove_spectrum(other.path)
    main_window._plot_data()
    assert main_window._alignment_regions == before
    assert len(_bands(main_window)) == 1
    assert [t.get_text() for t in main_window.axes.texts] == ["1"]


def test_band_extent_follows_calibration_display_units(qapp):
    main_window, active = _window()
    _mark(main_window, 100.0, 120.0)
    main_window.add_alignment_region_action.trigger()
    main_window._apply_calibration_change(Calibration(kind="linear", a=1.0, b=2.0), True)
    main_window._plot_data()
    (region,) = main_window._alignment_regions
    axis = axis_of(active)
    expected = sorted(main_window.channel_to_display(to_index(axis, c))
                      for c in (region.lo, region.hi))
    (band,) = _bands(main_window)
    x0 = band.get_x()
    got = sorted((x0, x0 + band.get_width()))
    assert np.allclose(got, expected)
    assert expected[0] == 1.0 + 2.0 * region.lo
