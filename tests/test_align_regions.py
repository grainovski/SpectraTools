"""Stored alignment regions: Operations > Add / Clear Alignment Region(s),
driven through the real window's actions."""

import os
import re
import tempfile

import numpy as np
import pytest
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


def test_add_refuses_a_zero_width_region(qapp):
    main_window, _ = _window()
    _mark(main_window, 100.0, 100.0)
    main_window.add_alignment_region_action.trigger()
    assert _message(main_window) == (
        "Mark a region of more than one channel (hold R, click twice at its edges).")
    assert main_window._alignment_regions == []
    assert main_window.fit_controller.state.fit_region == (100.0, 100.0)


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


# --- Align Spectra to two or more regions (the straight-line map) ---------

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_NA22_ACTIVE = os.path.join(
    _REPO, "Na22_261126_ANI_STEF_180", "UNFILTERED",
    "CH1@DT5780SCP_58363_Espectrum_Na22_261126_ANI_STEF_20261126_115128.txt")
_NA22_OTHER = os.path.join(
    _REPO, "Na22_112726", "FILTERED",
    "CH1@DT5780SCP_58363_EspectrumF_Na22_112726_20261127_161238.txt")

#: The other spectrum's channel x shows what the active one shows at
#: A + B*x (an offset AND a gain).
_A, _B = 15.0, 1.01
_LINES = (500.0, 1500.0)
_REGIONS = ((460.0, 530.0), (1440.0, 1530.0))


def _lines(centroids, seed, n=2000, background=20.0, sigma=3.0, area=20000.0):
    """Poisson counts: a flat background plus Gaussian lines (in bins)."""
    x = np.arange(n, dtype=float)
    mean = np.full(n, background)
    for c in centroids:
        mean += area / (sigma * np.sqrt(2 * np.pi)) * np.exp(-0.5 * ((x - c) / sigma) ** 2)
    return np.random.default_rng(seed).poisson(mean).astype(np.int64)


def _spectrum(main_window, name, data, active=False, axis=None):
    path = os.path.join(tempfile.mkdtemp(), name)
    spectrum = LoadedSpectrum(path, data, "#1f77b4")
    spectrum.axis = axis
    spectrum.active = active
    main_window.spectra.append(spectrum)
    main_window._plot_data()
    return spectrum


def _drifted(centroids):
    """Where the other spectrum has the active spectrum's lines."""
    return [(c - _A) / _B for c in centroids]


def _pair(lines=_LINES, other_lines=None, other_name="other.txt"):
    main_window = MainWindow()
    active = _spectrum(main_window, "active.txt", _lines(lines, seed=1), active=True)
    other_lines = _drifted(lines) if other_lines is None else other_lines
    other = _spectrum(main_window, other_name,
                      _lines(other_lines, seed=2, sigma=3.0 / _B))
    return main_window, active, other


def _store(main_window, regions):
    for lo, hi in regions:
        _mark(main_window, lo, hi)
        main_window.add_alignment_region_action.trigger()


def _centroid(spectrum, lo, hi):
    from spectrum_align import find_line
    data = np.asarray(spectrum.data, dtype=float)
    return find_line(data, spectrum.variance, 0.5 * (lo + hi), (lo, hi),
                     fit_region=True).centroid


def test_two_regions_correct_gain_and_offset(qapp):
    main_window, active, other = _pair()
    active_before = active.data.copy()
    _store(main_window, _REGIONS[:1])
    _mark(main_window, *_REGIONS[1])
    main_window.align_action.trigger()
    fwhm = 3.0 * 2.3548
    for lo, hi in _REGIONS:
        assert abs(_centroid(other, lo, hi) - _centroid(active, lo, hi)) < 0.05 * fwhm
    assert np.array_equal(active.data, active_before)
    assert _message(main_window).startswith("Aligned 1 spectrum at 2 regions")

    # One region stretches about channel 0: the far line stays off.
    main_window, active, other = _pair()
    _mark(main_window, *_REGIONS[0])
    main_window.align_action.trigger()
    far = abs(_centroid(other, 1400.0, 1600.0) - _centroid(active, 1400.0, 1600.0))
    assert far > fwhm


def test_last_ctrl_k_is_optional(qapp):
    first, _, other_first = _pair()
    _store(first, _REGIONS[:1])
    _mark(first, *_REGIONS[1])
    first.align_action.trigger()

    second, _, other_second = _pair()
    _store(second, _REGIONS)
    second.align_action.trigger()
    assert np.array_equal(other_first.data, other_second.data)
    assert np.array_equal(other_first.variance, other_second.variance)


def test_one_stored_region_behaves_as_today(qapp):
    stored, _, other_stored = _pair()
    _store(stored, _REGIONS[:1])
    stored.align_action.trigger()

    marked, _, other_marked = _pair()
    _mark(marked, *_REGIONS[0])
    marked.align_action.trigger()
    assert np.allclose(other_stored.data, other_marked.data, rtol=0, atol=1e-9)
    assert _message(stored) == _message(marked)
    assert _message(stored).startswith("Aligned 1 spectrum to channel ")
    assert stored._alignment_regions == []


def test_three_regions_report_chi2(qapp):
    lines = (400.0, 1000.0, 1600.0)
    main_window, _, other = _pair(lines=lines)
    _store(main_window, [(c - 40.0, c + 25.0) for c in lines])
    main_window.align_action.trigger()
    message = _message(main_window)
    assert message.startswith("Aligned 1 spectrum at 3 regions")
    assert "χ²/ν" in message


def test_message_gives_a_and_b_with_errors(qapp):
    main_window, _, _ = _pair()
    _store(main_window, _REGIONS)
    main_window.align_action.trigger()
    message = _message(main_window)
    assert re.search(r"other\.txt x' = [-\d.]+\(\d+\) \+ [\d.]+\(\d+\)·x", message), message
    assert "(channels " in message
    assert "χ²/ν" not in message


def test_spectrum_missing_one_line_is_skipped_and_named(qapp):
    main_window, active, other = _pair()
    # Its range ends at bin 1300, below the second line: nothing there.
    # (A flat noisy background is not used: a region fit can find a
    # "line" in noise, which is find_line's business, not this test's.)
    counts = _lines(_drifted(_LINES)[:1], seed=3, sigma=3.0 / _B)
    counts[1300:] = 0
    lacking = _spectrum(main_window, "lacking.txt", counts)
    before = lacking.data.copy()
    _store(main_window, _REGIONS)
    main_window.align_action.trigger()
    message = _message(main_window)
    skipped = message.split("Skipped:")[1]
    assert "lacking.txt (region 2: " in skipped
    assert np.array_equal(lacking.data, before)
    assert "Aligned 1 spectrum at 2 regions" in message
    assert "other.txt x' = " in message


def test_regions_too_close_refuse_everything(qapp):
    main_window, active, other = _pair(lines=(500.0, 525.0))
    before = other.data.copy()
    _store(main_window, [(470.0, 512.0), (513.0, 560.0)])
    main_window.align_action.trigger()
    assert _message(main_window) == (
        "Align: regions 1 and 2 are too close to fix a gain and an offset.")
    assert np.array_equal(other.data, before)
    assert main_window.undo_alignment_action.isEnabled() is False
    assert len(main_window._alignment_regions) == 2


def test_multi_region_all_skipped_keeps_stored_regions_and_current_marks(qapp):
    main_window, active, other = _pair()
    counts = _lines(_drifted(_LINES)[:1], seed=3, sigma=3.0 / _B)
    counts[1300:] = 0
    lacking = _spectrum(main_window, "lacking.txt", counts)
    main_window.spectra.remove(other)
    main_window._plot_data()
    before = lacking.data.copy()
    _store(main_window, [_REGIONS[0]])
    _mark(main_window, *_REGIONS[1])
    main_window.align_action.trigger()
    assert "Skipped:" in _message(main_window)
    assert np.array_equal(lacking.data, before)
    assert main_window.undo_alignment_action.isEnabled() is False
    assert len(main_window._alignment_regions) == 1
    assert main_window.fit_controller.state.fit_region == _REGIONS[1]


def test_one_region_all_skipped_still_resets_marks(qapp):
    main_window, active, other = _pair(lines=(500.0,), other_lines=[])
    other.data[:] = 0
    _mark(main_window, 470.0, 530.0)
    main_window.align_action.trigger()
    assert "Skipped:" in _message(main_window)
    assert main_window.fit_controller.state.fit_region is None


def test_current_region_overlapping_a_stored_one_refuses_at_align(qapp):
    main_window, active, other = _pair()
    _store(main_window, [_REGIONS[0]])
    lo, hi = _REGIONS[0]
    _mark(main_window, lo + 10.0, hi + 10.0)
    data_before, active_before = other.data.copy(), active.data.copy()
    stored = list(main_window._alignment_regions)
    main_window.align_action.trigger()
    assert _message(main_window) == "Align: regions 1 and 2 overlap."
    assert np.array_equal(other.data, data_before)
    assert np.array_equal(active.data, active_before)
    assert main_window.undo_alignment_action.isEnabled() is False
    assert main_window._alignment_undo == []
    assert main_window._alignment_regions == stored
    assert main_window.fit_controller.state.fit_region == (lo + 10.0, hi + 10.0)


def test_active_region_unfittable_changes_nothing(qapp):
    main_window, active, other = _pair(lines=(500.0,), other_lines=_drifted([500.0]))
    before = other.data.copy()
    _store(main_window, [_REGIONS[0], (1200.0, 1260.0)])
    main_window.align_action.trigger()
    assert _message(main_window).startswith(
        "Align: region 2 could not be fitted in the active spectrum (")
    assert np.array_equal(other.data, before)
    assert main_window.undo_alignment_action.isEnabled() is False
    assert len(main_window._alignment_regions) == 2


def test_two_regions_mixed_axes_use_detector_channels(qapp):
    # The active spectrum is one channel per bin; the other is two
    # channels per bin, from channel 1. Regions and lines are channels.
    coarse = ChannelAxis(1.0, 2.0)
    main_window = MainWindow()
    active = _spectrum(main_window, "active.txt", _lines(_LINES, seed=1), active=True)
    other_bins = [to_index(coarse, c) for c in _drifted(_LINES)]
    other = _spectrum(main_window, "other.txt",
                      _lines(other_bins, seed=2, n=1000, sigma=3.0 / _B / 2.0),
                      axis=coarse)
    _store(main_window, _REGIONS)
    main_window.align_action.trigger()
    assert "Aligned 1 spectrum at 2 regions" in _message(main_window)
    fwhm = 3.0 * 2.3548
    for lo, hi in _REGIONS:
        got = to_channel(coarse, _centroid(other, to_index(coarse, lo), to_index(coarse, hi)))
        assert abs(got - _centroid(active, lo, hi)) < 0.1 * fwhm


def test_undo_after_two_region_align_restores_everything(qapp):
    main_window, active, other = _pair()
    other.fits = [type("_FakeFit", (), {"visible": False})()]
    before = (other.data.copy(), other.variance, list(other.fits),
              getattr(other, "variance_floor", 1.0))
    _store(main_window, _REGIONS)
    main_window.align_action.trigger()
    assert not np.array_equal(other.data, before[0])
    assert other.fits == []
    assert main_window.undo_alignment_action.isEnabled() is True
    main_window.undo_alignment_action.trigger()
    assert np.array_equal(other.data, before[0])
    assert other.variance is before[1]
    assert other.fits == before[2]
    assert other.variance_floor == before[3]
    assert _message(main_window) == "Alignment undone for 1 spectrum."


def test_stored_regions_cleared_after_success_kept_after_refusal(qapp):
    main_window, _, _ = _pair(lines=(500.0,), other_lines=_drifted([500.0]))
    _store(main_window, [_REGIONS[0], (1200.0, 1260.0)])
    main_window.align_action.trigger()
    assert len(main_window._alignment_regions) == 2

    main_window, _, _ = _pair()
    _store(main_window, _REGIONS)
    main_window.align_action.trigger()
    assert main_window._alignment_regions == []
    assert main_window.clear_alignment_regions_action.isEnabled() is False
    assert len(_bands(main_window)) == 0


def test_real_na22_gain_drift_aligned_at_511_and_1275(qapp):
    from histogram_io import load_histogram
    for path in (_NA22_ACTIVE, _NA22_OTHER):
        if not os.path.exists(path):
            pytest.skip(f"real-data file not found: {path}")
    main_window = MainWindow()
    active = LoadedSpectrum(_NA22_ACTIVE, load_histogram(_NA22_ACTIVE), "#1f77b4")
    active.active = True
    other = LoadedSpectrum(_NA22_OTHER, load_histogram(_NA22_OTHER), "#ff7f0e")
    main_window.spectra.extend([active, other])
    main_window._plot_data()
    # 511 keV near channel 2189 (2200 in the other run), 1275 keV near
    # 5386 (5415): generous regions around both.
    regions = ((2050.0, 2330.0), (5200.0, 5600.0))
    lines_before = [abs(_centroid(other, lo, hi) - _centroid(active, lo, hi))
                    for lo, hi in regions]
    assert lines_before[0] > 5.0 and lines_before[1] > 20.0
    _store(main_window, regions)
    main_window.align_action.trigger()
    message = _message(main_window)
    assert message.startswith("Aligned 1 spectrum at 2 regions"), message
    from spectrum_align import find_line
    for lo, hi in regions:
        ref = find_line(np.asarray(active.data, float), active.variance,
                        0.5 * (lo + hi), (lo, hi), fit_region=True)
        got = _centroid(other, lo, hi)
        assert abs(got - ref.centroid) < 0.2 * ref.fwhm, (lo, got, ref)


def test_two_regions_with_a_real_offset_give_no_far_line_note(qapp):
    # The lines are 15-20 channels from the active ones (more than
    # ALIGN_FAR_LINE_FWHM FWHM), but two points lie on the map exactly.
    main_window, _, _ = _pair()
    _store(main_window, _REGIONS)
    main_window.align_action.trigger()
    message = _message(main_window)
    assert message.startswith("Aligned 1 spectrum at 2 regions"), message
    assert "off the straight line" not in message
    assert "channels from the expected position" not in message


def test_three_regions_note_names_the_non_linear_one(qapp):
    lines = (400.0, 1000.0, 1600.0)
    other_lines = _drifted(lines)
    other_lines[1] += 30.0          # region 2 off the straight line
    main_window, _, _ = _pair(lines=lines, other_lines=other_lines)
    _store(main_window, [(c - 50.0, c + 40.0) for c in lines])
    main_window.align_action.trigger()
    message = _message(main_window)
    assert message.startswith("Aligned 1 spectrum at 3 regions"), message
    assert re.search(r"other\.txt: region 2 is [\d.]+ channels off the straight "
                     r"line through all regions, check it\.", message), message
    assert "region 1 is" not in message and "region 3 is" not in message


def _coarse_active_pair():
    """The active spectrum at two channels per bin from channel 1; the
    other one channel per bin, drifted by _A + _B*x."""
    coarse = ChannelAxis(1.0, 2.0)
    main_window = MainWindow()
    active = _spectrum(main_window, "active.txt",
                       _lines([to_index(coarse, c) for c in _LINES], seed=1,
                              n=1000, sigma=1.5),
                       active=True, axis=coarse)
    other = _spectrum(main_window, "other.txt",
                      _lines(_drifted(_LINES), seed=2, sigma=3.0 / _B))
    return main_window, active, other, coarse


def test_coarse_active_axis_one_stored_region_and_two_regions(qapp):
    # Regions are marked in the active spectrum's (coarse) bins.
    bins = [(to_index(ChannelAxis(1.0, 2.0), lo), to_index(ChannelAxis(1.0, 2.0), hi))
            for lo, hi in _REGIONS]

    stored, _, other_stored, _ = _coarse_active_pair()
    _store(stored, bins[:1])
    stored.align_action.trigger()
    marked, _, other_marked, _ = _coarse_active_pair()
    _mark(marked, *bins[0])
    marked.align_action.trigger()
    assert _message(stored).startswith("Aligned 1 spectrum to channel ")
    assert np.allclose(other_stored.data, other_marked.data, rtol=0, atol=1e-9)
    assert _message(stored) == _message(marked)

    main_window, active, other, coarse = _coarse_active_pair()
    _store(main_window, bins)
    main_window.align_action.trigger()
    assert _message(main_window).startswith("Aligned 1 spectrum at 2 regions")
    fwhm = 3.0 * 2.3548
    for (lo, hi), (blo, bhi) in zip(_REGIONS, bins):
        ref = to_channel(coarse, _centroid(active, blo, bhi))
        assert abs(_centroid(other, lo, hi) - ref) < 0.1 * fwhm


def test_calibrated_message_gives_the_regions_in_kev(qapp):
    main_window, _, _ = _pair()
    main_window._apply_calibration_change(Calibration(kind="linear", a=1.0, b=2.0), True)
    _store(main_window, _REGIONS)
    main_window.align_action.trigger()
    message = _message(main_window)
    match = re.match(r"Aligned 1 spectrum at 2 regions \(channels ([\d.]+), ([\d.]+) "
                     r"/ ([\d.]+), ([\d.]+) keV\): ", message)
    assert match, message
    c1, c2, e1, e2 = map(float, match.groups())
    assert abs(e1 - (1.0 + 2.0 * c1)) < 0.02 and abs(e2 - (1.0 + 2.0 * c2)) < 0.02


def test_three_regions_unknown_chi2_says_n_a(qapp, monkeypatch):
    import dataclasses
    import main_window as mw_module
    real = mw_module.linear_map
    monkeypatch.setattr(mw_module, "linear_map", lambda *args: dataclasses.replace(
        real(*args), chi2_ndf=float("nan")))
    lines = (400.0, 1000.0, 1600.0)
    main_window, _, _ = _pair(lines=lines)
    _store(main_window, [(c - 40.0, c + 25.0) for c in lines])
    main_window.align_action.trigger()
    assert ", χ²/ν n/a" in _message(main_window)


def test_two_lines_note_in_a_region_says_check_it_only(qapp, monkeypatch):
    import dataclasses
    import main_window as mw_module
    real = mw_module.find_line
    monkeypatch.setattr(mw_module, "find_line", lambda *args, **kwargs: dataclasses.replace(
        real(*args, **kwargs), others=1))
    main_window, _, _ = _pair()
    _store(main_window, _REGIONS)
    main_window.align_action.trigger()
    message = _message(main_window)
    assert ("active.txt, region 1: two lines in the search window, check it."
            in message), message
    assert "other.txt, region 1: two lines in the search window, check it." in message
    assert "mark a region" not in message


# --- Align Spectra to four or more regions (the quadratic map) ------------

_QA, _QB, _QC = 10.0, 0.99, 3e-6
_QUAD_LINES = (300.0, 800.0, 1300.0, 1800.0)


def _quad_drifted(centroids, a=_QA, b=_QB, c=_QC):
    """Where the other spectrum has the active lines: the positive root x
    of a + b*x + c*x**2 = centroid."""
    return [(-b + np.sqrt(b * b + 4.0 * c * (p - a))) / (2.0 * c) for p in centroids]


def _quad_pair(lines=_QUAD_LINES, other_lines=None):
    main_window = MainWindow()
    _spectrum(main_window, "active.txt", _lines(lines, seed=1), active=True)
    other_lines = _quad_drifted(lines) if other_lines is None else other_lines
    other = _spectrum(main_window, "other.txt", _lines(other_lines, seed=2))
    return main_window, other


def _quad_regions(lines=_QUAD_LINES):
    return [(c - 40.0, c + 40.0) for c in lines]


def test_four_regions_fit_a_quadratic_and_report_c(qapp):
    main_window, other = _quad_pair()
    active = main_window.spectra[0]
    _store(main_window, _quad_regions())
    main_window.align_action.trigger()
    message = _message(main_window)
    assert message.startswith("Aligned 1 spectrum at 4 regions"), message
    assert re.search(r"x' = .*\(\d+\) \+ .*\(\d+\)·x [+−] [\d.]+\(\d+\)·x², χ²/ν", message), message
    assert "+ -" not in message
    for lo, hi in _quad_regions():
        assert abs(_centroid(other, lo, hi) - _centroid(active, lo, hi)) < 0.3, (lo, hi)


def test_quadratic_term_is_signed_as_an_operator():
    from main_window import _quadratic_term, _with_error
    assert _quadratic_term(3.96e-6, 1.6e-7) == f"+ {_with_error(3.96e-6, 1.6e-7)}·x²"
    assert _quadratic_term(-3.96e-6, 1.6e-7) == f"− {_with_error(3.96e-6, 1.6e-7)}·x²"
    assert _quadratic_term(-3.96e-6, 1.6e-7).startswith("− 0.0000039")
    assert "-" not in _quadratic_term(-3.96e-6, 1.6e-7)


def test_quadratic_term_without_an_error_keeps_significant_digits():
    from main_window import _quadratic_term, _with_error
    for err in (float("nan"), 0.0):
        assert _quadratic_term(3.0e-6, err) == "+ 3e-06·x²"
        assert _quadratic_term(-3.96e-6, err) == "− 3.96e-06·x²"
    # a and b keep their 4 decimals
    assert _with_error(1.02991, float("nan")) == "1.0299"


def test_three_regions_stay_linear(qapp):
    lines = (400.0, 1000.0, 1600.0)
    main_window, _, _ = _pair(lines=lines)
    _store(main_window, [(c - 40.0, c + 25.0) for c in lines])
    main_window.align_action.trigger()
    message = _message(main_window)
    assert message.startswith("Aligned 1 spectrum at 3 regions"), message
    assert "x²" not in message
    assert "χ²/ν" in message


def test_quadratic_that_turns_back_skips_that_spectrum(qapp, monkeypatch):
    import dataclasses
    import main_window as mw_module
    real = mw_module.quadratic_map
    calls = []

    def patched(*args):
        calls.append(1)
        result = real(*args)
        if len(calls) == 1:
            # a + b*x + c*x**2 with c = -1e-3 falls from channel ~500 on.
            return dataclasses.replace(result, c=-1e-3)
        return result

    monkeypatch.setattr(mw_module, "quadratic_map", patched)
    main_window, other = _quad_pair()
    third = _spectrum(main_window, "third.txt", _lines(_quad_drifted(_QUAD_LINES), seed=3))
    before = other.data.copy()
    _store(main_window, _quad_regions())
    main_window.align_action.trigger()
    message = _message(main_window)
    skipped = message.split("Skipped:")[1]
    assert "other.txt (" in skipped and "turns back" in skipped, message
    assert np.array_equal(other.data, before)
    assert "third.txt x' = " in message.split("Skipped:")[0]


def test_four_regions_far_line_note_uses_the_quadratic_residual(qapp):
    main_window, _ = _quad_pair()
    _store(main_window, _quad_regions())
    main_window.align_action.trigger()
    message = _message(main_window)
    assert message.startswith("Aligned 1 spectrum at 4 regions"), message
    assert "channels off the" not in message
    assert "channels from the expected position" not in message

    lines = list(_quad_drifted(_QUAD_LINES))
    lines[2] += 10.0 * 3.0 * 2.3548    # region 3, ten FWHM off
    main_window, _ = _quad_pair(other_lines=lines)
    _store(main_window, [(c - 120.0, c + 120.0) for c in _QUAD_LINES])
    main_window.align_action.trigger()
    message = _message(main_window)
    assert message.startswith("Aligned 1 spectrum at 4 regions"), message
    assert re.search(r"other\.txt: region 3 is [\d.]+ channels off the quadratic "
                     r"through all regions, check it\.", message), message
    assert "straight line" not in message


def test_undo_after_quadratic_align_restores_everything(qapp):
    main_window, other = _quad_pair()
    other.fits = [type("_FakeFit", (), {"visible": False})()]
    before = (other.data.copy(), other.variance, list(other.fits),
              getattr(other, "variance_floor", 1.0))
    _store(main_window, _quad_regions())
    main_window.align_action.trigger()
    assert not np.array_equal(other.data, before[0])
    assert other.fits == []
    main_window.undo_alignment_action.trigger()
    assert np.array_equal(other.data, before[0])
    assert other.variance is before[1]
    assert other.fits == before[2]
    assert other.variance_floor == before[3]
    assert _message(main_window) == "Alignment undone for 1 spectrum."


def test_four_regions_coarse_other_axis_map_in_channels(qapp):
    coarse = ChannelAxis(1.0, 2.0)
    main_window = MainWindow()
    active = _spectrum(main_window, "active.txt", _lines(_QUAD_LINES, seed=1), active=True)
    bins = [to_index(coarse, c) for c in _quad_drifted(_QUAD_LINES)]
    other = _spectrum(main_window, "other.txt",
                      _lines(bins, seed=2, n=1100, sigma=1.5), axis=coarse)
    _store(main_window, _quad_regions())
    main_window.align_action.trigger()
    message = _message(main_window)
    assert message.startswith("Aligned 1 spectrum at 4 regions"), message
    for lo, hi in _quad_regions():
        got = to_channel(coarse, _centroid(other, to_index(coarse, lo), to_index(coarse, hi)))
        assert abs(got - _centroid(active, lo, hi)) < 0.5, (lo, hi, got)
