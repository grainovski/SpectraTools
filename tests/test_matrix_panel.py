import functools
import os

import numpy as np
import pytest
from matplotlib.backend_bases import MouseEvent
from PySide6.QtCore import Qt

import fit_mode
import matrix_panel
from main_window import MainWindow
from matrix_panel import MatrixPanel
from spectrum import LoadedSpectrum

FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures")

# Every test in this file constructs a fresh MatrixPanel (needed for
# state isolation between tests), and MatrixPanel.__init__ decodes the
# real 8192x8192 gg.mtx fixture via load_mtx every time -- several
# seconds each. Without sharing decoded results across tests, this
# file's runtime balloons linearly with test count (12 tests ->
# ~190s). Same fix as test_mtx_io.py's own caching: memoize load_mtx
# by path and monkeypatch it in for every test, since all tests here
# use the same fixture path and load_mtx is a pure function of it.
_cached_load_mtx = functools.lru_cache(maxsize=None)(matrix_panel.load_mtx)


@pytest.fixture(autouse=True)
def _use_cached_load_mtx(monkeypatch):
    monkeypatch.setattr(matrix_panel, "load_mtx", _cached_load_mtx)


def test_matrix_panel_loads_matrix_and_computes_both_projections(qapp):
    main_window = MainWindow()
    panel = MatrixPanel(main_window, os.path.join(FIXTURES, "gg.mtx"))

    assert panel.matrix.shape == (8192, 8192)
    assert len(panel.projections["x"]) == 8192
    assert len(panel.projections["y"]) == 8192


def test_matrix_panel_defaults_to_x_projection(qapp):
    main_window = MainWindow()
    panel = MatrixPanel(main_window, os.path.join(FIXTURES, "gg.mtx"))

    assert panel.working_axis == "x"


def test_matrix_panel_switching_axis_updates_working_axis(qapp):
    main_window = MainWindow()
    panel = MatrixPanel(main_window, os.path.join(FIXTURES, "gg.mtx"))

    panel.axis_selector.setCurrentIndex(1)

    assert panel.working_axis == "y"


def test_matrix_panel_canvas_accepts_keyboard_focus(qapp):
    # Regression guard: a bare matplotlib canvas defaults to
    # Qt.FocusPolicy.NoFocus, which structurally cannot receive
    # QKeyEvents -- MatrixCutController's eventFilter KeyPress/KeyRelease
    # branch would be dead code in real usage (holding C/B while hovering
    # the plot would never set _held_key) without an explicit
    # setFocusPolicy upgrade, matching FitModeController's own
    # canvas.setFocusPolicy(Qt.FocusPolicy.StrongFocus) (fit_mode.py:405).
    main_window = MainWindow()
    panel = MatrixPanel(main_window, os.path.join(FIXTURES, "gg.mtx"))

    assert panel.canvas.focusPolicy() != Qt.FocusPolicy.NoFocus


def _click(panel, xdata, ydata=10.0):
    ax = panel.axes
    px, py = ax.transData.transform((xdata, ydata))
    event = MouseEvent("button_press_event", panel.canvas, px, py, button=1)
    panel.canvas.callbacks.process("button_press_event", event)


def _held_key_click(panel, key, xdata, ydata=10.0):
    panel.cut_controller._held_key = key
    _click(panel, xdata, ydata)
    panel.cut_controller._held_key = None


def test_matrix_panel_marking_cut_region_with_two_clicks(qapp):
    main_window = MainWindow()
    panel = MatrixPanel(main_window, os.path.join(FIXTURES, "gg.mtx"))

    _held_key_click(panel, "cut", 100.0)
    _held_key_click(panel, "cut", 200.0)

    # pytest.approx, not ==: a simulated click round-trips xdata through
    # ax.transData's forward (data->pixel) then inverse (pixel->data)
    # transform, which is not bit-exact in floating point -- the same
    # tolerant-comparison convention test_fit_mode_ui.py already uses for
    # every click-derived region assertion (e.g.
    # "fit_region == pytest.approx((85.0, 115.0))").
    assert panel.cut_controller.state.cut_regions == [pytest.approx((100.0, 200.0))]


def test_matrix_panel_marking_background_region_with_two_clicks(qapp):
    main_window = MainWindow()
    panel = MatrixPanel(main_window, os.path.join(FIXTURES, "gg.mtx"))

    _held_key_click(panel, "gate_bg", 300.0)
    _held_key_click(panel, "gate_bg", 350.0)

    # Compare the single tuple, not the whole list, via pytest.approx --
    # pytest.approx on a list containing tuples does not recurse into the
    # nested tuples (confirmed: only element-vs-element numeric comparison
    # is supported), matching the indexed-tuple comparison style
    # test_fit_mode_ui.py uses (e.g. "regions[0] == pytest.approx((70.0, 85.0))").
    assert len(panel.cut_controller.state.bg_regions) == 1
    assert panel.cut_controller.state.bg_regions[0] == pytest.approx((300.0, 350.0))


def test_matrix_panel_multiple_background_regions_allowed(qapp):
    main_window = MainWindow()
    panel = MatrixPanel(main_window, os.path.join(FIXTURES, "gg.mtx"))

    _held_key_click(panel, "gate_bg", 300.0)
    _held_key_click(panel, "gate_bg", 350.0)
    _held_key_click(panel, "gate_bg", 500.0)
    _held_key_click(panel, "gate_bg", 550.0)
    _held_key_click(panel, "gate_bg", 700.0)
    _held_key_click(panel, "gate_bg", 750.0)

    assert len(panel.cut_controller.state.bg_regions) == 3


def test_matrix_panel_activate_cut_disabled_without_cut_region(qapp):
    main_window = MainWindow()
    panel = MatrixPanel(main_window, os.path.join(FIXTURES, "gg.mtx"))

    assert panel.activate_cut_button.isEnabled() is False


def test_matrix_panel_activate_cut_enabled_once_cut_region_marked(qapp):
    main_window = MainWindow()
    panel = MatrixPanel(main_window, os.path.join(FIXTURES, "gg.mtx"))

    _held_key_click(panel, "cut", 100.0)
    _held_key_click(panel, "cut", 200.0)

    assert panel.activate_cut_button.isEnabled() is True


def test_matrix_panel_activate_cut_adds_spectrum_to_main_window(qapp):
    main_window = MainWindow()
    panel = MatrixPanel(main_window, os.path.join(FIXTURES, "gg.mtx"))

    _held_key_click(panel, "cut", 100.0)
    _held_key_click(panel, "cut", 300.0)
    before = len(main_window.spectra)

    panel._activate_cut()

    assert len(main_window.spectra) == before + 1
    added = main_window.spectra[-1]
    assert added.active is True
    assert len(added.data) == 8192  # Y-indexed result (gated on X projection)


def test_matrix_panel_activate_cut_result_matches_direct_computation(qapp):
    from matrix_cut import compute_cut

    main_window = MainWindow()
    panel = MatrixPanel(main_window, os.path.join(FIXTURES, "gg.mtx"))

    _held_key_click(panel, "cut", 100.0)
    _held_key_click(panel, "cut", 300.0)
    _held_key_click(panel, "gate_bg", 400.0)
    _held_key_click(panel, "gate_bg", 450.0)
    panel._activate_cut()

    expected = compute_cut(panel.matrix, "x", (100.0, 300.0), [(400.0, 450.0)])
    added = main_window.spectra[-1]
    assert added.data == pytest.approx(expected)


def test_matrix_panel_activate_cut_names_the_span_independent_of_marking_order(qapp):
    """The auto-log stem is named for the SPAN the gates cover; it used
    to read gates[0][0]/gates[-1][1] in MARKING order, so the same two
    gates marked in the other order produced a different stem (e.g.
    _cut_3000_600 vs _cut_500_3100) and scattered one logical cut's fit
    logs across two files. min/max over all bounds is order-blind."""
    main_window = MainWindow()
    panel = MatrixPanel(main_window, os.path.join(FIXTURES, "gg.mtx"))

    # High-channel gate marked FIRST -- the order the old naming got wrong.
    panel.cut_controller.state.cut_regions = [(3000.0, 3100.0), (500.0, 600.0)]
    panel._activate_cut()

    added = main_window.spectra[-1]
    assert os.path.basename(added.path) == "gg_x_cut_500_3100_x2.mtx"


def test_matrix_panel_log_scale_action_shares_the_main_windows_gesture(qapp):
    """A projection is a spectrum view; Log scale Y was the one view
    control with no counterpart here. Same key, same checkable toggle."""
    main_window = MainWindow()
    panel = MatrixPanel(main_window, os.path.join(FIXTURES, "gg.mtx"))

    assert panel.log_scale_action.isCheckable() is True
    assert panel.log_scale_action.shortcut().toString() == "Ctrl+Y"
    assert panel.log_scale_action in panel.nav_toolbar.actions()


def test_matrix_panel_log_scale_toggle_switches_yscale_and_floors_positive(qapp):
    main_window = MainWindow()
    panel = MatrixPanel(main_window, os.path.join(FIXTURES, "gg.mtx"))
    assert panel.axes.get_yscale() == "linear"

    panel.log_scale_action.setChecked(True)

    assert panel.axes.get_yscale() == "log"
    # A projection routinely holds zero-count channels; a non-positive
    # bottom bound would make the log axis silently ignore set_ylim.
    assert panel.axes.get_ylim()[0] > 0

    panel.log_scale_action.setChecked(False)
    assert panel.axes.get_yscale() == "linear"


def test_matrix_panel_log_scale_toggle_preserves_the_current_view(qapp):
    main_window = MainWindow()
    panel = MatrixPanel(main_window, os.path.join(FIXTURES, "gg.mtx"))
    panel.axes.set_xlim(100.0, 500.0)

    panel.log_scale_action.setChecked(True)

    assert panel.axes.get_xlim() == (100.0, 500.0)


def test_matrix_panel_activate_cut_label_includes_working_axis(qapp):
    # An X-gated cut and a Y-gated cut at the same nominal region bounds
    # are physically different results (compute_cut indexes by the
    # complementary axis) -- the label must disambiguate them, especially
    # since gamma-gamma matrices (like this fixture) are often
    # near-symmetric.
    main_window = MainWindow()
    panel = MatrixPanel(main_window, os.path.join(FIXTURES, "gg.mtx"))

    _held_key_click(panel, "cut", 100.0)
    _held_key_click(panel, "cut", 300.0)
    panel._activate_cut()

    added = main_window.spectra[-1]
    assert panel.working_axis in added.path


def test_matrix_panel_heatmap_button_opens_heatmap_window(qapp):
    main_window = MainWindow()
    panel = MatrixPanel(main_window, os.path.join(FIXTURES, "gg.mtx"))

    panel._open_heatmap()

    assert len(panel._heatmap_windows) == 1
    assert panel._heatmap_windows[0].isVisible()


def test_matrix_panel_heatmap_button_opening_twice_keeps_both_windows(qapp):
    # Regression guard for the actual bug: MatrixHeatmapWindow is
    # parentless and non-modal, so under PySide6's ownership rules the
    # Python-side reference held on the panel is what keeps it alive. A
    # single "self._heatmap_window = ..." attribute (rather than a list)
    # would be overwritten by a second open, dropping the first window's
    # only reference and leaving it eligible for garbage collection --
    # it could simply vanish. The list must retain both.
    main_window = MainWindow()
    panel = MatrixPanel(main_window, os.path.join(FIXTURES, "gg.mtx"))

    panel._open_heatmap()
    panel._open_heatmap()

    assert len(panel._heatmap_windows) == 2
    assert panel._heatmap_windows[0] is not panel._heatmap_windows[1]
    assert panel._heatmap_windows[0].isVisible()
    assert panel._heatmap_windows[1].isVisible()


def test_matrix_panel_projection_displayed_as_histogram(qapp):
    main_window = MainWindow()
    panel = MatrixPanel(main_window, os.path.join(FIXTURES, "gg.mtx"))

    line = panel.axes.lines[0]
    assert line.get_drawstyle() == "steps-mid"


def test_matrix_panel_wraps_projection_as_single_spectrum(qapp):
    main_window = MainWindow()
    panel = MatrixPanel(main_window, os.path.join(FIXTURES, "gg.mtx"))

    assert len(panel.spectra) == 1
    wrapped = panel.spectra[0]
    assert wrapped.active is True
    assert wrapped.visible is True
    assert wrapped.fits == []
    np.testing.assert_array_equal(wrapped.data, panel.projections["x"])


def test_matrix_panel_rebuilds_spectra_on_axis_switch(qapp):
    main_window = MainWindow()
    panel = MatrixPanel(main_window, os.path.join(FIXTURES, "gg.mtx"))

    panel.axis_selector.setCurrentIndex(1)

    assert len(panel.spectra) == 1
    np.testing.assert_array_equal(panel.spectra[0].data, panel.projections["y"])


def test_matrix_panel_calibration_shared_with_main_window(qapp):
    from calibration import Calibration

    main_window = MainWindow()
    panel = MatrixPanel(main_window, os.path.join(FIXTURES, "gg.mtx"))
    cal = Calibration(kind="linear", a=1.0, b=2.0, c=0.0)

    panel._calibration = cal
    panel._calibration_active = True

    assert main_window._calibration is cal
    assert main_window._calibration_active is True
    assert panel.channel_to_display(100) == pytest.approx(cal.apply(100))
    assert panel.display_to_channel(201.0) == pytest.approx(cal.invert(201.0))


def test_matrix_panel_channel_to_display_passthrough_when_uncalibrated(qapp):
    main_window = MainWindow()
    panel = MatrixPanel(main_window, os.path.join(FIXTURES, "gg.mtx"))

    assert panel.channel_to_display(150) == 150
    assert panel.display_to_channel(150) == 150


def test_matrix_panel_calibrate_button_opens_dialog_and_applies_result(qapp, monkeypatch):
    from calibration import Calibration
    from calibration_dialog import CalibrationDialog
    from PySide6.QtWidgets import QDialog

    main_window = MainWindow()
    panel = MatrixPanel(main_window, os.path.join(FIXTURES, "gg.mtx"))
    result = Calibration(kind="linear", a=0.0, b=1.5, c=0.0)

    def fake_exec(self):
        self.result_calibration = result
        self.result_active = True
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(CalibrationDialog, "exec", fake_exec)

    panel._open_calibration_dialog()

    assert main_window._calibration is result
    assert main_window._calibration_active is True


def test_matrix_panel_calibration_change_correctly_updates_main_window_view(qapp):
    # Regression guard: an earlier version of MatrixPanel._apply_calibration_change
    # called main_window._plot_data(preserve_view=True) directly, which reuses
    # main_window.axes.get_xlim()'s raw numbers verbatim -- captured AFTER the
    # calibration had already been overwritten, so those numbers carry no memory
    # of what they meant under the OLD calibration. That silently shows the wrong
    # region once the axis units change (identity-calibration tests couldn't catch
    # this, since naive reuse is coincidentally correct when b=1.0). The fix
    # delegates to main_window's own _apply_calibration_change, which round-trips
    # the view through channel space computed from the OLD calibration before
    # overwriting it -- this test uses a non-identity calibration and a real,
    # specific zoom to actually prove the round-trip, not just that a redraw
    # happened.
    from calibration import Calibration
    from spectrum import LoadedSpectrum

    main_window = MainWindow()
    data = np.full(200, 20, dtype=np.int64)
    spectrum = LoadedSpectrum("synthetic.txt", data, "#1f77b4")
    spectrum.active = True
    main_window.spectra.append(spectrum)
    main_window._plot_data()
    main_window.axes.set_xlim(20.0, 40.0)

    panel = MatrixPanel(main_window, os.path.join(FIXTURES, "gg.mtx"))
    panel._apply_calibration_change(Calibration(kind="linear", a=0.0, b=3.0, c=0.0), True)

    assert main_window.axes.get_xlabel() == "Energy (keV)"
    assert main_window.axes.get_xlim() == pytest.approx((60.0, 120.0))


def test_main_window_calibration_change_refreshes_open_matrix_panels(qapp):
    from calibration import Calibration

    main_window = MainWindow()
    # Construct via _open_matrix_panel, not MatrixPanel(...) directly --
    # that's what actually registers the panel in main_window._matrix_panels,
    # which is what MainWindow._apply_calibration_change iterates over to
    # decide which panels to refresh.
    panel = main_window._open_matrix_panel(os.path.join(FIXTURES, "gg.mtx"))
    panel.axes.set_xlabel("stale label")

    main_window._apply_calibration_change(Calibration(kind="linear", a=0.0, b=1.0, c=0.0), True)

    assert panel.axes.get_xlabel() != "stale label"


def test_matrix_panel_calibration_change_propagates_to_sibling_panels(qapp):
    # main_window._apply_calibration_change (which MatrixPanel now delegates
    # to) redraws every panel in main_window._matrix_panels, not just the one
    # that initiated the change -- a second, sibling matrix panel must also
    # pick up the update.
    from calibration import Calibration

    main_window = MainWindow()
    panel_a = main_window._open_matrix_panel(os.path.join(FIXTURES, "gg.mtx"))
    panel_b = main_window._open_matrix_panel(os.path.join(FIXTURES, "gg.mtx"))
    panel_b.axes.set_xlabel("stale label")

    panel_a._apply_calibration_change(Calibration(kind="linear", a=0.0, b=1.0, c=0.0), True)

    assert panel_b.axes.get_xlabel() != "stale label"


def test_matrix_panel_cut_marks_stored_in_channel_space(qapp):
    from calibration import Calibration

    main_window = MainWindow()
    panel = MatrixPanel(main_window, os.path.join(FIXTURES, "gg.mtx"))
    panel._calibration = Calibration(kind="linear", a=0.0, b=2.0, c=0.0)
    panel._calibration_active = True

    _held_key_click(panel, "cut", 200.0)
    _held_key_click(panel, "cut", 400.0)

    # Clicked at display (keV) positions 200/400 with b=2.0 -- channel
    # space is display / 2, so the stored region should be (100, 200),
    # not the raw display values (200, 400).
    assert panel.cut_controller.state.cut_regions == [pytest.approx((100.0, 200.0))]


def test_matrix_panel_pending_cut_click_shows_dashed_preview_line(qapp):
    main_window = MainWindow()
    panel = MatrixPanel(main_window, os.path.join(FIXTURES, "gg.mtx"))

    _held_key_click(panel, "cut", 150.0)

    lines = [a for a in panel.cut_controller._artists if hasattr(a, "get_linestyle")]
    assert any(line.get_linestyle() == "--" for line in lines)


def test_matrix_panel_pending_gate_bg_click_shows_dashed_preview_line(qapp):
    main_window = MainWindow()
    panel = MatrixPanel(main_window, os.path.join(FIXTURES, "gg.mtx"))

    _held_key_click(panel, "gate_bg", 300.0)

    lines = [a for a in panel.cut_controller._artists if hasattr(a, "get_linestyle")]
    assert any(line.get_linestyle() == "--" for line in lines)


def test_matrix_panel_plot_data_draws_histogram_with_calibration_aware_axis(qapp):
    from calibration import Calibration

    main_window = MainWindow()
    panel = MatrixPanel(main_window, os.path.join(FIXTURES, "gg.mtx"))
    panel._calibration = Calibration(kind="linear", a=0.0, b=2.0, c=0.0)
    panel._calibration_active = True

    panel._plot_data()

    line = panel.axes.lines[0]
    assert line.get_drawstyle() == "steps-mid"
    assert panel.axes.get_xlabel() == "Energy (keV)"


def test_matrix_panel_plot_data_preserves_view_when_requested(qapp):
    main_window = MainWindow()
    panel = MatrixPanel(main_window, os.path.join(FIXTURES, "gg.mtx"))
    panel.axes.set_xlim(100, 500)

    panel._plot_data(preserve_view=True)

    assert panel.axes.get_xlim() == pytest.approx((100, 500))


def test_matrix_panel_calibrating_preserves_the_current_view(qapp):
    from calibration import Calibration

    main_window = MainWindow()
    panel = MatrixPanel(main_window, os.path.join(FIXTURES, "gg.mtx"))
    panel.axes.set_xlim(100, 500)

    panel._apply_calibration_change(Calibration(kind="linear", a=0.0, b=2.0, c=0.0), True)

    # View was (100, 500) in channel space; after a b=2.0 calibration
    # the same channel window should now read as (200, 1000) in keV.
    assert panel.axes.get_xlim() == pytest.approx((200.0, 1000.0))


def test_matrix_panel_has_trimmed_toolbar_and_zoom_actions(qapp):
    main_window = MainWindow()
    panel = MatrixPanel(main_window, os.path.join(FIXTURES, "gg.mtx"))

    action_texts = [a.text() for a in panel.nav_toolbar.actions()]
    assert "Zoom" not in action_texts  # stock rectangle-zoom is trimmed out
    assert panel.zoom_in_action.shortcut().toString() == "Ctrl+="
    assert panel.zoom_out_action.shortcut().toString() == "Ctrl+-"
    assert panel.full_view_action.shortcut().toString() == "Ctrl+0"


def test_matrix_panel_zoom_in_narrows_xlim(qapp):
    main_window = MainWindow()
    panel = MatrixPanel(main_window, os.path.join(FIXTURES, "gg.mtx"))
    full_lo, full_hi = panel.axes.get_xlim()
    full_width = full_hi - full_lo

    panel.zoom_in_action.trigger()

    new_lo, new_hi = panel.axes.get_xlim()
    assert (new_hi - new_lo) < full_width


def test_matrix_panel_full_view_action_resets_zoom(qapp):
    main_window = MainWindow()
    panel = MatrixPanel(main_window, os.path.join(FIXTURES, "gg.mtx"))
    full_xlim = panel.axes.get_xlim()
    panel.axes.set_xlim(1000, 2000)

    panel.full_view_action.trigger()

    assert panel.axes.get_xlim() == pytest.approx(full_xlim)


def test_matrix_panel_scroll_event_zooms(qapp):
    from matplotlib.backend_bases import MouseEvent

    main_window = MainWindow()
    panel = MatrixPanel(main_window, os.path.join(FIXTURES, "gg.mtx"))
    full_lo, full_hi = panel.axes.get_xlim()
    full_width = full_hi - full_lo

    px, py = panel.axes.transData.transform((4096.0, 10.0))
    event = MouseEvent("scroll_event", panel.canvas, px, py, button="up")
    panel.canvas.callbacks.process("scroll_event", event)

    new_lo, new_hi = panel.axes.get_xlim()
    assert (new_hi - new_lo) < full_width


def test_matrix_panel_plot_data_autoscales_y(qapp, monkeypatch):
    # Regression guard: _plot_data originally set X limits but never
    # called _autoscale_y (unlike main_window's own _plot_data), so
    # zooming in on X left the Y axis at the full spectrum's count
    # range -- e.g. after a calibration change round-trips the X zoom
    # back into view, the peak the user zoomed in on would still look
    # visually squashed against the full spectrum's tallest peak.
    main_window = MainWindow()
    panel = MatrixPanel(main_window, os.path.join(FIXTURES, "gg.mtx"))

    calls = []
    monkeypatch.setattr(panel, "_autoscale_y", lambda xlim: calls.append(xlim))

    panel._plot_data()

    assert calls != []


def test_matrix_panel_plot_data_updates_nav_toolbar_history(qapp, monkeypatch):
    # Regression guard: _plot_data never called nav_toolbar.update()/
    # push_current() (unlike main_window's own _plot_data), so the
    # toolbar's Home button kept a stale view recorded from before an
    # axis switch or calibration change -- clicking Home could reapply
    # a different projection's (or a different calibration's) raw
    # xlim/ylim numbers onto the current plot.
    main_window = MainWindow()
    panel = MatrixPanel(main_window, os.path.join(FIXTURES, "gg.mtx"))

    calls = []
    monkeypatch.setattr(panel.nav_toolbar, "push_current", lambda: calls.append(True))

    panel._plot_data()

    assert calls != []


def test_calibration_change_from_main_window_preserves_matrix_panel_zoom(qapp):
    # Regression guard: main_window._apply_calibration_change's
    # panel-refresh loop originally called panel._plot_data() with no
    # arguments, which always resets to full view -- a calibration
    # change made from MAIN WINDOW'S OWN dialog/toolbar (not from the
    # matrix panel) silently discarded any open panel's zoom, unlike
    # main_window's own view, which was already correctly preserved.
    from calibration import Calibration

    main_window = MainWindow()
    panel = main_window._open_matrix_panel(os.path.join(FIXTURES, "gg.mtx"))
    panel.axes.set_xlim(20.0, 40.0)

    main_window._apply_calibration_change(Calibration(kind="linear", a=0.0, b=3.0, c=0.0), True)

    assert panel.axes.get_xlim() == pytest.approx((60.0, 120.0))


def test_calibration_change_from_one_panel_preserves_sibling_panel_zoom(qapp):
    # Same gap as above, from the other direction: a calibration change
    # initiated from panel_a only round-tripped panel_a's OWN view (via
    # MatrixPanel._apply_calibration_change's own logic) -- any OTHER
    # open panel still went through the bare, view-resetting loop.
    from calibration import Calibration

    main_window = MainWindow()
    panel_a = main_window._open_matrix_panel(os.path.join(FIXTURES, "gg.mtx"))
    panel_b = main_window._open_matrix_panel(os.path.join(FIXTURES, "gg.mtx"))
    panel_b.axes.set_xlim(20.0, 40.0)

    panel_a._apply_calibration_change(Calibration(kind="linear", a=0.0, b=3.0, c=0.0), True)

    assert panel_b.axes.get_xlim() == pytest.approx((60.0, 120.0))


def test_matrix_panel_theme_delegates_to_main_window(qapp):
    # Regression guard: FitModeController.draw_committed_fits reads
    # self.main_window._theme via getattr(..., "light") -- without a
    # _theme property on MatrixPanel, that always silently fell back to
    # "light" (MatrixPanel has no _theme attribute of its own), so every
    # committed fit/integration overlay in a dark-theme matrix panel was
    # drawn with light-theme colors tuned for the wrong background.
    main_window = MainWindow()
    panel = MatrixPanel(main_window, os.path.join(FIXTURES, "gg.mtx"))

    main_window._theme = "dark"

    assert panel._theme == "dark"


def test_matrix_panel_has_fit_and_parameters_docks(qapp):
    main_window = MainWindow()
    panel = MatrixPanel(main_window, os.path.join(FIXTURES, "gg.mtx"))

    assert panel.fit_controller.results_dock is not None
    assert panel.fit_controller.parameters_dock is not None
    assert panel.fit_controller.results_dock.parent() is panel
    assert panel.fit_controller.parameters_dock.parent() is panel


def test_matrix_panel_fit_button_disabled_without_fit_region(qapp):
    main_window = MainWindow()
    panel = MatrixPanel(main_window, os.path.join(FIXTURES, "gg.mtx"))

    assert panel.fit_button.isEnabled() is False


def test_matrix_panel_fitting_a_peak_on_the_projection_works(qapp):
    main_window = MainWindow()
    panel = MatrixPanel(main_window, os.path.join(FIXTURES, "gg.mtx"))
    data = panel.spectra[0].data
    # Any two bare channel positions bracketing a stretch of real
    # projection data -- this is a real 8192-channel fixture, not
    # synthetic, so a real fit may or may not converge depending on
    # the exact region; the point of this test is that the SAME
    # FitModeController machinery MainWindow uses is reachable and
    # produces a fits-list entry, not that any specific region fits
    # cleanly. Mark a wide fit region and one peak position roughly
    # in its middle, matching how test_fit_mode_ui.py's own tests
    # mark fits.
    lo, hi = 100.0, 300.0

    panel.cut_controller._held_key = None  # not used by fit marking; ensure no interference
    panel.fit_controller._held_key = "r"
    _click(panel, lo)
    _click(panel, hi)
    panel.fit_controller._held_key = "p"
    _click(panel, (lo + hi) / 2)
    panel.fit_controller._held_key = None

    assert panel.fit_controller.state.fit_region == pytest.approx((lo, hi))
    assert len(panel.fit_controller.state.peak_positions) == 1


def test_matrix_panel_integrate_action_reachable(qapp):
    main_window = MainWindow()
    panel = MatrixPanel(main_window, os.path.join(FIXTURES, "gg.mtx"))

    assert panel.integrate_button.shortcut().toString() == "Ctrl+I"
    assert panel.fit_button.shortcut().toString() == "Ctrl+F"
    assert panel.clear_fit_button.shortcut().toString() == "Ctrl+C"
    assert panel.background_preview_button.shortcut().toString() == "Ctrl+B"


def test_matrix_panel_fit_results_table_populates_after_fit(qapp, monkeypatch):
    # Regression guard: MatrixPanel._plot_data() never called
    # fit_controller.update_results_list(), so the Fit Results table
    # silently never populated after a fit or integration, contradicting
    # the HowTo page's claim that it "works exactly like the main
    # window's." The underlying fit data was always correct (appended to
    # the spectrum's own .fits list by run_fit() below) -- only the
    # table-refresh wiring was missing. Same append_auto_log side-effect
    # dodge test_matrix_panel_and_main_window_integrate_identically above
    # already uses.
    monkeypatch.setattr(fit_mode.fit_export, "append_auto_log", lambda *a, **k: None)
    main_window = MainWindow()
    panel = MatrixPanel(main_window, os.path.join(FIXTURES, "gg.mtx"))

    # A real fit (not just Integration's direct sum) needs marks
    # ready_to_fit() actually requires: two background regions AND a
    # fit region AND at least one peak -- test_matrix_panel_fitting_a_peak_on_the_projection_works
    # above only marks region+peak (it never calls run_fit(), so it
    # never needs bg regions), and test_matrix_panel_and_main_window_integrate_identically
    # marks b+r but no peak (Integration doesn't need one). This test
    # needs all three, so it combines both: b+r+p, same fixed-constant
    # style as test_matrix_panel_and_main_window_integrate_identically,
    # with region bounds chosen to bracket the real, dominant peak in
    # gg.mtx's x-projection (verified to actually converge, not just
    # reach ready_to_fit()).
    left_bg, right_bg, fit_region, peak = (60.0, 90.0), (310.0, 340.0), (100.0, 300.0), 200.0

    panel.fit_controller._held_key = "b"
    _click(panel, left_bg[0]); _click(panel, left_bg[1])
    _click(panel, right_bg[0]); _click(panel, right_bg[1])
    panel.fit_controller._held_key = "r"
    _click(panel, fit_region[0]); _click(panel, fit_region[1])
    panel.fit_controller._held_key = "p"
    _click(panel, peak)
    panel.fit_controller._held_key = None

    assert panel.fit_controller.state.ready_to_fit()
    panel.fit_controller.run_fit()

    assert len(panel.spectra[0].fits) == 1  # confirms the fit itself really did succeed
    assert panel.fit_controller.results_table.rowCount() == 1


def test_matrix_panel_activate_cut_shortcut(qapp):
    main_window = MainWindow()
    panel = MatrixPanel(main_window, os.path.join(FIXTURES, "gg.mtx"))

    assert panel.activate_cut_button.shortcut().toString() == "Ctrl+Alt+C"


def test_matrix_panel_switching_axis_clears_fit_state(qapp):
    main_window = MainWindow()
    panel = MatrixPanel(main_window, os.path.join(FIXTURES, "gg.mtx"))
    panel.fit_controller._held_key = "r"
    _click(panel, 100.0)
    _click(panel, 300.0)
    panel.fit_controller._held_key = None
    assert panel.fit_controller.state.fit_region is not None

    panel.axis_selector.setCurrentIndex(1)

    assert panel.fit_controller.state.fit_region is None


def test_matrix_panel_and_main_window_integrate_identically(qapp, monkeypatch):
    """Loads the identical numpy array as an ordinary spectrum in
    MainWindow and as a matrix projection in MatrixPanel, integrates
    the same region on both, and confirms matching gross/background/net
    -- proving the duck-typed FitModeController reuse produces
    identical results, not just that it runs without crashing."""
    # run_integration() unavoidably calls the real append_auto_log as a
    # side effect -- the main_window side's "synthetic.spe" spectrum is a
    # bare label with no real directory, so left unpatched this writes a
    # stray *_fits.jsonl into the repo root on every test run (the panel
    # side now resolves to a real path next to the committed gg.mtx
    # fixture, but that's tests/fixtures/, not exactly a welcome
    # surprise there either). Same technique test_fit_mode_ui.py already
    # uses to keep this class of side effect out of the repo; this test
    # only reads the in-memory FitResult objects, never the log file, so
    # a no-op is safe.
    monkeypatch.setattr(fit_mode.fit_export, "append_auto_log", lambda *a, **k: None)

    main_window = MainWindow()
    panel = MatrixPanel(main_window, os.path.join(FIXTURES, "gg.mtx"))
    data = panel.spectra[0].data

    from spectrum import LoadedSpectrum, next_color
    spectrum = LoadedSpectrum("synthetic.spe", data, color=next_color(0, "light"))
    spectrum.active = True
    main_window.spectra = [spectrum]
    # Real usage always calls _plot_data() immediately after adding a
    # spectrum (see e.g. main_window.py's own load path); without it,
    # main_window.axes keeps matplotlib's default (0, 1) xlim from
    # construction (when self.spectra was still empty), so every
    # simulated click below would land outside the axes bounding box
    # and be silently dropped by on_click's inaxes guard. Same idiom
    # already used by test_matrix_panel_calibration_change_correctly_updates_main_window_view
    # above.
    main_window._plot_data()

    left_bg, right_bg, fit_region = (50.0, 70.0), (250.0, 270.0), (100.0, 200.0)

    for target in (main_window, panel):
        target.fit_controller._held_key = "b"
        _click(target, left_bg[0]); _click(target, left_bg[1])
        _click(target, right_bg[0]); _click(target, right_bg[1])
        target.fit_controller._held_key = "r"
        _click(target, fit_region[0]); _click(target, fit_region[1])
        target.fit_controller._held_key = None
        target.fit_controller.run_integration()

    mw_result = main_window.spectra[0].fits[-1]
    panel_result = panel.spectra[0].fits[-1]
    assert panel_result.gross_area == pytest.approx(mw_result.gross_area)
    assert panel_result.background_area == pytest.approx(mw_result.background_area)
    assert panel_result.net_area == pytest.approx(mw_result.net_area)


def test_matrix_panel_projection_integration_auto_logs_next_to_source_matrix_file(qapp, tmp_path, monkeypatch):
    """Regression guard: integrating directly on a matrix panel's
    projection (not via "Activate Cut") must auto-log next to the real
    .mtx file with an unambiguous name. MatrixPanel._rebuild_spectra
    used to wrap the projection with a bare display-label .path (e.g.
    "gg.mtx x projection"), which fit_export.auto_log_path's
    os.path.splitext misparsed as stem "gg" with extension
    ".mtx x projection" -- losing the axis entirely, and since the
    label has no real directory, silently wrote gg_fits.jsonl into the
    process's cwd instead of beside the source matrix file."""
    small_matrix = np.zeros((50, 50))
    small_matrix[10:40, 10:40] = 100.0
    monkeypatch.setattr(matrix_panel, "load_mtx", lambda path: small_matrix)

    main_window = MainWindow()
    panel = MatrixPanel(main_window, str(tmp_path / "gg.mtx"))

    panel.fit_controller._held_key = "r"
    _click(panel, 5.0)
    _click(panel, 45.0)
    panel.fit_controller._held_key = None
    panel.fit_controller.run_integration()

    assert len(panel.spectra[0].fits) == 1
    log_path = fit_mode.fit_export.auto_log_path(panel.spectra[0].path)
    assert os.path.dirname(log_path) == str(tmp_path)
    assert os.path.basename(log_path) == "gg_x_projection_fits.jsonl"
    assert os.path.exists(log_path)


def test_matrix_panel_activate_cut_integration_auto_logs_next_to_source_matrix_file(qapp, tmp_path, monkeypatch):
    """Regression guard: integrating on a spectrum created via "Activate
    Cut" must auto-log next to the real .mtx file, not the process's
    cwd. _activate_cut wraps the cut result with a bare display-label
    path (e.g. "gg.mtx x cut [5.0, 45.0]"), which has no directory of
    its own -- fit_export.auto_log_path's empty os.path.dirname used to
    send the auto-log to the process's cwd instead of beside the source
    matrix file. The dirname assertion is checked before
    run_integration() executes, so a failing (RED) run never writes a
    stray log file outside tmp_path."""
    small_matrix = np.zeros((50, 50))
    small_matrix[10:40, 10:40] = 100.0
    monkeypatch.setattr(matrix_panel, "load_mtx", lambda path: small_matrix)

    main_window = MainWindow()
    panel = MatrixPanel(main_window, str(tmp_path / "gg.mtx"))

    _held_key_click(panel, "cut", 5.0)
    _held_key_click(panel, "cut", 45.0)
    panel._activate_cut()

    added = main_window.spectra[-1]
    log_path = fit_mode.fit_export.auto_log_path(added.path)
    assert os.path.dirname(log_path) == str(tmp_path)

    main_window.fit_controller._held_key = "r"
    _click(main_window, 5.0)
    _click(main_window, 45.0)
    main_window.fit_controller._held_key = None
    main_window.fit_controller.run_integration()

    assert len(added.fits) == 1
    assert os.path.exists(log_path)


def test_activate_cut_auto_log_filename_is_not_truncated_by_embedded_dots(qapp, tmp_path, monkeypatch):
    """Regression guard: _activate_cut's label used to embed the cut
    region bounds as raw .1f-formatted floats right after a literal
    ".mtx" (e.g. "gpff.mtx y cut [3004.4, 3859.9]"). fit_export.auto_log_path's
    os.path.splitext(os.path.basename(...)) truncates at the LAST '.' in
    that basename, which was always one of the region bounds' own
    decimal points -- silently dropping everything from there onward
    (confirmed by two stray files this exact bug left in the repo root:
    "gpff.mtx y cut [3004.4, 3859_fits.jsonl" and
    "gpff.mtx y cut [3019.0, 3766_fits.jsonl"). The auto-log path derived
    from an activated cut's spectrum must retain both region bounds in
    full, and two differently-bounded cuts on the same matrix must not
    collide onto the same auto-log file (rounding the bounds to remove
    their decimal points alone is not sufficient -- it merely unmasks
    self.path's own ".mtx" dot as the new last dot, which would make
    every cut on the same matrix resolve to the identical auto-log
    file)."""
    small_matrix = np.zeros((50, 50))
    small_matrix[10:40, 10:40] = 100.0
    monkeypatch.setattr(matrix_panel, "load_mtx", lambda path: small_matrix)

    main_window = MainWindow()
    panel = MatrixPanel(main_window, str(tmp_path / "gpff.mtx"))

    panel.cut_controller.state.cut_regions = [(3004.4, 3859.9)]
    panel._activate_cut()
    first = main_window.spectra[-1]
    first_log = fit_mode.fit_export.auto_log_path(first.path)
    first_name = os.path.basename(first_log)

    # Both rounded bounds must survive in full -- the old .1f format
    # truncated everything from the second bound's decimal point onward.
    assert "3004" in first_name
    assert "3860" in first_name  # round(3859.9) == 3860
    assert first_name.endswith("_fits.jsonl")

    # A second, differently-bounded cut on the same matrix must resolve
    # to a DIFFERENT auto-log file, not collide onto the same one.
    panel.cut_controller.state.cut_regions = [(100.0, 200.0)]
    panel._activate_cut()
    second = main_window.spectra[-1]
    second_log = fit_mode.fit_export.auto_log_path(second.path)

    assert second_log != first_log


def _opaque_icon_colors(icon, size=24):
    """Same technique as tests/test_theme.py's own helper of the same
    name -- the set of distinct, non-transparent pixel colors an icon
    actually renders. Sampling a single fixed coordinate is unreliable
    since it can easily land on a transparent gap between glyph
    strokes, and comparing QIcon objects for equality/identity would
    not reliably catch a stale-palette bug either (Qt icon objects can
    compare unequal for irrelevant reasons, or equal despite different
    rendered pixels)."""
    image = icon.pixmap(size, size).toImage()
    colors = set()
    for x in range(size):
        for y in range(size):
            color = image.pixelColor(x, y)
            if color.alpha() > 10:
                colors.add(color.name())
    return colors


def _save_icon(nav_toolbar):
    return next(a for a in nav_toolbar.actions() if a.text() == "Save").icon()


def _register_panel(main_window, path=None):
    """Constructs a MatrixPanel and registers it in
    main_window._matrix_panels -- the same registration
    main_window._open_matrix_panel performs -- WITHOUT calling
    panel.show(), unlike _open_matrix_panel itself.

    Deliberately NOT reusing _open_matrix_panel for the theme-toggle
    tests below: confirmed empirically that a SHOWN/polished toolbar's
    .palette() query can start reflecting this app's QSS on its own,
    via Qt's own stylesheet cascade, with none of this app's explicit
    theme.py code involved at all -- a never-shown widget's .palette()
    does not (see style_nav_toolbar_palette's docstring in theme.py).
    A palette-based assertion against a SHOWN-but-unfixed panel could
    therefore false-pass even if MatrixPanel._refresh_theme were never
    called. (The icon PIXMAP itself doesn't share this risk --
    confirmed separately that NavigationToolbar2QT._icon() never
    re-bakes on its own regardless of show/polish state, see
    refresh_builtin_toolbar_icons's docstring -- but never showing the
    panel here keeps every test in this block testing only this app's
    own explicit refresh path uniformly, matching how
    tests/test_theme.py's own MainWindow-toolbar tests never call
    main_window.show() either.)"""
    panel = MatrixPanel(main_window, path or os.path.join(FIXTURES, "gg.mtx"))
    main_window._matrix_panels.append(panel)
    return panel


def test_matrix_panel_toolbar_icons_follow_theme_toggle(qapp):
    """Regression guard: matrix_panel.py builds its own separate
    nav_toolbar, entirely independent of MainWindow's -- before this
    fix, matplotlib's built-in Home/Pan/Save icons never re-rendered
    when the app's theme was toggled after the panel was already open
    (confirmed empirically, panel never shown so matplotlib's own
    dynamic re-derivation -- see _register_panel above -- can't mask
    the bug: same icon bytes before and after)."""
    main_window = MainWindow()
    original_theme = main_window.settings.theme()
    try:
        main_window.dark_theme_action.setChecked(False)  # start from a known light state
        panel = _register_panel(main_window)
        assert _opaque_icon_colors(_save_icon(panel.nav_toolbar)) == {"#000000"}

        main_window.dark_theme_action.setChecked(True)
        assert _opaque_icon_colors(_save_icon(panel.nav_toolbar)) == {"#ffffff"}

        main_window.dark_theme_action.setChecked(False)
        assert _opaque_icon_colors(_save_icon(panel.nav_toolbar)) == {"#000000"}
    finally:
        main_window.settings.set_theme(original_theme)


def test_matrix_panel_opened_while_already_dark_gets_dark_toolbar_icons(qapp):
    """The other realistic case besides a live toggle: a panel opened
    while the app is ALREADY in dark theme must build its toolbar with
    dark-correct icons from construction, not just eventually pick them
    up on some LATER toggle."""
    main_window = MainWindow()
    original_theme = main_window.settings.theme()
    try:
        main_window.dark_theme_action.setChecked(True)
        panel = MatrixPanel(main_window, os.path.join(FIXTURES, "gg.mtx"))
        assert _opaque_icon_colors(_save_icon(panel.nav_toolbar)) == {"#ffffff"}
    finally:
        # Restoring the persisted setting is what matters (matching
        # every sibling test's cleanup below) -- this main_window
        # instance itself is discarded when the test ends, so there's
        # no need to also toggle its own dark_theme_action back first.
        main_window.settings.set_theme(original_theme)


def test_matrix_panel_toolbar_palette_background_reflects_theme(qapp):
    """Same regression guard as tests/test_theme.py's own
    test_nav_toolbar_palette_background_reflects_theme, mirrored for
    the matrix panel's own separate nav_toolbar: matplotlib's
    NavigationToolbar2QT._icon() reads the toolbar's *QPalette*, which
    this app's own QSS alone doesn't update (for a never-shown/
    never-polished toolbar -- see _register_panel above)."""
    main_window = MainWindow()
    original_theme = main_window.settings.theme()
    try:
        main_window.dark_theme_action.setChecked(False)
        panel = _register_panel(main_window)
        light_value = panel.nav_toolbar.palette().color(panel.nav_toolbar.backgroundRole()).value()
        assert light_value >= 128

        main_window.dark_theme_action.setChecked(True)
        dark_value = panel.nav_toolbar.palette().color(panel.nav_toolbar.backgroundRole()).value()
        assert dark_value < 128
    finally:
        main_window.settings.set_theme(original_theme)


def test_matrix_panel_axes_facecolor_follows_theme_toggle(qapp):
    """Companion regression guard, one level beyond the toolbar icons
    themselves: this panel's plot axes are ALSO styled via a one-shot
    call from a separate Figure/Axes MainWindow never touches again,
    so they never picked up a theme change made after the panel was
    already open either (confirmed empirically: facecolor stayed
    (1, 1, 1, 1) across a toggle to dark). Not subject to the
    show()-dependent confound _register_panel documents above --
    matplotlib's own icon engine is what dynamically re-derives icon
    color from a live Qt palette, and axes facecolor has nothing to
    do with either one -- but using _register_panel here too keeps
    this test symmetric with its sibling tests above/below."""
    main_window = MainWindow()
    original_theme = main_window.settings.theme()
    try:
        main_window.dark_theme_action.setChecked(False)
        panel = _register_panel(main_window)
        assert panel.axes.get_facecolor() == (1.0, 1.0, 1.0, 1.0)

        main_window.dark_theme_action.setChecked(True)
        r, g, b, _a = panel.axes.get_facecolor()
        assert round(r, 3) == round(30 / 255, 3)
        assert round(g, 3) == round(30 / 255, 3)
        assert round(b, 3) == round(30 / 255, 3)
    finally:
        main_window.settings.set_theme(original_theme)


def test_matrix_panel_theme_toggle_also_refreshes_its_open_heatmap_window(qapp):
    """End-to-end regression guard for the full chain: a MatrixHeatmapWindow
    opened from a registered panel must be reachable from
    main_window._apply_theme's loop (main_window._matrix_panels -> this
    panel -> panel._heatmap_windows), not just MatrixHeatmapWindow's own
    _refresh_theme in isolation (already covered directly in
    tests/test_matrix_heatmap.py). Registers both the panel and the
    heatmap window without showing either -- see _register_panel
    above for why panel._open_heatmap()'s own window.show() call would
    undermine this test the same way _open_matrix_panel's panel.show()
    would."""
    main_window = MainWindow()
    original_theme = main_window.settings.theme()
    try:
        main_window.dark_theme_action.setChecked(False)
        panel = _register_panel(main_window)
        from matrix_heatmap import MatrixHeatmapWindow

        heatmap_window = MatrixHeatmapWindow(panel.matrix, panel.path, main_window._theme, panel)
        panel._heatmap_windows.append(heatmap_window)
        assert _opaque_icon_colors(_save_icon(heatmap_window.nav_toolbar)) == {"#000000"}

        main_window.dark_theme_action.setChecked(True)
        assert _opaque_icon_colors(_save_icon(heatmap_window.nav_toolbar)) == {"#ffffff"}
    finally:
        main_window.settings.set_theme(original_theme)


def test_switching_projection_does_not_draw_the_outgoing_projection(qapp):
    # Clearing cut state used to force a canvas draw of the OLD
    # projection immediately before _plot_data() cleared the axes and
    # repainted -- one wholly discarded frame per switch (v3.1.0 audit,
    # Minor). Counts real canvas.draw() calls across the switch.
    main_window = MainWindow()
    panel = MatrixPanel(main_window, os.path.join(FIXTURES, "gg.mtx"))

    draws = []
    real_draw = panel.canvas.draw
    panel.canvas.draw = lambda *a, **k: (draws.append(1), real_draw(*a, **k))[1]

    index = 1 if panel.axis_selector.currentIndex() == 0 else 0
    panel._on_axis_changed(index)

    assert len(draws) == 1, f"expected a single canvas draw per switch, got {len(draws)}"


def test_clear_marks_button_still_redraws(qapp):
    # The other side of the redraw=False change: Clear Marks has nothing
    # following it, so it must still repaint.
    main_window = MainWindow()
    panel = MatrixPanel(main_window, os.path.join(FIXTURES, "gg.mtx"))

    draws = []
    real_draw = panel.canvas.draw
    panel.canvas.draw = lambda *a, **k: (draws.append(1), real_draw(*a, **k))[1]

    panel._clear_marks()

    assert len(draws) == 1


def test_ctrl_c_clears_cut_marks_exactly_like_the_clear_marks_button(qapp):
    """Ctrl+C used to call fit_controller.clear() only, so cut and
    background marks survived it. Worse, a replot drops their artists
    without redrawing them, so they could disappear from the plot while
    the state still held them and Activate Cut stayed enabled. Ctrl+C now
    does what Clear Marks does as well.
    """
    main_window = MainWindow()
    panel = MatrixPanel(main_window, os.path.join(FIXTURES, "gg.mtx"))
    cut = panel.cut_controller

    cut._held_key = "cut"
    cut.state.add_cut_click(1000)
    cut.state.add_cut_click(1200)
    cut._held_key = "gate_bg"
    cut.state.add_bg_click(500)
    cut.state.add_bg_click(600)
    cut._held_key = None
    assert cut.state.cut_regions
    assert cut.state.bg_regions

    panel._clear_everything()

    assert cut.state.cut_regions == []
    assert cut.state.bg_regions == []
    assert cut.state._pending_cut_click is None
    assert cut.state._pending_bg_click is None
    assert panel.activate_cut_button.isEnabled() is False


def test_ctrl_c_leaves_the_panel_in_the_same_cut_state_as_clear_marks(qapp):
    """"Exact analogy" is the requirement, so compare the two paths
    directly rather than asserting a hand-written expectation."""
    main_window = MainWindow()

    def marked_panel():
        panel = MatrixPanel(main_window, os.path.join(FIXTURES, "gg.mtx"))
        cut = panel.cut_controller
        cut._held_key = "cut"
        cut.state.add_cut_click(800)
        cut.state.add_cut_click(900)
        cut._held_key = "gate_bg"
        cut.state.add_bg_click(200)
        cut.state.add_bg_click(300)
        cut._held_key = None
        return panel

    via_button = marked_panel()
    via_button._clear_marks()
    via_ctrl_c = marked_panel()
    via_ctrl_c._clear_everything()

    for attr in ("cut_regions", "bg_regions", "_pending_cut_click", "_pending_bg_click"):
        assert getattr(via_ctrl_c.cut_controller.state, attr) == \
               getattr(via_button.cut_controller.state, attr), f"{attr} differs"


def test_right_drag_pans_the_projection_keeping_span_and_refitting_y(qapp):
    from matplotlib.backend_bases import MouseEvent

    main_window = MainWindow()
    panel = MatrixPanel(main_window, os.path.join(FIXTURES, "gg.mtx"))
    panel.resize(900, 600)
    panel.show()
    qapp.processEvents()

    panel.axes.set_xlim(1000, 1500)
    panel._autoscale_y((1000, 1500))
    before = panel.axes.get_xlim()

    def px(xdata):
        return float(panel.axes.transData.transform((xdata, 0))[0])

    ymid = float(panel.axes.bbox.y0 + panel.axes.bbox.height / 2)
    panel._on_pan_press(MouseEvent("button_press_event", panel.canvas, px(1400), ymid, button=3))
    panel._pan_to(MouseEvent("motion_notify_event", panel.canvas, px(1100), ymid))
    panel._on_pan_release(MouseEvent("button_release_event", panel.canvas, px(1100), ymid, button=3))

    after = panel.axes.get_xlim()
    assert after[0] > before[0], "dragging left should walk the view right"
    assert abs((after[1] - after[0]) - (before[1] - before[0])) < 1e-6, "X span must be preserved"


def _panel_drag(panel, from_x, to_x, button=1):
    ymid = float(panel.axes.bbox.y0 + panel.axes.bbox.height / 2)
    px = lambda v: float(panel.axes.transData.transform((v, 0))[0])
    panel._on_pan_press(
        MouseEvent("button_press_event", panel.canvas, px(from_x), ymid, button=button))
    panel._pan_to(MouseEvent("motion_notify_event", panel.canvas, px(to_x), ymid))


def _ready_panel(qapp):
    main_window = MainWindow()
    panel = MatrixPanel(main_window, os.path.join(FIXTURES, "gg.mtx"))
    panel.resize(900, 600)
    panel.show()
    qapp.processEvents()
    panel.axes.set_xlim(1000, 1500)
    return panel


def test_left_drag_pans_the_projection(qapp):
    """v4.0.1: the projection view is a spectrum view and gets the same
    bare-left-drag pan as the main window -- behaving differently would
    read as a bug."""
    panel = _ready_panel(qapp)
    before = panel.axes.get_xlim()

    _panel_drag(panel, 1200, 1100)

    after = panel.axes.get_xlim()
    assert after != before
    assert (after[1] - after[0]) == pytest.approx(before[1] - before[0])
    assert after[0] > before[0]


def test_a_held_cut_or_bg_key_suppresses_left_drag_panning(qapp):
    """C and G here are what B/R/P are in the main window: marking wins."""
    for key in ("cut", "gate_bg"):
        panel = _ready_panel(qapp)
        before = panel.axes.get_xlim()
        panel.cut_controller._held_key = key
        _panel_drag(panel, 1200, 1100)
        assert panel.axes.get_xlim() == before, f"panned while {key!r} was held"


def test_a_held_fit_key_also_suppresses_left_drag_panning(qapp):
    """The panel carries the main window's fit marking too (B/R/P on the
    projection), so those must suppress panning just as C/G do."""
    panel = _ready_panel(qapp)
    before = panel.axes.get_xlim()
    panel.fit_controller._held_key = "r"
    _panel_drag(panel, 1200, 1100)
    assert panel.axes.get_xlim() == before


def test_panel_left_drag_stands_down_for_the_toolbar(qapp):
    panel = _ready_panel(qapp)
    before = panel.axes.get_xlim()
    panel.nav_toolbar.mode = "zoom rect"
    _panel_drag(panel, 1200, 1100)
    assert panel.axes.get_xlim() == before


# --- C4 completed: several gates per cut (v4.0.0) ----------------------


def test_marking_a_second_gate_adds_it_rather_than_replacing_the_first(qapp):
    """The defect this fixes. compute_cut had accepted several gates since
    v4.0.0's Phase 1 -- summed, with the cut-line count accumulating
    across them -- but the panel's state ASSIGNED where the background
    equivalent appended, so marking a second gate silently discarded the
    first and the feature was unreachable from the UI.
    """
    main_window = MainWindow()
    panel = MatrixPanel(main_window, os.path.join(FIXTURES, "gg.mtx"))

    _held_key_click(panel, "cut", 100.0)
    _held_key_click(panel, "cut", 200.0)
    _held_key_click(panel, "cut", 400.0)
    _held_key_click(panel, "cut", 500.0)

    regions = panel.cut_controller.state.cut_regions
    assert len(regions) == 2, "the second gate must not replace the first"
    assert regions[0] == pytest.approx((100.0, 200.0))
    assert regions[1] == pytest.approx((400.0, 500.0))


def test_every_marked_gate_is_drawn(qapp):
    """A gate the user marked but cannot see is worse than one that does
    not exist -- they would have no way to tell it registered."""
    main_window = MainWindow()
    panel = MatrixPanel(main_window, os.path.join(FIXTURES, "gg.mtx"))

    for x in (100.0, 200.0, 400.0, 500.0, 700.0, 800.0):
        _held_key_click(panel, "cut", x)

    spans = [a for a in panel.cut_controller._artists
             if type(a).__name__ in ("Polygon", "Rectangle")]
    assert len(spans) >= 3, "each of the three gates needs its own shaded span"


def test_activating_a_multi_gate_cut_sums_every_gate(qapp, tmp_path):
    """End to end: what the panel hands to compute_cut is the whole list,
    so the resulting spectrum is the sum of all gates minus the weighted
    background -- not just the last one marked."""
    import numpy as np
    from matrix_cut import compute_cut

    main_window = MainWindow()
    panel = MatrixPanel(main_window, os.path.join(FIXTURES, "gg.mtx"))
    panel.path = str(tmp_path / "m.mtx")

    state = panel.cut_controller.state
    state.cut_regions = [(10.0, 19.0), (40.0, 49.0)]
    state.bg_regions = [(80.0, 99.0)]
    panel._update_activate_button()
    assert panel.activate_cut_button.isEnabled()

    before = len(main_window.spectra)
    panel._activate_cut()
    assert len(main_window.spectra) == before + 1

    expected = compute_cut(panel.matrix, panel.working_axis,
                           state.cut_regions, state.bg_regions)
    assert main_window.spectra[-1].data == pytest.approx(expected)
    # And it genuinely differs from gating on the last region alone.
    only_last = compute_cut(panel.matrix, panel.working_axis,
                            [(40.0, 49.0)], state.bg_regions)
    assert not np.allclose(expected, only_last)


def test_the_auto_log_name_distinguishes_gate_sets_that_share_a_span(qapp, tmp_path):
    """One wide gate and two narrow ones at its ends cover the same span,
    so the span alone cannot name them apart -- their fit logs would
    collide into one file."""
    main_window = MainWindow()
    panel = MatrixPanel(main_window, os.path.join(FIXTURES, "gg.mtx"))
    panel.path = str(tmp_path / "run.mtx")

    panel.cut_controller.state.cut_regions = [(10.0, 90.0)]
    panel._activate_cut()
    wide = main_window.spectra[-1].path

    panel.cut_controller.state.cut_regions = [(10.0, 20.0), (80.0, 90.0)]
    panel._activate_cut()
    split = main_window.spectra[-1].path

    assert wide != split
    assert "_x2" in split and "_x2" not in wide
    # The constraint the surrounding comment exists for: no decimal point
    # anywhere in the stem, or splitext truncates the descriptor.
    assert "." not in os.path.basename(split)[:-len(".mtx")]


def test_matrix_panel_passes_both_of_its_controllers_to_the_pan_predicate(qapp):
    """v4.1.0 audit C1: the pan rule is now shared with the main window
    (spectrum.pan_button_is_active). This panel carries cut marking as
    well as fit marking, so it must hand over BOTH controllers -- passing
    only the fit one would let a drag nudge the view while a cut mark was
    being placed, which is invisible in a diff of either file alone.
    """
    class _Event:
        inaxes = None
        button = 1
        x = 10.0

    seen = {}
    original = matrix_panel.pan_button_is_active

    def spy(event, axes, nav_toolbar, controllers):
        seen["controllers"] = tuple(controllers)
        return original(event, axes, nav_toolbar, controllers)

    main_window = MainWindow()
    panel = MatrixPanel(main_window, os.path.join(FIXTURES, "gg.mtx"))
    monkey = matrix_panel.pan_button_is_active
    matrix_panel.pan_button_is_active = spy
    try:
        panel._pan_button_is_active(_Event())
    finally:
        matrix_panel.pan_button_is_active = monkey

    assert set(seen["controllers"]) == {panel.cut_controller, panel.fit_controller}


def test_projection_line_is_as_thick_as_the_main_window_spectrum(qapp):
    """A projection is a spectrum and must be drawn like one. The panel
    used to hard-code linewidth=0.8 against the main window's matplotlib
    default of 1.5, so identical data looked fainter in one view than the
    other for no reason.

    Compared against the MAIN WINDOW's own line rather than a hard-coded
    1.5, so the two cannot drift apart again if the default is ever
    changed in one place.
    """
    main_window = MainWindow()
    data = np.arange(64, dtype=np.int64) + 10
    spectrum = LoadedSpectrum("s.spk", data, "#1f77b4")
    spectrum.active = True
    main_window.spectra.append(spectrum)
    main_window._plot_data()
    main_lines = [
        line for line in main_window.axes.get_lines()
        if len(line.get_xdata()) == len(data)
    ]
    assert main_lines, "no spectrum line drawn in the main window"
    expected = main_lines[0].get_linewidth()

    panel = MatrixPanel(main_window, os.path.join(FIXTURES, "gg.mtx"))
    panel_spectrum = panel.spectra[0]
    panel_lines = [
        line for line in panel.axes.get_lines()
        if len(line.get_xdata()) == len(panel_spectrum.data)
    ]
    assert panel_lines, "no projection line drawn in the matrix panel"
    assert panel_lines[0].get_linewidth() == pytest.approx(expected)


# --- spectrum colours, 5.2.6 -------------------------------------------
#
# Light theme draws spectra along a red-to-blue ramp. A projection is a
# spectrum, so it follows the ramp -- except in dark theme, which the
# change was asked to leave exactly as it was.


@pytest.fixture
def restore_theme():
    """Toggling the theme writes it to settings, and every MainWindow
    constructed afterwards anywhere in the suite reads it back."""
    from settings import Settings

    settings = Settings()
    original = settings.theme()
    yield
    settings.set_theme(original)


def _trace_color(panel):
    """The colour actually drawn, not the one on the model object."""
    return panel.axes.lines[0].get_color()


def test_the_projection_trace_is_red_in_light_theme(qapp, restore_theme):
    main_window = MainWindow()
    main_window.dark_theme_action.setChecked(False)
    panel = MatrixPanel(main_window, os.path.join(FIXTURES, "gg.mtx"))

    assert panel.spectra[0].color == "#FF0000"
    assert _trace_color(panel) == "#FF0000"


def test_the_projection_trace_keeps_its_old_blue_in_dark_theme(qapp, restore_theme):
    """This trace used to be hardcoded to the light palette's first entry
    and never followed the theme at all, so before 5.2.6 it drew this blue
    in BOTH themes -- which made it the one place where changing the light
    palette could leak into dark."""
    from spectrum import next_color

    main_window = MainWindow()
    main_window.dark_theme_action.setChecked(True)
    panel = MatrixPanel(main_window, os.path.join(FIXTURES, "gg.mtx"))

    assert panel.spectra[0].color == "#1f77b4"
    assert _trace_color(panel) == "#1f77b4"
    assert panel.spectra[0].color != next_color(0, "dark"), (
        "the dark cycle's own first entry is TV's yellow; the projection "
        "keeps the blue it has always drawn instead"
    )


def test_toggling_the_theme_moves_the_projection_trace(qapp, restore_theme):
    main_window = MainWindow()
    main_window.dark_theme_action.setChecked(False)
    panel = MatrixPanel(main_window, os.path.join(FIXTURES, "gg.mtx"))
    # What main_window's own open-matrix path does, and what _apply_theme's
    # loop needs in order to reach this panel at all.
    main_window._matrix_panels.append(panel)

    assert _trace_color(panel) == "#FF0000"
    main_window.dark_theme_action.setChecked(True)
    assert _trace_color(panel) == "#1f77b4"
    main_window.dark_theme_action.setChecked(False)
    assert _trace_color(panel) == "#FF0000"


def test_toggling_the_theme_keeps_the_projection_view(qapp, restore_theme):
    """Re-colouring the trace means replotting, and a replot can throw away
    the zoom. preserve_view=True is what stops it, so a panel zoomed into a
    peak stays there across a theme toggle."""
    main_window = MainWindow()
    main_window.dark_theme_action.setChecked(False)
    panel = MatrixPanel(main_window, os.path.join(FIXTURES, "gg.mtx"))
    main_window._matrix_panels.append(panel)

    panel.axes.set_xlim(1000.0, 2000.0)
    main_window.dark_theme_action.setChecked(True)

    lo, hi = panel.axes.get_xlim()
    assert (round(lo), round(hi)) == (1000, 2000)


def test_a_gated_spectrum_takes_the_next_colour_on_the_ramp(qapp, restore_theme):
    """A cut result is just the next spectrum: same counter, same
    next_color as a loaded file. With nothing else open the first gate
    comes out red and the second blue."""
    from spectrum import next_color

    main_window = MainWindow()
    main_window.dark_theme_action.setChecked(False)
    panel = MatrixPanel(main_window, os.path.join(FIXTURES, "gg.mtx"))
    assert not main_window.spectra

    _held_key_click(panel, "cut", 100.0)
    _held_key_click(panel, "cut", 300.0)
    panel._activate_cut()
    assert main_window.spectra[-1].color == "#FF0000"

    panel._clear_marks()
    _held_key_click(panel, "cut", 400.0)
    _held_key_click(panel, "cut", 600.0)
    panel._activate_cut()
    assert main_window.spectra[-1].color == "#0000FF"

    colors = [s.color for s in main_window.spectra]
    assert len(set(colors)) == len(colors) == 2, colors
    # color_index is what lets a theme toggle re-derive them later.
    assert all(
        s.color == next_color(s.color_index, "light") for s in main_window.spectra
    )


def _small_matrix_panel(window, path="C:/runs/synthetic.mtx", variance=None, axes=None):
    rng = np.random.default_rng(8)
    m = rng.integers(1, 20, size=(64, 128))
    return window._open_matrix_panel(path, matrix=m, variance=variance, axes=axes)


def test_send_projection_adds_the_selected_axis(qapp):
    window = MainWindow()
    var = np.full((64, 128), 2.5)
    panel = _small_matrix_panel(window, variance=var)
    assert panel.send_projection_button.text() == "Send Projection"
    panel.axis_selector.setCurrentIndex(1)
    before = len(window.spectra)

    panel.send_projection_button.click()

    assert len(window.spectra) == before + 1
    added = window.spectra[-1]
    assert os.path.basename(added.path) == "synthetic_y_projection.mtx"
    np.testing.assert_array_equal(added.data, panel.projections["y"])
    np.testing.assert_array_equal(added.variance, panel.projection_variances["y"])
    assert added.axis == panel.channel_axes["y"]
    assert added.active is True


def test_send_projection_without_variance_sends_none(qapp):
    window = MainWindow()
    panel = _small_matrix_panel(window)
    panel._send_projection()
    added = window.spectra[-1]
    assert os.path.basename(added.path) == "synthetic_x_projection.mtx"
    np.testing.assert_array_equal(added.data, panel.projections["x"])
    assert added.variance is None


def test_send_projection_of_a_rebinned_matrix_keeps_its_axis(qapp):
    from channel_axis import ChannelAxis
    window = MainWindow()
    axes = (ChannelAxis(1.5, 4.0), ChannelAxis(0.5, 2.0))
    panel = _small_matrix_panel(window, axes=axes)
    panel._send_projection()
    assert window.spectra[-1].axis == ChannelAxis(1.5, 4.0)
    panel.axis_selector.setCurrentIndex(1)
    panel._send_projection()
    assert window.spectra[-1].axis == ChannelAxis(0.5, 2.0)


def test_sending_twice_gets_a_suffix(qapp):
    window = MainWindow()
    panel = _small_matrix_panel(window)
    panel._send_projection()
    panel._send_projection()
    first, second = window.spectra[-2:]
    assert second.path == first.path + " (2)"
    np.testing.assert_array_equal(second.data, first.data)


def test_send_projection_reports_a_failure(qapp, monkeypatch):
    from PySide6.QtWidgets import QMessageBox
    window = MainWindow()
    panel = _small_matrix_panel(window)
    shown = []
    monkeypatch.setattr(QMessageBox, "critical", lambda *a, **k: shown.append(a[2]))

    def boom(*a, **k):
        raise RuntimeError("no room")
    monkeypatch.setattr(window, "_add_combined_spectrum", boom)
    panel._send_projection()
    assert shown and "no room" in shown[0]


def test_send_projection_button_is_on_the_window_beside_activate_cut(qapp):
    # The button must be placed in the window, not only exist: before the
    # fix it was created but never added to the top bar.
    window = MainWindow()
    panel = _small_matrix_panel(window)
    assert panel.send_projection_button.isVisibleTo(panel)
    bar = panel.activate_cut_button.parentWidget().layout()
    found = None
    for i in range(bar.count()):
        if bar.itemAt(i).layout() is not None:
            row = bar.itemAt(i).layout()
            widgets = [row.itemAt(j).widget() for j in range(row.count())]
            if panel.activate_cut_button in widgets:
                found = widgets
    assert found is not None
    assert found.index(panel.send_projection_button) == found.index(panel.activate_cut_button) + 1
