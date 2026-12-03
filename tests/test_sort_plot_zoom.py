"""Zoom on the plots of the list-mode sort wizard (7.0.3).

User: "Have zoom in/out capabilities for the spectra opened from the
sorting window." Every plot of steps 2-4, step 3's Show spectra... and
Show fit... windows and the gain-shift review gets a navigation toolbar
and mouse-wheel zoom of the x axis about the cursor (plot_zoom).

Each check drives a real scroll_event through the canvas's callbacks,
the way a wheel notch arrives, and asserts that the x range actually
changed (by the factor, about the cursor), so it fails without the
feature; Home must then bring back the full range. Clicks that pick a
pair must be ignored while the toolbar's Zoom or Pan is on and work
again once it is off.
"""

import numpy as np
import pytest
from matplotlib.backend_bases import MouseEvent
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT

import plot_zoom
from listmode_singles_dialog import ListModeSinglesDialog
from test_gain_shift import first, tracked_dialog  # noqa: F401  (fixtures)
from test_listmode_singles_dialog import _session as _singles_session
from test_time_window_dialog import G, make_session
from time_window_dialog import TimeWindowDialog
from flows import wait_flow

F = plot_zoom.WHEEL_FACTOR


def _scroll(canvas, axes, xdata, up=True, step=None):
    """A wheel notch at data x `xdata`, half-way up `axes`."""
    canvas.draw()
    px = axes.transData.transform((xdata, 1.0))[0]
    py = axes.transAxes.transform((0.5, 0.5))[1]
    if step is None:
        step = 1 if up else -1
    event = MouseEvent("scroll_event", canvas, px, py,
                       button="up" if up else "down", step=step)
    assert event.inaxes is axes
    canvas.callbacks.process("scroll_event", event)


def _check_wheel_and_home(owner, axes):
    """Wheel up narrows about the cursor, down widens, Home restores."""
    canvas, toolbar = owner.canvas, owner.toolbar
    assert isinstance(toolbar, NavigationToolbar2QT)
    assert toolbar.canvas is canvas
    full = tuple(axes.get_xlim())
    lo, hi = full
    x = lo + 0.3 * (hi - lo)
    _scroll(canvas, axes, x, up=True)
    zl, zh = axes.get_xlim()
    assert (zl, zh) != pytest.approx(full), "wheel up did not zoom"
    assert zh - zl == pytest.approx((hi - lo) / F)
    # the cursor keeps its place in the plot
    assert (x - zl) / (zh - zl) == pytest.approx(0.3)
    _scroll(canvas, axes, x, up=True)
    assert axes.get_xlim()[1] - axes.get_xlim()[0] == pytest.approx((hi - lo) / F ** 2)
    _scroll(canvas, axes, x, up=False)
    wl, wh = axes.get_xlim()
    assert wh - wl == pytest.approx((hi - lo) / F)
    # Back goes to the previous wheel step; Home to the full range
    toolbar.back()
    assert axes.get_xlim()[1] - axes.get_xlim()[0] == pytest.approx((hi - lo) / F ** 2)
    toolbar.home()
    assert tuple(axes.get_xlim()) == pytest.approx(full)
    # zooming out never goes past the full range
    _scroll(canvas, axes, x, up=False)
    _scroll(canvas, axes, x, up=False)
    assert tuple(axes.get_xlim()) == pytest.approx(full)
    return full


# ------------------------------------------------------------------ helper


def test_zoomed_xlim_about_cursor_and_clamped():
    assert plot_zoom.zoomed_xlim((0, 100), 50, 0.5) == pytest.approx((25, 75))
    assert plot_zoom.zoomed_xlim((0, 100), 0, 0.5) == pytest.approx((0, 50))
    # wider than home -> home; poking out -> shifted inside
    assert plot_zoom.zoomed_xlim((10, 90), 50, 2.0, home=(0, 100)) == (0, 100)
    assert plot_zoom.zoomed_xlim((0, 40), 10, 1.5, home=(0, 100)) == pytest.approx((0, 60))


def test_toolbar_idle_follows_the_mode(qapp):
    d = ListModeSinglesDialog(_singles_session())
    assert plot_zoom.toolbar_idle(d.toolbar)
    d.toolbar.zoom()
    assert not plot_zoom.toolbar_idle(d.toolbar)
    d.toolbar.zoom()
    d.toolbar.pan()
    assert not plot_zoom.toolbar_idle(d.toolbar)
    d.toolbar.pan()
    assert plot_zoom.toolbar_idle(d.toolbar)


# ------------------------------------------------------------------ step 2


def test_step2_singles_toolbar_wheel_and_home(qapp):
    d = ListModeSinglesDialog(_singles_session())
    d.load_from_session()
    full = _check_wheel_and_home(d, d.axes)
    assert full == pytest.approx((0, 16383))


def test_step2_button_only_wheel_event_zooms(qapp):
    """A wheel event without a step (button only) still zooms."""
    d = ListModeSinglesDialog(_singles_session())
    d.load_from_session()
    _scroll(d.canvas, d.axes, 8000, up=True, step=0)
    lo, hi = d.axes.get_xlim()
    assert hi - lo == pytest.approx(16383 / F)


def test_step2_log_toggle_keeps_the_zoom_and_home_still_full(qapp):
    d = ListModeSinglesDialog(_singles_session())
    d.load_from_session()
    _scroll(d.canvas, d.axes, 4000, up=True)
    _scroll(d.canvas, d.axes, 4000, up=True)
    zoomed = d.axes.get_xlim()
    d.log_check.setChecked(False)                     # clears and redraws
    assert d.axes.get_yscale() == "linear"
    assert d.axes.get_xlim() == pytest.approx(zoomed)
    d.toolbar.home()
    assert d.axes.get_xlim() == pytest.approx((0, 16383))
    # and the wheel still works after the redraw
    _scroll(d.canvas, d.axes, 4000, up=True)
    assert d.axes.get_xlim()[1] - d.axes.get_xlim()[0] == pytest.approx(16383 / F)


# ------------------------------------------------------------------ step 3


def test_step3_plots_toolbar_wheel_and_home(tracked_dialog):
    dlg = tracked_dialog
    for axes in (dlg.overlay_axes, dlg.map_axes, dlg.residual_axes):
        _check_wheel_and_home(dlg, axes)


def test_step3_refit_keeps_the_zoom(tracked_dialog):
    dlg = tracked_dialog
    nchan = int(dlg.session.nchan)
    _scroll(dlg.canvas, dlg.overlay_axes, 3000, up=True)
    zoomed = dlg.overlay_axes.get_xlim()
    before = list(dlg.gain.coefficients)
    dlg.set_included(1, False)                        # refit + redraw
    assert dlg.gain.coefficients != before
    assert dlg.overlay_axes.get_xlim() == pytest.approx(zoomed)
    dlg.toolbar.home()
    assert dlg.overlay_axes.get_xlim() == pytest.approx((0, nchan - 1))


def test_spectra_window_wheel_home_and_click_in_modes(tracked_dialog):
    dlg = tracked_dialog
    win = dlg.show_spectra_window()
    for axes in (win.x_axes, win.y_axes, win.overlay_axes):
        _check_wheel_and_home(win, axes)
    # a zoomed window still picks a peak with no mode on...
    xs, ys, _rows = win._markers[win.y_axes]
    _scroll(win.canvas, win.y_axes, xs[2], up=True)
    _scroll(win.canvas, win.y_axes, xs[2], up=True)
    zoomed = win.y_axes.get_xlim()
    from test_gain_shift import _click
    for mode in (win.toolbar.zoom, win.toolbar.pan):
        mode()                                        # on: a click is ignored
        _click(win, win.y_axes, xs[2], ys[2])
        assert dlg.pairs[2].included is True
        mode()                                        # off again
    _click(win, win.y_axes, xs[2], ys[2])
    assert dlg.pairs[2].included is False
    # ...and the toggle's redraw kept the zoom; Home is the full range
    assert win.y_axes.get_xlim() == pytest.approx(zoomed)
    win.toolbar.home()
    assert win.y_axes.get_xlim() == pytest.approx((0, int(dlg.session.nchan) - 1))


def test_fit_window_wheel_home_and_click_in_pan_mode(tracked_dialog):
    dlg = tracked_dialog
    win = dlg.show_fit_window()
    for axes in (win.residual_axes, win.map_axes):
        _check_wheel_and_home(win, axes)
    from test_gain_shift import _click
    xs, ys, _rows = win._markers[win.map_axes]
    win.toolbar.pan()
    _click(win, win.map_axes, xs[1], ys[1])
    assert dlg.pairs[1].included is True
    win.toolbar.pan()
    _click(win, win.map_axes, xs[1], ys[1])
    assert dlg.pairs[1].included is False


def test_gain_shift_review_toolbar_wheel_and_home(tracked_dialog):
    dlg = tracked_dialog
    review = wait_flow(dlg.open_shift_dialog(exec_=False))
    assert review.toolbar.canvas is review.canvas
    for axes in (review.y_axes, review.x_axes):
        full = _check_wheel_and_home(review, axes)
        assert full == pytest.approx((0.5, 3.5))
    # removing a file redraws; nothing breaks and the wheel still works
    _scroll(review.canvas, review.y_axes, 2.0, up=True)
    assert review.remove_file(1)
    _scroll(review.canvas, review.y_axes, 1.5, up=True)
    lo, hi = review.y_axes.get_xlim()
    assert hi - lo < 2.0


# ------------------------------------------------------------------ step 4


def _drag(d, x0, x1):
    """A real left-button drag across the step-4 plot from x0 to x1 ns."""
    canvas, axes = d.canvas, d.axes
    canvas.draw()
    py = axes.transAxes.transform((0.5, 0.5))[1]
    for name, x in (("button_press_event", x0), ("motion_notify_event", x1),
                    ("button_release_event", x1)):
        px = axes.transData.transform((x, 1.0))[0]
        event = MouseEvent(name, canvas, px, py, button=1)
        canvas.callbacks.process(name, event)


def test_step4_wheel_zoom_and_drag_only_without_a_mode(qapp):
    d = TimeWindowDialog(make_session())
    _check_wheel_and_home(d, d.axes)
    prompt = d.windows()[0]
    d.toolbar.zoom()
    _drag(d, 300.0, 400.0)
    assert d.windows()[0] == prompt, "a zoom drag also marked a window"
    d.toolbar.zoom()
    _drag(d, 300.0, 400.0)
    new = d.windows()[0]
    assert new != prompt
    assert new[0] == pytest.approx(300_000, abs=G) and new[1] == pytest.approx(400_000, abs=G)
    assert np.isfinite(d.axes.get_xlim()).all()
