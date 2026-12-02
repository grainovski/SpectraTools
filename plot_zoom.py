"""Zoom for the plots of Sort List-Mode gamma-gamma Data (7.0.3).

Every plot of the sort wizard (steps 2 to 4, step 3's Show spectra... and
Show fit... windows and its gain-shift review) has a matplotlib
navigation toolbar (Home, Back, Forward, Pan, Zoom to rectangle) and,
through this module, mouse-wheel zoom on the energy (x) axis:

* ``add_toolbar(dialog, canvas, theme)`` builds the toolbar, themed the
  way step 4's is, and connects the wheel to it.
* The wheel zooms the x axis of the plot under the cursor about the
  cursor: up narrows the range by WHEEL_FACTOR per notch, down widens it,
  never past the view the toolbar's Home goes back to. Every wheel step
  is pushed onto the toolbar's view history, so Home, Back and Forward
  work after it as after a toolbar zoom.
* ``keep_x_zoom(toolbar)`` wraps a redraw that clears the axes (a new
  gain, a ticked pair, the log box): the zoomed x range of each plot is
  put back afterwards, and the history is rebuilt so Home goes to the
  redrawn full view, not to the one from before the redraw.
* ``toolbar_idle(toolbar)`` -- whether neither Pan nor Zoom is on; a
  click handler on these canvases acts only then, so a zoom drag never
  also picks a peak.
"""

from contextlib import contextmanager

from matplotlib.backends.backend_qtagg import NavigationToolbar2QT

import theme as theme_module

#: Range factor per wheel notch.
WHEEL_FACTOR = 1.25


def toolbar_idle(toolbar):
    """True when the toolbar's Pan and Zoom are both off."""
    if toolbar is None:
        return True
    mode = getattr(toolbar, "mode", "")
    return not str(getattr(mode, "value", mode) or "")


def _stack(toolbar):
    return getattr(toolbar, "_nav_stack", None)


def _home_xlim(toolbar, axes):
    """The x range Home returns `axes` to, or None with no history."""
    stack = _stack(toolbar)
    if stack is None or not len(stack):
        return None
    entry = stack[0].get(axes)
    if entry is None:
        return None
    return tuple(entry[0]["xlim"])


def _ensure_home(toolbar):
    """Record the current view as Home if nothing is recorded yet (as
    matplotlib's own Pan and Zoom do before their first change)."""
    stack = _stack(toolbar)
    if stack is not None and stack() is None:
        toolbar.push_current()


def zoomed_xlim(xlim, x, scale, home=None):
    """`xlim` scaled by `scale` about `x` (scale < 1 zooms in); a range
    wider than `home` becomes `home`, and one that pokes out of it is
    shifted back inside."""
    lo, hi = float(xlim[0]), float(xlim[1])
    new_lo = x - (x - lo) * scale
    new_hi = x + (hi - x) * scale
    if home is not None:
        h_lo, h_hi = sorted(float(v) for v in home)
        if new_hi - new_lo >= h_hi - h_lo:
            return h_lo, h_hi
        if new_lo < h_lo:
            new_lo, new_hi = h_lo, new_hi + (h_lo - new_lo)
        elif new_hi > h_hi:
            new_lo, new_hi = new_lo - (new_hi - h_hi), h_hi
    return new_lo, new_hi


def wheel_zoom(toolbar, event, factor=WHEEL_FACTOR):
    """Zoom the x axis under a scroll `event` about the cursor. Returns
    True when it changed the view."""
    axes = event.inaxes
    if axes is None or event.xdata is None:
        return False
    step = getattr(event, "step", 0) or {"up": 1, "down": -1}.get(event.button, 0)
    if not step:
        return False
    _ensure_home(toolbar)
    scale = factor ** (-float(step))
    home = _home_xlim(toolbar, axes) if scale > 1 else None
    new = zoomed_xlim(axes.get_xlim(), float(event.xdata), scale, home)
    if tuple(new) == tuple(axes.get_xlim()):
        return False
    axes.set_xlim(*new)
    toolbar.push_current()
    axes.figure.canvas.draw_idle()
    return True


def connect_wheel_zoom(canvas, toolbar, factor=WHEEL_FACTOR):
    """Connect wheel zoom on `canvas`; returns the callback id."""
    def on_scroll(event):
        try:
            wheel_zoom(toolbar, event, factor)
        except Exception:  # never break the canvas over a zoom step
            pass
    return canvas.mpl_connect("scroll_event", on_scroll)


def add_toolbar(parent, canvas, theme):
    """A navigation toolbar for `canvas`, themed like step 4's, with
    wheel zoom connected. The caller adds it to a layout."""
    toolbar = NavigationToolbar2QT(canvas, parent)
    theme_module.style_nav_toolbar_palette(toolbar, theme)
    toolbar.wheel_zoom_cid = connect_wheel_zoom(canvas, toolbar)
    return toolbar


@contextmanager
def keep_x_zoom(toolbar):
    """Wrap a redraw that clears and redraws the figure's axes: each
    axes' zoomed x range (one that differs from Home's) is restored
    after it, clipped to the redrawn full range, and the view history
    restarts at the redrawn full view."""
    if toolbar is None:
        yield
        return
    figure = toolbar.canvas.figure
    zoomed = {}
    for axes in figure.axes:
        home = _home_xlim(toolbar, axes)
        current = tuple(axes.get_xlim())
        if home is not None and current != home:
            zoomed[axes] = current
    yield
    toolbar.update()
    restored = False
    if zoomed:
        toolbar.push_current()           # Home: the redrawn full view
        for axes, (lo, hi) in zoomed.items():
            if axes not in figure.axes:
                continue
            f_lo, f_hi = sorted(axes.get_xlim())
            lo, hi = max(lo, f_lo), min(hi, f_hi)
            if hi > lo:
                axes.set_xlim(lo, hi)
                restored = True
        if restored:
            toolbar.push_current()
        else:
            toolbar.update()
        toolbar.canvas.draw_idle()
