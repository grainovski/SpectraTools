"""Two large windows of step 3 (gain matching), 7.0.2.

The step-3 dialog shows the spectra and the fit in three small plots
under the pair table, which is too small to judge a peak by. Each of its
two right-hand boxes now opens a window of its own:

* **Pairing -> Show spectra...** (SpectraWindow): the two singles
  spectra the peaks come from, one above the other, each with every
  fitted peak marked -- a paired and included peak as a filled triangle
  numbered like its table row, a paired but excluded one hollow, a peak
  that was found but not paired as a small grey cross -- and below them
  CH0 with the gain-matched CH1 laid over it, the included pairs drawn
  as vertical lines.
* **Fit -> Show fit...** (FitWindow): the residuals of every pair with
  their error bars, and the map with the pair-covered range and the
  extrapolated parts (guard (a)), large.

A click on a numbered pair in either window ticks or unticks it, exactly
as its box in the table does: the window calls the dialog's
set_included, the dialog refits, and every view (table, small plots and
both windows) is redrawn from the dialog's state. A click is a toggle
only when no toolbar mode (zoom, pan) is on, so zooming never changes a
tick.

The windows are non-modal children of the (modal) step dialog, so they
stay usable and on top of it, and close with it.
"""

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QCheckBox, QDialog, QHBoxLayout, QLabel, QVBoxLayout

import plot_zoom
from theme import style_axes

#: How close (in screen pixels) a click must land to a marker to pick it.
PICK_TOLERANCE_PX = 10

INCLUDED_COLOR = "C2"
EXCLUDED_COLOR = "C3"
#: The file-1 lines a re-anchored map was anchored to, and that map (7.4.1).
ANCHOR_COLOR = "C4"


def draw_gain_map(ax, d):
    """Map ch0 = P(ch1) over the whole ADC range (guard a), for the gain
    dialog `d` (GainMatchDialog): the fit solid over the pairs' range and
    dashed beyond it, the extrapolated range shaded, the order-1 fit
    dotted, and each pair numbered, filled when included and hollow when
    left out. Drawn the same in step 3's own panel and in the fit window.
    The curve is the calibration fit P (d.calibration_gain); a map
    re-anchored to file 1 (7.4.1) is drawn beside it, dash-dotted, with
    the file-1 lines it was anchored to as open squares (not pickable).
    Returns the pair markers as (xs, ys, rows) for picking."""
    import gain_match_dialog
    g = d.calibration_gain
    nchan = int(d.session.nchan)
    x = np.arange(nchan, dtype=float)
    covered = gain_match_dialog.pair_range(d.pairs)
    if g is not None:
        if covered is None:
            ax.plot(x, g.map(x), "--", color="C0", lw=1)
        else:
            lo, hi = covered
            inside = (x >= lo) & (x <= hi)
            ax.plot(x[inside], g.map(x[inside]), "-", color="C0", lw=1.8,
                    label="fitted (pair range)")
            for part in (x < lo, x > hi):
                if part.any():
                    ax.plot(x[part], g.map(x[part]), "--", color="C0", lw=1)
            if lo > 0:
                ax.axvspan(0, lo, color="gray", alpha=0.2, lw=0)
            if hi < nchan - 1:
                ax.axvspan(hi, nchan - 1, color="gray", alpha=0.2, lw=0,
                           label="extrapolated")
        if d.linear is not None:
            ax.plot(x, d.linear.map(x), ":", color="C1", lw=1, label="order 1")
    anchored = d.gain
    if anchored is not None and anchored.anchor is not None:
        ax.plot(x, anchored.map(x), "-.", color=ANCHOR_COLOR, lw=1,
                label="re-anchored to file 1")
        lines = anchored.anchor.pairs
        ax.plot([q.ch1 for q in lines], [q.ch0 for q in lines], "s", ms=8,
                color=ANCHOR_COLOR, mfc="none", mew=1.5, ls="none",
                label="file 1 anchor lines")
    mx, my, mrows = [], [], []
    for row, p in enumerate(d.pairs):
        color = INCLUDED_COLOR if p.included else EXCLUDED_COLOR
        ax.plot([p.ch1], [p.ch0], "o", ms=8, color=color,
                mfc=color if p.included else "none")
        ax.annotate(f"{row + 1}", (p.ch1, p.ch0), xytext=(6, -12),
                    textcoords="offset points", fontsize=9, color=color)
        mx.append(p.ch1)
        my.append(p.ch0)
        mrows.append(row)
    ax.set_xlim(0, nchan - 1)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=8, loc="upper left")
    return mx, my, mrows
UNPAIRED_COLOR = "gray"


def nearest_point(axes, xs, ys, event, tolerance=PICK_TOLERANCE_PX):
    """Index of the (xs, ys) point nearest to a mouse `event` in `axes`,
    measured on screen, or None when none is within `tolerance` pixels
    (or the click was in another axes)."""
    if event is None or event.inaxes is not axes or not len(xs):
        return None
    points = axes.transData.transform(np.column_stack([np.asarray(xs, float),
                                                       np.asarray(ys, float)]))
    d = np.hypot(points[:, 0] - event.x, points[:, 1] - event.y)
    d = np.where(np.isfinite(d), d, np.inf)
    k = int(np.argmin(d))
    return k if d[k] <= tolerance else None


def _height(counts, centroid):
    """Counts at the channel nearest `centroid`, the top of a marked peak
    (the largest of the three channels around it, so a marker sits on
    the peak, not in a dip next to it)."""
    i = int(round(float(centroid)))
    lo, hi = max(0, i - 1), min(counts.size, i + 2)
    if lo >= hi:
        return 1.0
    return max(float(np.max(counts[lo:hi])), 1.0)


class _View(QDialog):
    """Common frame: a toolbar, a canvas, a status line; non-modal."""

    def __init__(self, dialog, title):
        super().__init__(dialog)
        self.dialog = dialog
        self.setWindowTitle(title)
        self.setModal(False)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, False)
        self.resize(1200, 850)
        layout = QVBoxLayout(self)
        self.figure = Figure(figsize=(12.0, 8.5))
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.toolbar = plot_zoom.add_toolbar(self, self.canvas, dialog._theme)
        self.controls = QHBoxLayout()
        layout.addWidget(self.toolbar)
        layout.addLayout(self.controls)
        layout.addWidget(self.canvas, 1)
        self.hint = QLabel("")
        self.hint.setWordWrap(True)
        layout.addWidget(self.hint)
        self.canvas.mpl_connect("button_press_event", self._on_press)

    def _toolbar_idle(self):
        return plot_zoom.toolbar_idle(self.toolbar)

    def _on_press(self, event):
        if event.button != 1 or not self._toolbar_idle():
            return
        row = self.pick(event)
        if row is not None:
            self.toggle(row)

    def toggle(self, row):
        """Tick or untick pair `row` through the dialog, as its box does."""
        d = self.dialog
        if not d.table.isEnabled() or not (0 <= row < len(d.pairs)):
            return False
        d.set_included(row, not d.pairs[row].included)
        return True

    def pick(self, event):  # pragma: no cover - overridden
        return None

    def refresh(self):
        """Redraw from the dialog's state, keeping each plot's x zoom."""
        with plot_zoom.keep_x_zoom(self.toolbar):
            self._draw()

    def _draw(self):  # pragma: no cover - overridden
        pass


class SpectraWindow(_View):
    """Both singles spectra with their peaks, and the overlay."""

    def __init__(self, dialog):
        super().__init__(dialog, dialog._ch("Gain Matching — Spectra and Peaks"))
        self.log_check = QCheckBox("Logarithmic counts")
        self.log_check.setChecked(True)
        self.log_check.toggled.connect(lambda _c: self.refresh())
        self.controls.addWidget(self.log_check)
        self.controls.addStretch(1)
        grid = self.figure.add_gridspec(3, 1, hspace=0.45)
        self.x_axes = self.figure.add_subplot(grid[0])
        self.y_axes = self.figure.add_subplot(grid[1])
        self.overlay_axes = self.figure.add_subplot(grid[2], sharex=self.y_axes)
        self._markers = {}   # axes -> (xs, ys, rows)
        self.hint.setText(dialog._ch(
            "Filled triangles: pairs used in the fit, numbered as in the table. "
            "Hollow: paired but left out. Grey crosses: peaks found but not "
            "paired. Click a numbered peak to include or exclude its pair "
            "(with no zoom or pan mode on)."))
        self.refresh()

    def pick(self, event):
        for axes, (xs, ys, rows) in self._markers.items():
            k = nearest_point(axes, xs, ys, event)
            if k is not None:
                return rows[k]
        return None

    def _draw_channel(self, axes, counts, found, pairs, which, title, log):
        style_axes(axes, self.dialog._theme)
        axes.set_title(title, fontsize=10)
        x = np.arange(counts.size)
        axes.step(x, counts, where="mid", lw=0.7, color="C0")
        if log:
            axes.set_yscale("symlog", linthresh=1.0)
        paired_positions = []
        xs, ys, rows = [], [], []
        for row, p in enumerate(pairs):
            c = p.ch1 if which == "x" else p.ch0
            h = _height(counts, c)
            paired_positions.append(c)
            color = INCLUDED_COLOR if p.included else EXCLUDED_COLOR
            axes.plot([c], [h], marker="v", ms=11, color=color,
                      mfc=color if p.included else "none", mew=1.5, ls="none")
            label = f"{row + 1}" + ("" if p.energy is None else f" ({p.energy:g} keV)")
            axes.annotate(label, (c, h), xytext=(0, 12), textcoords="offset points",
                          ha="center", fontsize=9, color=color)
            xs.append(c)
            ys.append(h)
            rows.append(row)
        for q in found or ():
            if any(abs(q.centroid - c) < 1e-6 for c in paired_positions):
                continue
            axes.plot([q.centroid], [_height(counts, q.centroid)], marker="x", ms=7,
                      color=UNPAIRED_COLOR, ls="none")
        axes.set_xlim(0, counts.size - 1)
        self._markers[axes] = (xs, ys, rows)

    def _draw(self):
        d = self.dialog
        log = self.log_check.isChecked()
        self._markers = {}
        for axes in (self.x_axes, self.y_axes, self.overlay_axes):
            axes.clear()
            style_axes(axes, d._theme)
        spectra = d.peak_spectra()
        found1, found0 = d.found_peaks if d.found_peaks is not None else (None, None)
        if spectra is None:
            self.x_axes.set_title(d._ch("No singles to show"), fontsize=10)
            self.canvas.draw_idle()
            return
        ch1, ch0 = spectra
        self._draw_channel(self.x_axes, ch1, found1, d.pairs, "x",
                           d._ch("CH1 singles (mapped detector), CH1 channels"), log)
        self._draw_channel(self.y_axes, ch0, found0, d.pairs, "y",
                           d._ch("CH0 singles (gain reference), CH0 channels"), log)
        ax = self.overlay_axes
        ax.set_title(d._ch("CH0 and gain-matched CH1, CH0 channels"), fontsize=10)
        ax.step(np.arange(ch0.size), ch0, where="mid", lw=0.7, color="C0",
                label=d._ch("CH0"))
        shown = d.overlay_gain()
        if shown is not None:
            import gain_match_dialog
            mx, my = gain_match_dialog.mapped_histogram(shown, ch1)
            ax.plot(mx, my, lw=0.7, color="C1", label=d._ch("CH1 mapped"))
        for p in d.pairs:
            if p.included:
                ax.axvline(p.ch0, color=INCLUDED_COLOR, lw=0.8, ls="--")
        if log:
            ax.set_yscale("symlog", linthresh=1.0)
        ax.set_ylim(bottom=0)       # counts: no negative decade below zero
        ax.set_xlabel(d._ch("CH0 channel"))
        ax.legend(fontsize=8, loc="upper right")
        self.canvas.draw_idle()


class FitWindow(_View):
    """Residuals and the map, large, with click-to-exclude."""

    def __init__(self, dialog):
        super().__init__(dialog, dialog._ch("Gain Matching — Fit"))
        self.summary = QLabel("")
        self.summary.setWordWrap(True)
        self.summary.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.controls.addWidget(self.summary, 1)
        grid = self.figure.add_gridspec(2, 1, height_ratios=(1, 1.3), hspace=0.35)
        self.residual_axes = self.figure.add_subplot(grid[0])
        self.map_axes = self.figure.add_subplot(grid[1])
        self._markers = {}
        self.hint.setText(
            "Filled: pairs in the fit. Hollow: left out (their residual is "
            "from the fit without them). Click a point to include or exclude "
            "its pair (with no zoom or pan mode on).")
        self.refresh()

    def pick(self, event):
        for axes, (xs, ys, rows) in self._markers.items():
            k = nearest_point(axes, xs, ys, event)
            if k is not None:
                return rows[k]
        return None

    def _draw(self):
        d = self.dialog
        g = d.calibration_gain     # its own residuals, as in step 3 (7.4.1)
        self._markers = {}
        for axes in (self.residual_axes, self.map_axes):
            axes.clear()
            style_axes(axes, d._theme)
        text = d.summary.text()
        if d.extrapolation_warning_shown():
            text += "\n" + d.extrapolation_label.text()
        self.summary.setText(text or "No fit yet.")

        ax = self.residual_axes
        ax.set_title(d._ch("Residuals ch0 − P(ch1)"), fontsize=10)
        ax.set_xlabel(d._ch("CH1 channel"))
        ax.set_ylabel("channels")
        ax.axhline(0.0, color="gray", lw=0.8)
        xs, ys, rows = [], [], []
        if g is not None and d.pairs:
            for row, (p, r) in enumerate(zip(d.pairs, g.residuals)):
                color = INCLUDED_COLOR if p.included else EXCLUDED_COLOR
                ax.errorbar([p.ch1], [r], yerr=[p.ch0_err], fmt="o", ms=8,
                            color=color, mfc=color if p.included else "none",
                            capsize=3)
                ax.annotate(f"{row + 1}", (p.ch1, r), xytext=(6, 6),
                            textcoords="offset points", fontsize=9, color=color)
                xs.append(p.ch1)
                ys.append(r)
                rows.append(row)
        self._markers[ax] = (xs, ys, rows)

        ax = self.map_axes
        ax.set_title(d._ch("Map ch0 = P(ch1)"), fontsize=10)
        ax.set_xlabel(d._ch("CH1 channel"))
        ax.set_ylabel(d._ch("CH0 channel"))
        self._markers[ax] = draw_gain_map(ax, d)
        self.canvas.draw_idle()
