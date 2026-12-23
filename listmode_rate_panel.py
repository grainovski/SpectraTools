"""The counting-rate panel of Sort List-Mode gamma-gamma Data, step 1 (7.3.0).

Under step 1's Files table: the counting rate of each channel of ONE file
-- the one selected in the Files table, or the first (reference) file
when none is selected -- against the run's own clock, from the events
the Flags table keeps. It is drawn from the per-second histogram that
open_listmode builds in its one pass (ListModeFile.rate), so nothing is
read again when the selection, a Flags tick, the bin width or the unit
changes.

* Time axis: the raw timestamps. CoMPASS's subrun files continue the
  clock (SData_<run>_1.root starts where SData_<run>.root ended), so a
  subrun sits where it was measured.
* The file's span, first to last timestamp, is shaded, and a dashed
  line at its start is labelled with its subrun suffix (_1, _2, ...; a
  file without one is _0).
* The rate in a bin is its count over the part of the bin inside the
  span, so the partly covered first and last bins are not biased low.
  They still read high (their exposure ends at an event), so the y
  range is set by the fully covered bins only (autoscale_top).
* Beside the controls: CH(X)/CH(Y), the X detector's kept events over
  the Y detector's (the gain reference), with a Poisson uncertainty, for
  this file and, with several files, for all of them together.
"""

import os
import re

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from matplotlib.transforms import blended_transform_factory
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox, QHBoxLayout, QLabel, QMessageBox, QSizePolicy, QSpinBox,
    QVBoxLayout, QWidget,
)

import listmode_io
from theme import _AXES_COLORS, style_axes

#: Bin width offered, whole seconds.
MIN_BIN_S, MAX_BIN_S, DEFAULT_BIN_S = 1, 3600, 10

#: Line colours per theme: CH0 red, CH1 blue, then a fixed palette.
CHANNEL_COLOURS = {
    "light": ["#d62728", "#1f5fbf", "#2ca02c", "#ff7f0e", "#9467bd",
              "#8c564b", "#e377c2", "#17becf"],
    "dark": ["#ff6b6b", "#5aa9ff", "#6fd36f", "#ffb347", "#c39bff",
             "#d2a679", "#ff9ee0", "#5fe0f0"],
}

#: Least height of the plot, px; it grows with the dialog.
CANVAS_HEIGHT = 160

_SUBRUN = re.compile(r"_(0|[1-9]\d{0,2})$")


def subrun_suffix(path, run_id=None):
    """The subrun label of an SData file: '_N' for SData_<run>_N.root,
    '_0' for a file without a subrun number.

    With the run ID (from <run>_info.txt) the run's own name is taken
    off first, so a run named after a date (Co60_021226) is not read as
    subrun 21226. Without it, a trailing _N counts as the subrun only
    for N of at most three digits without a leading zero: CoMPASS
    numbers subruns 1, 2, 3..., while a date suffix has six digits."""
    stem = os.path.basename(str(path))
    if stem.lower().endswith(".root"):
        stem = stem[:-5]
    if run_id:
        m = re.match(r"^SData[RF]?_" + re.escape(run_id) + r"(?:_(\d+))?$",
                     stem)
        if m:
            return f"_{int(m.group(1)) if m.group(1) else 0}"
    m = _SUBRUN.search(stem)
    return f"_{m.group(1)}" if m else "_0"


def channel_ratio(numerator, denominator):
    """(r, sigma) of numerator / denominator event counts, with the
    Poisson uncertainty sigma = r * sqrt(1/a + 1/b), written as
    sqrt(a (a + b) / b^3) so that a = 0 gives 0 +- 0; None when the
    denominator is 0."""
    a, b = int(numerator), int(denominator)
    if b <= 0:
        return None
    return a / b, float(np.sqrt(a * (a + b) / b ** 3))


def format_ratio(value):
    """'1.0312 ± 0.0006', or '—' for None (a zero denominator)."""
    if value is None:
        return "—"
    r, sigma = value
    return f"{r:.4f} ± {sigma:.4f}"


def ratio_text(rate, all_rates, exclude, x_channel, y_channel):
    """The ratio label: 'CH1/CH0 = r ± s (this file)' and, with several
    files, a second line 'CH1/CH0 = r ± s (all n files)'. `rate` is the file shown,
    `all_rates` every file's (RateHistogram or None). Empty without two
    different detectors or without a file."""
    if rate is None or x_channel is None or y_channel is None \
            or x_channel == y_channel:
        return ""
    x, y = int(x_channel), int(y_channel)

    def ratio(rates):
        a = b = 0
        for r in rates:
            kept = listmode_io.kept_counts(r, exclude)
            a += kept.get(x, 0)
            b += kept.get(y, 0)
        return channel_ratio(a, b)

    name = f"{listmode_io.channel_label(x)}/{listmode_io.channel_label(y)}"
    text = f"{name} = {format_ratio(ratio([rate]))} (this file)"
    if len(all_rates) > 1:
        whole = (None if any(r is None for r in all_rates)
                 else ratio(all_rates))
        text += (f"\n{name} = {format_ratio(whole)} "
                 f"(all {len(all_rates)} files)")
    return text


def reference_ratios_text(rate, all_rates, exclude, detectors, reference):
    """(label, tooltip) for several detectors (7.5.0): every detector's
    events over the reference's, in this file; the tooltip adds the ratios
    over all files."""
    if rate is None:
        return "", ""
    others = [d for d in detectors if d != reference]
    lines = [ratio_text(rate, [rate], exclude, d, reference) for d in others]
    whole = [ratio_text(rate, all_rates, exclude, d, reference) for d in others]
    return "\n".join(lines), "\n".join(whole)


def autoscale_top(curves, bin_s):
    """The highest rate the y range must show: the largest over the bins
    the file's span covers in full.

    A partly covered bin -- in practice the first and the last -- has an
    exposure that ends at an event (the first or last timestamp), not at
    a clock edge, so its expected rate is about lambda + 1/exposure
    rather than lambda: up to several times the true rate when the
    exposure is short or the rate low (7.3.0 audit, S8). The subrun's
    own start and stop would give the right exposure, but an SData file
    holds only the event tree (no start/stop), and <run>_info.txt has
    the whole run's times, not each subrun's. So such a bin is still
    drawn, but it does not set the y range (it may run off the top).
    Falls back to every finite bin when no bin is covered in full (a
    file shorter than two bins)."""
    rates = curves.rates
    full = np.asarray(curves.exposure_s) >= float(bin_s)
    chosen = rates[:, full] if full.any() else rates
    finite = chosen[np.isfinite(chosen)]
    return float(finite.max()) if finite.size else 0.0


class RatePanel(QWidget):
    """Counting rate of one file against the run clock, with the bin
    width, the time unit and the CH(X)/CH(Y) ratios. Fed by step 1
    through set_data; redraws itself when its own controls change."""

    def __init__(self, theme="light", parent=None):
        super().__init__(parent)
        self._theme = theme
        self._rate = None
        self._path = None
        self._run_id = None
        self._all_rates = []
        self._exclude = set()
        self._x = self._y = None
        self._detectors = ()        # several detectors: all of them (7.5.0)
        self.curves = None          # RateCurves last drawn, or None
        self.lines = {}             # channel -> Line2D
        self.span = None            # the shaded file span
        self.marker = None          # the dashed line at the file's start
        self.marker_label = None    # its subrun suffix (Text)

        # The plot, with the controls in a column to its right: beside it
        # rather than above, so step 1 still fits a 1080-pixel screen.
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        controls = QVBoxLayout()
        title = QLabel("<b>Counting rate</b>")
        controls.addWidget(title)
        form = QHBoxLayout()
        form.addWidget(QLabel("Bin width:"))
        self.bin_spin = QSpinBox()
        self.bin_spin.setRange(MIN_BIN_S, MAX_BIN_S)
        self.bin_spin.setValue(DEFAULT_BIN_S)
        self.bin_spin.setSuffix(" s")
        # Redraw when the number is finished (Enter, focus out, the
        # arrows), not on every digit typed: "3600" was four redraws.
        self.bin_spin.setKeyboardTracking(False)
        self.bin_spin.setToolTip(
            "Width of each rate bin, in whole seconds of the run clock.")
        self.bin_spin.valueChanged.connect(self._on_control)
        form.addWidget(self.bin_spin)
        form.addStretch(1)
        controls.addLayout(form)
        form = QHBoxLayout()
        form.addWidget(QLabel("Time in:"))
        self.unit_combo = QComboBox()
        self.unit_combo.addItem("s", 1.0)
        self.unit_combo.addItem("min", 60.0)
        self.unit_combo.currentIndexChanged.connect(self._on_control)
        form.addWidget(self.unit_combo)
        form.addStretch(1)
        controls.addLayout(form)
        self.ratio_label = QLabel("")
        self.ratio_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse)
        self._ratio_tip = (
            "Events of the X detector over events of the Y detector (the "
            "gain reference), counting only the events the Flags table "
            "keeps; ± is the Poisson uncertainty.")
        self.ratio_label.setToolTip(self._ratio_tip)
        controls.addWidget(self.ratio_label)
        controls.addStretch(1)

        self.figure = Figure(figsize=(5.5, 2.0), layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.canvas.setMinimumHeight(CANVAS_HEIGHT)
        self.canvas.setSizePolicy(QSizePolicy.Policy.Expanding,
                                  QSizePolicy.Policy.Expanding)
        self.axes = self.figure.add_subplot(1, 1, 1)
        layout.addWidget(self.canvas, 1)
        layout.addLayout(controls)
        self.redraw()

    # ------------------------------------------------------------- input
    def set_data(self, rate, path=None, run_id=None, all_rates=(),
                 exclude=(), x_channel=None, y_channel=None, detectors=()):
        """Show `rate` (the file's RateHistogram, or None for no file)
        and redraw. `all_rates`: every listed file's RateHistogram, for
        the all-files ratio; `exclude`: the Flags values excluded;
        x_channel / y_channel: the detectors, for the ratio."""
        self._rate = rate
        self._path = path
        self._run_id = run_id
        self._all_rates = list(all_rates)
        self._exclude = {int(v) for v in exclude}
        self._x, self._y = x_channel, y_channel
        self._detectors = tuple(detectors)
        self.redraw()

    def bin_s(self):
        return int(self.bin_spin.value())

    def unit_scale(self):
        """Seconds per unit of the time axis (1 or 60)."""
        return float(self.unit_combo.currentData())

    def _on_control(self, *_):
        try:
            self.redraw()
        except Exception as exc:  # a slot must never swallow it
            QMessageBox.warning(self, "Counting rate",
                                f"{type(exc).__name__}: {exc}")

    # ----------------------------------------------------------- drawing
    def redraw(self):
        rate = self._rate
        if self._detectors:
            text, tip = reference_ratios_text(
                rate, self._all_rates, self._exclude, self._detectors, self._y)
            self.ratio_label.setText(text)
            self.ratio_label.setToolTip(f"{self._ratio_tip}\n\n{tip}")
        else:
            self.ratio_label.setText(ratio_text(
                rate, self._all_rates, self._exclude, self._x, self._y))
            self.ratio_label.setToolTip(self._ratio_tip)
        axes = self.axes
        axes.clear()
        style_axes(axes, self._theme)
        self.curves = None
        self.lines = {}
        self.span = self.marker = self.marker_label = None
        colors = _AXES_COLORS.get(self._theme, _AXES_COLORS["light"])
        fg = colors["fg"]
        message = None
        if rate is None:
            message = "No file" if self._path is None else "No events"
        elif rate.counts is None:
            message = ("No counting rate: the timestamps span more than "
                       f"{listmode_io.MAX_RATE_SPAN_S // 86400} days")
        if message:
            axes.set_xticks([])
            axes.set_yticks([])
            axes.text(0.5, 0.5, message, transform=axes.transAxes,
                      ha="center", va="center", color=fg, fontsize=9)
            self.canvas.draw_idle()
            return
        w = self.bin_s()
        scale = self.unit_scale()
        curves = listmode_io.rate_curves(rate, self._exclude, w)
        self.curves = curves
        x = curves.edges_s / scale
        palette = CHANNEL_COLOURS.get(self._theme, CHANNEL_COLOURS["light"])
        for row, c in enumerate(curves.channels):
            y = curves.rates[row]
            # By channel number for the first eight, so CH0 is always red;
            # beyond them by order, so two detectors never share a colour
            # before the palette runs out.
            colour = palette[c] if c < len(palette) else f"C{row % 10}"
            (line,) = axes.plot(x, np.append(y, y[-1]), drawstyle="steps-post",
                                color=colour, lw=1.0, label=listmode_io.channel_label(c))
            self.lines[c] = line
        t0, t1 = rate.t_first_s / scale, rate.t_last_s / scale
        self.span = axes.axvspan(t0, t1, color=fg, alpha=0.08, lw=0,
                                 zorder=0)
        self.marker = axes.axvline(t0, color=fg, ls="--", lw=0.8)
        self.marker_label = axes.text(
            t0, 0.97, " " + subrun_suffix(self._path or "", self._run_id),
            transform=blended_transform_factory(axes.transData,
                                                axes.transAxes),
            ha="left", va="top", color=fg, fontsize=8)
        lo, hi = min(x[0], t0), max(x[-1], t1)
        pad = 0.02 * (hi - lo) if hi > lo else 1.0 / scale
        axes.set_xlim(lo - pad, hi + pad)
        top = autoscale_top(curves, w)
        # Headroom above the highest bin for the subrun label.
        axes.set_ylim(0.0, 1.2 * top if top > 0 else 1.0)
        unit = "min" if scale == 60.0 else "s"
        axes.set_xlabel(f"time ({unit})", fontsize=8)
        axes.set_ylabel(f"rate (1/s), per {w} s", fontsize=8)
        axes.tick_params(labelsize=7)
        if self.lines:
            axes.legend(fontsize=7, loc="lower right", facecolor=colors["bg"],
                        edgecolor=colors["grid"], labelcolor=fg)
        self.canvas.draw_idle()
