"""Step 3 of Sort List-Mode gamma-gamma Data: gain matching CH1 onto CH0.

A UI layer over gain_match, which is Qt-free and tested against spectra
whose answer is known. gain_match.gain_match() would do the whole step
in one call; this dialog calls the four steps one by one instead
(find_peaks, pair_peaks, fit_gain, GainMatch.map) so that the user can
see and override each of them: which spectra the peaks come from, which
pairs are used, the polynomial order, and whether to gain match at all.

What the dialog does on the real Na-22 run (Na22_261126_ANI_STEF, its
UNFILTERED SData with the default excluded flags, re-checked for 7.0.1;
the 30-s fixture behaves the same): Find and pair peaks fits 4 CH1 and 3
CH0 peaks (compressed by two, see gain_match.find_peaks) and pairs 3 by
position. The lowest pair, CH0 ~150, is the threshold edge and starts
unticked under the low-channel cutoff, so 2 pairs are ticked -- 511 and
1275 keV, CH1 ~2189 -> CH0 ~2172 and ~5386 -> ~5391 -- and with two the
order is 1: ch0 = -31.5 + 1.0068 ch1. With na22.sou chosen as the source
the same two lines are paired by energy and give the same map.

The three guards come from Task 3's review of the same run's FILTERED
CoMPASS spectra (v7 plan, Task 5), where K-40's 1461 keV line is strong
enough to make four pairs: before guard (c) the automatic choice was
order 2, its curvature taken from the threshold feature near CH0 channel
150, not a line both detectors see. A straight line through the three
real lines fits to a few channels, while the quadratic leaves it by ~380
channels near ADC 16000, far beyond the last pair, where nothing
constrains it. A gain fitted that way passes through every point it was
fitted to and looks entirely reasonable, which is why each guard is a visible part of the
dialog rather than a check that fires once:

(a) the map is drawn over the whole ADC range with the part outside the
    pair-covered range dashed and shaded, and the range is stated;
(b) with order 2 the same pairs are also fitted at order 1, and a label
    warns when the two differ by more than one FWHM anywhere outside the
    pair range (see extrapolation_check);
(c) pairs whose CH0 centroid lies below an editable low-channel cutoff
    start unticked (see DEFAULT_LOW_CUTOFF).

The order is the user's choice; gain_match's automatic choice is only
the starting value.
"""

import dataclasses
import os
import re

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QRadioButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

import gain_match
import gain_match_views
import peak_search
import plot_zoom
from bundled_sources import bundled_source_files
from histogram_io import ParseError
from dialog_utils import pick_source_file, start_flow
from listmode_io import channel_label
from listmode_session import StepDialog, progress_job, step_title
from settings import Settings
from sou_io import load_sou
from spectrum_files import SPECTRUM_FILTER, load_spectrum_file_with_notes
from theme import style_axes

#: Pairs whose CH0 centroid is below this channel start unticked (guard
#: (c)). Below a few hundred channels of a 16k digitizer spectrum sit the
#: trigger threshold edge, noise and, for an HPGe, X-rays -- features
#: whose position depends on each detector's own threshold and noise, not
#: on the gain, so they are not "a line both detectors see" even when
#: the matcher pairs them. On the real Na-22 run the matcher pairs such a
#: feature near CH0 channel 150 while the lowest real line, 511 keV, is at
#: channel ~2170 (0.24 keV per channel): 300 channels (~70 keV there)
#: lies safely between the two. For an HPGe at 16k (0.1-0.2 keV per
#: channel) 300 channels is 30-60 keV, below the lowest lines normally
#: used (Eu-152's 121.8 keV, Ba-133's 81 keV at 0.2 keV per channel is
#: channel ~400). It only sets the starting ticks; the user can tick any
#: pair back or move the cutoff, which re-applies the default ticks.
DEFAULT_LOW_CUTOFF = 300

#: The plots' floor, in pixels: room for three readable plots under the
#: zoom toolbar.
MIN_PLOT_HEIGHT = 380

#: Order labels in the combo, index = order - 1.
ORDER_LABELS = ("1 (linear)", "2 (quadratic)")

#: What the user is told CH1 does when gain matching is skipped.
SKIP_EXPLANATION = (
    "Gain matching is skipped: CH1 is sorted on its own ADC scale (the "
    "identity map). The two matrix axes then have different gains, so "
    "the matrix must not be symmetrized as it is.")


# ------------------------------------------------------------- pure helpers


_CHANNEL_TOKEN = re.compile(r"\b(CH|ch)([01])\b")


def relabel(text, x_channel=1, y_channel=0):
    """`text` written for the default assignment (X = CH1, Y = CH0) with
    every CH1 / CH0 renamed to the channels actually chosen in step 1.
    Both are replaced in one pass, so swapping the two is safe.

    The lowercase formula notation (``ch0 = P(ch1)``, the plot titles and
    the fit summary) is renamed the same way and keeps its case (7.0.1;
    before, only the uppercase labels followed the session)."""
    names = {"1": channel_label(x_channel), "0": channel_label(y_channel)}
    return _CHANNEL_TOKEN.sub(
        lambda m: (names[m.group(2)] if m.group(1) == "CH"
                   else names[m.group(2)].lower()), text)


def _load_1d(path, notes=None):
    """Counts of a 1-D spectrum file as floats, read by the same
    spectrum_files.load_spectrum_file_with_notes as File > Open. An
    embedded energy calibration is ignored: gain matching works in ADC
    channels. The reader's notes (a text file's skipped lines) are added
    to `notes` when it is a list. Raises ParseError or OSError.
    """
    data, _calibration, file_notes = load_spectrum_file_with_notes(path)
    if notes is not None:
        notes.extend(file_notes)
    return np.asarray(data, dtype=float)


def _padded(counts, nchan):
    """`counts` as float, zero-padded up to `nchan` channels. Never cut:
    a longer spectrum keeps its top, so no peak is silently dropped."""
    counts = np.asarray(counts, dtype=float).ravel()
    if counts.size < nchan:
        counts = np.concatenate([counts, np.zeros(nchan - counts.size)])
    return counts


def pair_range(pairs):
    """(lowest, highest) CH1 centroid of the included pairs, or None.

    In CH1 channels, because that is the map's domain: the map is
    constrained between these two CH1 values and extrapolated outside.
    """
    xs = [p.ch1 for p in pairs if p.included]
    if not xs:
        return None
    return float(min(xs)), float(max(xs))


def _largest_fwhm(gain, pairs):
    """The largest FWHM of the included pairs, in CH0 channels, or None.

    CH0's own fitted width when known, otherwise CH1's width carried
    through the slope of the map (a width maps by P').
    """
    widths = []
    for p in pairs:
        if not p.included:
            continue
        if np.isfinite(p.fwhm0) and p.fwhm0 > 0:
            widths.append(float(p.fwhm0))
        elif np.isfinite(p.fwhm1) and p.fwhm1 > 0:
            widths.append(float(p.fwhm1 * gain.derivative(p.ch1)))
    return max(widths) if widths else None


@dataclasses.dataclass
class Extrapolation:
    """How far an order-2 map leaves the order-1 fit of the same pairs
    outside the pair-covered range. `deviation` (CH0 channels) is the
    largest |P2 - P1| there, at CH1 channel `channel`; `fwhm` is the
    threshold it was compared with (None when no width is known)."""

    deviation: float
    channel: int
    fwhm: float
    warn: bool


def extrapolation_check(gain, linear, pairs, nchan):
    """Guard (b): compare the order-2 `gain` with the order-1 `linear`
    outside the pair range, over CH1 channels 0 ... nchan-1.

    The threshold is ONE FWHM, and the FWHM used is the LARGEST of the
    included pairs. Extrapolating the width instead would need a
    resolution model the dialog does not know -- a scintillator's grows
    as sqrt(E), an HPGe's barely at all -- and a width extrapolated by
    the wrong model would make the warning depend on an assumption. The
    largest measured width is a measured number; it is generous below the
    range (where real widths are smaller) and, for a scintillator, a
    little strict above it, which is the side where Na-22's quadratic
    goes wrong: there the deviation is ~380 channels against a largest
    width of ~110.

    Returns an Extrapolation, or None when there is nothing to compare
    (an order-1 map, no linear fit, or pairs covering the whole range).
    """
    if gain is None or linear is None or gain.order != 2:
        return None
    covered = pair_range(pairs)
    if covered is None:
        return None
    lo, hi = covered
    x = np.arange(int(nchan), dtype=float)
    outside = x[(x < lo) | (x > hi)]
    if outside.size == 0:
        return None
    diff = np.abs(gain.map(outside) - linear.map(outside))
    k = int(np.argmax(diff))
    fwhm = _largest_fwhm(gain, pairs)
    deviation = float(diff[k])
    warn = fwhm is not None and deviation > fwhm
    return Extrapolation(deviation, int(outside[k]), fwhm, warn)


def mapped_histogram(gain, counts):
    """(x, y) to draw CH1 singles on CH0's channel scale.

    Each CH1 channel i is drawn at P(i) with its counts divided by
    P'(i), i.e. as counts per CH0 channel, so a peak keeps its area and
    its height is comparable with CH0's. This is for display only, and is
    chosen over GainMatch.apply on events expanded from the histogram
    because it is exact, deterministic and costs one polynomial per
    channel: a 16k singles spectrum of a long run holds tens of millions
    of events, and expanding them would cost that much memory just to
    draw a curve. The sorter itself uses apply, event by event.
    """
    counts = np.asarray(counts, dtype=float)
    i = np.arange(counts.size, dtype=float)
    slope = gain.derivative(i)
    with np.errstate(divide="ignore", invalid="ignore"):
        y = np.where(slope > 0, counts / slope, np.nan)
    return gain.map(i), y


def _fmt_err(value, err):
    if value is None or not np.isfinite(value):
        return ""
    if err is None or not np.isfinite(err):
        return f"{value:.2f}"
    return f"{value:.2f} ± {err:.2f}"


def _fmt(value, digits=1):
    if value is None or not np.isfinite(value):
        return ""
    return f"{value:.{digits}f}"


def _terms(coefficients):
    """The polynomial's right-hand side, ``a + b ch1 + c ch1^2``."""
    return " ".join(
        f"{'+' if c >= 0 and k else ''}{c:.6g}{'' if k == 0 else ' ch1' if k == 1 else ' ch1^2'}"
        for k, c in enumerate(coefficients))


#: What anchor_to_data appends to the source of a re-anchored map.
ANCHOR_SUFFIX = " re-anchored to file 1"


def unanchored(gain, nchan):
    """The calibration-run map P a re-anchored `gain` (A after P) was made
    from; `gain` itself when it carries no anchor.

    P is refitted from the gain's own pairs, which are the calibration
    run's (anchor_to_data copies them unchanged), at the gain's order: the
    same fit that made P. Only when they cannot be fitted (too few
    included) is A inverted instead, p = (c - a0) / a1 term by term, with
    the covariance divided by a1^2 -- an upper bound, because it still
    holds A's own share."""
    if gain is None or gain.anchor is None:
        return gain
    source = gain.source or ""
    if source.endswith(ANCHOR_SUFFIX):
        source = source[:-len(ANCHOR_SUFFIX)]
    try:
        return gain_match.fit_gain([dataclasses.replace(p) for p in gain.pairs],
                                   order=gain.order, source=source or None,
                                   nchan=int(nchan))
    except gain_match.GainMatchError:
        pass
    a0, a1 = (float(c) for c in gain.anchor.coefficients)
    p = np.asarray(gain.coefficients, dtype=float) / a1
    p[0] -= a0 / a1
    base = gain_match.GainMatch(p, pairs=[dataclasses.replace(q) for q in gain.pairs],
                                covariance=np.asarray(gain.covariance) / a1 ** 2,
                                source=source or None, nchan=int(nchan))
    if base.pairs:
        x = np.array([q.ch1 for q in base.pairs], dtype=float)
        y = np.array([q.ch0 for q in base.pairs], dtype=float)
        base.residuals = (y - base.map(x)).tolist()
        used = np.array([q.included for q in base.pairs], dtype=bool)
        if used.any():
            base.rms = float(np.sqrt(np.mean(np.asarray(base.residuals)[used] ** 2)))
    return base


class _AnchorWait:
    """A flow's wait for the dialog's re-anchoring flow to end (Find and
    pair peaks and a calibration run's sort end only once the map they
    lead to is anchored). Has start_wait, so a flow may yield it."""

    def __init__(self, dialog):
        self.dialog = dialog

    def __repr__(self):
        return "<wait for re-anchoring>"

    def start_wait(self, resume):
        flow = self.dialog._anchor_flow
        if flow is None or flow.done:
            resume(True)
        else:
            self.dialog._anchor_waiters.append(resume)


# ------------------------------------------------------------------ dialog


class GainMatchDialog(StepDialog):
    """Step 3: fit ch0' = P(ch1) or skip, and write it to the session.

    Reads ``session.singles`` (the default peak source), ``run_info``,
    ``exclude_values``, ``nchan`` and ``x_channel`` / ``y_channel``;
    writes ``session.gain`` and ``session.gain_skipped``. The current
    fit is ``self.gain`` (None until there is one), its pairs
    ``self.pairs``. With peaks from a calibration run and the anchor box
    ticked (7.4.1) ``self.gain`` is that fit re-anchored to file 1's lines
    (gain_match.anchor_to_data) and ``self.calibration_gain`` the fit
    itself; otherwise the two are the same object.
    """

    #: Table columns.
    COLUMNS = ("Use", "CH1 centroid", "CH0 centroid", "Energy (keV)",
               "FWHM CH1", "FWHM CH0", "Residual (ch)")

    def __init__(self, session, parent=None):
        super().__init__(session, step_title(3, "Gain Matching"), parent)
        self._theme = getattr(parent, "_theme", "light")
        self.gain = None            # the current GainMatch (what the sort uses)
        # 7.4.1: the fit of the pairs, never re-anchored. Equal to `gain`
        # unless the map is re-anchored to file 1 (Calibration run with
        # the anchor box ticked); the residuals, the table and the
        # calibration run's overlay show this one.
        self.calibration_gain = None
        self.anchor_reason = None   # why the last re-anchoring failed
        self._anchor_flow = None    # the running re-anchoring flow
        self._anchor_waiters = []   # flows waiting for it (_AnchorWait)
        self._anchor_generation = 0  # bumped by every request; stale results dropped
        self._anchor_pending = False
        # What the pairs were found in: the peak_spectra() tuple of the
        # last Find and pair, "loaded" for a gain shown as it is, or None.
        self._fit_origin = None
        # Sentences re-anchoring appends to the status, by key, and the
        # suffix last appended (stripped before appending again).
        self._status_notes = {}
        self._status_suffix = ""
        self.linear = None          # order-1 fit of the same pairs (guard b)
        self.extrapolation = None   # Extrapolation or None
        self.pairs = []             # GainPair list shown in the table
        self.pair_reason = None     # pair_peaks' failure reason, verbatim
        self.fit_error = None       # fit_gain's refusal, verbatim
        self._calibration = None    # (ch1 counts, ch0 counts) or None
        # Recorded in the gain's "source" and so in a saved sidecar: what
        # the pairs in the table were found in (7.5.0; before, whichever
        # run had been chosen last).
        self.this_run_description = (
            f"this run ({os.path.basename(str(session.path))})"
            if session.path else "this run")
        self.source_description = self.this_run_description
        self.pairs_source = self.this_run_description
        # False for the pairs of loaded coefficients, found in no spectrum
        # of this session.
        self.pairs_found_here = True
        self.source_lines = None
        self.source_path = None
        # Load Source opens on, and remembers, the folder shared with the
        # calibration dialogs (dialog_utils.pick_source_file).
        self._settings = Settings()
        # (CH1 peaks, CH0 peaks) of the last Find and pair, for the
        # spectra window's unpaired markers; None when the pairs came
        # from elsewhere (a saved file, the session).
        self.found_peaks = None
        self.spectra_window = None  # gain_match_views windows, made on demand
        self.fit_window = None
        self._updating = False
        self._peak_source_restored = False   # _restore_peak_source ran
        self._build()
        self.load_from_session()

    def _ch(self, text):
        """`text` with CH1 / CH0 renamed to this session's X / Y channels."""
        return relabel(text, self.session.x_channel, self.session.y_channel)

    # ---------------------------------------------------------------- UI

    def _build(self):
        intro = QLabel(self._ch(
            "CH1 (X) is mapped onto CH0's (Y) ADC channel scale by a "
            "polynomial fitted to peaks both detectors see; CH0 is not "
            "changed. Find and pair the peaks, check the pairs and the "
            "order, then press Next."))
        intro.setWordWrap(True)
        self.body.addWidget(intro)

        top = QHBoxLayout()
        self.body.addLayout(top)

        # Peak source ---------------------------------------------------
        source_box = QGroupBox("Peaks from")
        sl = QVBoxLayout(source_box)
        self.this_run_radio = QRadioButton("This run")
        self.this_run_radio.setChecked(True)
        self.calibration_radio = QRadioButton("Calibration run")
        self.calibration_radio.setEnabled(False)
        sl.addWidget(self.this_run_radio)
        sl.addWidget(self.calibration_radio)
        row = QHBoxLayout()
        self.load_sdata_button = QPushButton("SData file...")
        self.load_sdata_button.setToolTip(
            "Sort another CoMPASS list-mode file into singles, with the same "
            "excluded flags and channels, and take the peaks from it.")
        self.load_spectra_button = QPushButton("Two spectra...")
        self.load_spectra_button.setToolTip(self._ch(
            "Take the peaks from two 1-D spectra: one of CH0 (reference) "
            "and one of CH1 (mapped)."))
        row.addWidget(self.load_sdata_button)
        row.addWidget(self.load_spectra_button)
        sl.addLayout(row)
        self.peak_source_label = QLabel("")
        self.peak_source_label.setWordWrap(True)
        sl.addWidget(self.peak_source_label)
        # 7.4.1: on by default (the user's choice); shown only with
        # Calibration run, where the run's gains need not be the data's.
        self.anchor_check = QCheckBox("Re-anchor the map to this run's own lines")
        self.anchor_check.setChecked(True)
        self.anchor_check.setToolTip(self._ch(
            "The calibration run's detector gains need not be the data's. With "
            "this ticked, the peaks both detectors show in file 1's singles "
            "(this step's sensitivity and low-channel cutoff) are paired after "
            "the calibration map P, and a straight line A, ch0 = a0 + a1 * "
            "P(ch1), is fitted to them; the sort uses A after P. It needs at "
            "least 2 such lines; with fewer the calibration map is used as it "
            "is and the step says why."))
        self.anchor_check.setVisible(False)
        self.anchor_check.toggled.connect(self._on_anchor_toggled)
        sl.addWidget(self.anchor_check)
        top.addWidget(source_box, 1)
        self.this_run_radio.toggled.connect(self._on_peak_source_toggled)
        self.load_sdata_button.clicked.connect(self._on_load_sdata_clicked)
        self.load_spectra_button.clicked.connect(self._on_load_spectra_clicked)

        # Pairing -------------------------------------------------------
        pair_box = QGroupBox("Pairing")
        pl = QGridLayout(pair_box)
        pl.addWidget(QLabel("Source file:"), 0, 0)
        self.source_combo = QComboBox()
        self.source_combo.setToolTip(self._ch(
            "Optional. With a .sou file each channel's peaks are identified "
            "by energy and paired by energy; without one CH1's peaks are "
            "paired with CH0's by position."))
        self._fill_source_combo()
        self.source_combo.activated.connect(self._on_source_activated)
        pl.addWidget(self.source_combo, 0, 1)
        pl.addWidget(QLabel("Sensitivity:"), 1, 0)
        self.sensitivity = QDoubleSpinBox()
        self.sensitivity.setRange(2.0, 30.0)
        self.sensitivity.setSingleStep(0.5)
        self.sensitivity.setDecimals(1)
        self.sensitivity.setSuffix(" sigma")
        self.sensitivity.setValue(peak_search.DEFAULT_SENSITIVITY)
        pl.addWidget(self.sensitivity, 1, 1)
        self.find_button = QPushButton("Find and pair peaks")
        self.find_button.clicked.connect(self.find_and_pair)
        pl.addWidget(self.find_button, 2, 0, 1, 2)
        self.show_spectra_button = QPushButton("Show spectra...")
        self.show_spectra_button.setToolTip(self._ch(
            "Open a large window with the CH1 and CH0 spectra the peaks come "
            "from, every fitted peak marked, and CH0 with the gain-matched CH1 "
            "over it. Click a numbered peak there to include or exclude its pair."))
        self.show_spectra_button.clicked.connect(self.show_spectra_window)
        pl.addWidget(self.show_spectra_button, 3, 0, 1, 2)
        top.addWidget(pair_box, 1)

        # Fit -----------------------------------------------------------
        fit_box = QGroupBox("Fit")
        fl = QGridLayout(fit_box)
        fl.addWidget(QLabel("Low-channel cutoff:"), 0, 0)
        self.cutoff = QSpinBox()
        self.cutoff.setRange(0, max(0, int(self.session.nchan) - 1))
        self.cutoff.setValue(DEFAULT_LOW_CUTOFF)
        self.cutoff.setSuffix(self._ch(" ch (CH0)"))
        self.cutoff.setToolTip(self._ch(
            "Pairs whose CH0 centroid is below this start unticked: the "
            "threshold edge and noise sit there, and their position is not "
            "set by the gain. Changing it re-applies the default ticks."))
        self.cutoff.valueChanged.connect(self._on_cutoff_changed)
        fl.addWidget(self.cutoff, 0, 1)
        fl.addWidget(QLabel("Order:"), 1, 0)
        self.order_combo = QComboBox()
        self.order_combo.addItems(ORDER_LABELS)
        self.order_combo.currentIndexChanged.connect(self._on_order_changed)
        fl.addWidget(self.order_combo, 1, 1)
        self.order_note = QLabel("")
        self.order_note.setWordWrap(True)
        fl.addWidget(self.order_note, 2, 0, 1, 2)
        row = QHBoxLayout()
        self.save_button = QPushButton("Save coefficients...")
        self.load_button = QPushButton("Load coefficients...")
        self.save_button.clicked.connect(self._on_save_clicked)
        self.load_button.clicked.connect(self._on_load_clicked)
        row.addWidget(self.save_button)
        row.addWidget(self.load_button)
        fl.addLayout(row, 3, 0, 1, 2)
        self.show_fit_button = QPushButton("Show fit...")
        self.show_fit_button.setToolTip(
            "Open a large window with the residuals and the map. Click a "
            "point there to include or exclude its pair.")
        self.show_fit_button.clicked.connect(self.show_fit_window)
        fl.addWidget(self.show_fit_button, 4, 0, 1, 2)
        top.addWidget(fit_box, 1)

        self.status = QLabel("")
        self.status.setWordWrap(True)
        self.status.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.body.addWidget(self.status)

        middle = QHBoxLayout()
        self.body.addLayout(middle, 1)
        self.table = QTableWidget(0, len(self.COLUMNS))
        self.table.setHorizontalHeaderLabels([self._ch(c) for c in self.COLUMNS])
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.ResizeToContents)
        self.table.itemChanged.connect(self._on_item_changed)
        middle.addWidget(self.table, 1)

        self.figure = Figure(figsize=(9.0, 6.0))
        # "tight" re-fits the three plots' labels on every draw, a resize
        # of the window included; one tight_layout() after a redraw left
        # them overlapping once the window was resized (7.0.3).
        self.figure.set_layout_engine("tight")
        self.canvas = FigureCanvasQTAgg(self.figure)
        # The plots are the one part of this crowded step that can give up
        # height, and with no floor they gave up nearly all of it: 116 px
        # under the zoom toolbar, three plots on top of each other's labels
        # ("this is also unusable", 7.0.3).
        self.canvas.setMinimumHeight(MIN_PLOT_HEIGHT)
        grid = self.figure.add_gridspec(2, 2)
        self.residual_axes = self.figure.add_subplot(grid[0, 0])
        self.map_axes = self.figure.add_subplot(grid[0, 1])
        self.overlay_axes = self.figure.add_subplot(grid[1, :])
        plot_column = QVBoxLayout()
        self.toolbar = plot_zoom.add_toolbar(self, self.canvas, self._theme)
        plot_column.addWidget(self.toolbar)
        plot_column.addWidget(self.canvas, 1)
        middle.addLayout(plot_column, 2)

        self.summary = QLabel("")
        self.summary.setWordWrap(True)
        self.summary.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.body.addWidget(self.summary)
        # Guard (b): a label, never a popup -- it must stay in view while
        # the user changes ticks and order, not be dismissed once.
        self.extrapolation_label = QLabel("")
        self.extrapolation_label.setWordWrap(True)
        self.extrapolation_label.setStyleSheet("color: #d04000; font-weight: bold;")
        self.extrapolation_label.setVisible(False)
        self.body.addWidget(self.extrapolation_label)

        self.skip_check = QCheckBox(self._ch("Skip gain matching (CH1 keeps its own scale)"))
        self.skip_check.toggled.connect(self._on_skip_toggled)
        self.body.addWidget(self.skip_check)
        self.skip_label = QLabel(self._ch(SKIP_EXPLANATION))
        self.skip_label.setWordWrap(True)
        self.skip_label.setVisible(False)
        self.body.addWidget(self.skip_label)

        # Gain-shift tracking of the later files (7.0.2) ---------------
        n_more = len(self.session.more_files)
        self.shift_box = QGroupBox(f"Later files ({n_more}): gain shift")
        shl = QGridLayout(self.shift_box)
        self.track_check = QCheckBox(self._track_text(n_more))
        # Says which reference is in use; _update_shift_status keeps it so.
        self.track_check.setToolTip(self._tracking_tooltip())
        self.track_check.toggled.connect(self._on_track_toggled)
        shl.addWidget(self.track_check, 0, 0)
        self.measure_shift_button = QPushButton("Measure and review...")
        # Not connect(self.open_shift_dialog): clicked(bool) passes its
        # checked=False into the first parameter, exec_, and the review
        # window was built and measured but never shown -- "nothing
        # happens after pressing Measure and review" (user, 7.0.2).
        self.measure_shift_button.clicked.connect(self._on_measure_clicked)
        shl.addWidget(self.measure_shift_button, 0, 1)
        self.shift_status = QLabel("")
        self.shift_status.setWordWrap(True)
        shl.addWidget(self.shift_status, 1, 0, 1, 2)
        self.body.addWidget(self.shift_box)
        self.shift_box.setVisible(n_more > 0)
        # 7.4.1: with Calibration run, file 1's own peaks are the tracking
        # reference, found with this sensitivity -- a new value makes the
        # measurements stale.
        self.sensitivity.valueChanged.connect(self._on_sensitivity_changed)

        self._update_peak_source_label()

    def _fill_source_combo(self):
        """None, the bundled .sou files, then Browse..., so the packaged
        sources are one click away as in the calibration dialogs."""
        self.source_combo.clear()
        self.source_combo.addItem("None (pair by position)", None)
        for path in bundled_source_files():
            self.source_combo.addItem(os.path.basename(path), path)
        if self.source_path and self.source_combo.findData(self.source_path) < 0:
            self.source_combo.addItem(os.path.basename(self.source_path), self.source_path)
        self.source_combo.addItem("Browse...", "browse")
        index = self.source_combo.findData(self.source_path) if self.source_path else 0
        self.source_combo.setCurrentIndex(max(0, index))

    # ------------------------------------------------------ session state

    def load_from_session(self):
        """Show the session's choice. A stored gain (Back from step 4)
        is shown as it was chosen, pairs and ticks included; a skip shows
        the skip. A calibration run chosen before is the peak source again,
        with the anchor box, sensitivity and cutoff as they were (7.4.1)."""
        s = self.session
        self._restore_peak_source()
        if s.gain_skipped:
            self.skip_check.setChecked(True)
        elif s.gain is not None:
            self.skip_check.setChecked(False)
            if s.gain is not self.gain:
                self.pairs_found_here = bool(s.gain_pairs_found_here)
                self._show_gain(s.gain, note="The gain match chosen before.")
                if self._anchor_wanted() and s.gain.anchor is None:
                    # An un-anchored fallback chosen before, with the box
                    # ticked: say so rather than nothing (7.4.1).
                    self.anchor_reason = ("the gain match chosen before was not "
                                          "re-anchored; tick the box again or "
                                          "refit to re-anchor it")
                    self._update_summary()
        self.track_check.setChecked(bool(s.track_gain_shift))
        self._update_peak_source_label()
        self._update_buttons()
        self._update_shift_status()

    def _restore_peak_source(self):
        """Back to step 3 (7.4.1): put the session's sensitivity, cutoff,
        anchor box and calibration run back on screen without a refit or a
        re-anchoring -- the session's gain is already the map they made,
        and the shifts measured against it stay current. Read from the
        session before anything is set, since a status update writes the
        boxes back to it. Once per dialog: load_from_session runs twice."""
        if self._peak_source_restored:
            return
        self._peak_source_restored = True
        s = self.session
        sensitivity, cutoff = s.shift_sensitivity, s.shift_cutoff
        spectra, description = s.calibration_spectra, s.calibration_description
        anchor_box = bool(s.gain_anchor_box)
        self._updating = True
        widgets = (self.sensitivity, self.cutoff, self.anchor_check,
                   self.this_run_radio, self.calibration_radio)
        blocked = [w.blockSignals(True) for w in widgets]
        try:
            if sensitivity is not None:
                self.sensitivity.setValue(float(sensitivity))
            if cutoff is not None:
                self.cutoff.setValue(int(round(float(cutoff))))
            self.anchor_check.setChecked(anchor_box)
            if spectra is not None:
                self._calibration = tuple(spectra)
                self.source_description = description or "calibration run"
                self.calibration_radio.setEnabled(True)
                self.calibration_radio.setChecked(True)
        finally:
            for w, was in zip(widgets, blocked):
                w.blockSignals(was)
            self._updating = False
        self._update_peak_source_label()

    def _store_peak_source(self):
        """Keep the calibration run in use, and the anchor box, on the
        session, so Back to step 3 shows them again (7.4.1). The run is
        forgotten while the peaks come from this run. Written by a
        successful Next only, beside the gain they made: what changes
        before Back is not kept, as on every step."""
        s = self.session
        if self._calibration_mode():
            s.calibration_spectra = self._calibration
            s.calibration_description = self.source_description
        else:
            s.calibration_spectra = None
            s.calibration_description = None
        s.gain_anchor_box = bool(self.anchor_check.isChecked())

    def apply_to_session(self):
        s = self.session
        self._store_shift_reference()
        s.track_gain_shift = bool(self.track_check.isChecked()) and bool(s.more_files)
        if self.skip_check.isChecked():
            s.gain = None
            s.gain_skipped = True
            self._store_peak_source()
            return None
        if self._anchor_pending:
            return ("The map is still being re-anchored to file 1's lines; "
                    "wait for it to finish.")
        if self.gain is None:
            why = self.fit_error or (
                f"The peaks could not be paired: {self.pair_reason}"
                if self.pair_reason else None)
            message = ("There is no gain match yet. Find and pair the peaks, "
                       "load saved coefficients, or tick Skip gain matching.")
            return f"{why}\n\n{message}" if why else message
        if s.track_gain_shift:
            missing = self.unmeasured_files()
            if missing:
                return (f"Gain-shift tracking is on, but {len(missing)} later "
                        f"file(s) have not been measured against this gain "
                        f"match. Press Measure and review..., or turn "
                        f"tracking off.")
        s.gain = self.gain
        s.gain_skipped = False
        s.gain_pairs_found_here = self.pairs_found_here
        self._store_peak_source()
        return None

    # ----------------------------------------------- gain-shift tracking

    def shift_reference_mode(self):
        """What the later files' shifts are measured against (7.4.1):
        gain_shift.FIRST_FILE -- file 1's own peaks -- when the peaks come
        from a loaded calibration run (whose lines the data need not
        contain), else gain_shift.GAIN_PAIRS, the gain match's pairs. A
        map re-anchored to file 1 is always measured against file 1: its
        pairs are the calibration run's lines."""
        import gain_shift
        if self.calibration_radio.isChecked() and self._calibration is not None:
            return gain_shift.FIRST_FILE
        if self.gain is not None and self.gain.anchor is not None:
            return gain_shift.FIRST_FILE
        if not self.pairs_found_here:
            # Loaded coefficients (7.5.0): their lines are where another
            # run had them, and file 1 is not moved there, so moving only
            # the later files would pull them away from it.
            return gain_shift.FIRST_FILE
        return gain_shift.GAIN_PAIRS

    def _store_shift_reference(self):
        """Put the reference on screen (mode, sensitivity, cutoff) on the
        session, so that its shift_key -- the one every check uses --
        follows what this step shows."""
        s = self.session
        s.shift_reference = self.shift_reference_mode()
        s.shift_sensitivity = float(self.sensitivity.value())
        s.shift_cutoff = float(self.cutoff.value())

    def shift_key(self):
        """The key a current measurement of a later file carries: the
        session's shift_key against this step's gain match, with the
        reference on screen."""
        self._store_shift_reference()
        return self.session.shift_key(self.gain)

    def unmeasured_files(self):
        """Later files with no gain-shift measurement against the current
        gain match and reference (paths)."""
        key = self.shift_key()
        out = []
        for f in self.session.more_files:
            shift = self.session.gain_shifts.get(f.path)
            if shift is None or shift.key != key:
                out.append(f.path)
        return out

    def _tracking_tooltip(self):
        import gain_shift
        if self.shift_reference_mode() == gain_shift.FIRST_FILE:
            text = (
                "The gain match above is made on the calibration run, whose lines "
                "the data need not contain. With tracking on, the reference is "
                "file 1's own lines: the peaks found in file 1's CH0 and CH1 "
                "singles (this step's sensitivity and low-channel cutoff). Each "
                "later file's singles are searched for them, and a straight line "
                "per detector puts that file onto file 1's CH0 and CH1 scales "
                "before the calibration run's gain match is applied. "
                + self.file1_tie_text())
        else:
            text = (
                "The gain match above is made on the first file. With tracking on, "
                "each later file's singles are searched for the included pairs' "
                "lines, and a straight line per detector puts that file onto the "
                "CH0 and CH1 scales of the lines the gain match was made from (the "
                "first file's with This run) before it is sorted.")
        return self._ch(text)

    def file1_anchored(self):
        """Whether the map in use is re-anchored to file 1's lines."""
        return self.gain is not None and self.gain.anchor is not None

    def file1_tie_text(self):
        """How file 1 itself is tied to the calibration run's gain match
        (7.4.1): by re-anchoring, or by assumption -- and why, when the
        anchor box is ticked but no anchor was made."""
        if self.file1_anchored():
            n = len(self.gain.anchor.pairs)
            return (f"File 1 itself is tied to the data by re-anchoring: the map "
                    f"is re-anchored to {n} lines both detectors show in file 1.")
        assumed = ("file 1 itself is assumed to share the calibration run's "
                   "detector gains; nothing checks that.")
        if self.anchor_check.isChecked() and self._anchor_pending:
            return "Re-anchoring to file 1 is still running; until it ends " + assumed
        if self.anchor_check.isChecked() and self.anchor_reason:
            return f"Re-anchoring failed ({self.anchor_reason}), so " + assumed
        return assumed[0].upper() + assumed[1:]

    def _track_text(self, n_more):
        files = "file 2" if n_more == 1 else f"files 2–{n_more + 1}"
        return self._ch(f"Track the gain shift of {files} against file 1 "
                        f"(CH0 and CH1 each corrected per file)")

    def _on_track_toggled(self, _checked):
        self._update_buttons()
        self._update_shift_status()

    def _on_measure_clicked(self, _checked=False):
        """Measure and review... button: always opens the review window.
        Guarded (7.1.0): an exception escaping a slot only reaches the
        console, and the button looks as if it did nothing."""
        try:
            self.open_shift_dialog(exec_=True)
        except Exception as exc:   # noqa: BLE001 -- shown to the user
            self._measure_failed(exc)

    def _measure_failed(self, exc):
        QMessageBox.warning(self, "Gain-Shift Tracking",
                            f"Could not measure the later files:\n\n"
                            f"{type(exc).__name__}: {exc}")

    def open_shift_dialog(self, exec_=True):
        """Measure the later files that need it and show the table (a
        modal child window). Returns a dialog_utils.Flow whose value is
        the GainShiftDialog: the measuring is a job, and the table is
        shown from its finished (7.1.1), after this returns."""
        return start_flow(self._shift_dialog_flow(exec_), error_parent=self,
                          error_title="Gain-Shift Tracking")

    def _shift_dialog_flow(self, exec_):
        import gain_shift_dialog
        dlg = gain_shift_dialog.GainShiftDialog(self)
        try:
            yield from dlg.measure_missing_flow()
            if exec_:
                # An ordinary modal dialog (modal to this step only); it
                # holds nothing but this step's own retitling below.
                dlg.exec()
                self._after_shift_dialog()
        except Exception as exc:   # noqa: BLE001 -- shown, as by the slot
            self._measure_failed(exc)
        return dlg

    def _after_shift_dialog(self):
        """The shift dialog may have removed files: retitle the box."""
        n_more = len(self.session.more_files)
        self.shift_box.setTitle(f"Later files ({n_more}): gain shift")
        self.track_check.setText(self._track_text(n_more))
        self.shift_box.setVisible(n_more > 0)
        if n_more == 0:
            self.track_check.setChecked(False)
        self._update_shift_status()

    def _on_sensitivity_changed(self, _value):
        self._guarded_shift_status()

    def _guarded_shift_status(self):
        """_update_shift_status from a slot: a failure is shown, not lost."""
        try:
            self._update_shift_status()
        except Exception as exc:   # noqa: BLE001 -- shown to the user
            QMessageBox.warning(self, "Gain-Shift Tracking",
                                f"Could not update the gain-shift status:\n\n"
                                f"{type(exc).__name__}: {exc}")

    def _update_shift_status(self):
        import gain_shift
        self.track_check.setToolTip(self._tracking_tooltip())
        if not self.session.more_files:
            self.shift_status.setText("")
            return
        first_file = self.shift_reference_mode() == gain_shift.FIRST_FILE
        if not self.track_check.isChecked():
            self.shift_status.setText(
                "Not tracked: the later files are sorted on their own scales, "
                + ("with the calibration run's gain match." if first_file
                   else "with the first file's gain match."))
            return
        if self._anchor_pending:
            self.shift_status.setText(
                "Re-anchoring the map to file 1's lines is running; the shifts "
                "are measured against the map it gives.")
            return
        if self.gain is None:
            self.shift_status.setText(
                "Make the gain match first; the shifts are measured against "
                + ("file 1's own lines." if first_file else "its included pairs."))
            return
        missing = self.unmeasured_files()
        if missing:
            against = ("file 1's own lines (Calibration run)" if first_file
                       else "this gain match")
            not_sorted = (" File 1's singles are not sorted yet."
                          if first_file and self.session.singles is None else "")
            self.shift_status.setText(
                f"{len(missing)} of {len(self.session.more_files)} later file(s) "
                f"not measured against {against} yet.{not_sorted}")
            return
        shifts = [self.session.gain_shifts[f.path] for f in self.session.more_files]
        used = sum(sh.applied for sh in shifts)
        largest = [v for sh in shifts if sh.applied
                   for v in (sh.x.largest_shift(), sh.y.largest_shift()) if v is not None]
        tail = (f"; largest shift at a line {max(largest):.1f} channels"
                if largest else "")
        if not first_file:
            onto = ""
        elif self.file1_anchored():
            onto = (" onto file 1's scales (file 1's own lines; file 1 is tied to "
                    "the data by re-anchoring)")
        else:
            onto = (" onto file 1's scales (file 1's own lines; file 1 is assumed to "
                    "share the calibration run's gains)")
        self.shift_status.setText(
            f"{used} of {len(shifts)} later file(s) will be corrected{onto}{tail}.")

    # ---------------------------------------------------------- spectra

    def peak_spectra(self):
        """(CH1 counts, CH0 counts) the peaks come from, or None."""
        if self._calibration_mode():
            return self._calibration
        return self.file1_singles()

    def file1_singles(self):
        """(CH1 counts, CH0 counts) of this run's (file 1's) singles, or
        None when they are not sorted."""
        singles = self.session.singles
        if singles is None:
            return None
        try:
            ch1 = singles[self.session.x_channel]
            ch0 = singles[self.session.y_channel]
        except (KeyError, IndexError, TypeError):
            return None
        n = int(self.session.nchan)
        return _padded(ch1, n), _padded(ch0, n)

    def _calibration_mode(self):
        """The peaks come from a loaded calibration run."""
        return self.calibration_radio.isChecked() and self._calibration is not None

    def overlay_gain(self):
        """The map to draw peak_spectra()'s CH1 with: the calibration run's
        own fit for a calibration run's spectra, else the map in use."""
        return self.calibration_gain if self._calibration_mode() else self.gain

    def _on_peak_source_toggled(self, _checked):
        try:
            self._update_peak_source_label()
            # The map follows the peak source (7.4.1): re-anchored with
            # Calibration run and the box ticked, else the fit itself.
            self._reanchor()
            self._refresh()
        except Exception as exc:   # noqa: BLE001 -- shown to the user
            self._show_error(exc)

    def _on_anchor_toggled(self, _checked):
        try:
            self._reanchor()
            self._refresh()
        except Exception as exc:   # noqa: BLE001 -- shown to the user
            self._show_error(exc)

    def _show_error(self, exc):
        QMessageBox.warning(self, "Gain Matching", f"{type(exc).__name__}: {exc}")

    # ------------------------------------------------- re-anchoring (7.4.1)

    def _anchor_wanted(self):
        """Re-anchor: peaks from a calibration run and the box ticked."""
        return self._calibration_mode() and self.anchor_check.isChecked()

    def _reanchor(self):
        """Set self.gain from self.calibration_gain: re-anchored to file
        1's lines (gain_match.anchor_to_data, on a worker) when wanted,
        else the fit itself. Called after every change of the fit, the
        peak source or the box. While the job runs self.gain is None, so
        nothing can take the un-anchored map for the anchored one. One
        re-anchoring flow at a time: a request while it runs makes it
        start again with the new fit. Returns that flow, or None."""
        self._anchor_generation += 1
        self._status_notes.pop("failed", None)
        self._status_notes.pop("origin", None)
        if self.calibration_gain is None or not self._anchor_wanted():
            self._anchor_pending = False
            self.anchor_reason = None
            self.gain = self.calibration_gain
            self._show_status_notes()
            return None
        origin = self._fit_origin
        if origin is not None and origin != "loaded" and origin is not self._calibration:
            # A fit of other spectra (This run, or the calibration run
            # loaded before) is re-anchored as it is; say how to refit.
            self._status_notes["origin"] = (
                "The fit shown was not made from the calibration run now "
                "loaded; press Find and pair peaks to fit this calibration run.")
        self._show_status_notes()
        self._anchor_pending = True
        self.anchor_reason = None
        self.gain = None
        if self._anchor_flow is not None and not self._anchor_flow.done:
            return self._anchor_flow
        self._anchor_flow = None
        flow = start_flow(self._anchor_job_flow(), on_done=self._anchor_flow_done,
                          error_parent=self, error_title="Gain Matching")
        if not flow.done:
            self._anchor_flow = flow
        return flow

    def _anchor_job_flow(self):
        while True:
            generation = self._anchor_generation
            base = self.calibration_gain
            if base is None or not self._anchor_wanted():
                return False        # _reanchor has set the gain already
            spectra = self.file1_singles()
            if spectra is None:
                self._apply_anchor(base, None, "file 1's singles are not sorted yet")
                return False
            ch1, ch0 = spectra
            sensitivity = float(self.sensitivity.value())
            cutoff = float(self.cutoff.value())
            nchan = int(self.session.nchan)

            def work(_progress, base=base, ch1=ch1, ch0=ch0):
                return gain_match.anchor_to_data(base, ch1, ch0, sensitivity,
                                                 cutoff, nchan)

            outcome, error = yield from progress_job(
                self, "Gain Matching", "Re-anchoring the map to file 1's lines...",
                work)
            if generation != self._anchor_generation:
                continue            # the fit or the choice changed meanwhile
            if error:
                self._apply_anchor(base, None, error)
                return False
            anchored, why = outcome
            self._apply_anchor(base, anchored, why)
            return anchored is not None

    def _apply_anchor(self, base, anchored, reason):
        """Use `anchored`, or `base` (the calibration fit) with `reason`."""
        self._anchor_pending = False
        if anchored is not None:
            self.gain = anchored
            self.anchor_reason = None
        else:
            self.gain = base
            self.anchor_reason = reason or "re-anchoring failed"
            # Appended, so the pairing result stays readable.
            self._status_notes["failed"] = (
                f"The map is not re-anchored to file 1 ({self.anchor_reason}); "
                f"the calibration run's map is used as it is.")
            self._show_status_notes()
        self._refresh()

    def _show_status_notes(self):
        """Append the re-anchoring notes to the status text, replacing
        the ones appended before (only when they are still at its end:
        a new status from elsewhere is kept whole)."""
        text = self.status.text()
        if self._status_suffix and text.endswith(self._status_suffix):
            text = text[:-len(self._status_suffix)]
        notes = " ".join(self._status_notes.values())
        self._status_suffix = (" " + notes if text and notes else notes)
        self.status.setText(text + self._status_suffix)

    def _anchor_flow_done(self, flow):
        if flow is self._anchor_flow or self._anchor_flow is None:
            self._anchor_flow = None
        try:
            if flow.error is not None and self._anchor_pending:
                # The exception is shown by start_flow; the map falls back.
                self._anchor_pending = False
                self.gain = self.calibration_gain
                self.anchor_reason = f"{type(flow.error).__name__}: {flow.error}"
                self._refresh()
        finally:
            # Whatever happened above, the flows waiting on re-anchoring
            # (Find and pair, a calibration run's sort) must go on.
            waiters, self._anchor_waiters = self._anchor_waiters, []
            for resume in waiters:
                resume(True)

    def _update_peak_source_label(self):
        if self.calibration_radio.isChecked() and self._calibration is not None:
            text = f"In use: {self.source_description}"
        elif self.session.singles is None:
            text = "In use: this run -- but its singles are not sorted yet."
        else:
            text = "In use: this run's singles."
        self.peak_source_label.setText(text)
        self.anchor_check.setVisible(self.calibration_radio.isChecked())

    def _set_calibration(self, ch1, ch0, description):
        n = max(int(self.session.nchan), len(ch1), len(ch0))
        self._calibration = (_padded(ch1, n), _padded(ch0, n))
        self.source_description = description
        self.calibration_radio.setEnabled(True)
        if self.calibration_radio.isChecked():
            # Already checked, so no toggled: a new calibration run
            # re-anchors here (7.4.1).
            self._update_peak_source_label()
            self._reanchor()
            self._refresh()
        else:
            self.calibration_radio.setChecked(True)   # toggled re-anchors

    def _on_load_sdata_clicked(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Calibration Run (list mode)", "",
            "CoMPASS list-mode files (*.root);;All files (*)")
        if path:
            self.load_calibration_sdata(path)

    def load_calibration_sdata(self, path):
        """Sort a calibration-run SData file into singles on a worker,
        with this run's excluded flag values and channel assignment, and
        take the peaks from it. Returns a dialog_utils.Flow whose value
        is True on success; the peaks are taken from the job's finished
        (7.1.1), after this returns."""
        return start_flow(self._calibration_sdata_flow(path), error_parent=self,
                          error_title="Calibration Run")

    def _calibration_sdata_flow(self, path):
        import listmode_io
        import listmode_sort

        s = self.session
        channels = (int(s.y_channel), int(s.x_channel))
        exclude = s.exclude_values
        nchan = int(s.nchan)

        def work(progress):
            try:  # only for the progress bar; iter_events validates anyway
                total = listmode_io.num_entries(path)
            except Exception:  # noqa: BLE001 -- iter_events reports it
                total = 0
            done = [0]

            def chunks():
                for chunk in listmode_io.iter_events(path):
                    done[0] += len(chunk.channel)
                    progress(done[0], total)
                    yield chunk

            return listmode_sort.sort_singles(chunks(), channels=channels,
                                              nchan=nchan, exclude_flags=exclude)

        singles, error = yield from progress_job(
            self, "Calibration Run", f"Sorting {os.path.basename(path)}...", work)
        if error:
            self.status.setText(f"The calibration run could not be read: {error}")
            return False
        # Status first: a re-anchoring failure below replaces it.
        self.status.setText("Calibration run sorted. Press Find and pair peaks.")
        self._set_calibration(singles[s.x_channel], singles[s.y_channel],
                              f"calibration run {os.path.basename(path)}")
        yield _AnchorWait(self)
        return True

    def _on_load_spectra_clicked(self):
        ch0, _ = QFileDialog.getOpenFileName(
            self, self._ch("Calibration Spectrum of CH0 (reference, Y)"), "",
            SPECTRUM_FILTER)
        if not ch0:
            return
        ch1, _ = QFileDialog.getOpenFileName(
            self, self._ch("Calibration Spectrum of CH1 (mapped, X)"), os.path.dirname(ch0),
            SPECTRUM_FILTER)
        if not ch1:
            return
        self.load_calibration_spectra(ch1, ch0)

    def load_calibration_spectra(self, ch1_path, ch0_path):
        """Take the peaks from two 1-D spectra. Returns True on success."""
        notes = []
        try:
            ch1 = _load_1d(ch1_path, notes)
            ch0 = _load_1d(ch0_path, notes)
        except (ParseError, OSError) as exc:
            self.status.setText(f"The spectrum could not be read: {exc}")
            return False
        # Status first: a re-anchoring failure below replaces it.
        self.status.setText("Calibration spectra loaded"
                            + "".join(f"; {n}" for n in notes)
                            + ". Press Find and pair peaks.")
        self._set_calibration(
            ch1, ch0, self._ch(f"spectra {os.path.basename(ch1_path)} (CH1) and "
                               f"{os.path.basename(ch0_path)} (CH0)"))
        return True

    # ------------------------------------------------------------ source

    def _on_source_activated(self, index):
        data = self.source_combo.itemData(index)
        if data == "browse":
            path = pick_source_file(self, self._settings)
            if not path or not self.load_source(path):
                self._fill_source_combo()  # back to the previous choice
        elif data is None:
            self.load_source(None)
        else:
            self.load_source(data)

    def load_source(self, path):
        """Use the .sou at `path` for pairing by energy, or none with
        None. Returns True on success; a failure keeps the previous
        source and says why."""
        if path is None:
            self.source_lines = None
            self.source_path = None
            self._fill_source_combo()
            return True
        try:
            lines = load_sou(path)
        except ParseError as exc:
            self.status.setText(str(exc))
            return False
        self.source_lines = lines
        self.source_path = path
        if self._settings is not None:
            self._settings.set_last_source_folder(os.path.dirname(path))
        self._fill_source_combo()
        self.status.setText(f"Source {os.path.basename(path)}: {len(lines)} lines; "
                            f"press Find and pair peaks to pair by energy.")
        return True

    # ---------------------------------------------------- find and pair

    def find_and_pair(self, _checked=False):
        """find_peaks on both spectra and pair_peaks, on a worker (a 16k
        spectrum is searched at four compressions, which takes seconds).
        A pairing failure is shown verbatim and leaves no gain. Returns a
        dialog_utils.Flow whose value is True when pairs were found; they
        are taken from the job's finished (7.1.1), after this returns."""
        return start_flow(self._find_and_pair_flow(), error_parent=self,
                          error_title="Gain Matching")

    def _find_and_pair_flow(self):
        # A re-anchoring job still running (a calibration run just loaded)
        # would refuse this one: one job at a time.
        yield _AnchorWait(self)
        spectra = self.peak_spectra()
        if spectra is None:
            self.status.setText("There are no singles to find peaks in.")
            return False
        source = (self.source_description if self._calibration_mode()
                  else self.this_run_description)
        ch1, ch0 = spectra
        sensitivity = float(self.sensitivity.value())
        lines = self.source_lines

        def work(progress):
            p1 = gain_match.find_peaks(ch1, sensitivity)
            progress(1, 3)
            p0 = gain_match.find_peaks(ch0, sensitivity)
            progress(2, 3)
            return p1, p0, gain_match.pair_peaks(p1, p0, lines)

        outcome, error = yield from progress_job(
            self, "Gain Matching", "Finding and pairing peaks...", work)
        if error:
            self.found_peaks = None
            self.set_pairs([], reason=error)
            return False
        p1, p0, paired = outcome
        self.found_peaks = (p1, p0)
        self._fit_origin = spectra
        self.pairs_source, self.pairs_found_here = source, True
        if not paired.ok:
            self.set_pairs([], reason=paired.reason or "the peaks could not be paired",
                            counts=(len(p1), len(p0)))
            return False
        self.set_pairs(paired.pairs, note=paired.note, counts=(len(p1), len(p0)),
                        method=paired.method)
        # With a calibration run the fit is re-anchored on a worker; this
        # flow ends when the map it leads to is ready (7.4.1).
        yield _AnchorWait(self)
        return True

    def set_pairs(self, pairs, reason=None, note=None, counts=None, method=None):
        """New pairs from pair_peaks: default ticks, automatic order, fit."""
        self.pairs = [dataclasses.replace(p) for p in pairs]
        self.pair_reason = reason
        self.gain = None
        self.calibration_gain = None
        self.linear = None
        self.extrapolation = None
        self.fit_error = None
        self._apply_default_ticks()
        found = "" if counts is None else self._ch(
            f"{counts[0]} CH1 and {counts[1]} CH0 peaks fitted. ")
        if reason:
            self.status.setText(f"{found}The peaks could not be paired: {reason}")
        else:
            how = {"source": "by energy", "match": "by position",
                   "few": "by position (few peaks)"}.get(method, "")
            self.status.setText(
                f"{found}{len(self.pairs)} pairs found {how}." + (f" {note}" if note else ""))
        n_used = sum(p.included for p in self.pairs)
        auto = 2 if n_used >= gain_match.MIN_PAIRS_QUADRATIC else 1
        self._set_order(auto)
        self.refit()

    def _apply_default_ticks(self):
        """Guard (c): a pair starts ticked when the matcher trusted it and
        its CH0 centroid is at or above the cutoff. The matcher's verdict
        travels on the pair (GainPair.matcher_ok), so it survives a Back
        visit, a saved sidecar and every refit; a pair it doubted is never
        re-ticked by moving the cutoff."""
        cutoff = float(self.cutoff.value())
        for p in self.pairs:
            p.included = bool(p.matcher_ok and p.ch0 >= cutoff)

    def _on_cutoff_changed(self, _value):
        if self._updating:
            return
        if not self.pairs:
            # No refit to refresh it, but the cutoff is part of the
            # calibration-run tracking key (7.4.1).
            self._guarded_shift_status()
            return
        self._apply_default_ticks()
        self.refit()

    # -------------------------------------------------------------- fit

    def _set_order(self, order):
        self._updating = True
        try:
            self.order_combo.setCurrentIndex(int(order) - 1)
        finally:
            self._updating = False

    def selected_order(self):
        return self.order_combo.currentIndex() + 1

    def _on_order_changed(self, _index):
        if not self._updating:
            self.refit()

    def _on_item_changed(self, item):
        if self._updating or item.column() != 0:
            return
        row = item.row()
        if 0 <= row < len(self.pairs):
            self.pairs[row].included = item.checkState() == Qt.CheckState.Checked
            self.refit()

    def set_included(self, row, included):
        """Tick or untick pair `row`, as a click on its box would."""
        self.table.item(row, 0).setCheckState(
            Qt.CheckState.Checked if included else Qt.CheckState.Unchecked)

    def is_included(self, row):
        return self.table.item(row, 0).checkState() == Qt.CheckState.Checked

    def _update_order_availability(self):
        """Order 2 is offered only with MIN_PAIRS_QUADRATIC included
        pairs; with fewer the choice falls back to 1 and says why."""
        n_used = sum(p.included for p in self.pairs)
        possible = n_used >= gain_match.MIN_PAIRS_QUADRATIC
        item = self.order_combo.model().item(1)
        item.setEnabled(possible)
        if not possible and self.selected_order() == 2:
            self._set_order(1)
        if possible:
            self.order_note.setText("")
            self.order_combo.setToolTip("")
        else:
            why = (f"Order 2 needs at least {gain_match.MIN_PAIRS_QUADRATIC} included "
                   f"pairs (three fix a quadratic exactly, so nothing could "
                   f"disagree with it); {n_used} are included.")
            self.order_note.setText(why)
            self.order_combo.setToolTip(why)

    def refit(self):
        """Fit the included pairs at the selected order, and the order-1
        comparison for guard (b), then re-anchor the fit when wanted
        (7.4.1). Called on every change. Returns the re-anchoring flow, or
        None when there is none to wait for."""
        self._update_order_availability()
        self.gain = None
        self.calibration_gain = None
        self.linear = None
        self.extrapolation = None
        self.fit_error = None
        if self.pairs:
            source = self.pairs_source
            pairs = [dataclasses.replace(p) for p in self.pairs]
            nchan = int(self.session.nchan)
            try:
                self.calibration_gain = gain_match.fit_gain(
                    pairs, order=self.selected_order(), source=source, nchan=nchan)
            except gain_match.GainMatchError as exc:
                self.fit_error = str(exc)
            if self.calibration_gain is not None and self.calibration_gain.order == 2:
                try:
                    self.linear = gain_match.fit_gain(pairs, order=1, nchan=nchan)
                except gain_match.GainMatchError:
                    self.linear = None
                self.extrapolation = extrapolation_check(
                    self.calibration_gain, self.linear, self.pairs, nchan)
        flow = self._reanchor()
        self._refresh()
        return None if flow is None or flow.done else flow

    def _show_gain(self, gain, note="", anchor=False):
        """Show a gain that was not fitted here (loaded, or from the
        session) exactly as it is, with its stored pairs and ticks. A
        re-anchored gain shows the calibration fit it was made from
        (unanchored) beside it. With `anchor` (Load coefficients...) and
        the peaks from a calibration run, the loaded map is re-anchored
        to file 1 like a fitted one -- or used un-anchored with the box
        unticked; with This run it is used as it is (7.4.1)."""
        self.pairs = [dataclasses.replace(p) for p in gain.pairs]
        self.pair_reason = None
        self.fit_error = None
        self.found_peaks = None
        self.calibration_gain = unanchored(gain, int(self.session.nchan))
        self.gain = gain
        self.pairs_source = gain.source or "loaded coefficients"
        self._fit_origin = "loaded"
        self.anchor_reason = None
        self.linear = None
        self.extrapolation = None
        if self.pairs:
            self._update_order_availability()
        self._set_order(gain.order)
        if gain.order == 2:
            try:
                self.linear = gain_match.fit_gain(
                    [dataclasses.replace(p) for p in self.pairs], order=1,
                    nchan=int(self.session.nchan))
            except gain_match.GainMatchError:
                self.linear = None
            self.extrapolation = extrapolation_check(
                self.calibration_gain, self.linear, self.pairs, int(self.session.nchan))
        if note:
            self.status.setText(note)
        if anchor and self._calibration_mode():
            self._reanchor()
        self._refresh()

    # ------------------------------------------------- save / load / skip

    def _on_save_clicked(self):
        if self.gain is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Gain-Match Coefficients", "gain_match.json",
            "Gain-match files (*.json);;All files (*)")
        if path:
            self.save_coefficients(path)

    def save_coefficients(self, path):
        try:
            self.gain.save(path)
        except OSError as exc:
            self.status.setText(f"Cannot write {path}: {exc}")
            return False
        self.status.setText(f"Coefficients saved to {os.path.basename(path)}.")
        return True

    def _on_load_clicked(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Load Gain-Match Coefficients", "",
            "Gain-match files (*.json);;All files (*)")
        if path:
            self.load_coefficients(path)

    def load_coefficients(self, path):
        """Use a saved gain match as it is; no peaks are needed. Changing
        a tick or the order afterwards refits from its stored pairs."""
        try:
            gain = gain_match.GainMatch.load(path)
        except gain_match.GainMatchError as exc:
            self.status.setText(str(exc))
            return False
        self.skip_check.setChecked(False)
        self.pairs_found_here = False
        self._show_gain(gain, note=f"Coefficients loaded from {os.path.basename(path)}.",
                        anchor=True)
        return True

    def _on_skip_toggled(self, checked):
        self.skip_label.setVisible(checked)
        self._update_buttons()

    def _update_buttons(self):
        skipped = self.skip_check.isChecked()
        for widget in (self.this_run_radio, self.calibration_radio,
                       self.anchor_check, self.load_sdata_button, self.load_spectra_button,
                       self.source_combo, self.sensitivity, self.cutoff,
                       self.order_combo, self.load_button, self.table):
            widget.setEnabled(not skipped)
        self.calibration_radio.setEnabled(not skipped and self._calibration is not None)
        self.find_button.setEnabled(not skipped and self.peak_spectra() is not None)
        self.save_button.setEnabled(not skipped and self.gain is not None)
        # Without pairs (coefficients loaded from a file that stored
        # none) there is nothing to refit at another order or with other
        # ticks, so the controls that would refit are off.
        self.order_combo.setEnabled(not skipped and bool(self.pairs))
        self.cutoff.setEnabled(not skipped and bool(self.pairs))
        self.show_spectra_button.setEnabled(self.peak_spectra() is not None
                                            or bool(self.pairs))
        self.show_fit_button.setEnabled(bool(self.pairs) or self.gain is not None)
        # Tracking needs a gain match to measure against.
        self.track_check.setEnabled(not skipped)
        self.measure_shift_button.setEnabled(
            not skipped and self.gain is not None and self.track_check.isChecked()
            and any(p.included for p in self.pairs))

    # ----------------------------------------------------- large windows

    def show_spectra_window(self):
        """Open (or raise) the large spectra window. Returns it."""
        if self.spectra_window is None:
            self.spectra_window = gain_match_views.SpectraWindow(self)
        else:
            self.spectra_window.refresh()
        self.spectra_window.show()
        self.spectra_window.raise_()
        return self.spectra_window

    def show_fit_window(self):
        """Open (or raise) the large fit window. Returns it."""
        if self.fit_window is None:
            self.fit_window = gain_match_views.FitWindow(self)
        else:
            self.fit_window.refresh()
        self.fit_window.show()
        self.fit_window.raise_()
        return self.fit_window

    def _refresh_windows(self):
        for window in (self.spectra_window, self.fit_window):
            if window is not None and not window.isHidden():
                window.refresh()

    # ---------------------------------------------------------- display

    def _refresh(self):
        self._fill_table()
        self._update_summary()
        self._update_buttons()
        self._redraw()
        self._refresh_windows()
        self._update_shift_status()

    def _fill_table(self):
        self._updating = True
        try:
            # The calibration fit's own residuals (7.4.1): the anchored
            # map's, at the calibration run's pairs, would mostly show
            # the gain drift between that run and the data.
            fit = self.calibration_gain
            residuals = fit.residuals if fit is not None else []
            self.table.setRowCount(len(self.pairs))
            for row, p in enumerate(self.pairs):
                use = QTableWidgetItem("")
                use.setFlags(Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled)
                use.setCheckState(Qt.CheckState.Checked if p.included
                                  else Qt.CheckState.Unchecked)
                self.table.setItem(row, 0, use)
                residual = residuals[row] if row < len(residuals) else None
                cells = (_fmt_err(p.ch1, p.ch1_err), _fmt_err(p.ch0, p.ch0_err),
                         "" if p.energy is None else f"{p.energy:g}",
                         _fmt(p.fwhm1), _fmt(p.fwhm0), _fmt(residual, 2))
                for col, text in enumerate(cells, start=1):
                    item = QTableWidgetItem(text)
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight
                                          | Qt.AlignmentFlag.AlignVCenter)
                    self.table.setItem(row, col, item)
        finally:
            self._updating = False

    def _update_summary(self):
        g = self.calibration_gain
        covered = pair_range(self.pairs)
        range_text = ("no included pairs" if covered is None else
                      f"pairs cover {self._ch('CH1')} channels "
                      f"{covered[0]:.0f}-{covered[1]:.0f} "
                      f"of 0-{int(self.session.nchan) - 1}; the map is "
                      f"extrapolated outside that range")
        if g is None:
            text = self.fit_error or ""
            if self.pairs and covered is not None:
                text = (text + " " if text else "") + f"({range_text})"
            self.summary.setText(text)
        else:
            chi = ("" if g.reduced_chi2 is None
                   else f", reduced chi2 {g.reduced_chi2:.3g}")
            rms = "" if not np.isfinite(g.rms) else f"rms {g.rms:.3g} ch{chi}; "
            formula = self._ch(f"ch0 = {_terms(g.coefficients)}")
            anchor = self.anchor_summary()
            self.summary.setText(f"{formula}   ({rms}{range_text})"
                                 + (f"\n{anchor}" if anchor else ""))
        x = self.extrapolation
        if x is not None and x.warn:
            self.extrapolation_label.setText(
                f"Warning: outside the pair range the quadratic leaves the "
                f"straight line through the same pairs by up to "
                f"{x.deviation:.0f} channels (at {self._ch('CH1')} channel {x.channel}), more "
                f"than one FWHM ({x.fwhm:.0f} ch). Nothing constrains the "
                f"curvature there; consider order 1, or pairs that reach "
                f"further.")
            self.extrapolation_label.setVisible(True)
        else:
            self.extrapolation_label.setText("")
            self.extrapolation_label.setVisible(False)

    def anchor_summary(self):
        """The coefficients line's second line (7.4.1): the re-anchoring
        A, its lines and rms, and the map the sort uses; or why there is
        none while it is wanted; or "" with nothing to say."""
        g = self.gain
        if g is not None and g.anchor is not None:
            a0, a1 = (float(c) for c in g.anchor.coefficients)
            n = len(g.anchor.pairs)
            rms = ("" if not np.isfinite(g.anchor.rms)
                   else f", rms {g.anchor.rms:.3g} ch")
            return self._ch(
                f"Re-anchored to file 1 at {n} lines: ch0 = {a0:.6g} "
                f"{'+' if a1 >= 0 else '-'} {abs(a1):.6g} * P(ch1){rms}. "
                f"The sort uses ch0 = {_terms(g.coefficients)}.")
        if not self._anchor_wanted():
            return ""
        if self._anchor_pending:
            return "Re-anchoring the map to file 1's lines..."
        if self.anchor_reason:
            return (f"Not re-anchored ({self.anchor_reason}); the calibration "
                    f"run's map is used as it is.")
        return ""

    def extrapolation_warning_shown(self):
        """Whether guard (b)'s warning is on screen (isVisible needs a
        shown window; this does not)."""
        return not self.extrapolation_label.isHidden()

    def _redraw(self):
        with plot_zoom.keep_x_zoom(getattr(self, "toolbar", None)):
            self._draw_plots()

    def _draw_plots(self):
        theme = self._theme
        nchan = int(self.session.nchan)
        for axes in (self.residual_axes, self.map_axes, self.overlay_axes):
            axes.clear()
            style_axes(axes, theme)
        g = self.calibration_gain

        # (1) residuals per pair; excluded ones hollow, so the evidence
        # for leaving them out stays visible.
        ax = self.residual_axes
        ax.set_title(self._ch("Residuals ch0 - P(ch1)"), fontsize=9)
        ax.set_xlabel(self._ch("CH1 channel"), fontsize=8)
        ax.axhline(0.0, color="gray", lw=0.8)
        if g is not None and self.pairs:
            for p, r in zip(self.pairs, g.residuals):
                ax.errorbar([p.ch1], [r], yerr=[p.ch0_err], fmt="o", color="C0",
                            mfc="C0" if p.included else "none", ms=5)

        # (2) the map over the whole ADC range, guard (a).
        ax = self.map_axes
        ax.set_title(self._ch("Map ch0 = P(ch1)"), fontsize=9)
        ax.set_xlabel(self._ch("CH1 channel"), fontsize=8)
        gain_match_views.draw_gain_map(ax, self)

        # (3) CH0 and mapped CH1 singles overlaid.
        ax = self.overlay_axes
        ax.set_title(self._ch("CH0 and gain-matched CH1 singles"), fontsize=9)
        ax.set_xlabel(self._ch("CH0 channel"), fontsize=8)
        spectra = self.peak_spectra()
        if spectra is not None:
            ch1, ch0 = spectra
            ax.plot(np.arange(ch0.size), ch0, color="C0", lw=0.8, label=self._ch("CH0"))
            shown = self.overlay_gain()
            if shown is not None:
                mx, my = mapped_histogram(shown, ch1)
                ax.plot(mx, my, color="C1", lw=0.8, label=self._ch("CH1 mapped"))
            ax.set_yscale("symlog", linthresh=1.0)
            ax.set_xlim(0, nchan - 1)
            ax.legend(fontsize=7, loc="upper right")
        self.figure.tight_layout()
        self.canvas.draw_idle()
