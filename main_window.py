import math
import os
import time
from dataclasses import dataclass
from datetime import datetime
from functools import partialmethod

import matplotlib

matplotlib.use("QtAgg")

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from PySide6.QtCore import QEvent, Qt, QRectF, QThread, QTimer, Signal
from PySide6.QtGui import QAction, QColor, QIcon, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QCheckBox,
    QDialog,
    QDockWidget,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMenu,
    QMessageBox,
    QRadioButton,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from calibration import turning_point
from atomic_write import write_atomically
from channel_axis import (
    axis_of, compose, describe as describe_axis, fit_marks_onto_axis, rebinned, same_axis,
    to_channel, to_index, width_to_channel,
)
from calibration_plot_dialog import CalibrationPlotDialog
from dialog_utils import close_previous, release
from calibration_view import (
    CalibrationViewMixin,
    SpectrumViewMixin,
    wheel_zoom_factor,
    zoomed_limits,
)
from goto_view import GoToMixin
from combine_dialog import CombineDialog
from energy_assignments import EnergyAssignments
from factor_dialog import FactorDialog
from fit_mode import FitModeController
from help_content import (
    build_about_html,
    build_howto_html,
    build_knowledge_database_html,
    open_help_page,
)
import fit_persist
from histogram_io import ParseError, save_histogram
from matrix_panel import MatrixPanel, gain_skipped_in
import matrix_cache
from json_matrix_io import load_json_matrix_full, memory_needed_to_open, sparse_shape
from mtx_io import load_mtx
from peak_fit import FitError, channel_indices
from settings import Settings
from spe_io import save_spe
from spectrum import (
    LoadedSpectrum, active_spectrum, next_color, pan_button_is_active,
)
from spectrum_align import (
    DRIFT_BAND,
    SEARCH_HALF_WIDTH_FWHM, AlignError, affine_floor, affine_rebin, find_line,
    gain_factor_with_error, linear_map, poly_floor, poly_rebin, quadratic_map,
    stretch, stretched_floor,
)
from spectrum_operations import (
    add, combined_floor, combined_variance, multiply, normalize_factors, rebin, rebinned_variance,
    counts_between, rebinned_floor, reference_value, scaled_floor, scaled_variance, subtract,
)
from spectrum_files import SPECTRUM_FILTER, load_spectrum_file_with_notes
from spk_io import save_spk
import system_memory
from theme import qt_stylesheet, refresh_builtin_toolbar_icons, style_axes, style_nav_toolbar_palette
from value_format import compact, count_text

ZOOM_FACTOR = 1.5
_ICON_SIZE = 24

def _pairs_in_channels(pairs, axis):
    """((bin, energy), ...) -> ((channel, energy), ...): stored
    assignments are matched against fitted_peak_choices, which are in
    channels."""
    return tuple((to_channel(axis, ch), energy) for ch, energy in pairs)


def _peaks_in_channels(peaks, axis):
    """caleneff_export.committed_peaks tuples, bins -> channels."""
    return [
        (to_channel(axis, pos), width_to_channel(axis, err),
         width_to_channel(axis, fwhm), area, area_err)
        for pos, err, fwhm, area, area_err in peaks
    ]


def _axis_mismatch_text(spectrum_a, spectrum_b):
    """Why Add/Subtract refuses two spectra on different channel axes,
    and what to do instead."""
    def line(letter, spectrum):
        axis = describe_axis(axis_of(spectrum)) or "one channel per bin"
        return f"Spectrum {letter} ({os.path.basename(spectrum.path)}): {axis}."

    return (
        "The two spectra are binned differently on the detector's channel "
        "scale, so their bins do not line up and cannot be combined bin by "
        "bin, even when they have the same number of bins.\n\n"
        + line("A", spectrum_a) + "\n" + line("B", spectrum_b) + "\n\n"
        "A .txt, .spe or .spk file holds no channel scale. It is read as one "
        "channel per bin, so SpectraTools cannot know that it covers the same "
        "range as a rebinned spectrum.\n\n"
        "To combine them, either:\n"
        "- use full-resolution spectra and Rebin by Factor both by the same "
        "factor; or\n"
        "- if you know that both cover the same range with the same number of "
        "bins, save each rebinned one (File > Save Spectrum...), open the "
        "saved file and combine that instead: it opens at one channel per bin."
    )


def _scale_not_saved_text(axis):
    """What saving a spectrum on this channel axis loses; None when the
    axis is the ordinary one channel per bin and nothing is lost."""
    described = describe_axis(axis)
    if described is None:
        return None
    return (
        "The file holds one count per bin and no channel scale. In this "
        f"spectrum {described}; the saved file reopens at one channel per bin "
        "(bin 0 is channel 0). An energy calibration that is right for this "
        "spectrum will not fit the reopened file."
    )


@dataclass(frozen=True)
class AlignmentRegion:
    """A region stored for Align Spectra to Peak, in detector channels (so
    it means the same thing in every spectrum, whatever its binning).
    `background` is the two B regions ((lo, hi), (lo, hi)) in channels, or
    None to read the background just outside the region."""
    lo: float
    hi: float
    background: tuple | None = None


#: Align Spectra reports the counts a stretch pushed off the end only when
#: they exceed this fraction of the spectrum's total: a little background
#: from the last few bins always goes, and is not worth a warning.
ALIGN_LOST_REPORT_FRACTION = 0.005
#: How many names each list in Align's status message shows before
#: "and N more".
ALIGN_MESSAGE_LIST_LIMIT = 3
#: A line found in another spectrum more than this many of the active
#: line's FWHM from where the active line puts it is still aligned to, but
#: pointed out: it may be a different line.
ALIGN_FAR_LINE_FWHM = 2.0
#: Each spectrum's search window, once in its own bins, spans at least this
#: many of its own bins either side of the expected position, so a coarse
#: spectrum is not searched in a window narrower than its bins.
ALIGN_MIN_WINDOW_BINS = 2.0
#: A line found in another spectrum is aligned to only if its fitted FWHM
#: in detector channels is within these multiples of the width the active
#: line implies there (the active FWHM / g: a gain drift scales widths as
#: it scales positions). Outside, it is a different or a runaway line.
ALIGN_WIDTH_MATCH = (0.67, 1.5)
#: Stretch factors outside this band are refused: a gain drift between
#: runs of one detector is a few percent, so a factor this far from 1
#: means a different line was taken.
ALIGN_FACTOR_BAND = DRIFT_BAND
#: With two or more regions, Align refuses outright if two of their lines
#: in the active spectrum are closer than this many of the larger FWHM:
#: a gain and an offset fixed by two nearly coincident points are not
#: determined.
ALIGN_MIN_REGION_SEPARATION_FWHM = 5.0

#: From this many regions Ctrl+J fits x' = a + b*x + c*x**2; with fewer it
#: fits the straight line (a quadratic needs a fourth point to have a
#: chi-squared).
ALIGN_QUADRATIC_MIN_REGIONS = 4


def _aligned_line_checks(name, factor, lines, shape="straight line"):
    """The checks a spectrum passes before it is aligned, the same for the
    one-region stretch, the straight-line map and the quadratic.

    `factor` is the gain: g of the stretch, b of the map x' = a + b*x, or
    the local slope b + 2*c*x of the quadratic in the middle of the lines.
    `lines` holds one (label, fwhm, ref_fwhm, found, expected, others) per
    region, in detector channels: the line's FWHM and the active line's,
    where it was found and where the active line is, and how many other
    peaks find_line chose it from; `label` is "" with one region, else
    "region k". With a label, `found` is where the fitted map puts the
    line (a + b*p, or a + b*p + c*p**2 for the quadratic) and the far-line
    note is about its residual from that map, not about the raw distance: a
    real offset moves every line, and only a line off the `shape` fitted
    through all the regions is suspect. `shape` names the map in the note:
    "straight line" (the default) or "quadratic".

    Raises AlignError with the reason (after "region k: " when labelled)
    when the factor is outside ALIGN_FACTOR_BAND or a line's width is not
    within ALIGN_WIDTH_MATCH of the active line's divided by the factor (a
    gain drift scales widths as it scales positions). Otherwise returns
    the notes the user should look at: two lines to choose from, or a line
    more than ALIGN_FAR_LINE_FWHM active FWHM from the active line (one
    region) or off the fitted `shape` (several).
    """
    if not ALIGN_FACTOR_BAND[0] <= factor <= ALIGN_FACTOR_BAND[1]:
        raise AlignError(
            f"factor x{factor:.4f} outside {ALIGN_FACTOR_BAND[0]:g}-"
            f"{ALIGN_FACTOR_BAND[1]:g}, a different line?")
    notes = []
    for label, fwhm, ref_fwhm, found, expected, others in lines:
        width_ratio = fwhm / (ref_fwhm / factor)
        if not ALIGN_WIDTH_MATCH[0] <= width_ratio <= ALIGN_WIDTH_MATCH[1]:
            prefix = f"{label}: " if label else ""
            raise AlignError(
                f"{prefix}line {width_ratio:.2f}x the expected width, a different line?")
        where = f"{name}, {label}" if label else name
        if others:
            # A region is already marked: "mark a region" would be no help.
            advice = "check it." if label else "check it or mark a region."
            notes.append(f"{where}: two lines in the search window, {advice}")
        distance = abs(found - expected)
        if distance > ALIGN_FAR_LINE_FWHM * ref_fwhm:
            if label:
                notes.append(f"{name}: {label} is {distance:.1f} channels off the "
                             f"{shape} through all regions, check it.")
            else:
                notes.append(f"{where}: line found {distance:.1f} channels from the "
                             "expected position, check it or mark a region.")
    return notes


def _with_error(value, error, fallback=".4f"):
    """`value` with its error when the error is usable, else formatted with
    `fallback` (4 decimals by default)."""
    if math.isfinite(error) and error > 0:
        return compact(value, error)
    return format(value, fallback)


def _quadratic_term(c, c_err):
    """The c·x² term of the quadratic map's status text, signed as an
    operator ("+ 0.0000040(16)·x²", "− ..." for c < 0). Without a usable
    error it keeps 3 significant digits: c is typically ~1e-6, which 4
    decimals would print as 0.0000 and hide the curvature."""
    sign = "−" if c < 0 else "+"
    return f"{sign} {_with_error(abs(c), c_err, '.3g')}·x²"


def _spectra_count(n):
    return f"{n} spectrum" if n == 1 else f"{n} spectra"


def _capped(items, sep):
    """`items` joined by `sep`, at most ALIGN_MESSAGE_LIST_LIMIT of them
    and then "and N more"."""
    shown = sep.join(items[:ALIGN_MESSAGE_LIST_LIMIT])
    rest = len(items) - ALIGN_MESSAGE_LIST_LIMIT
    return f"{shown} and {rest} more" if rest > 0 else shown


def _magnifier_icon(sign, dark=False):
    # A filled silhouette (ring + handle, both solid-filled, no stroked
    # outlines) rather than pen-drawn lines -- matplotlib's own toolbar
    # icons (Home/Pan/Save/...) are all flat filled shapes, so matching
    # that construction is what actually makes these icons "look like"
    # the built-in ones side by side, not just sharing a color.
    pixmap = QPixmap(_ICON_SIZE, _ICON_SIZE)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    color = QColor("white") if dark else QColor("black")

    lens_rect = QRectF(2.5, 2.5, 12.0, 12.0)
    ring = 2.2
    cx, cy = lens_rect.center().x(), lens_rect.center().y()
    bar_len, bar_w = 6.0, 1.8

    path = QPainterPath()
    path.setFillRule(Qt.FillRule.OddEvenFill)
    path.addEllipse(lens_rect)
    path.addEllipse(lens_rect.adjusted(ring, ring, -ring, -ring))
    path.addRect(QRectF(cx - bar_len / 2, cy - bar_w / 2, bar_len, bar_w))
    if sign == "+":
        path.addRect(QRectF(cx - bar_w / 2, cy - bar_len / 2, bar_w, bar_len))
    painter.fillPath(path, color)

    # Handle: a short filled bar rotated off the lens's lower-right edge.
    painter.save()
    painter.translate(lens_rect.right() - 1.0, lens_rect.bottom() - 1.0)
    painter.rotate(45)
    painter.fillRect(QRectF(0, -1.1, 8.0, 2.2), color)
    painter.restore()

    painter.end()
    return QIcon(pixmap)


def _full_spectrum_icon(dark=False):
    pixmap = QPixmap(_ICON_SIZE, _ICON_SIZE)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setBrush(QColor("white") if dark else QColor("black"))
    painter.setPen(Qt.PenStyle.NoPen)
    heights = (6, 14, 9, 18, 11)
    bar_width = 3
    gap = 1
    base_y = 21
    x = 2
    for height in heights:
        painter.drawRect(x, base_y - height, bar_width, height)
        x += bar_width + gap
    painter.end()
    return QIcon(pixmap)


def _calibration_icon(dark=False):
    # A diagonal ruler with notched tick marks -- evokes calibration/
    # measurement, visually distinct from the magnifying-glass zoom
    # icons and the full-spectrum bar chart already in this toolbar.
    # Ticks are cut as transparent notches out of the solid ruler body
    # via OddEvenFill (the same technique _magnifier_icon uses for its
    # ring), which reads correctly on any toolbar background.
    pixmap = QPixmap(_ICON_SIZE, _ICON_SIZE)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    color = QColor("white") if dark else QColor("black")

    painter.translate(_ICON_SIZE / 2, _ICON_SIZE / 2)
    painter.rotate(-40)

    path = QPainterPath()
    path.setFillRule(Qt.FillRule.OddEvenFill)
    path.addRect(QRectF(-9.5, -3.0, 19.0, 6.0))
    for x in (-6.5, -2.5, 1.5, 5.5):
        path.addRect(QRectF(x, -3.0, 1.2, 3.0))
    painter.fillPath(path, color)

    painter.end()
    return QIcon(pixmap)


def _calibration_active_icon(active, dark=False):
    # A toggle-switch glyph -- outlined pill track with a filled knob on
    # the right when active, left when inactive. Two distinct pixmaps
    # (not a single icon relying on Qt's checked-state highlight, which
    # this project has found unreliable across themes -- see the
    # matplotlib/Qt toolbar gotchas already worked around for the
    # built-in icons) so on/off stays unambiguous regardless of theme.
    pixmap = QPixmap(_ICON_SIZE, _ICON_SIZE)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    color = QColor("white") if dark else QColor("black")

    track = QRectF(2.0, 8.0, 20.0, 8.0)
    radius = track.height() / 2
    # Stroked outline rather than this file's usual flat-filled
    # silhouette (see _magnifier_icon) -- a filled pill would read as a
    # solid bar, not a switch; the outline is what makes the track
    # legible as a track for the knob below to sit in.
    painter.setPen(QPen(color, 1.6))
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.drawRoundedRect(track, radius, radius)

    knob_d = 6.0
    knob_x = track.right() - knob_d - 1.2 if active else track.left() + 1.2
    knob_y = track.center().y() - knob_d / 2
    painter.setBrush(color)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.drawEllipse(QRectF(knob_x, knob_y, knob_d, knob_d))

    painter.end()
    return QIcon(pixmap)


def _color_swatch_pixmap(color):
    pixmap = QPixmap(16, 16)
    pixmap.fill(QColor(color))
    return pixmap


_APP_ICON_SIZES = (16, 32, 48, 128, 256)
_APP_ICON_BAR_HEIGHTS = (0.35, 0.7, 0.5, 0.9, 0.6, 0.8, 0.45)
# The icon's own palette. It used to read the light spectrum cycle, but
# that became a red-to-blue ramp in 5.2.6 and the icon has a different job:
# it is the application's mark, on the taskbar and in the installer, and
# should not shift when the way traces are coloured changes. These are the
# ten values the light cycle held before that change, so the icon renders
# exactly as it always has.
_APP_ICON_COLORS = (
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
    "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
)


def _app_icon_pixmap(size):
    # Bars coloured from the icon's own palette, _APP_ICON_COLORS.
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(Qt.PenStyle.NoPen)
    margin = size * 0.1
    gap = size * 0.03
    n = len(_APP_ICON_BAR_HEIGHTS)
    bar_width = (size - 2 * margin - (n - 1) * gap) / n
    base_y = size - margin
    radius = bar_width * 0.15
    for i, fraction in enumerate(_APP_ICON_BAR_HEIGHTS):
        painter.setBrush(QColor(_APP_ICON_COLORS[i % len(_APP_ICON_COLORS)]))
        height = fraction * (size - 2 * margin)
        x = margin + i * (bar_width + gap)
        painter.drawRoundedRect(x, base_y - height, bar_width, height, radius, radius)
    painter.end()
    return pixmap


def _app_icon():
    icon = QIcon()
    for size in _APP_ICON_SIZES:
        icon.addPixmap(_app_icon_pixmap(size))
    return icon


class _TrimmedNavigationToolbar(NavigationToolbar2QT):
    """Matplotlib's default toolbar (Home/Back/Forward/Pan/Zoom/
    Subplots/Customize/Save) with the items this app doesn't use
    dropped: Back/Forward (this app's own zoom already keeps its own
    history via push_current(), and duplicate view-history controls are
    confusing), Zoom-to-rectangle/Subplots/Customize (box-zoom, subplot
    layout, and curve/image styling aren't relevant to a fixed
    single-axes spectrum view). Leaves Home, Pan, and Save -- this
    app's own zoom-in/zoom-out/full-spectrum actions are then appended
    right after Save (see MainWindow._build_zoom_buttons)."""

    toolitems = [
        item for item in NavigationToolbar2QT.toolitems
        if item[0] not in ("Back", "Forward", "Zoom", "Subplots", "Customize")
    ]


class _MatrixLoadWorker(QThread):
    """Decodes a matrix off the GUI thread.

    The decode is several seconds of CPU. Run on the GUI thread it
    froze the whole window: no repaint, no menu, an unresponsive title
    bar, which is what made a merely-slow operation feel broken.

    Only decodes and reports; every widget touched in response lives in
    the GUI thread's slots. The decoded numpy array is handed over via
    the `loaded` signal -- safe to pass between threads, since ownership
    moves with it and this thread never looks at it again.
    """

    progressed = Signal(int, int)
    loaded = Signal(object)
    failed = Signal(str)

    def __init__(self, path, parent=None):
        super().__init__(parent)
        self._path = path
        #: The (x_axis, y_axis) the matrix's file gives it: a SpectraTools
        #: JSON compressed by f carries a ChannelAxis, everything else is
        #: one bin per channel. Read by the GUI thread after wait().
        self.axes = (None, None)
        #: The per-cell variance a SpectraTools JSON carries since 7.0.1
        #: (matrix_variance.CellVariance), else None -- every .mtx, CoMPASS
        #: and 7.0.0 file. Read by the GUI thread after wait().
        self.variance = None
        #: A SpectraTools JSON's ``spectratools`` metadata block (dict),
        #: else None. Read by the GUI thread after wait().
        self.meta = None
        #: The outcome, kept here as well as signalled: the GUI thread
        #: reads them after wait(), when the queued signals have not been
        #: delivered yet (v7.0.1 audit). Exactly one is set once run()
        #: has returned.
        self.matrix = None
        self.error = None
        self.loaded.connect(self._keep_matrix, Qt.ConnectionType.DirectConnection)
        self.failed.connect(self._keep_error, Qt.ConnectionType.DirectConnection)

    def _keep_matrix(self, matrix):
        self.matrix = matrix

    def _keep_error(self, message):
        self.error = message

    def run(self):
        # Nothing may escape run(): an exception escaping it would end the
        # thread with neither a matrix nor an error, and the panel would
        # then try to decode the file again on the GUI thread (v7.0.1
        # audit: a JSON whose "data" is null raised TypeError here).
        try:
            self._run()
        except MemoryError:
            self.failed.emit(
                f"Not enough memory to open {os.path.basename(self._path)}.")
        except Exception as exc:
            self.failed.emit(
                f"{os.path.basename(self._path)} could not be read as a "
                f"matrix ({type(exc).__name__}: {exc}).")

    def _run(self):
        # A JSON matrix skips the cache below, which exists for the .mtx
        # decode. A 4096 x 4096 file takes several seconds, so it is read
        # here, and in pieces: one json.load call would hold the
        # interpreter, and with it the window, for all of that time (see
        # json_matrix_io._read_document).
        if os.path.splitext(self._path)[1].lower() == ".json":
            self._load_json()
            return
        # A cache hit skips the decode entirely, which is the whole cost
        # of opening a matrix -- about 4.9 s for the reference file. Read
        # on the worker thread, not before starting it, so a slow or
        # stalled disk cannot freeze the GUI where the decode no longer
        # does. No progress is reported for a hit: it is a single array
        # read, and a bar that jumps straight to done says less than no
        # bar at all.
        try:
            target = matrix_cache.cached_path(self._path)
        except OSError:
            target = None       # load_mtx below says what is wrong
        cached = matrix_cache.load(self._path)
        if cached is not None:
            self.loaded.emit(cached)
            return
        try:
            matrix = load_mtx(self._path, progress=self.progressed.emit)
        except ParseError as exc:
            # ParseError already carries a user-facing message, and
            # load_mtx converts OSError into one too, so this is the
            # single failure channel. Caught here rather than left to
            # propagate because an exception escaping run() would take
            # down the thread with no way for the GUI to report it.
            self.failed.emit(str(exc))
            return
        # Stored after a successful decode only, so a matrix that failed
        # to parse is never cached as if it had worked. store() reports
        # failure rather than raising -- a cache that cannot be written is
        # not something to interrupt the user for.
        # Filed under the file as it was before the decode: one rewritten
        # meanwhile must not get the old array (7.5.0).
        matrix_cache.store(self._path, matrix, target=target)
        self.loaded.emit(matrix)

    def _load_json(self):
        """A CoMPASS or SpectraTools JSON matrix, with the channel axes its
        metadata gives (load_json_matrix_with_meta). A full-resolution
        sparse SpectraTools file densifies to 8 bytes per cell -- 2 GiB at
        16384 x 16384 -- so it is refused up front, with the numbers, when
        the OS says that much memory is not available."""
        needed = memory_needed_to_open(self._path)
        if needed is not None:
            ny, nx = sparse_shape(self._path)
            problem = system_memory.shortfall_message(
                f"Opening {os.path.basename(self._path)} ({nx:,} x {ny:,} "
                f"cells, read into memory as a dense matrix)", needed)
            if problem:
                self.failed.emit(
                    problem + " A compressed copy (the dense JSON written "
                    "with a compression factor) needs far less.")
                return
        try:
            matrix, meta, axes, variance = load_json_matrix_full(self._path)
        except ParseError as exc:
            self.failed.emit(str(exc))
            return
        except MemoryError:
            self.failed.emit(
                f"Not enough memory to open {os.path.basename(self._path)}.")
            return
        self.axes = axes
        self.variance = variance
        self.meta = meta
        self.loaded.emit(matrix)


class MainWindow(CalibrationViewMixin, SpectrumViewMixin, GoToMixin, QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("SpectraTools")
        self.setWindowIcon(_app_icon())
        self.resize(900, 600)

        self.spectra = []
        self._matrix_panels = []  # currently-open MatrixPanel windows -- see _on_activated
        # Monotonically increasing, never reused -- unlike len(self.spectra),
        # this can't collide with a still-loaded spectrum's color after one
        # is removed (there's no plot legend, so color is the only way to
        # tell traces apart; a collision would make two spectra
        # indistinguishable on the plot).
        self._next_color_index = 0

        self.figure = Figure()
        self.axes = self.figure.add_subplot(111)
        self.canvas = FigureCanvasQTAgg(self.figure)
        # coordinates=False: matplotlib's built-in toolbar otherwise adds
        # an expanding mouse-position readout label after Save, which
        # stretches to fill the toolbar and pushes anything appended
        # afterward (this app's own Zoom In X/Zoom Out X/Show Full
        # Spectrum actions) to hug the far-right edge instead of sitting
        # next to Save. This app already shows the mouse position in its
        # own status bar (_on_mouse_move), making that label redundant.
        self.nav_toolbar = _TrimmedNavigationToolbar(self.canvas, self, coordinates=False)

        container = QWidget()
        layout = QVBoxLayout(container)
        layout.addWidget(self.nav_toolbar)
        layout.addWidget(self.canvas)
        self.setCentralWidget(container)

        self.settings = Settings()
        # The spectra each tagged list-mode send added (the gain-matched
        # singles, 7.0.1), by tag, kept across sort sessions: a later send
        # with the same tag (same run and channels) replaces them.
        self._listmode_sent = {}
        # A list-mode sort's steps are on screen (7.0.3: they no longer
        # block this window, so a second one could otherwise be started).
        self._listmode_running = False
        # This window has been closed (7.1.1): a job's continuation that
        # comes in afterwards (Open Matrix) opens nothing.
        self._closed = False
        # List-mode sends (singles, gain-matched singles) that arrived
        # while a modal dialog was open, applied in order once none is
        # (7.1.2, _add_listmode_spectra), and the timer that looks again.
        self._pending_listmode_sends = []
        self._pending_sends_timer = QTimer(self)
        self._pending_sends_timer.setSingleShot(True)
        self._pending_sends_timer.setInterval(200)
        self._pending_sends_timer.timeout.connect(
            lambda: self._apply_pending_listmode_sends(from_timer=True))
        self._theme = self.settings.theme()
        self._apply_theme(self._theme)

        self._calibration = None  # Calibration | None -- last-set coefficients, persist across on/off toggles
        self._calibration_active = False
        #: The efficiency most recently fitted, held the way the
        #: calibration is: set once, usable until replaced. Without this it
        #: would live only as long as its results window, and applying it to
        #: a spectrum loaded later would mean refitting.
        self._efficiency = None
        #: One level of Undo Alignment: (spectrum, aligned_data, old_data,
        #: old_variance, old_fits) for each spectrum the last alignment
        #: changed. Empty when there is nothing to undo.
        self._alignment_undo = []
        #: Regions stored with Add Alignment Region, for Align Spectra to
        #: Peak (in detector channels). They live here, not in the fit
        #: marks, so reset_marks() and closing or reloading spectra leave
        #: them alone.
        self._alignment_regions = []

        self._build_spectrum_panel()
        self._build_menu()
        self._update_recent_menu()

        self._pan_last_px = None
        self.canvas.mpl_connect("motion_notify_event", self._on_mouse_move)
        self.canvas.mpl_connect("scroll_event", self._on_scroll)
        self.canvas.mpl_connect("button_press_event", self._on_pan_press)
        self.canvas.mpl_connect("button_release_event", self._on_pan_release)

        self._build_zoom_buttons()
        self._build_calibration_toolbar_buttons()

        self.fit_controller = FitModeController(self)
        self._build_fit_mode_buttons()
        self.fit_controller.build_results_panel()
        self.fit_controller.build_parameters_panel()
        self.canvas.mpl_connect("button_press_event", self._on_canvas_click)
        self._update_fit_mode_availability()
        self._update_operations_availability()

    def showEvent(self, event):
        super().showEvent(event)
        # b/r/p marking depends entirely on the canvas holding keyboard
        # focus (see FitModeController.eventFilter). The Fit Parameters
        # dock is visible from app startup and contains focusable
        # checkboxes/a table, so on some window managers the initial
        # focus assignment on first show can land there instead of the
        # canvas -- explicitly reclaim it every time the window is shown
        # rather than relying solely on figure_enter_event (mouse-move
        # into the plot), which only fires after the user has already
        # moved the cursor there.
        self.canvas.setFocus()

    def changeEvent(self, event):
        super().changeEvent(event)
        if event.type() == QEvent.Type.WindowActivate:
            self._on_activated()

    def closeEvent(self, event):
        # Every window this app keeps open alongside the main one is a
        # PARENTLESS top-level: matrix panels and their heatmaps have
        # always been (see matrix_panel.py), and the calibration plot and
        # efficiency window joined them so that clicking the main window
        # can bring it to the front -- Windows keeps a window that is owned
        # by another permanently above it, so an owned window can never be
        # got out of the way.
        #
        # The cost of being parentless is that Qt does not destroy them
        # with this window, and quitOnLastWindowClosed does not fire while
        # any of them is still visible: app.exec() would never return and
        # the process would linger with nothing on screen to explain it.
        #
        # Closing every other top-level rather than a list of the ones we
        # happen to remember: a window added later would otherwise
        # reintroduce exactly that hang, silently. list(...) copies first
        # because closing a window mutates the collections behind it --
        # MatrixPanel.closeEvent removes itself from _matrix_panels.
        #
        # A list-mode sort no longer blocks this window (7.0.3). Its steps
        # are closed below like any other window (which cancels the sort),
        # but a sort job behind a progress bar -- pairing, sorting, writing
        # -- runs on a worker thread that cannot be stopped and goes on
        # writing files, so quitting waits for it. (Other jobs, e.g. a
        # matrix panel's Rebin..., have always been abandoned on close:
        # their panel closes and the result is dropped. So only the sort's
        # own jobs count here, 7.1.0: with a sort open and another job
        # running, the question below is asked as when nothing runs.)
        from dialog_utils import sort_job_depth

        if self._listmode_running and sort_job_depth() > 0:
            QMessageBox.information(
                self, "SpectraTools",
                "A list-mode sort is still running. Quit when it has "
                "finished.")
            event.ignore()
            return
        if self._listmode_running and QMessageBox.question(
                self, "SpectraTools",
                "A list-mode sort is open. Cancel it and quit?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No) != QMessageBox.StandardButton.Yes:
            event.ignore()
            return
        self._closed = True
        # Closing the sort's step below ends its flow (Cancel), which then
        # clears _listmode_running -- from the step's finished, in the
        # next turn of the event loop (7.1.1), so it never shows another
        # step: Cancel goes nowhere.
        for widget in list(QApplication.topLevelWidgets()):
            if widget is not self and widget.isWindow() and widget.isVisible():
                widget.close()
        super().closeEvent(event)

    def _build_menu(self):
        self.file_menu = self.menuBar().addMenu("&File")

        open_action = QAction("&Open...", self)
        open_action.setShortcut("Ctrl+O")
        open_action.triggered.connect(self._open_file_dialog)
        self.file_menu.addAction(open_action)

        self.open_matrix_action = QAction("Open Matrix...", self)
        self.open_matrix_action.setShortcut("Ctrl+Shift+O")
        self.open_matrix_action.triggered.connect(self._open_matrix_dialog)
        self.file_menu.addAction(self.open_matrix_action)

        # Separate from "Open..." because a ROOT file needs a second
        # question -- which of its objects -- that no other format does.
        self.open_root_action = QAction("Open ROOT File...", self)
        self.open_root_action.triggered.connect(self._open_root_dialog)
        self.file_menu.addAction(self.open_root_action)

        self.save_fits_action = QAction("Save Fits...", self)
        self.save_fits_action.setEnabled(False)
        self.save_fits_action.triggered.connect(self._save_fits_dialog)
        self.file_menu.addAction(self.save_fits_action)

        self.load_fits_action = QAction("Load Fits...", self)
        self.load_fits_action.setEnabled(False)
        self.load_fits_action.triggered.connect(self._load_fits_dialog)
        self.file_menu.addAction(self.load_fits_action)

        self.reload_spectrum_action = QAction("Reload Spectrum", self)
        self.reload_spectrum_action.setShortcut("F5")
        self.reload_spectrum_action.setEnabled(False)
        self.reload_spectrum_action.setToolTip(
            "Re-read the active spectrum's file, keeping its fits and marks"
        )
        self.reload_spectrum_action.triggered.connect(self._reload_active_spectrum)
        self.file_menu.addAction(self.reload_spectrum_action)

        self.save_spectrum_action = QAction("Save Spectrum...", self)
        self.save_spectrum_action.setShortcut("Ctrl+S")
        self.save_spectrum_action.setEnabled(False)
        self.save_spectrum_action.triggered.connect(self._open_save_spectrum_dialog)
        self.file_menu.addAction(self.save_spectrum_action)

        self.close_spectrum_action = QAction("Close Spectrum", self)
        self.close_spectrum_action.setShortcut("Ctrl+W")
        self.close_spectrum_action.setEnabled(False)
        self.close_spectrum_action.triggered.connect(self._close_active_spectrum)
        self.file_menu.addAction(self.close_spectrum_action)

        self.recent_menu = self.file_menu.addMenu("Recent Files")

        self.file_menu.addSeparator()

        self.exit_action = QAction("E&xit", self)
        self.exit_action.setShortcut("Ctrl+Q")
        self.exit_action.triggered.connect(self.close)
        self.file_menu.addAction(self.exit_action)

        view_menu = self.menuBar().addMenu("&View")
        self.goto_action = QAction("Go To...", self)
        # Ctrl+G is what every editor and browser uses for "go to", and it
        # was worth reclaiming: Log scale Y moved to Ctrl+Y, which is the
        # better mnemonic for it anyway (it scales the Y axis).
        self.goto_action.setShortcut("Ctrl+G")
        self.goto_action.triggered.connect(self.open_goto_dialog)
        view_menu.addAction(self.goto_action)

        self.log_scale_action = QAction("Log scale Y", self)
        self.log_scale_action.setShortcut("Ctrl+Y")
        self.log_scale_action.setCheckable(True)
        self.log_scale_action.toggled.connect(self._on_log_scale_toggled)
        view_menu.addAction(self.log_scale_action)

        self.toggle_spectrum_panel_action.setShortcut("Ctrl+1")
        view_menu.addAction(self.toggle_spectrum_panel_action)

        view_menu.addSeparator()
        self.dark_theme_action = QAction("Dark theme", self)
        self.dark_theme_action.setShortcut("Ctrl+D")
        self.dark_theme_action.setCheckable(True)
        self.dark_theme_action.setChecked(self._theme == "dark")
        self.dark_theme_action.toggled.connect(self._on_theme_toggled)
        view_menu.addAction(self.dark_theme_action)

        self.operations_menu = self.menuBar().addMenu("&Operations")
        self.calibration_action = QAction("Calibration...", self)
        self.calibration_action.setShortcut("Ctrl+L")
        self.calibration_action.triggered.connect(self._open_calibration_dialog)
        self.operations_menu.addAction(self.calibration_action)

        self.calibration_active_menu_action = QAction("Toggle Calibration Active", self)
        self.calibration_active_menu_action.setShortcut("Ctrl+T")
        self.calibration_active_menu_action.setCheckable(True)
        self.calibration_active_menu_action.setEnabled(self._calibration is not None)
        # This action and Clear Calibration below sound alike, and the
        # difference between them is the whole point of having both, so
        # each says plainly what it does to the coefficients.
        self.calibration_active_menu_action.setToolTip(
            "Show channels instead of energies. The calibration is kept "
            "and can be switched back on."
        )
        self.calibration_active_menu_action.toggled.connect(self._on_calibration_toggle_action)
        self.operations_menu.addAction(self.calibration_active_menu_action)

        self.clear_calibration_action = QAction("Clear Calibration", self)
        self.clear_calibration_action.setEnabled(self._calibration is not None)
        self.clear_calibration_action.setToolTip(
            "Discard the calibration coefficients entirely. Unlike the "
            "toggle above there is nothing left to switch back on, so you "
            "would have to calibrate again from scratch."
        )
        self.clear_calibration_action.triggered.connect(self.clear_calibration)
        self.operations_menu.addAction(self.clear_calibration_action)

        self.show_efficiency_action = QAction("Show Efficiency...", self)
        self.show_efficiency_action.setEnabled(False)
        self.show_efficiency_action.setToolTip(
            "Reopen the efficiency fitted earlier, to examine it or apply "
            "it to another spectrum"
        )
        self.show_efficiency_action.triggered.connect(self.show_efficiency)
        self.operations_menu.addAction(self.show_efficiency_action)

        self.load_efficiency_action = QAction("Load Efficiency...", self)
        self.load_efficiency_action.setToolTip(
            "Read back an efficiency saved earlier -- together with the "
            "energy calibration it was made under -- and apply it to a "
            "spectrum without fitting again"
        )
        self.load_efficiency_action.triggered.connect(
            lambda: self.load_efficiency())
        self.operations_menu.addAction(self.load_efficiency_action)

        # After the two existing calibration entries rather than between
        # them: those two are the primitives (set the coefficients, turn
        # them on) and belong together, while this one is a way of
        # arriving at coefficients.
        self.calibrate_from_peaks_action = QAction("Calibrate from Fitted Peaks...", self)
        self.calibrate_from_peaks_action.setEnabled(False)
        self.calibrate_from_peaks_action.setToolTip(
            "Assign known energies to peaks you have already fitted, and "
            "calibrate from their fitted centroids"
        )
        self.calibrate_from_peaks_action.triggered.connect(
            self._open_calibrate_from_peaks_dialog
        )
        self.operations_menu.addAction(self.calibrate_from_peaks_action)

        # The automatic route to the same dialog: it finds and fits the
        # peaks itself and identifies them against a source file, so it
        # needs a spectrum but no fits. Ctrl+Shift+L beside Calibration's
        # Ctrl+L, the way Subtract's Ctrl+Shift+A sits beside Add's Ctrl+A;
        # L is not a marking key, so the Ctrl+letter trap described in
        # fit_mode.is_bare_key_event does not arise.
        self.auto_calibrate_action = QAction("Automatic Calibration...", self)
        self.auto_calibrate_action.setShortcut("Ctrl+Shift+L")
        self.auto_calibrate_action.setEnabled(False)
        self.auto_calibrate_action.setToolTip(
            "Find and fit the peaks of the active spectrum, identify them "
            "against a .sou source file, and calibrate from them -- no "
            "calibration needed to start"
        )
        self.auto_calibrate_action.triggered.connect(self._open_auto_calibrate_dialog)
        self.operations_menu.addAction(self.auto_calibrate_action)

        self.operations_menu.addSeparator()

        self.multiply_action = QAction("Multiply by Factor...", self)
        self.multiply_action.setShortcut("Ctrl+M")
        self.multiply_action.setEnabled(False)
        self.multiply_action.triggered.connect(self._open_multiply_dialog)
        self.operations_menu.addAction(self.multiply_action)

        self.rebin_action = QAction("Rebin by Factor...", self)
        self.rebin_action.setShortcut("Ctrl+R")
        self.rebin_action.setEnabled(False)
        self.rebin_action.triggered.connect(self._open_rebin_dialog)
        self.operations_menu.addAction(self.rebin_action)

        self.normalize_action = QAction("Normalize Spectra", self)
        self.normalize_action.setShortcut("Ctrl+N")
        self.normalize_action.setEnabled(False)
        self.normalize_action.triggered.connect(self._normalize_spectra)
        self.operations_menu.addAction(self.normalize_action)

        self.align_action = QAction("Align Spectra to Peak", self)
        self.align_action.setShortcut("Ctrl+J")
        self.align_action.setToolTip(
            "Align every other visible spectrum to the active one: stretch to "
            "one marked line, or map gain and offset (a + b·x) through two or "
            "three regions, or a + b·x + c·x² through four or more (Ctrl+K)")
        self.align_action.setEnabled(False)
        self.align_action.triggered.connect(self._align_spectra)
        self.operations_menu.addAction(self.align_action)

        self.add_alignment_region_action = QAction("Add Alignment Region", self)
        self.add_alignment_region_action.setShortcut("Ctrl+K")
        self.add_alignment_region_action.setToolTip(
            "Store the marked R region (and its B regions) as an alignment "
            "region, then mark another. Align Spectra to Peak uses them all.")
        self.add_alignment_region_action.setEnabled(False)
        self.add_alignment_region_action.triggered.connect(self._add_alignment_region)
        self.operations_menu.addAction(self.add_alignment_region_action)

        self.clear_alignment_regions_action = QAction("Clear Alignment Regions", self)
        self.clear_alignment_regions_action.setShortcut("Ctrl+Shift+K")
        self.clear_alignment_regions_action.setEnabled(False)
        self.clear_alignment_regions_action.triggered.connect(self._clear_alignment_regions)
        self.operations_menu.addAction(self.clear_alignment_regions_action)

        self.undo_alignment_action = QAction("Undo Alignment", self)
        self.undo_alignment_action.setShortcut("Ctrl+Shift+J")
        self.undo_alignment_action.setEnabled(False)
        self.undo_alignment_action.triggered.connect(self._undo_alignment)
        self.operations_menu.addAction(self.undo_alignment_action)

        self.add_action = QAction("Add Spectra...", self)
        self.add_action.setShortcut("Ctrl+A")
        self.add_action.setEnabled(False)
        self.add_action.triggered.connect(self._open_add_dialog)
        self.operations_menu.addAction(self.add_action)

        self.subtract_action = QAction("Subtract Spectra...", self)
        self.subtract_action.setShortcut("Ctrl+Shift+A")
        self.subtract_action.setEnabled(False)
        self.subtract_action.triggered.connect(self._open_subtract_dialog)
        self.operations_menu.addAction(self.subtract_action)

        self.operations_menu.addSeparator()

        # Its own group: it starts from a list-mode file on disk, not from
        # the spectra loaded here, so it is always available. Ctrl+Shift+G
        # for gamma-gamma: free in this window and the matrix panel (Ctrl+G
        # is Go To in both; G is the panel's bare "hold G" background key,
        # which a Shift+Ctrl chord cannot trigger -- see
        # fit_mode.is_bare_key_event).
        self.sort_listmode_action = QAction("Sort List-Mode γγ Data...", self)
        self.sort_listmode_action.setShortcut("Ctrl+Shift+G")
        self.sort_listmode_action.setToolTip(
            "Sort a CoMPASS list-mode file (SData_<run>.root) into singles, "
            "gain-match the detectors, mark prompt and random time windows, "
            "and write the random-subtracted gamma-gamma matrix")
        self.sort_listmode_action.triggered.connect(
            lambda: self._open_listmode_operation())
        self.operations_menu.addAction(self.sort_listmode_action)

        self.help_menu = self.menuBar().addMenu("&Help")

        self.howto_action = QAction("HowTo", self)
        self.howto_action.setShortcut("F1")
        self.howto_action.triggered.connect(self._open_howto)
        self.help_menu.addAction(self.howto_action)

        self.knowledge_database_action = QAction("Knowledge Database", self)
        self.knowledge_database_action.triggered.connect(self._open_knowledge_database)
        self.help_menu.addAction(self.knowledge_database_action)

        self.about_action = QAction("About", self)
        self.about_action.triggered.connect(self._open_about)
        self.help_menu.addAction(self.about_action)

    def _open_howto(self):
        if not open_help_page(build_howto_html()):
            self.fit_controller._show_status_message("Couldn't open the HowTo page in your browser.", 5000)

    def _open_knowledge_database(self):
        if not open_help_page(build_knowledge_database_html()):
            self.fit_controller._show_status_message(
                "Couldn't open the Knowledge Database page in your browser.", 5000
            )

    def _open_about(self):
        if not open_help_page(build_about_html()):
            self.fit_controller._show_status_message("Couldn't open the About page in your browser.", 5000)

    def _apply_theme(self, theme):
        app = QApplication.instance()
        if app is not None:
            app.setStyleSheet(qt_stylesheet(theme))
        style_axes(self.axes, theme)
        self._theme = theme
        style_nav_toolbar_palette(self.nav_toolbar, theme)
        refresh_builtin_toolbar_icons(self.nav_toolbar)
        self._refresh_zoom_icons()
        self._refresh_calibration_icons()
        # Re-derive each already-loaded spectrum's trace color from the
        # new theme's palette, using the index remembered at load time --
        # spectra loaded via a direct LoadedSpectrum(...) construction
        # (e.g. in tests) have no color_index and are left as-is.
        for spectrum in self.spectra:
            color_index = getattr(spectrum, "color_index", None)
            if color_index is not None:
                spectrum.color = next_color(color_index, theme)
        # Matrix panels (and any heatmap windows opened from them) each
        # build their own separate nav_toolbar/axes, entirely independent
        # of this window's own -- push the new theme out to each one
        # explicitly, the same way _apply_calibration_change (below)
        # already loops over self._matrix_panels to share a calibration
        # change with every open panel. Without this loop, an
        # already-open panel (and any heatmap window opened from it)
        # would keep showing whatever theme was active when IT was
        # constructed and never follow a later toggle here -- confirmed
        # empirically before this fix: both the toolbar's built-in icon
        # bytes and the plot axes' facecolor stayed byte-for-byte
        # unchanged across a toggle.
        for panel in self._matrix_panels:
            panel._refresh_theme()
            for heatmap_window in panel._heatmap_windows:
                heatmap_window._refresh_theme(theme)

    def clear_calibration(self):
        """Discard the calibration coefficients, back to the state before
        any calibration was set.

        Distinct from the Ctrl+T toggle, which reverts the axis to channels
        but keeps the coefficients so they can be switched on again. This
        one leaves nothing to switch on -- which is exactly why it asks
        first, and why the toggle does not: a toggle is its own undo, and
        this has none.

        An efficiency fitted under this calibration is deliberately left
        alone. It is still a valid curve; it simply cannot be applied until
        some calibration is active again, which the Apply control explains
        on its own.
        """
        if self._calibration is None:
            return
        choice = QMessageBox.question(
            self,
            "Clear calibration",
            "Discard the energy calibration?\n\n"
            "The coefficients are forgotten entirely and the axis returns "
            "to channels. This cannot be undone -- calibrating again means "
            "starting from scratch. To simply show channels while keeping "
            "the calibration, use Toggle Calibration Active instead.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if choice != QMessageBox.StandardButton.Yes:
            return
        self._apply_calibration_change(None, False)

    def _apply_calibration_change(self, new_calibration, new_active):
        """Applies a new calibration/active state and replots, keeping
        the same detector-channel region in view across the unit change
        -- re-expresses the current view's bounds (captured in channel
        space using the OLD calibration state, below) through the NEW
        calibration, rather than resetting to the full spectrum or
        reusing the old view's raw x-values verbatim (which would show
        a nonsensical region once the axis units change). Shared by the
        calibration dialog's OK handler and the toolbar's quick Active
        toggle, so either path keeps the plot, the toolbar button, and
        the Fit Results table in sync."""
        # Captured before the overwrite below so the fold check can tell a
        # genuinely NEW calibration from the Active toggle, which passes the
        # very same object back and must not re-warn on every flip.
        previous_calibration = self._calibration
        channel_bounds = None
        if self.spectra:
            old_xlim = self.axes.get_xlim()
            channel_bounds = (
                self.display_to_channel(old_xlim[0]),
                self.display_to_channel(old_xlim[1]),
            )
        # Same reasoning as channel_bounds above, applied to every open
        # matrix panel too -- captured under the OLD calibration, before
        # it's overwritten below, so a zoomed-in panel doesn't silently
        # reset to full view just because the change came from here
        # (or from a SIBLING panel) rather than from that panel's own
        # calibration dialog.
        panel_channel_bounds = {
            panel: (
                panel.display_to_channel(panel.axes.get_xlim()[0]),
                panel.display_to_channel(panel.axes.get_xlim()[1]),
            )
            for panel in self._matrix_panels
        }
        self._calibration = new_calibration
        self._calibration_active = new_active
        self.calibration_toggle_action.setEnabled(new_calibration is not None)
        self.calibration_toggle_action.setChecked(new_active)
        self.calibration_active_menu_action.setEnabled(new_calibration is not None)
        self.calibration_active_menu_action.setChecked(new_active)
        # Guarded: _apply_calibration_change runs during __init__, before
        # the menu exists.
        if hasattr(self, "clear_calibration_action"):
            self.clear_calibration_action.setEnabled(new_calibration is not None)
        if self.spectra:
            new_xlim = (
                self.channel_to_display(channel_bounds[0]),
                self.channel_to_display(channel_bounds[1]),
            )
            self._plot_data(xlim_override=new_xlim)
        self.fit_controller.refresh_parameters_panel_calibration()
        if (new_calibration is not None and new_active
                and new_calibration is not previous_calibration):
            self._warn_if_calibration_folds(new_calibration)
        # Calibration is shared with any open MatrixPanel (its
        # _calibration/_calibration_active are properties delegating to
        # these exact attributes, not a separate copy) -- a change made
        # here needs to visibly redraw those windows too, not just leave
        # their already-drawn plot showing the old units until something
        # else happens to trigger a redraw. Each panel's own zoom is
        # restored via panel_channel_bounds captured above, the same way
        # this window's own zoom is preserved just above -- not just
        # reset to full view.
        for panel, old_bounds in panel_channel_bounds.items():
            panel_new_xlim = (
                panel.channel_to_display(old_bounds[0]),
                panel.channel_to_display(old_bounds[1]),
            )
            panel._plot_data(xlim_override=panel_new_xlim)
            panel.fit_controller.refresh_parameters_panel_calibration()

    def _ask_factor_for_active(self, title, parse, validate, apply):
        """Multiply/Rebin by Factor: ask for the factor, then
        apply(active spectrum, factor). Nothing without an active one."""
        active = active_spectrum(self.spectra)
        if active is None:
            return
        dialog = FactorDialog(self, title, "Factor:", parse=parse, validate=validate)
        accepted = dialog.exec() == QDialog.DialogCode.Accepted
        release(dialog)
        if accepted:
            apply(active, dialog.result_factor)

    def _open_multiply_dialog(self):
        self._ask_factor_for_active(
            "Multiply by Factor", float,
            lambda v: None if (math.isfinite(v) and v > 0) else "Factor must be a finite number greater than zero.",
            self._apply_multiply,
        )

    def _apply_multiply(self, spectrum, factor):
        try:
            data = multiply(spectrum.data, factor)
        except ValueError as exc:
            QMessageBox.warning(self, "Multiply by Factor", f"Could not multiply: {exc}")
            return
        # Variance before counts: scaled_variance materializes the Poisson
        # assumption from the PRE-multiply counts when the spectrum carries
        # no propagated variance, so it must still be able to see them.
        # The overflow branch above returns before touching either, so the
        # two can never end up describing different data.
        spectrum.variance = scaled_variance(spectrum.variance, factor, spectrum.data)
        # One count now weighs f**2 in the fit's variance floor too (S1,
        # audit 7.4.2), or the floor overwrites the scaled variance.
        spectrum.variance_floor = scaled_floor(
            getattr(spectrum, "variance_floor", 1.0), factor)
        spectrum.data = data
        self.fit_controller.reset_marks()
        spectrum.fits.clear()
        self._plot_data(preserve_view=True)

    def _open_rebin_dialog(self):
        self._ask_factor_for_active(
            "Rebin by Factor", int,
            lambda v: None if v >= 2 else "Rebin factor must be an integer of at least 2.",
            self._apply_rebin,
        )

    def _apply_rebin(self, spectrum, factor):
        spectrum.data = rebin(spectrum.data, factor)
        # Grouped and summed exactly as the counts were. Without this the
        # variance kept its pre-rebin length and fit_peaks' own length check
        # then refused the spectrum outright, leaving a rebinned cut
        # impossible to fit for the rest of the session.
        spectrum.variance = rebinned_variance(spectrum.variance, factor)
        # Every spectrum keeps its bins on the detector's scale by widening
        # its channel axis, the way ROOT and HDTV rebin (a plain spectrum
        # gets one, starting from the identity, as the summed singles do
        # since 7.4.1). The calibration is a function of the CHANNEL,
        # which rebinning does not move, so the one calibration every
        # loaded spectrum shares is never touched. Before 7.4.3 a plain
        # spectrum had the shared calibration rescaled instead, which put
        # every OTHER loaded spectrum's keV axis wrong (H5, Help audit
        # 7.4.2).
        spectrum.variance_floor = rebinned_floor(
            getattr(spectrum, "variance_floor", 1.0), factor)
        spectrum.axis = rebinned(axis_of(spectrum), factor)
        self.fit_controller.reset_marks()
        spectrum.fits.clear()
        self._plot_data()

    def _normalize_spectra(self):
        # Both status messages below use fit_controller._show_status_message
        # (not statusBar() directly) -- it arms _status_message_until, which
        # _on_mouse_move checks before overwriting the status bar with the
        # ordinary hover readout. Without this, either message gets wiped by
        # the very next mouse move over the canvas -- and for the first
        # message in particular, moving the mouse onto the canvas to make a
        # mark is the literal next thing the message tells the user to do.
        # (Same class of bug found and fixed for Rebin's warning in Task 10;
        # applied here proactively rather than waiting to rediscover it.)
        visible = [s for s in self.spectra if s.visible]
        if len(visible) < 2:
            return
        state = self.fit_controller.state
        if state.fit_region is not None:
            region, channel = state.fit_region, None
        elif state.pending_fit_click is not None:
            region, channel = None, state.pending_fit_click
        else:
            self.fit_controller._show_status_message(
                "Mark a channel or region (hold r, click) to normalize against.", 5000
            )
            return

        # The marks are in BINS of the active spectrum; each spectrum is
        # read over the same detector CHANNELS in its own bins. A single
        # channel compares counts per channel, since a 16-channel bin
        # holds about 16 times what a 1-channel bin does.
        mark_axis = axis_of(active_spectrum(self.spectra))

        def own_bins(spectrum, b):
            return to_index(axis_of(spectrum), to_channel(mark_axis, b))

        values = []
        for s in visible:
            if region is not None:
                if same_axis(axis_of(s), mark_axis):
                    values.append(reference_value(s.data, region=region))
                else:
                    # The same channels exactly (7.5.0), a partly covered
                    # bin by its covered part: whole bins would sum 32
                    # channels of one spectrum against 16 of another.
                    lo, hi = sorted(int(round(b)) for b in region)
                    values.append(counts_between(
                        s.data, own_bins(s, lo - 0.5), own_bins(s, hi + 0.5)))
            else:
                value = reference_value(s.data, channel=own_bins(s, channel))
                width = width_to_channel(axis_of(s), 1.0)
                values.append(value if width == 1.0 else value / width)
        if all(v <= 0 for v in values):
            self.fit_controller._show_status_message(
                "Nothing to normalize -- every visible spectrum reads zero or less at the marked channel/region.",
                5000,
            )
            self.fit_controller.reset_marks()
            self._plot_data(preserve_view=True)
            return
        factors = normalize_factors(values)

        skipped = []
        for spectrum, factor in zip(visible, factors):
            if factor is None:
                skipped.append(os.path.basename(spectrum.path))
                continue
            if factor == 1.0:
                continue
            scaled = multiply(spectrum.data, factor)
            # Normalize scales through the same multiply(), so it carries
            # the same obligation -- and the same ordering as
            # _apply_multiply: scaled_variance reads the PRE-multiply
            # counts, so it runs before the counts are replaced.
            spectrum.variance = scaled_variance(spectrum.variance, factor, spectrum.data)
            spectrum.variance_floor = scaled_floor(
                getattr(spectrum, "variance_floor", 1.0), factor)
            spectrum.data = scaled
            spectrum.fits.clear()

        self.fit_controller.reset_marks()
        self._plot_data(preserve_view=True)

        if skipped:
            self.fit_controller._show_status_message(
                f"Skipped (zero or negative reference value): {', '.join(skipped)}", 5000
            )

    def _align_spectra(self, _checked=False):
        """Align every other visible spectrum to the active one, which is the
        reference and never changes. With one region (or a single mark)
        each is stretched about channel 0 so the line falls at the same
        detector channel; with two or more regions each is mapped by the
        straight line x' = a + b*x that puts every region's line where it
        is in the active spectrum (_align_to_regions)."""
        visible = [s for s in self.spectra if s.visible]
        active = active_spectrum(self.spectra)
        if len(visible) < 2 or active is None:
            return
        regions = self._regions_for_alignment()
        if len(regions) >= 2:
            self._align_to_regions(visible, active, regions)
            return
        show = self.fit_controller._show_status_message
        state = self.fit_controller.state
        ref_axis = axis_of(active)
        # Marks are in BINS of the active spectrum, as for Normalize.
        bg_channels = None
        if state.fit_region is not None:
            region = (min(state.fit_region), max(state.fit_region))
            near = 0.5 * (region[0] + region[1])
            if len(state.bg_regions) == 2:
                bg_channels = tuple(
                    (to_channel(ref_axis, lo), to_channel(ref_axis, hi))
                    for lo, hi in state.ordered_bg_regions())
        elif regions:
            # One stored region and no R mark: aligned to exactly as if it
            # were marked with R, with the background stored with it.
            stored = regions[0]
            region = (to_index(ref_axis, stored.lo), to_index(ref_axis, stored.hi))
            near = 0.5 * (region[0] + region[1])
            bg_channels = stored.background
        elif state.pending_fit_click is not None:
            region, near = None, state.pending_fit_click
        else:
            show("Mark the line (hold r, click) or a region around it to align to.", 8000)
            return

        # A marked region is fitted as marked, in every spectrum (audit
        # 7.4.2 A2): over the region, against the two background regions
        # marked with B when both are set, else against a background read
        # just outside the region. A single mark uses peak_search's
        # automatic windows. The background marks are in active-spectrum
        # bins too; like the region, they are carried in detector channels
        # into each spectrum's own bins.
        fit_region = region is not None

        def own_background(axis):
            if bg_channels is None:
                return None
            return tuple((to_index(axis, lo), to_index(axis, hi))
                         for lo, hi in bg_channels)

        try:
            ref_line = find_line(active.data, active.variance, near, region,
                                 fit_region=fit_region,
                                 background=own_background(ref_axis),
                                 variance_floor=getattr(active, "variance_floor", 1.0))
        except AlignError as exc:
            show("Align: the marked line could not be fitted in the active "
                 f"spectrum ({exc}).", 8000)
            return
        # Everything from here on is in detector CHANNELS, so spectra with
        # different binning compare correctly.
        p_ref = to_channel(ref_axis, ref_line.centroid)
        p_ref_err = width_to_channel(ref_axis, ref_line.centroid_err)
        if region is None:
            half = SEARCH_HALF_WIDTH_FWHM * width_to_channel(ref_axis, ref_line.fwhm)
            channel_window = (p_ref - half, p_ref + half)
        else:
            channel_window = (to_channel(ref_axis, region[0]),
                              to_channel(ref_axis, region[1]))

        ref_fwhm = width_to_channel(ref_axis, ref_line.fwhm)
        factors, skipped, lost_notes, undo = [], [], [], []
        # Things the user should look at: find_line took the found peak
        # nearest the line fitted in the active spectrum, and when it had to
        # choose, or the line it took is far from where it was expected,
        # it may be the wrong one.
        notes = []
        if ref_line.others:
            notes.append(f"{os.path.basename(active.path)}: two lines in the "
                         "search window, check it or mark a region.")
        for s in visible:
            if s is active:
                continue
            name = os.path.basename(s.path)
            axis = axis_of(s)
            expected = to_index(axis, p_ref)
            window = (min(to_index(axis, channel_window[0]), expected - ALIGN_MIN_WINDOW_BINS),
                      max(to_index(axis, channel_window[1]), expected + ALIGN_MIN_WINDOW_BINS))
            try:
                line = find_line(s.data, s.variance, expected, window,
                                 fit_region=fit_region,
                                 background=own_background(axis),
                                 variance_floor=getattr(s, "variance_floor", 1.0))
                g, g_err = gain_factor_with_error(
                    p_ref, p_ref_err, to_channel(axis, line.centroid),
                    width_to_channel(axis, line.centroid_err))
                line_notes = _aligned_line_checks(name, g, [(
                    "", width_to_channel(axis, line.fwhm), ref_fwhm,
                    to_channel(axis, line.centroid), p_ref, line.others)])
                new_data, new_variance, lost = stretch(s.data, s.variance, axis, g)
            except AlignError as exc:
                skipped.append(f"{name} ({exc})")
                continue
            notes.extend(line_notes)
            # With its error when both fits gave one, else to 4 decimals.
            factors.append(f"{name} x{_with_error(g, g_err)}")
            if abs(g - 1.0) <= 1e-9:
                continue
            old_floor = getattr(s, "variance_floor", 1.0)
            undo.append((s, new_data, s.data, s.variance, s.fits, old_floor, new_variance,
                         stretched_floor(old_floor, axis, g)))
            self._note_alignment_loss(s, name, lost, lost_notes)

        where = f"channel {p_ref:.2f}"
        if self._calibration_active and self._calibration is not None:
            where += f" ({self.raw_to_display(p_ref):.2f} keV)"
        self._finish_alignment(
            f"Aligned {_spectra_count(len(factors))} to {where}",
            factors, skipped, lost_notes, notes, undo)

    def _align_to_regions(self, visible, active, regions):
        """Align with two or more regions (AlignmentRegion, in detector
        channels): each region is the search and fit region of its line in
        every spectrum, with its own background; every other visible
        spectrum is re-binned by the weighted straight line x' = a + b*x
        (spectrum_align.linear_map) that takes its lines onto the active
        spectrum's (from ALIGN_QUADRATIC_MIN_REGIONS regions the weighted
        parabola x' = a + b*x + c*x**2, spectrum_align.quadratic_map). A
        spectrum is aligned only if every region's line is
        found in it and passes the checks; else it is skipped and named."""
        show = self.fit_controller._show_status_message
        ref_axis = axis_of(active)

        def own(axis, region):
            """The region and its background in this axis's bins."""
            window = (to_index(axis, region.lo), to_index(axis, region.hi))
            background = None if region.background is None else tuple(
                (to_index(axis, lo), to_index(axis, hi)) for lo, hi in region.background)
            return window, background

        for i, first in enumerate(regions, start=1):
            for j, second in enumerate(regions[i:], start=i + 1):
                if first.lo < second.hi and second.lo < first.hi:
                    show(f"Align: regions {i} and {j} overlap.", 8000)
                    return

        # The active spectrum's lines, in channels: (position, error, FWHM).
        refs, notes = [], []
        for k, region in enumerate(regions, start=1):
            window, background = own(ref_axis, region)
            try:
                line = find_line(active.data, active.variance, 0.5 * (window[0] + window[1]),
                                 window, fit_region=True, background=background,
                                 variance_floor=getattr(active, "variance_floor", 1.0))
            except AlignError as exc:
                show(f"Align: region {k} could not be fitted in the active "
                     f"spectrum ({exc}).", 8000)
                return
            refs.append((to_channel(ref_axis, line.centroid),
                         width_to_channel(ref_axis, line.centroid_err),
                         width_to_channel(ref_axis, line.fwhm)))
            if line.others:
                notes.append(f"{os.path.basename(active.path)}, region {k}: two lines "
                             "in the search window, check it.")
        for i in range(len(refs)):
            for j in range(i + 1, len(refs)):
                separation = abs(refs[i][0] - refs[j][0])
                if separation < ALIGN_MIN_REGION_SEPARATION_FWHM * max(refs[i][2], refs[j][2]):
                    show(f"Align: regions {i + 1} and {j + 1} are too close to fix "
                         "a gain and an offset.", 8000)
                    return
        p_ref = [r[0] for r in refs]
        err_ref = [r[1] for r in refs]

        quadratic = len(regions) >= ALIGN_QUADRATIC_MIN_REGIONS
        maps, skipped, lost_notes, undo = [], [], [], []
        for s in visible:
            if s is active:
                continue
            name = os.path.basename(s.path)
            axis = axis_of(s)
            floor = getattr(s, "variance_floor", 1.0)
            try:
                lines = []
                for k, (region, ref) in enumerate(zip(regions, refs), start=1):
                    window, background = own(axis, region)
                    expected = to_index(axis, ref[0])
                    window = (min(window[0], expected - ALIGN_MIN_WINDOW_BINS),
                              max(window[1], expected + ALIGN_MIN_WINDOW_BINS))
                    try:
                        lines.append(find_line(s.data, s.variance, expected, window,
                                               fit_region=True, background=background,
                                               variance_floor=floor))
                    except AlignError as exc:
                        raise AlignError(f"region {k}: {exc}") from None
                found = [to_channel(axis, line.centroid) for line in lines]
                found_err = [width_to_channel(axis, line.centroid_err) for line in lines]
                if quadratic:
                    m = quadratic_map(p_ref, err_ref, found, found_err)
                    coeffs = (m.a, m.b, m.c)
                    # First: a map that turns back is named as such, not
                    # by the gain it happens to have in the middle.
                    new_data, new_variance, lost = poly_rebin(
                        s.data, s.variance, axis, coeffs)
                    # The gain the widths and the band are judged by: the
                    # local slope, since b alone is the slope at channel 0.
                    gain = m.b + 2.0 * m.c * (sum(found) / len(found))
                else:
                    m = linear_map(p_ref, err_ref, found, found_err)
                    coeffs = (m.a, m.b)
                    gain = m.b
                line_notes = _aligned_line_checks(name, gain, [
                    # Its residual from the map, which is zero with two
                    # regions: two points always lie on a straight line.
                    (f"region {k}", width_to_channel(axis, line.fwhm), ref[2],
                     sum(co * p ** i for i, co in enumerate(coeffs)), ref[0], line.others)
                    for k, (line, p, ref) in enumerate(zip(lines, found, refs), start=1)],
                    shape="quadratic" if quadratic else "straight line")
                if not quadratic:
                    new_data, new_variance, lost = affine_rebin(
                        s.data, s.variance, axis, m.a, m.b)
            except AlignError as exc:
                skipped.append(f"{name} ({exc})")
                continue
            notes.extend(line_notes)
            text = f"{name} x' = {_with_error(m.a, m.a_err)} + {_with_error(m.b, m.b_err)}·x"
            if quadratic:
                text += f" {_quadratic_term(m.c, m.c_err)}"
            if len(regions) >= 3:
                # nan in linear_map's unweighted fallback: said, not hidden.
                text += (f", χ²/ν {m.chi2_ndf:.2f}" if math.isfinite(m.chi2_ndf)
                         else ", χ²/ν n/a")
            maps.append(text)
            if (abs(m.b - 1.0) <= 1e-9 and abs(m.a) <= 1e-9
                    and (not quadratic or abs(m.c) <= 1e-12)):
                continue
            undo.append((s, new_data, s.data, s.variance, s.fits, floor, new_variance,
                         poly_floor(floor, axis, coeffs) if quadratic
                         else affine_floor(floor, axis, m.a, m.b)))
            self._note_alignment_loss(s, name, lost, lost_notes)

        where = "channels " + ", ".join(f"{p:.2f}" for p in p_ref)
        if self._calibration_active and self._calibration is not None:
            where += " / " + ", ".join(f"{self.raw_to_display(p):.2f}" for p in p_ref) + " keV"
        self._finish_alignment(
            f"Aligned {_spectra_count(len(maps))} at {len(regions)} regions ({where})",
            maps, skipped, lost_notes, notes, undo, keep_marks_if_none=True)

    @staticmethod
    def _note_alignment_loss(spectrum, name, lost, lost_notes):
        # Against the counts in the spectrum, not its net total: a
        # subtracted spectrum can sum to about nothing.
        total = float(np.sum(np.abs(spectrum.data)))
        if abs(lost) > ALIGN_LOST_REPORT_FRACTION * total:
            lost_notes.append(f"{lost:.1f} counts in {name}")

    def _finish_alignment(self, head, aligned, skipped, lost_notes, notes, undo,
                          keep_marks_if_none=False):
        """Apply an alignment (both paths): replace the data, keep one level
        of undo, clear fits and marks (and the stored regions once anything
        was aligned), and report. With keep_marks_if_none (the regions path)
        the R/B marks stay when nothing was aligned, to retry."""
        if undo:
            # One level: a new alignment replaces whatever could be undone.
            self._alignment_undo = []
            for s, new_data, *old, new_variance, new_floor in undo:
                self._alignment_undo.append((s, new_data, *old))
                s.data = new_data
                s.variance = new_variance
                s.variance_floor = new_floor
                s.fits = []
        if aligned:
            self._alignment_regions = []

        if aligned or not keep_marks_if_none:
            self.fit_controller.reset_marks()
        self._plot_data(preserve_view=True)
        self._update_operations_availability()

        message = head
        message += f": {_capped(aligned, ', ')}." if aligned else "."
        if skipped:
            message += f" Skipped: {_capped(skipped, '; ')}."
        if lost_notes:
            message += f" Lost off the end: {_capped(lost_notes, '; ')}."
        for note in notes[:ALIGN_MESSAGE_LIST_LIMIT]:
            message += f" {note}"
        if len(notes) > ALIGN_MESSAGE_LIST_LIMIT:
            message += (f" And {len(notes) - ALIGN_MESSAGE_LIST_LIMIT} more "
                        "to check.")
        self.fit_controller._show_status_message(message, 8000)

    def _regions_for_alignment(self):
        """The stored regions plus the R region now marked, unless that one
        is already stored (the same channels, to 1e-6). In detector channels."""
        regions = list(self._alignment_regions)
        current = self._current_marked_region()
        if current is not None and not any(
                abs(r.lo - current.lo) <= 1e-6 and abs(r.hi - current.hi) <= 1e-6
                for r in regions):
            regions.append(current)
        return regions

    def _current_marked_region(self):
        """The R region (and both B regions when set) now marked in the
        active spectrum, as an AlignmentRegion in detector channels; None
        when there is no R region or no active spectrum."""
        active = active_spectrum(self.spectra)
        state = self.fit_controller.state
        if active is None or state.fit_region is None:
            return None
        axis = axis_of(active)
        lo, hi = sorted(to_channel(axis, b) for b in state.fit_region)
        background = None
        if len(state.bg_regions) == 2:
            background = tuple(
                (to_channel(axis, blo), to_channel(axis, bhi))
                for blo, bhi in state.ordered_bg_regions())
        return AlignmentRegion(lo, hi, background)

    def _add_alignment_region(self, _checked=False):
        show = self.fit_controller._show_status_message
        region = self._current_marked_region()
        if region is None:
            show("Mark a region (hold R, click twice) first.", 8000)
            return
        if region.lo == region.hi:
            show("Mark a region of more than one channel "
                 "(hold R, click twice at its edges).", 8000)
            return
        for n, other in enumerate(self._alignment_regions, start=1):
            if region.lo < other.hi and other.lo < region.hi:
                show(f"That region overlaps alignment region {n} "
                     f"(channels {other.lo:.1f}-{other.hi:.1f}); nothing added.", 8000)
                return
        self._alignment_regions.append(region)
        self.fit_controller.reset_marks()
        self._plot_data(preserve_view=True)
        show(f"Alignment region {len(self._alignment_regions)} added "
             f"(channels {region.lo:.1f}-{region.hi:.1f}). "
             "Mark another, or Ctrl+J to align.", 8000)

    def _clear_alignment_regions(self, _checked=False):
        self._alignment_regions = []
        self._plot_data(preserve_view=True)
        self.fit_controller._show_status_message("Alignment regions cleared.", 8000)

    def _undo_alignment(self, _checked=False):
        """Put back what the last alignment changed, for every spectrum
        still loaded whose data has not been changed again since."""
        restored, not_restored = 0, []
        for s, aligned_data, old_data, old_variance, old_fits, old_floor in self._alignment_undo:
            name = os.path.basename(s.path)
            if not any(s is loaded for loaded in self.spectra):
                not_restored.append(f"{name} (closed)")
            elif s.data is not aligned_data:
                not_restored.append(f"{name} (changed since)")
            else:
                s.data, s.variance, s.fits = old_data, old_variance, old_fits
                s.variance_floor = old_floor
                restored += 1
        self._alignment_undo = []
        self.fit_controller.reset_marks()
        self._plot_data(preserve_view=True)
        self._update_operations_availability()
        message = f"Alignment undone for {_spectra_count(restored)}."
        if not_restored:
            message += f" Not restored: {_capped(not_restored, '; ')}."
        self.fit_controller._show_status_message(message, 8000)

    # Add and Subtract differ only in the operation and its wording:
    # (window title, verb in the error, sign in the result's name).
    _COMBINE_WORDS = {
        "add": ("Add Spectra", "add", "+"),
        "subtract": ("Subtract Spectra", "subtract", "-"),
    }

    def _open_combine_dialog(self, op, _checked=False):
        if len(self.spectra) < 2:
            return
        active = active_spectrum(self.spectra)
        dialog = CombineDialog(self, self._COMBINE_WORDS[op][0], self.spectra, active)
        accepted = dialog.exec() == QDialog.DialogCode.Accepted
        release(dialog)
        if accepted:
            self._combine(op, dialog.result_spectrum_a, dialog.result_spectrum_b,
                          dialog.result_factor)

    def _combine(self, op, spectrum_a, spectrum_b, factor):
        """A + factor*B ("add") or A - factor*B ("subtract") as a new
        spectrum on A's axis."""
        title, verb, sign = self._COMBINE_WORDS[op]
        if not same_axis(axis_of(spectrum_a), axis_of(spectrum_b)):
            QMessageBox.warning(self, title, _axis_mismatch_text(spectrum_a, spectrum_b))
            return
        operation = add if op == "add" else subtract
        try:
            data = operation(spectrum_a.data, spectrum_b.data, factor)
        except ValueError as exc:
            QMessageBox.warning(self, title, f"Could not {verb}: {exc}")
            return
        name_a = os.path.basename(spectrum_a.path)
        name_b = os.path.basename(spectrum_b.path)
        label = (f"{name_a} {sign} {name_b}" if factor == 1
                 else f"{name_a} {sign} {factor}x{name_b}")
        # Anchored at Spectrum A's directory (the operand named first, and
        # the dialog's default "active" pick) so fit_export.auto_log_path
        # and fit_mode.py's "Export Fit Report" default directory -- both
        # of which read os.path.dirname of a spectrum's .path -- resolve
        # somewhere real instead of silently falling back to the process's
        # cwd. Spectrum B's directory is dropped; there is no single
        # correct choice when the two operands live in different places.
        path = os.path.join(os.path.dirname(spectrum_a.path), label)
        # Variance ADDS on subtraction too -- the factor is squared. Two
        # spectra that cancel to zero leave a result more uncertain than
        # either input, not less.
        if spectrum_a is spectrum_b:
            # The same counts twice, not two measurements: A +/- f*A is
            # (1 +/- f) A, with (1 +/- f)**2 of its variance (7.5.0).
            variance = scaled_variance(
                spectrum_a.variance, 1.0 + factor if op == "add" else 1.0 - factor,
                spectrum_a.data)
        else:
            variance = combined_variance(
                spectrum_a.data, spectrum_b.data, factor,
                spectrum_a.variance, spectrum_b.variance)
        self._add_combined_spectrum(path, data, variance=variance, axis=axis_of(spectrum_a),
            variance_floor=combined_floor(
                getattr(spectrum_a, "variance_floor", 1.0),
                getattr(spectrum_b, "variance_floor", 1.0), factor))

    _open_add_dialog = partialmethod(_open_combine_dialog, "add")
    _open_subtract_dialog = partialmethod(_open_combine_dialog, "subtract")
    _apply_add = partialmethod(_combine, "add")
    _apply_subtract = partialmethod(_combine, "subtract")

    def _add_combined_spectrum(self, path, data, variance=None, axis=None,
                               variance_floor=1.0, redraw=True):
        # Shared by _combine (Add/Subtract) and by the matrix panel's
        # Activate Cut -- inserting a newly computed spectrum into the
        # loaded list and refreshing every UI surface that depends on it
        # is identical bookkeeping either way; only the operation and
        # naming above differ.
        #
        # `variance` is the propagated per-channel variance where the
        # caller knows it. Every spectrum reaching this method is DERIVED,
        # so none of them is Poisson in its own counts; passing it through
        # is what lets a fit weight them correctly.
        # Read before the new spectrum joins the list: keep the X range the
        # user is looking at, unless nothing is on screen yet.
        keep_view = self._has_visible_spectrum()
        existing_paths = {s.path for s in self.spectra}
        if path in existing_paths:
            suffix = 2
            while f"{path} ({suffix})" in existing_paths:
                suffix += 1
            path = f"{path} ({suffix})"
        color_index = self._next_color_index
        self._next_color_index += 1
        spectrum = LoadedSpectrum(path, data, next_color(color_index, self._theme), variance=variance)
        # One count in the source's units (spectrum_operations.scaled_floor);
        # 1 for a matrix cut or projection, which is in raw counts.
        spectrum.variance_floor = variance_floor
        spectrum.color_index = color_index
        # Made here, not read from a file: Reload Spectrum says so rather
        # than re-reading whatever file the path-shaped name may name.
        spectrum.made_here = True
        # A matrix cut or projection, or an operation on a spectrum that
        # has one, keeps its bins on the detector's channel scale.
        spectrum.axis = axis
        previous = active_spectrum(self.spectra)
        for s in self.spectra:
            s.active = False
        spectrum.active = True
        self.spectra.append(spectrum)
        # Appending one row rather than rebuilding every existing one:
        # this path runs once per Add/Subtract, so repeated use used to
        # pay O(N^2) widget construction. _sync_active_radios() then
        # moves the checked radio onto the new spectrum, since the loop
        # above just deactivated the one that had it.
        self._append_spectrum_row(spectrum)
        self._sync_active_radios()
        if redraw:
            self._follow_active(previous)
            self._plot_data(preserve_view=keep_view)

    def set_efficiency(self, result):
        """Remember a fitted efficiency so it can be reopened and reapplied.

        Held on the window rather than in the dialog that produced it, for
        the same reason the calibration is: the useful lifetime of a fit is
        the session, not one window.
        """
        self._efficiency = result
        self.show_efficiency_action.setEnabled(result is not None)

    def show_efficiency(self):
        """Reopen the held efficiency's results window."""
        if self._efficiency is None:
            return
        from efficiency_dialog import EfficiencyDialog

        close_previous(getattr(self, "_efficiency_dialog", None))
        errors = [0.0] * len(self._efficiency.fit.E)
        # Parentless, like the matrix panels: a widget parent makes a
        # window Win32-owned, and Windows keeps an owned window above its
        # owner -- so this would pin itself above the main window and stop
        # the main window ever being clicked to the front.
        self._efficiency_dialog = EfficiencyDialog(
            None, self._efficiency, errors, theme=self._theme,
            main_window=self,
            # Detector channels, since the calibration is a function of
            # them: a 1k matrix cut still covers 16k of them.
            channels=(int(round(self._last_channel(active_spectrum(self.spectra)))) + 1
                      if active_spectrum(self.spectra) is not None else 4096),
        )
        self._efficiency_dialog.setAttribute(
            Qt.WidgetAttribute.WA_DeleteOnClose)
        self._efficiency_dialog.show()

    def load_efficiency(self, path=None):
        """Read a saved efficiency and open a window to apply it.

        `path` skips the file dialog, which is how the tests reach this.
        Returns the window, or None if nothing was loaded.
        """
        from efficiency_io import SavedEfficiencyError, read_saved_efficiency
        from saved_efficiency_dialog import SavedEfficiencyDialog

        if path is None:
            path, _ = QFileDialog.getOpenFileName(
                self, "Load Efficiency", "",
                "Saved efficiency (*_bins.txt *_peaks.txt);;"
                "Text files (*.txt);;All files (*)")
            if not path:
                return None
        try:
            saved = read_saved_efficiency(path)
        except SavedEfficiencyError as exc:
            QMessageBox.warning(self, "Could not load efficiency", str(exc))
            return None
        close_previous(getattr(self, "_saved_efficiency_dialog", None))
        # Parentless for the same reason as the fitted-efficiency window:
        # a widget parent makes a window Win32-owned and pins it above this
        # one whatever is clicked.
        self._saved_efficiency_dialog = SavedEfficiencyDialog(
            None, saved, main_window=self)
        self._saved_efficiency_dialog.setAttribute(
            Qt.WidgetAttribute.WA_DeleteOnClose)
        self._saved_efficiency_dialog.show()
        return self._saved_efficiency_dialog

    def use_calibration(self, calibration):
        """Make `calibration` the active energy calibration.

        The same path the calibration dialog's OK takes, so a calibration
        read from a file keeps the view in place, carries open matrix panels
        along, and still triggers the warning for a quadratic that folds
        inside the loaded data.
        """
        self._apply_calibration_change(calibration, True)

    @staticmethod
    def efficiency_label(spectrum, result):
        """The name a correction of `spectrum` under `result` would take.

        A single definition because two callers need to agree on it: this
        is what the new spectrum is called, and it is also how Apply to all
        recognises that a correction already exists and skips making a
        second identical one.
        """
        return "%s [eff-corrected %s]" % (
            spectrum.path, "KRF" if result.model == "krf" else "RW")

    def can_apply_efficiency(self):
        """An efficiency correction needs an energy per bin, which only an
        active calibration provides."""
        return bool(self._calibration_active and self._calibration is not None)

    def apply_efficiency(self, spectrum, result):
        """Divide `spectrum` by `result`'s selected curve and add the answer
        as a new spectrum beside it.

        The original is untouched: a correction you cannot compare against
        the thing it corrected is much less useful, and an in-place change
        would be unrecoverable without reloading the file.
        """
        from efficiency_apply import apply_efficiency as _apply

        # The calibration is a function of the CHANNEL; the correction
        # needs an energy per BIN of this spectrum.
        # Seconds for a 16k spectrum with 10,000 Monte Carlo draws.
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            out = _apply(spectrum.data, compose(self._calibration, axis_of(spectrum)),
                         result, variance=getattr(spectrum, "variance", None),
                         variance_floor=getattr(spectrum, "variance_floor", 1.0))
        finally:
            QApplication.restoreOverrideCursor()
        self._add_combined_spectrum(
            self.efficiency_label(spectrum, result), out.counts,
            variance=out.variance, axis=axis_of(spectrum),
            # One value per channel: one count there is 1/efficiency.
            variance_floor=out.variance_floor)
        # Flagged rather than recognised by name: Apply to all skips these,
        # and a name is something the user can change.
        self.spectra[-1].efficiency_corrected = True
        # Triggered by the UNEXPECTED zeroing only. The low band goes on
        # every single correction by design, so letting it raise a modal
        # box would put one in front of the user every time they pressed
        # Apply -- and a modal with nobody to dismiss it is what hung the
        # test run that first caught this.
        if out.zeroed_nonpositive or out.zeroed_nonfinite:
            parts = []
            if out.zeroed_low:
                from efficiency_apply import ZEROED_BELOW_KEV

                parts.append(
                    "%d lay below %g keV and are zeroed whatever their "
                    "efficiency, because dividing by an efficiency "
                    "extrapolated that far below the lowest calibration "
                    "line produces counts large enough to swamp the plot"
                    % (out.zeroed_low, ZEROED_BELOW_KEV))
            if out.zeroed_nonpositive:
                parts.append("%d had a non-positive efficiency"
                             % out.zeroed_nonpositive)
            if out.zeroed_nonfinite:
                parts.append("%d a non-finite one" % out.zeroed_nonfinite)
            QMessageBox.information(
                self, "Efficiency applied",
                "%d of %d bins were zeroed: %s. A non-positive or non-finite "
                "efficiency means the curve was evaluated outside the range "
                "it was fitted over."
                % (out.zeroed, len(spectrum.data), "; ".join(parts)))

    def _open_save_spectrum_dialog(self):
        active = active_spectrum(self.spectra)
        if active is None:
            return
        path, chosen_filter = QFileDialog.getSaveFileName(
            self, "Save Spectrum", os.path.dirname(active.path),
            "SPE files (*.spe);;SPK files (*.spk);;Text files (*.txt);;All files (*)",
        )
        if not path:
            return
        self._write_spectrum(active, path, chosen_filter)

    def _write_spectrum(self, spectrum, path, chosen_filter):
        lower = path.lower()
        if not lower.endswith((".spe", ".spk", ".txt")):
            # QFileDialog.getSaveFileName() has no setDefaultSuffix
            # equivalent, and unlike the native Windows/macOS Save dialogs,
            # Qt's own cross-platform dialog -- what Linux gets without
            # native GTK auto-suffixing -- does not append the chosen
            # filter's extension to a bare filename on its own. Left alone,
            # that file would stay extension-less on disk, and
            # _try_load_spectrum dispatches purely by extension, so
            # reloading it later would silently fall through to the
            # plain-text histogram loader regardless of the binary format
            # actually written. Append the extension implied by the chosen
            # filter so the file is always loadable again afterward.
            #
            # "All files (*)" (and any other unrecognized filter string)
            # falls back to .spe rather than .txt: SPE is both the
            # first-listed filter in _open_save_spectrum_dialog's filter
            # string and -- since getSaveFileName is never given a
            # selectedFilter there -- the dialog's actual pre-selected
            # default, so it's the more consistent "no clearly chosen
            # format" default than an arbitrary second special case.
            if chosen_filter.startswith("SPK"):
                path += ".spk"
            elif chosen_filter.startswith("Text"):
                path += ".txt"
            else:
                path += ".spe"
            lower = path.lower()
        # By this point `lower` always ends in one of the three recognized
        # extensions (either it already did, or the block above just
        # appended one), so the writer is fully determined by the
        # extension alone -- a path with a recognized-but-mismatched
        # extension (e.g. "out.spe" saved with the SPK filter selected)
        # deliberately keeps its own extension's writer and filename
        # rather than being forced to match the chosen filter.
        if lower.endswith(".spe"):
            writer = save_spe
        elif lower.endswith(".spk"):
            writer = save_spk
        else:
            writer = save_histogram
        try:
            # Complete or not at all: a full disk no longer destroys the
            # file being replaced (7.5.0).
            write_atomically(path, lambda tmp: writer(tmp, spectrum.data))
        except OSError as exc:
            QMessageBox.warning(self, "Save Spectrum", f"Could not save: {exc}")
            return
        except ValueError as exc:
            QMessageBox.warning(
                self, "Save Spectrum",
                f"Could not save in this format: {exc}\n\n"
                "Try a different format (e.g. Text), or Multiply by a smaller factor first.",
            )
            return
        lost = []
        if spectrum.variance is not None:
            # A derived spectrum (matrix cut, Add/Subtract, Multiply result)
            # carries a propagated per-channel variance that no spectrum
            # file format can hold -- the save quietly kept only the counts,
            # and reloading the file will re-assume Poisson uncertainties
            # read off them. That silent downgrade is exactly what the
            # variance propagation exists to prevent, so say it happened
            # rather than let a later analysis trust the wrong error bars.
            lost.append(
                "Saved counts only. This spectrum carries propagated "
                "uncertainties (it is a derived spectrum), and no spectrum "
                "file format stores them -- reloading the saved file will "
                "assume Poisson uncertainties from the counts instead, "
                "which are not the ones this spectrum carries now."
            )
        # Nor can any of the formats hold the channel axis of a rebinned
        # spectrum, a matrix cut or a ROOT histogram: a x4 spectrum at
        # 0.5 keV/channel came back with its 4000.75 keV line at 1000 keV
        # and nothing said (final review of 7.4.3).
        scale_lost = _scale_not_saved_text(axis_of(spectrum))
        if scale_lost is not None:
            lost.append(scale_lost)
        if lost:
            QMessageBox.information(self, "Save Spectrum", "\n\n".join(lost))

    def _on_theme_toggled(self, checked):
        theme = "dark" if checked else "light"
        self._apply_theme(theme)
        self.settings.set_theme(theme)
        if hasattr(self, "spectrum_list"):
            self._update_spectrum_list()
        if self.spectra:
            self._plot_data(preserve_view=True)
        else:
            self.canvas.draw()

    def _open_file_dialog(self):
        # A .root file is offered too (in "All files" and its own filter):
        # a CoMPASS list-mode file opened here starts Sort List-Mode γγ
        # Data with it, and a histogram file goes to the ROOT object dialog,
        # rather than either being read as a text histogram and refused.
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Open Histogram",
            self.settings.last_folder(),
            SPECTRUM_FILTER.replace(
                ";;All files (*)",
                ";;ROOT files, incl. CoMPASS list-mode data (*.root);;All files (*)"),
        )
        if paths:
            self._load_files(paths)

    def _open_matrix_dialog(self):
        """File > Open Matrix...: pick a file, then read it on a worker.
        Returns the reading's dialog_utils.Flow (its value: the new
        MatrixPanel, or None), or None when no file was picked. The panel
        opens from the job's finished (7.1.1), not before this returns."""
        from dialog_utils import start_flow

        path, _ = QFileDialog.getOpenFileName(
            self, "Open Matrix", self.settings.last_folder(),
            "Matrix files (*.mtx *.json);;TV matrix (*.mtx);;"
            "JSON matrix, CoMPASS or SpectraTools (*.json);;All files (*)"
        )
        if not path:
            return None
        return start_flow(self._open_matrix_flow(path), error_parent=self,
                          error_title="Open Matrix")

    def _open_matrix_flow(self, path):
        from dialog_utils import ANOTHER_JOB_RUNNING

        matrix, error, axes, variance, meta = yield from self._load_matrix_with_progress(
            path, with_variance=True)
        if error is None and matrix is None:
            # Never hand MatrixPanel matrix=None from here: it would
            # decode the file again, on the GUI thread, as a .mtx.
            error = f"{os.path.basename(path)} could not be read as a matrix."
        if error == ANOTHER_JOB_RUNNING:
            return None         # refused, and already said so (dialog_utils.Job)
        if self._closed:
            # This window was closed while the file was read (quitting
            # abandons Open Matrix): open nothing, or the new panel
            # would keep the application running with no main window.
            return None
        if error is not None:
            QMessageBox.warning(self, "Could not open matrix", error)
            return None
        # A SpectraTools JSON's variance (7.0.1) goes with the matrix;
        # without one (.mtx, CoMPASS, 7.0.0) the call is as before. So
        # does whether its sort skipped the gain match (Symmetrize...
        # refuses such a matrix).
        extra = {} if variance is None else {"variance": variance}
        if gain_skipped_in(meta):
            extra["gain_skipped"] = True
        panel = self._open_matrix_panel(path, matrix=matrix, axes=axes, **extra)
        self.settings.set_last_folder(os.path.dirname(path))
        return panel

    def fitted_peak_choices(self):
        """(label, channel, channel_err, fwhm, area, area_err) for every
        committed peak on the active spectrum, in Fit Results order --
        context peaks (PeakResult.context) left out, numbering unchanged.

        The uncertainty travels with the channel so the calibration can be
        weighted by it -- an unweighted fit lets a barely-visible line pull
        exactly as hard as the strongest peak in the spectrum, and the two
        routinely differ in precision by an order of magnitude.

        FWHM rides along so a restored assignment can be matched back to
        the peak it came from after a refit nudges the centroid (see
        energy_assignments.restore). Area is peak.area -- the NET,
        background-subtracted value, not full_area -- because the
        calibration plot hands these to CalEnEff, which divides counts by
        intensity to get efficiency; a gross area would fold the
        background into that curve.

        The area's uncertainty is the one an efficiency point carries,
        not quite the fit's own: widened by sqrt(chi2/ndf) where the fit
        describes its peak worse than counting statistics allow (see
        caleneff_export.efficiency_area_error). Nothing here uses it but
        the calibration plot and the CalEnEff export; Fit Results keeps
        showing the fit's own.

        Always in CHANNELS, even when a calibration is already active: the
        user is assigning energies in order to determine the calibration,
        so offering them positions that a previous calibration already
        converted would be circular.
        """
        from caleneff_export import efficiency_area_error

        active = active_spectrum(self.spectra)
        if active is None:
            return []
        # In detector CHANNELS, not bins: the calibration this feeds is a
        # function of the channel, so one made on a 1k matrix cut must be
        # the same calibration as one made on the 16k spectrum.
        axis = axis_of(active)
        choices = []
        for fit_index, result in enumerate(active.fits, start=1):
            # active.fits holds integration results alongside fits, and an
            # IntegrationResult has no peaks at all -- it reports a region's
            # gross/background/net totals, not fitted centroids. The index
            # still advances over them so the numbering here matches what
            # the Fit Results panel shows.
            for peak_index, peak in enumerate(getattr(result, "peaks", []) or [], start=1):
                # A context peak (a neighbour the refit fitted only so the
                # line beside it is not biased) is never an efficiency
                # point or a calibration point, so it is not offered here
                # -- the same rule as caleneff_export.committed_peaks. It
                # still counts in peak_index, so labels match Fit Results.
                if getattr(peak, "context", False):
                    continue
                choices.append(
                    (f"Fit {fit_index}, peak {peak_index}",
                     to_channel(axis, peak.position),
                     width_to_channel(axis, peak.position_err),
                     width_to_channel(axis, peak.fwhm), peak.area,
                     efficiency_area_error(peak.area_err,
                                           getattr(result, "reduced_chi2", None)))
                )
        return choices

    def _open_calibrate_from_peaks_dialog(self):
        choices = self.fitted_peak_choices()
        if not choices:
            return
        # Fetched once and reused below: _apply_calibration_change does not
        # touch which spectrum is active, so a second lookup after it would
        # only ever repeat this same answer.
        active = active_spectrum(self.spectra)
        self._assign_energies(
            active, choices, active.energy_assignments if active else None
        )

    def _assign_energies(self, active, choices, assignments, status=None,
                         show_plot=True):
        """Open the Calibrate from Fitted Peaks dialog on `choices`,
        prefilled from `assignments`, and apply what comes back. Returns
        the applied Calibration, or None if the dialog was cancelled.

        Shared by the manual entry point and the automatic one, which
        differ only in where the assignments come from -- the dialog, its
        live plot, the ticks and the stored record are the same either
        way. `status` is a first line for the dialog's status label; the
        automatic run puts its summary there. `show_plot=False` lets the
        automatic run open the plot itself, on the refit that follows.
        """
        from energy_assign_dialog import EnergyAssignDialog

        # Parentless, with the main window passed explicitly instead: a
        # widget parent would make this dialog Win32-owned by the main
        # window, and activating an owned window drags its owner up the Z
        # order, dropping the calibration plot behind the main window.
        dialog = EnergyAssignDialog(
            None, choices, main_window=self,
            quadratic=(self._calibration is not None
                       and self._calibration.kind == "quadratic"),
            settings=self.settings,
            assignments=assignments,
            # Enables the live preview, which needs the channel range to
            # draw over and a name to offer its export under.
            max_channel=(self._last_channel(active) if active is not None else None),
            export_default_path=(
                self._caleneff_default_path(active) if active is not None else None
            ),
        )
        if status:
            dialog.status.setText(status)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return None
        calibration = dialog.result_calibration
        self._apply_calibration_change(calibration, True)
        if show_plot:
            # By hand only: the automatic run says its own result.
            count = len(dialog.fit_assignments()[0])
            self.fit_controller._show_status_message(
                f"Calibrated from {count} peaks, worst residual "
                f"{dialog.worst_residual:.3g} keV.", 10000)
        if active is not None:
            self._store_energy_assignments(active, dialog)
            if show_plot:
                self._show_calibration_plot(
                    active, calibration, dialog.export_points(),
                    dialog.source_lines, dialog.excluded_energies(),
                )
        return calibration

    def _open_auto_calibrate_dialog(self):
        """Find, fit and identify the peaks of the active spectrum, then
        hand the result to the ordinary Calibrate from Fitted Peaks dialog
        for review -- prefilled when the identification was confident,
        blank with the reason on show when it was not."""
        from auto_calibrate_dialog import AutoCalibrateDialog

        active = active_spectrum(self.spectra)
        if active is None:
            return
        remembered = active.energy_assignments
        dialog = AutoCalibrateDialog(
            self, active.data, settings=self.settings,
            # None for a spectrum read from a file; set for a matrix cut
            # or an Add/Subtract result, exactly as run_fit passes it.
            variance=getattr(active, "variance", None),
            variance_floor=getattr(active, "variance_floor", 1.0),
            # The source already chosen for this spectrum, if any, so it
            # need not be picked twice.
            source_path=remembered.source_path if remembered is not None else None,
        )
        if dialog.exec() != QDialog.DialogCode.Accepted:
            release(dialog)
            return
        outcome = dialog.outcome
        release(dialog)
        existing = len(active.fits)
        # Appended, never replacing: whatever was fitted by hand stays, and
        # the automatic fits join it in Fit Results. Committed through the
        # same path as the Fit button, so each is logged and drawn exactly
        # as a hand fit would be.
        stamp = datetime.now().isoformat(timespec="seconds")
        for result in outcome.results:
            result.timestamp = stamp
            # NOT logged yet. If the review is accepted, every one of
            # these is replaced by a refit of the same peak, and logging
            # both would put two records of each line in the spectrum's
            # `_fits.jsonl` -- the same double count the in-memory list
            # goes to some trouble to avoid, in the file the HowTo tells
            # people to process with other tools. Logged below, once it
            # is known which pass the user is keeping.
            self.fit_controller._commit_result(active, result, log=False)
        self._plot_data(preserve_view=True)
        summary = outcome.summary(existing, dialog.source_name())
        self.fit_controller._show_status_message(summary, 10000)
        # Stored now rather than only on OK, so cancelling the review does
        # not throw the identifications away -- running again would append
        # a second copy of every fit. A refused match stores the source
        # alone, which is still worth remembering. Points the efficiency
        # test doubts open UNTICKED: assigned and visible, hollow on the
        # plot, but out of the fit until the user says otherwise.
        # But a refusal never replaces energies already assigned (7.5.0):
        # the fits they belong to are still there.
        refused = not outcome.pairs and remembered is not None and remembered.pairs
        active.energy_assignments = EnergyAssignments(
            source_path=dialog.source_path(),
            pairs=(remembered.pairs if refused
                   else _pairs_in_channels(outcome.pairs, axis_of(active))),
            excluded=remembered.excluded if refused else outcome.suspect_energies,
        )
        calibration = self._assign_energies(
            active, self.fitted_peak_choices(), active.energy_assignments,
            status=summary, show_plot=False,
        )
        if calibration is None or dialog.source_lines is None:
            # No refit is coming, so these fits are the ones being kept.
            for result in outcome.results:
                self.fit_controller.append_auto_log(active, result)
            return
        self._refit_for_caleneff(active, dialog, outcome, calibration)

    def _refit_for_caleneff(self, active, dialog, outcome, calibration):
        """With the calibration applied, fit every source line that is
        visibly present, one at a time, and make THOSE the fits on the
        spectrum -- the input CalEnEff needs is one clean area per line
        of the source.

        The fits from the identification pass are replaced, not kept
        beside the new ones: they were the same peaks, and a spectrum
        carrying two fits of every line would export every efficiency
        point twice. Fits made by hand before the run are untouched.

        A point the user unticked in the review is left out of this pass
        as well. Unticking here means the area does not belong on the
        efficiency curve, and the whole purpose of the refit is to
        measure areas for that curve.
        """
        import auto_calibrate

        remembered = active.energy_assignments
        unticked = tuple(remembered.excluded) if remembered is not None else ()
        axis = axis_of(active)
        # The refit works in this spectrum's bins, so it is handed the
        # calibration as a function of the bin.
        refit = auto_calibrate.refit_source_lines(
            channel_indices(len(active.data)), active.data, dialog.source_lines,
            compose(calibration, axis), sensitivity=dialog.sensitivity.value(),
            variance=getattr(active, "variance", None), excluded=unticked,
            variance_floor=getattr(active, "variance_floor", 1.0),
            # The search Run made, reused when the counts are still the
            # ones it was made from (the cache is keyed on their content).
            candidates=getattr(dialog, "candidate_cache", None),
        )
        superseded = {id(result) for result in outcome.results}
        active.fits[:] = [f for f in active.fits if id(f) not in superseded]
        stamp = datetime.now().isoformat(timespec="seconds")
        for result in refit.results:
            result.timestamp = stamp
            self.fit_controller._commit_result(active, result)
        self.fit_controller.update_results_list()
        self._plot_data(preserve_view=True)
        active.energy_assignments = EnergyAssignments(
            source_path=dialog.source_path(),
            pairs=_pairs_in_channels(refit.pairs, axis),
            # Kept though none of these lines is now on the spectrum:
            # the user's decision outlives the fits it was made about.
            excluded=unticked,
        )
        # Each line's share of its peak, with the uncertainty an efficiency
        # point carries -- not simply peaks[0]'s area and error, which
        # would hand a blended neighbour's counts to the line and claim the
        # precision of a fit that describes its peak badly. Every peak on
        # the spectrum goes in, named or not, exactly as Calibrate from
        # Fitted Peaks passes them, so reopening that dialog shows these
        # same points.
        from caleneff_export import committed_peaks, share_blended_areas

        peaks, energies = committed_peaks(
            active.fits,
            {id(result.peaks[0]): energy
             for result, (_channel, energy) in zip(refit.results, refit.pairs)})
        points = share_blended_areas(
            _peaks_in_channels(peaks, axis), energies, dialog.source_lines, calibration)
        self._show_calibration_plot(active, calibration, points, dialog.source_lines, ())
        self.fit_controller._show_status_message(refit.summary(dialog.source_name()), 10000)

    def _store_energy_assignments(self, spectrum, dialog):
        """Remember what the dialog was told, so a refit does not throw it
        away.

        Derived from the table's live contents rather than from the Clear
        button's flag: Clear followed by fresh energies is the ordinary way
        to start over, and a flag that only ever latches True would erase
        exactly the assignments the user had just retyped.
        """
        channels, energies, _errors = dialog.assignments()
        if not channels:
            spectrum.energy_assignments = None
            return
        spectrum.energy_assignments = EnergyAssignments(
            source_path=dialog.source_path(),
            pairs=tuple(zip(channels, energies)),
            # Which points the user left out of the fit is part of what
            # they told the dialog, so it is stored with the energies
            # rather than being rediscovered after every refit.
            excluded=dialog.excluded_energies(),
        )

    def _caleneff_default_path(self, spectrum):
        """Filename the CalEnEff export is offered under, derived from
        the spectrum's own name. Shared by the live preview and the
        window opened on OK so the two never propose different files
        for the same spectrum."""
        source = spectrum.path.split("::", 1)[0]
        stem = os.path.splitext(os.path.basename(source))[0]
        return os.path.join(os.path.dirname(source), f"{stem}_En_Area.txt")

    def _show_calibration_plot(self, spectrum, calibration, points, source_lines,
                               excluded):
        """The coefficients alone look equally plausible whether or not
        a line was misidentified; the plot's residual strip is where
        that shows."""
        default_path = self._caleneff_default_path(spectrum)
        # Qt keeps a parented dialog alive after the attribute is rebound,
        # so without this a second calibration leaves the first window on
        # screen showing different coefficients and offering to export to
        # the same filename.
        # ...and the user may have closed it already, which destroys the
        # C++ object out from under the attribute. See dialog_utils.
        close_previous(getattr(self, "_calibration_plot", None))
        # Parentless for the same reason as the efficiency window above.
        self._calibration_plot = CalibrationPlotDialog(
            None, calibration, points, source_lines,
            self._last_channel(spectrum), default_path, excluded=excluded,
            main_window=self,
        )
        self._calibration_plot.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self._calibration_plot.show()

    def _save_fits_dialog(self):
        active = active_spectrum(self.spectra)
        if active is None or not fit_persist.savable(active.fits):
            return
        stem = os.path.splitext(os.path.basename(active.path.split("::", 1)[0]))[0]
        directory = os.path.dirname(active.path.split("::", 1)[0])
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Fits", os.path.join(directory, f"{stem}_fits.json"),
            "Fit files (*.json);;All files (*)",
        )
        if not path:
            return
        saved = fit_persist.savable(active.fits)
        try:
            fit_persist.save(path, active.fits, active.path, axis=axis_of(active))
        except OSError as exc:
            QMessageBox.warning(self, "Could not save fits", str(exc))
            return
        skipped = len(active.fits) - len(saved)
        message = f"Saved {len(saved)} fit(s)."
        if skipped:
            # Said out loud rather than left for the user to discover on
            # reload: integrations are visible in the same panel, so
            # "Saved 2 fits" when the panel shows 5 rows needs explaining.
            message += f" {skipped} integration result(s) were not saved."
        self.fit_controller._show_status_message(message, 5000)

    def _load_fits_dialog(self):
        active = active_spectrum(self.spectra)
        if active is None:
            return
        directory = os.path.dirname(active.path.split("::", 1)[0])
        path, _ = QFileDialog.getOpenFileName(
            self, "Load Fits", directory, "Fit files (*.json);;All files (*)"
        )
        if not path:
            return
        try:
            results, saved_spectrum, saved_axis = fit_persist.load(path, with_axis=True)
        except fit_persist.FitFileError as exc:
            QMessageBox.warning(self, "Could not load fits", str(exc))
            return
        if not results:
            QMessageBox.warning(self, "Could not load fits", "That file holds no fits.")
            return

        # Loading fits saved against a DIFFERENT spectrum is allowed --
        # comparing one run's fits against another's is a real thing to
        # want -- but it is worth saying out loud, because the marks will
        # land wherever those channel numbers fall in this spectrum.
        note = ""
        if saved_spectrum and saved_spectrum != active.path:
            note = (
                f"\n\nThese fits were saved against:\n{saved_spectrum}\n"
                f"and will be applied to:\n{active.path}"
            )

        # Fits saved on a spectrum binned differently (a 1k matrix cut
        # against a 16k spectrum) are stored in THAT spectrum's bins. Their
        # marks are carried onto this one's bins through the detector
        # channel scale, and they can only be re-run: their fitted values
        # are counts per bin of the old binning.
        binned_differently = not same_axis(saved_axis, axis_of(active))
        if binned_differently:
            results = [fit_marks_onto_axis(r, saved_axis, axis_of(active)) for r in results]
            choice = QMessageBox.question(
                self, "Load Fits",
                f"Load {len(results)} fit(s)?\n\n"
                "They were saved on a spectrum binned differently from this one, "
                "so their saved values do not apply here. Their marks will be "
                "placed on the same detector channels and each fit re-run on "
                "this spectrum." + note,
                QMessageBox.StandardButton.Ok | QMessageBox.StandardButton.Cancel,
            )
            if choice == QMessageBox.StandardButton.Cancel:
                return
            choice = QMessageBox.StandardButton.No
        else:
            choice = QMessageBox.question(
                self, "Load Fits",
                f"Load {len(results)} fit(s)?\n\n"
                "Yes  - restore the saved results exactly as they were\n"
                "No   - re-run each fit from its saved marks using the current "
                "fitting code" + note,
                QMessageBox.StandardButton.Yes
                | QMessageBox.StandardButton.No
                | QMessageBox.StandardButton.Cancel,
            )
        if choice == QMessageBox.StandardButton.Cancel:
            return

        if choice == QMessageBox.StandardButton.Yes:
            loaded = results
            failures = []
        else:
            loaded, failures = [], []
            x = channel_indices(len(active.data))
            for index, result in enumerate(results, start=1):
                try:
                    refitted = fit_persist.refit(
                        result, x, active.data, getattr(active, "variance", None),
                        variance_floor=getattr(active, "variance_floor", 1.0),
                    )
                except FitError as exc:
                    failures.append(f"Fit {index}: {exc}")
                    continue
                refitted.timestamp = datetime.now().isoformat(timespec="seconds")
                loaded.append(refitted)

        active.fits.extend(loaded)
        self.fit_controller.update_results_list()
        self._plot_data(preserve_view=True)
        self.fit_controller._show_status_message(
            f"Loaded {len(loaded)} fit(s)"
            + (f"; {len(failures)} could not be refitted." if failures else "."),
            6000,
        )
        if failures:
            QMessageBox.warning(self, "Some fits could not be refitted", "\n".join(failures))

    def _calibration_default_path(self):
        active = active_spectrum(self.spectra)
        return self._calibration_path_for(active.path) if active is not None else ""

    def _reload_active_spectrum(self):
        """Re-read the active spectrum's file in place, keeping its
        calibration, fits and marks.

        For watching an acquisition that is still counting: the file on
        disk grows, and this picks up the new counts without losing the
        analysis set up around them. Manual rather than polled -- a timer
        would redraw under the user's hands mid-measurement, and
        file-watching behaves differently on Windows and Linux.
        """
        active = active_spectrum(self.spectra)
        if active is None:
            return

        if getattr(active, "made_here", False):
            # Its name is path-shaped (in the folder of what it came from,
            # so fits auto-log there), but nothing was ever read from that
            # path; a same-named file there, if any, is not this spectrum.
            QMessageBox.information(
                self, "Reload Spectrum",
                f"{os.path.basename(active.path)} was made in SpectraTools "
                f"(a sum or difference, a matrix cut or projection, an "
                f"efficiency-corrected copy or sorted singles), not read from "
                f"a file, so there is no file to reload it from.",
            )
            return

        path = active.path
        object_path = None
        if "::" in path:
            # A ROOT spectrum is one object inside a file; both halves are
            # needed to find it again.
            path, object_path = path.split("::", 1)

        if not os.path.exists(path):
            QMessageBox.warning(
                self, "Could not reload",
                f"{os.path.basename(path)} is no longer on disk.",
            )
            return

        previous_length = len(active.data)
        previous_axis = axis_of(active)
        notes = []
        try:
            if object_path is not None:
                from root_io import RootError, list_objects, load_spectrum
                try:
                    # The cycle suffix is not in the displayed path, so the
                    # object is matched on its stem.
                    key = next(
                        k for k, _cls, kind in list_objects(path)
                        if kind == "spectrum" and k.split(";")[0] == object_path
                    )
                except StopIteration:
                    raise RootError(f"{object_path!r} is no longer in the file")
                data, axis = load_spectrum(path, key)
                variance = None
            else:
                spectrum, error, _calibration = self._try_load_spectrum(path, notes)
                if error:
                    QMessageBox.warning(self, "Could not reload", error)
                    return
                data = spectrum.data
                variance = spectrum.variance
                axis = axis_of(spectrum)
                # _try_load_spectrum allocates a colour for the throwaway
                # spectrum it builds; hand it back so reloading repeatedly
                # does not walk the palette.
                self._next_color_index -= 1
        except Exception as exc:
            QMessageBox.warning(self, "Could not reload", f"{os.path.basename(path)}: {exc}")
            return

        # Aligned, multiplied or normalized here: the counts read back are not
        # the ones the fits were made on, whose positions or areas would go on
        # as if they were (7.5.0). Only an operation sets these two.
        changed_here = (active.variance is not None and variance is None) or bool(
            np.any(np.asarray(getattr(active, "variance_floor", 1.0)) != 1.0))
        active.data = data
        # What the file says, not what an operation left behind: an
        # aligned, multiplied or normalized spectrum carries a propagated
        # variance for its OLD counts, which would otherwise weight fits
        # of the fresh ones.
        active.variance = variance
        # And the floor of the file's raw counts, not a Multiply's.
        active.variance_floor = 1.0
        # And the file's channel axis: a Rebin widened it (7.4.3 gives
        # every rebinned spectrum one), and the file's counts are not
        # rebinned.
        active.axis = axis
        # A spectrum that changed length invalidates anything anchored to a
        # channel number: the marks and fits describe positions that may no
        # longer mean the same thing. Dropping them silently would be worse
        # than saying so -- the user would keep reading fits that no longer
        # match the data under them.
        length_changed = len(data) != previous_length
        axis_changed = not same_axis(axis, previous_axis)
        if length_changed or axis_changed or changed_here:
            active.fits.clear()
            self.fit_controller.reset_marks()
            self.fit_controller.update_results_list()
            changes = []
            if length_changed:
                changes.append(f"channel count changed {previous_length} -> {len(data)}")
            if axis_changed:
                changes.append("the channel axis changed")
            if changed_here and not changes:
                changes.append("the counts changed in SpectraTools are the file's again")
            self.fit_controller._show_status_message(
                f"Reloaded: {' and '.join(changes)}, "
                "so fits and marks were cleared." + "".join(f" {n}." for n in notes), 8000,
            )
        elif notes:
            self._show_load_notes(notes, prefix="Reloaded from disk. ")
        else:
            self.fit_controller._show_status_message("Reloaded from disk.", 4000)
        self._plot_data(preserve_view=True)

    def _open_root_dialog(self):
        """Open a ROOT file: pick the file, then pick what to take out of
        it. Spectra join the spectrum list; a matrix opens its own panel."""
        path, _ = QFileDialog.getOpenFileName(
            self, "Open ROOT File", self.settings.last_folder(),
            "ROOT files (*.root);;All files (*)",
        )
        if path:
            self._open_root_path(path)

    def _open_root_path(self, path):
        """The ROOT object dialog for `path`; or, for a CoMPASS list-mode
        file (events in a TTree, no histograms), the offer to sort it."""
        from root_dialog import RootObjectDialog
        from root_io import RootError, list_objects

        try:
            objects = list_objects(path)
        except RootError as exc:
            QMessageBox.warning(self, "Could not open ROOT file", str(exc))
            return
        if not objects:
            if self._offer_listmode_operation(path):
                return
            QMessageBox.warning(
                self, "Could not open ROOT file",
                f"{os.path.basename(path)} contains no 1D or 2D histograms.",
            )
            return

        dialog = RootObjectDialog(self, path, objects)
        accepted = dialog.exec() == QDialog.DialogCode.Accepted
        release(dialog)
        if not accepted:
            return
        self.settings.set_last_folder(os.path.dirname(path))
        if dialog.result_matrix is not None:
            self._open_root_matrix(path, dialog.result_matrix)
        elif dialog.result_spectra:
            self._load_root_spectra(path, dialog.result_spectra)

    def _load_root_spectra(self, path, object_paths):
        """Loads the chosen 1D histograms as spectra.

        Deliberately mirrors _load_files' sequencing rather than reusing
        it: _load_files is keyed on a file path per spectrum, and here one
        file yields several. A ROOT axis no longer becomes an energy
        calibration: it is kept per spectrum as its channel axis (see
        channel_axis), so nothing here touches the shared calibration.
        """
        from root_io import RootError, load_spectrum

        keep_view = self._has_visible_spectrum()
        failures = []
        added = []
        already = []
        for object_path in object_paths:
            display = f"{path}::{object_path.split(';')[0]}"
            if any(s.path == display for s in self.spectra):
                already.append(display)
                continue
            try:
                data, axis = load_spectrum(path, object_path)
            except RootError as exc:
                failures.append(f"{object_path}: {exc}")
                continue
            color_index = self._next_color_index
            self._next_color_index += 1
            spectrum = LoadedSpectrum(display, data, next_color(color_index, self._theme))
            spectrum.color_index = color_index
            # The histogram's own axis, kept as its channel axis -- the way
            # ROOT and HDTV show it -- rather than turned into an energy
            # calibration: a ROOT axis says where a bin sits, not what
            # energy it holds.
            spectrum.axis = axis
            if not self.spectra:
                spectrum.active = True
            self.spectra.append(spectrum)
            added.append(spectrum)

        if added:
            self.settings.add_recent_file(path)
            self._update_recent_menu()
            for spectrum in added:
                self._append_spectrum_row(spectrum)
            self._sync_active_radios()
            self._plot_data(preserve_view=keep_view)
        self._say_already_open(already)
        if failures:
            QMessageBox.warning(
                self, "Could not open ROOT file", "\n".join(failures)
            )

    def _say_already_open(self, paths):
        """A file opened again is not read again; say so (7.5.0)."""
        if paths:
            names = _capped([os.path.basename(p) for p in paths], ", ")
            self.fit_controller._show_status_message(
                f"Already open: {names}. Reload Spectrum (F5) re-reads the "
                f"active one from disk.", 8000)

    def _offer_listmode_operation(self, path):
        """If `path` is a CoMPASS list-mode file, offer to sort it and
        return True (whatever the answer); False for any other file."""
        import listmode_io

        if not listmode_io.is_listmode_file(path):
            return False
        answer = QMessageBox.question(
            self, "List-mode data",
            f"{os.path.basename(path)} is a CoMPASS list-mode file: it holds "
            f"events, not histograms, so there is no spectrum to open.\n\n"
            f"Sort it into singles and a random-subtracted γγ matrix "
            f"(Operations > Sort List-Mode γγ Data...)?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.Yes,
        )
        if answer == QMessageBox.StandardButton.Yes:
            self.settings.set_last_folder(os.path.dirname(path))
            self._open_listmode_operation(open_path=path)
        return True

    def _open_listmode_operation(self, open_path=None, open_paths=None):
        """Operations > Sort List-Mode γγ Data...: run the five steps, with
        `open_path` (or several files, `open_paths`) already opened in
        step 1 when given (File > Open of SData files). Returns the
        operation's dialog_utils.Flow (7.1.1: it runs on after this
        returns; its value is the finished session, or None), or None
        when it was not started.

        The hand-offs: singles join the spectrum list as ordinary
        spectra, and the result opens in a Matrix panel. Both read the
        session (its run, its written files) to give what they add a
        path-shaped name in the run's folder, like every other derived
        spectrum here, so auto-logged fits land beside the run.
        """
        from listmode_operation import TITLE, run_listmode_operation
        from listmode_session import ListModeSession, active_step

        # The main window stays usable during a sort (7.0.3), so its menu
        # and File > Open can ask for a second one while the first is on
        # screen: bring that one forward instead of nesting another.
        if self._listmode_running:
            step = active_step()
            if step is not None and step.isVisible():
                step.showNormal()
                step.raise_()
                step.activateWindow()
            QMessageBox.information(
                self, TITLE, "A list-mode sort is already open. Finish or "
                "cancel it before starting another.")
            return None
        # Nor while another window's job runs (a matrix panel's Rebin...,
        # 7.1.0). Until 7.1.1 the sort's steps would have waited inside
        # that job's local loop and held its result back; nothing waits in
        # a local loop now, but step 1 reads the files it is opened with
        # at once (a job of its own), which would only be refused.
        from dialog_utils import refuse_if_busy
        if refuse_if_busy(self, TITLE):
            return None
        session = ListModeSession()
        # What tagged sends added (the gain-matched singles, 7.0.1), shared
        # by every session of this window: the tag names the run and the
        # channels, not the session, so a second sort of the same run
        # replaces the first one's spectra instead of adding "(2)" copies.
        sent = self._listmode_sent
        session.send_spectra = (
            lambda spectra, replace=None, note=None: self._add_listmode_spectra(
                spectra, session, replace=replace, sent=sent, note=note))
        session.open_matrix = (
            lambda name, matrix, axes, variance=None: self._open_listmode_matrix(
                name, matrix, axes, session, variance=variance))
        self._listmode_running = True

        def ended(_flow):
            # However the flow ends: Finish, Cancel, an error, or its step
            # closed by closeEvent (7.1.1: it ends after this returns).
            self._listmode_running = False

        try:
            first = open_path or (open_paths[0] if open_paths else None)
            flow = run_listmode_operation(
                self, initial_path=first or self.settings.last_folder(),
                open_path=open_path, open_paths=open_paths, session=session,
                on_done=ended)
        except Exception as exc:  # a slot must never swallow it
            self._listmode_running = False
            QMessageBox.critical(self, TITLE, f"{type(exc).__name__}: {exc}")
            return None
        return flow

    @staticmethod
    def _listmode_output_path(name, session, ext):
        """A path-shaped name for something the list-mode operation hands
        over: `name` made file-safe, in the run's folder (where step 5
        writes by default), with `ext` last -- fit_export.auto_log_path
        splits on the last dot of the basename."""
        import re

        from listmode_output_dialog import default_folder

        safe = name.replace(" (×", "_x").replace("×", "x")
        safe = re.sub(r'[<>:"/\\|?*()\s]+', "_", safe).strip("_") or "listmode"
        folder = (os.path.dirname(session.written[0]) if session.written
                  else str(default_folder(session)))
        return os.path.join(folder, safe + ext)

    def _add_listmode_spectra(self, spectra, session, replace=None, sent=None,
                              note=None):
        """The singles of step 2 (and, from 7.0.1, the gain-matched singles
        of steps 3 and 5), as ordinary spectra: (name, counts) each, or
        (name, counts, ChannelAxis) when step 5 rebinned the matrix by one
        factor for X and Y and the summed singles follow it (7.4.1).
        Counts, so no variance is attached (Poisson is right -- a
        gain-matched count is still one count, moved), and one bin per
        ADC channel unless an axis says otherwise.

        `replace` is a send's tag (listmode_output_dialog.gain_matched_tag:
        the kind, the run, the channels, the number of files); the spectra
        an earlier send with the same tag added -- in this sort session or
        an earlier one, recorded in `sent` -- are removed first, so going
        Back and changing the gain, or sorting the same run again, leaves
        one set, not two. Only those very spectrum objects are removed:
        any the user has already closed are left aside, and nothing else
        is touched -- not a file the user loaded under the same name, nor
        the untagged sends (step 2's Send to main window, step 5's Send
        summed singles). `note` goes to the status bar (what the gain map
        dropped).

        A send that arrives while a modal dialog is open waits until none
        is, then is applied -- sends in the order they came (7.1.2). Since
        7.1.1 a sort's jobs hand on from their finished signal in
        whatever event loop runs, a dialog's included, so the gain-matched
        singles sent on leaving step 3 could replace the previous ones
        under an open Add/Subtract or Multiply dialog: that dialog keeps
        the list it was opened with, and a user who chose the singles got
        a result from the ones just replaced while the list already showed
        the new ones under the same name. Waiting keeps every dialog
        working on the list as it stands. Windows' native file picker
        counts too (measured: activeModalWidget() is its QFileDialog)."""
        self._pending_listmode_sends.append((spectra, session, replace, sent, note))
        self._apply_pending_listmode_sends()

    def _apply_pending_listmode_sends(self, from_timer=False):
        """Apply the waiting list-mode sends, oldest first, unless a modal
        dialog is open -- then look again shortly (_add_listmode_spectra).
        A window that has been closed applies nothing. Applied at once, a
        send's error reaches its caller as before (the sort reports it);
        applied later `from_timer`, there is no caller, so it is shown
        here -- an exception leaving a timer slot reaches only stderr,
        which a --windowed build does not have."""
        if self._closed:
            self._pending_listmode_sends.clear()
            return
        if QApplication.activeModalWidget() is not None:
            if self._pending_listmode_sends:
                self._pending_sends_timer.start()
            return
        while self._pending_listmode_sends:
            args = self._pending_listmode_sends.pop(0)
            if not from_timer:
                self._apply_listmode_send(*args)
                continue
            try:
                self._apply_listmode_send(*args)
            except Exception as exc:  # noqa: BLE001 -- shown, never swallowed
                QMessageBox.warning(
                    self, "Sort List-Mode γγ Data",
                    f"Could not add the sorted singles to the main window:"
                    f"\n\n{type(exc).__name__}: {exc}")

    def _apply_listmode_send(self, spectra, session, replace, sent, note):
        """One send of _add_listmode_spectra, applied now."""
        # One redraw for the whole send, not one per spectrum (7.5.0), and
        # the marks move once, from the spectrum active before it to the one
        # active after it: in between the list can be empty.
        previous = active_spectrum(self.spectra)
        keep_view = self._has_visible_spectrum()
        added = []
        try:
            if replace is not None and sent is not None:
                for old in sent.get(replace, []):
                    if any(s is old for s in self.spectra):
                        self._remove_spectrum(old.path, redraw=False)
                keep_view = self._has_visible_spectrum()
            for item in spectra:
                # (name, counts), or (name, counts, axis) when the counts
                # were rebinned like the matrix (7.4.1).
                name, counts = item[0], item[1]
                axis = item[2] if len(item) > 2 else None
                self._add_combined_spectrum(
                    self._listmode_output_path(name, session, ".txt"),
                    np.asarray(counts), axis=axis, redraw=False)
                added.append(self.spectra[-1])
        finally:
            self._follow_active(previous)
            self._plot_data(preserve_view=keep_view)
        if replace is not None and sent is not None:
            sent[replace] = added
        self._update_operations_availability()
        if note:
            self.fit_controller._show_status_message(note, 10000)

    def _open_listmode_matrix(self, name, matrix, axes, session, variance=None):
        """Step 5's Open result: the subtracted matrix in a Matrix panel,
        with the axes the step gives it ((None, None) at full resolution,
        each axis's rebin / compression ChannelAxis otherwise) and, since
        7.0.1, its per-cell variance P + w**2 R. A sort that skipped the
        gain match says so, and the panel then refuses Symmetrize...: its
        X is still on CH1's own scale."""
        return self._open_matrix_panel(
            self._listmode_output_path(name, session, ".json"),
            matrix=matrix, axes=axes, variance=variance,
            gain_skipped=bool(getattr(session, "gain_skipped", False)))

    def _open_root_matrix(self, path, object_path):
        from root_io import RootError, load_matrix

        try:
            matrix, x_axis, y_axis = load_matrix(path, object_path)
        except RootError as exc:
            QMessageBox.warning(self, "Could not open matrix", str(exc))
            return
        # No progress dialog: a ROOT TH2 is already decoded by uproot into
        # a numpy array in one step, so there is no row-by-row pass to
        # report on the way .mtx has. Each axis keeps the channel scale the
        # file gives it, so a CoMPASS 1023-bin matrix reads 0-16383 as it
        # does in ROOT and HDTV, and its cuts line up with the 16k spectra.
        self._open_matrix_panel(f"{path}::{object_path.split(';')[0]}", matrix=matrix,
                                axes=(x_axis, y_axis))

    def _load_matrix_with_progress(self, path, with_variance=False):
        """Decodes `path` in a worker thread behind a progress dialog; a
        step of a flow (dialog_utils.start_flow), used as
        ``... = yield from self._load_matrix_with_progress(path)``.

        Returns (matrix, None, axes) or (None, error_message, None), axes
        being the (x_axis, y_axis) the file gives the matrix (see
        _MatrixLoadWorker.axes). With with_variance=True two more values:
        the file's per-cell variance or None (_MatrixLoadWorker.variance)
        and its SpectraTools metadata block or None (_MatrixLoadWorker.meta).

        This used to run on the GUI thread behind a wait cursor and a
        status message flushed with processEvents(). That told the user
        something was happening but the window still could not repaint
        for the several seconds the decode takes, so it still looked
        hung. A worker thread keeps the event loop alive, and because
        load_mtx reports row progress the bar shows real progress rather
        than an indeterminate spinner.

        The dialog has no cancel button on purpose: load_mtx builds the
        matrix in one pass with no unwind path, so a cancel could only be
        honoured between rows and would leave a half-decoded array to
        throw away. A few seconds does not warrant that machinery. Escape
        and the dialog's close button do not end the wait either
        (dialog_utils.BusyProgressDialog, 7.0.1). Nor does anything else
        hold it: the wait is the flow's, not a local event loop, so a
        modal dialog opened meanwhile in another window no longer keeps
        the loaded matrix back until it is closed (7.1.1).

        Deliberately NOT folded into _open_matrix_panel: that method is
        the synchronous seam every other caller (and every test) uses to
        get a panel back immediately, and threading it would turn a
        simple call into an event-loop dependency.
        """
        from dialog_utils import ANOTHER_JOB_RUNNING, Job

        worker = _MatrixLoadWorker(path, self)
        # The job deleteLater's the worker and the dialog once the worker
        # has finished: they would otherwise pile up for every matrix
        # opened. The outcome is read from the worker, set on its own
        # thread, not from its queued signals.
        if not (yield Job(self, "Open Matrix", "Reading matrix...", worker)):
            # Another job is running (7.1.0); the user has been told.
            return (None, ANOTHER_JOB_RUNNING, None) + ((None, None) if with_variance else ())
        matrix, error = worker.matrix, worker.error
        axes, variance, meta = worker.axes, worker.variance, worker.meta
        worker.matrix = worker.variance = None
        if error is None and matrix is None:
            error = f"{os.path.basename(path)} could not be read as a matrix."
        if error is not None:
            return (None, error, None) + ((None, None) if with_variance else ())
        if with_variance:
            return matrix, None, axes, variance, meta
        return matrix, None, axes

    def _open_matrix_panel(self, path, matrix=None, symmetric_diagonal=None, axes=None,
                           variance=None, gain_skipped=False):
        panel = MatrixPanel(self, path, matrix=matrix,
                            symmetric_diagonal=symmetric_diagonal, axes=axes,
                            variance=variance, gain_skipped=gain_skipped)
        self._matrix_panels.append(panel)
        panel.show()
        return panel

    def _on_activated(self):
        for panel in self._matrix_panels:
            panel.setEnabled(False)
        self.setEnabled(True)

    def _try_load_spectrum(self, path, notes=None):
        """(spectrum, None, calibration) or (None, error message, None).

        Always three values: both callers unpack three, and the failure
        path used to return two, so a file that failed to parse raised
        ValueError in the caller instead of being reported.

        What the reader has to say about the file (a text file's skipped
        text lines, 7.4.3) is added to `notes` when the caller passes a
        list, to be shown with the rest of a batch; otherwise it goes
        straight to the status bar."""
        try:
            data, calibration, file_notes = load_spectrum_file_with_notes(path)
        except ParseError as exc:
            return None, f"{os.path.basename(path)}: {exc}", None
        except OSError as exc:
            return None, f"{os.path.basename(path)}: {exc}", None
        if notes is not None:
            notes.extend(file_notes)
        elif file_notes:
            self._show_load_notes(file_notes)

        color_index = self._next_color_index
        self._next_color_index += 1
        spectrum = LoadedSpectrum(path, data, next_color(color_index, self._theme))
        # Remembered so _apply_theme can re-derive this spectrum's color
        # from the new theme's palette without needing to reload the file
        # or renumber already-loaded spectra.
        spectrum.color_index = color_index
        # The calibration is RETURNED rather than applied here: applying
        # it mid-load fired _apply_calibration_change while this spectrum
        # was still not in self.spectra, redrawing a plot that didn't yet
        # contain the file that supplied the calibration, and then getting
        # redrawn again by _load_files moments later. _load_files applies
        # it once the list is complete instead.
        return spectrum, None, calibration

    def _show_load_notes(self, notes, prefix=""):
        """The reader's notes in the status bar. Through
        fit_controller._show_status_message, which holds the message
        against the hover readout of the next mouse move."""
        if notes:
            self.fit_controller._show_status_message(prefix + "; ".join(notes), 8000)

    def _has_visible_spectrum(self):
        """Whether a spectrum is on screen -- i.e. whether there is a view
        worth keeping when another spectrum arrives. Opening a file or
        adding a gate used to snap back to full scale every time; now the
        X range stays and only the first spectrum (or the first after
        everything was hidden) opens at full scale."""
        return any(s.visible for s in self.spectra)

    def _load_files(self, paths):
        # ROOT files hold objects to choose from, or list-mode events to
        # sort, never a single spectrum; each goes its own way below once
        # the ordinary files are in.
        root_paths = [p for p in paths if p.lower().endswith(".root")]
        paths = [p for p in paths if not p.lower().endswith(".root")]
        self._load_spectrum_files(paths)
        # Several list-mode files picked together: offered ONCE, and the
        # sort starts with all of them (the first one the reference).
        # A single one keeps the one-file route through _open_root_path.
        if len(root_paths) > 1:
            listmode = [p for p in root_paths if self._is_listmode_only(p)]
            if len(listmode) > 1:
                root_paths = [p for p in root_paths if p not in listmode]
                self._offer_listmode_files(listmode)
        for path in root_paths:
            self._open_root_path(path)

    @staticmethod
    def _is_listmode_only(path):
        """A CoMPASS list-mode file with no histograms in it -- what
        _open_root_path would offer to sort rather than open."""
        import listmode_io
        from root_io import RootError, list_objects

        try:
            if list_objects(path):
                return False
        except RootError:
            return False
        return listmode_io.is_listmode_file(path)

    def _offer_listmode_files(self, paths):
        """Offer once to sort several list-mode files together."""
        names = "\n".join(f"    {os.path.basename(p)}" for p in paths)
        answer = QMessageBox.question(
            self, "List-mode data",
            f"These {len(paths)} files are CoMPASS list-mode files: they hold "
            f"events, not histograms, so there is no spectrum to open.\n\n"
            f"{names}\n\n"
            f"Sort them together into one random-subtracted γγ matrix "
            f"(Operations > Sort List-Mode γγ Data...)? The first one, "
            f"{os.path.basename(paths[0])}, is the reference the settings "
            f"are chosen on.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.Yes,
        )
        if answer == QMessageBox.StandardButton.Yes:
            self.settings.set_last_folder(os.path.dirname(paths[0]))
            self._open_listmode_operation(open_paths=list(paths))

    def _load_spectrum_files(self, paths):
        keep_view = self._has_visible_spectrum()
        failures = []
        loaded_any = False
        # First embedded calibration wins, matching the previous
        # per-file behaviour: the old code applied one as soon as it saw
        # it, which set _calibration_active and made every later file in
        # the same batch skip its own.
        pending_calibration = None
        added = []
        notes = []
        already = []
        for path in paths:
            listed = next((s for s in self.spectra if s.path == path), None)
            if listed is not None:
                if getattr(listed, "made_here", False):
                    failures.append(
                        f"{os.path.basename(path)}: a spectrum made in "
                        f"SpectraTools already has this name. Close it, then "
                        f"open the file.")
                else:
                    already.append(path)
                continue
            spectrum, error, calibration = self._try_load_spectrum(path, notes)
            if error:
                failures.append(error)
                continue
            if not self.spectra:
                spectrum.active = True
            self.spectra.append(spectrum)
            added.append(spectrum)
            self.settings.set_last_folder(os.path.dirname(path))
            self.settings.add_recent_file(path)
            if calibration is not None and pending_calibration is None:
                pending_calibration = calibration
            loaded_any = True

        if loaded_any:
            self._update_recent_menu()
            # Only the newly loaded spectra need rows built; opening a
            # batch into an already-populated list no longer reconstructs
            # the rows that were already there.
            for spectrum in added:
                self._append_spectrum_row(spectrum)
            self._sync_active_radios()
            if pending_calibration is not None and not self._calibration_active:
                # Redraws by itself, so it replaces the _plot_data()
                # below rather than adding to it.
                self._apply_calibration_change(pending_calibration, True)
            else:
                self._plot_data(preserve_view=keep_view)
            # After the redraw, so nothing it shows replaces them.
            self._show_load_notes(notes)
        if not notes:
            self._say_already_open(already)

        if failures:
            QMessageBox.warning(self, "Some files could not be loaded", "\n".join(failures))

    def _plot_data(self, preserve_view=False, xlim_override=None):
        # Captured before axes.clear() (which resets limits) -- used to
        # keep the user's current zoom when a replot is triggered by
        # something unrelated to loading/showing a spectrum, e.g.
        # committing or removing a peak fit.
        saved_xlim = self.axes.get_xlim() if preserve_view else None
        self.axes.clear()
        style_axes(self.axes, self._theme)
        visible = [s for s in self.spectra if s.visible]
        # The final limits are resolved BEFORE anything is drawn, purely
        # so draw_committed_fits can skip fits that fall outside them.
        # They are still applied below, in the original place, so the
        # autoscale behaviour is unchanged -- this only moves the
        # decision earlier. It has to be: set_xlim happens after the
        # loop, so a fit-culling test reading axes.get_xlim() from inside
        # the loop would see matplotlib's provisional data-derived
        # limits, not the view the user ends up looking at, and would
        # drop fits that belong on screen.
        view_xlim = None
        # With everything hidden the view is still kept, or the next Show
        # would open on matplotlib's empty 0 to 1 (7.5.0).
        if self.spectra:
            if xlim_override is not None:
                view_xlim = xlim_override
            elif saved_xlim is not None:
                view_xlim = saved_xlim
            else:
                view_xlim = self._full_display_limits(visible or self.spectra)
        for spectrum in visible:
            # channel_indices rather than a fresh np.arange: this runs
            # for every visible spectrum on every replot, and the cached
            # read-only axis exists for exactly this.
            channels = channel_indices(len(spectrum.data))
            # Each spectrum on its OWN channel axis: a 1k matrix cut and
            # the 16k spectrum of the same detector overlay peak on peak,
            # as they do in ROOT and HDTV.
            x = self.spectrum_to_display(spectrum, channels)
            self.axes.plot(x, spectrum.data, drawstyle="steps-mid", color=spectrum.color)
            self.fit_controller.draw_committed_fits(spectrum, view_xlim=view_xlim)
        self.draw_goto_marker()
        self.fit_controller.draw_alignment_bands()
        self.axes.set_xlabel("Energy (keV)" if self._calibration_active else "Channel")
        self.axes.set_ylabel("Counts")
        self.axes.grid(True)
        self.axes.set_yscale("log" if self.log_scale_action.isChecked() else "linear")
        if visible:
            # Channel numbers can't be negative; override Matplotlib's
            # default 5% autoscale margin, which would otherwise show them
            # as such. Span the widest currently-visible spectrum, since
            # loaded files can have different channel counts.
            # Same value the fit-culling above already resolved.
            xlim = view_xlim
            self.axes.set_xlim(xlim)
            self._autoscale_y(xlim)
        elif view_xlim is not None:
            self.axes.set_xlim(view_xlim)
        self.fit_controller.redraw_marks_after_replot()
        self.canvas.draw()
        # Our custom zoom bypasses the toolbar's usual box-zoom/pan path, so
        # without this the Home/Back/Forward buttons wouldn't know about
        # this view. Reset the navigation history and record this full view
        # as the new "home" baseline.
        self.nav_toolbar.update()
        self.nav_toolbar.push_current()
        self._update_fit_mode_availability()
        self._update_operations_availability()
        self.fit_controller.update_results_list()

    def _pan_button_is_active(self, event):
        """Whether this press starts a drag-pan -- see
        spectrum.pan_button_is_active, which the matrix panel shares."""
        return pan_button_is_active(
            event, self.axes, self.nav_toolbar, (self.fit_controller,)
        )

    def _on_mouse_move(self, event):
        if self._pan_to(event):
            return
        if time.monotonic() < self.fit_controller._status_message_until:
            return
        visible = [s for s in self.spectra if s.visible]
        if not visible or event.inaxes != self.axes or event.xdata is None:
            self.statusBar().clearMessage()
            return
        # The detector channel under the cursor, and for each spectrum the
        # bin of ITS OWN that holds it: overlaid spectra may be binned
        # differently (a 1k matrix cut over a 16k spectrum).
        raw = float(self.display_to_raw(event.xdata))
        channel = int(round(raw))
        if self._calibration_active:
            parts = [f"Channel: {channel}  Energy: {event.xdata:.2f} keV"]
        else:
            parts = [f"Channel: {channel}"]
        for spectrum in visible:
            index = int(round(to_index(axis_of(spectrum), raw)))
            if 0 <= index < len(spectrum.data):
                parts.append(f"{os.path.basename(spectrum.path)}: "
                             f"{count_text(spectrum.data[index])}")
            else:
                parts.append(f"{os.path.basename(spectrum.path)}: -")
        self.statusBar().showMessage("  |  ".join(parts))

    def _on_log_scale_toggled(self, checked):
        if self.spectra:
            self._plot_data(preserve_view=True)

    def _update_recent_menu(self):
        self.recent_menu.clear()
        for path in self.settings.recent_files():
            action = QAction(path, self)
            action.triggered.connect(lambda checked=False, p=path: self._open_recent(p))
            self.recent_menu.addAction(action)

    def _open_recent(self, path):
        if not os.path.exists(path):
            QMessageBox.warning(self, "File not found", f"{path} no longer exists.")
            self.settings.remove_recent_file(path)
            self._update_recent_menu()
            return
        self._load_files([path])

    def _build_spectrum_panel(self):
        self.spectrum_list = QListWidget()
        self.spectrum_list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.spectrum_list.customContextMenuRequested.connect(self._on_spectrum_context_menu)
        self.active_button_group = QButtonGroup(self)

        self.spectrum_dock = QDockWidget("Loaded Spectra", self)
        self.spectrum_dock.setWidget(self.spectrum_list)
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, self.spectrum_dock)

        self.toggle_spectrum_panel_action = QAction("Spectra", self)
        self.toggle_spectrum_panel_action.setCheckable(True)
        self.toggle_spectrum_panel_action.setToolTip("Show/hide the loaded spectra list")
        self.toggle_spectrum_panel_action.toggled.connect(self.spectrum_dock.setVisible)
        self.spectrum_dock.visibilityChanged.connect(self.toggle_spectrum_panel_action.setChecked)
        # Starts closed -- the dock is only ever a click away via the
        # always-visible tab below, never left open by default.
        self.spectrum_dock.setVisible(False)

        spectrum_tab_bar = QToolBar("Spectra Tab", self)
        spectrum_tab_bar.setMovable(False)
        spectrum_tab_bar.setFloatable(False)
        spectrum_tab_bar.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
        spectrum_tab_bar.addAction(self.toggle_spectrum_panel_action)
        self.addToolBar(Qt.ToolBarArea.LeftToolBarArea, spectrum_tab_bar)

    def _update_spectrum_list(self):
        self.spectrum_list.clear()
        # Recreated each rebuild. Detaching the old group from `self`
        # first is load-bearing, not tidiness: QButtonGroup(self) hands
        # C++ ownership to the main window, so merely rebinding the
        # Python attribute leaks the old group -- it survives as a child
        # of the window forever (measured: 21 live instances after 20
        # rebuilds, even after gc.collect()). setParent(None) hands
        # ownership back to Python, so the rebind below drops the last
        # reference and the C++ object goes with it. Deterministic, unlike
        # deleteLater(), which needs an event-loop turn that a rebuild
        # triggered from a menu action doesn't necessarily reach.
        old_group = getattr(self, "active_button_group", None)
        if old_group is not None:
            old_group.setParent(None)
        self.active_button_group = QButtonGroup(self)

        for spectrum in self.spectra:
            self._append_spectrum_row(spectrum)

    def _append_spectrum_row(self, spectrum):
        """Builds and appends ONE spectrum's row.

        Used both by _update_spectrum_list()'s full rebuild and, on its
        own, by the add/load paths -- appending a row for a newly loaded
        spectrum leaves every existing row untouched, so N sequential
        single-spectrum operations cost O(N) row constructions instead
        of O(N^2). (Measured before this: rebuilding the whole list took
        5.5 ms at 20 spectra, 17 ms at 50, 96 ms at 200, on every single
        add or remove.)

        Order matters in two places, both load-bearing: each widget's
        state is set BEFORE its signal is connected, so populating a row
        never emits toggled() and never re-enters the handlers; and the
        radio joins the exclusive button group only after its checked
        state is set, so the group never briefly sees two checked
        buttons.
        """
        item = QListWidgetItem()
        item.setData(Qt.ItemDataRole.UserRole, spectrum.path)

        row = QWidget()
        row_layout = QHBoxLayout(row)
        row_layout.setContentsMargins(4, 2, 4, 2)

        show_checkbox = QCheckBox()
        show_checkbox.setToolTip("Show")
        show_checkbox.setChecked(spectrum.visible)
        show_checkbox.toggled.connect(
            lambda checked, p=spectrum.path: self._on_show_toggled(p, checked)
        )
        row_layout.addWidget(show_checkbox)

        active_radio = QRadioButton()
        active_radio.setToolTip("Active (for future fitting/peak-finding operations)")
        active_radio.setChecked(spectrum.active)
        active_radio.toggled.connect(
            lambda checked, p=spectrum.path: self._on_active_toggled(p, checked)
        )
        self.active_button_group.addButton(active_radio)
        row_layout.addWidget(active_radio)

        swatch = QLabel()
        swatch.setPixmap(_color_swatch_pixmap(spectrum.color))
        row_layout.addWidget(swatch)

        row_layout.addWidget(QLabel(os.path.basename(spectrum.path)))
        row_layout.addStretch()

        item.setSizeHint(row.sizeHint())
        self.spectrum_list.addItem(item)
        self.spectrum_list.setItemWidget(item, row)

    def _sync_active_radios(self):
        """Re-points the checked radio at whichever spectrum is active,
        without rebuilding any row. Needed after an incremental removal,
        which can promote a different spectrum to active. Signals are
        blocked because these radios already reflect a decision the
        model has made -- letting them re-emit would drive
        _on_active_toggled and re-enter the very update that is running.
        Exclusivity is lifted for the duration for the same reason it is
        in the append path: an exclusive group refuses to have zero
        checked buttons mid-update."""
        group = self.active_button_group
        was_exclusive = group.exclusive()
        group.setExclusive(False)
        try:
            for index, spectrum in enumerate(self.spectra):
                item = self.spectrum_list.item(index)
                if item is None:
                    continue
                widget = self.spectrum_list.itemWidget(item)
                if widget is None:
                    continue
                for radio in widget.findChildren(QRadioButton):
                    radio.blockSignals(True)
                    radio.setChecked(spectrum.active)
                    radio.blockSignals(False)
        finally:
            group.setExclusive(was_exclusive)

    def _remove_spectrum_row(self, path):
        """Drops the one row whose spectrum has `path`, leaving the rest
        in place. Returns True if a row was found and removed; a False
        return means the list and self.spectra have diverged, and the
        caller should fall back to a full rebuild rather than carry on
        with a stale list."""
        for index in range(self.spectrum_list.count()):
            item = self.spectrum_list.item(index)
            if item is not None and item.data(Qt.ItemDataRole.UserRole) == path:
                widget = self.spectrum_list.itemWidget(item)
                if widget is not None:
                    for radio in widget.findChildren(QRadioButton):
                        self.active_button_group.removeButton(radio)
                self.spectrum_list.takeItem(index)
                return True
        return False

    def _on_show_toggled(self, path, checked):
        for spectrum in self.spectra:
            if spectrum.path == path:
                spectrum.visible = checked
                break
        self._plot_data(preserve_view=True)

    def _on_active_toggled(self, path, checked):
        if not checked:
            return
        previous = active_spectrum(self.spectra)
        for spectrum in self.spectra:
            spectrum.active = spectrum.path == path
        # Marks are held in BINS of the active spectrum. Moving to one
        # binned differently (a 1k matrix cut beside a 16k spectrum) would
        # leave them at the same bin numbers -- a different place on the
        # detector -- so they are carried over through the channel scale.
        current = active_spectrum(self.spectra)
        if previous is not None and current is not None and not same_axis(
                axis_of(previous), axis_of(current)):
            self._remap_marks(axis_of(previous), axis_of(current))
        self._update_fit_mode_availability()
        self._update_operations_availability()
        self.fit_controller.update_results_list()

    def _on_spectrum_context_menu(self, position):
        item = self.spectrum_list.itemAt(position)
        if item is None:
            return
        menu = QMenu(self)
        remove_action = menu.addAction("Remove")
        chosen = menu.exec(self.spectrum_list.viewport().mapToGlobal(position))
        if chosen == remove_action:
            path = item.data(Qt.ItemDataRole.UserRole)
            self._remove_spectrum(path)

    def _remove_spectrum(self, path, redraw=True):
        removed_was_active = any(s.path == path and s.active for s in self.spectra)
        previous = active_spectrum(self.spectra)
        self.spectra = [s for s in self.spectra if s.path != path]
        # A closed spectrum cannot be un-aligned; Undo then covers the rest
        # (and is greyed out by _plot_data's availability update when
        # nothing is left).
        self._alignment_undo = [e for e in self._alignment_undo if e[0].path != path]
        if removed_was_active and self.spectra:
            self.spectra[0].active = True
        # Drop just this row; every other row is unaffected by a removal.
        # Falls back to a full rebuild if the row isn't found, rather
        # than leaving the list out of step with self.spectra.
        if self._remove_spectrum_row(path):
            self._sync_active_radios()
        else:
            self._update_spectrum_list()
        if redraw:
            self._follow_active(previous)
            self._plot_data(preserve_view=True)

    def _close_active_spectrum(self):
        active = active_spectrum(self.spectra)
        if active is None:
            return
        self._remove_spectrum(active.path)

    def _build_zoom_buttons(self):
        self.nav_toolbar.addSeparator()
        dark = self._theme == "dark"

        self.zoom_in_action = QAction(_magnifier_icon("+", dark), "Zoom In X", self)
        self.zoom_in_action.setShortcut("Ctrl+=")
        self.zoom_in_action.triggered.connect(lambda: self._zoom_x(1 / ZOOM_FACTOR))
        self.nav_toolbar.addAction(self.zoom_in_action)

        self.zoom_out_action = QAction(_magnifier_icon("-", dark), "Zoom Out X", self)
        self.zoom_out_action.setShortcut("Ctrl+-")
        self.zoom_out_action.triggered.connect(lambda: self._zoom_x(ZOOM_FACTOR))
        self.nav_toolbar.addAction(self.zoom_out_action)

        self.full_spectrum_action = QAction(_full_spectrum_icon(dark), "Show Full Spectrum", self)
        self.full_spectrum_action.setShortcut("Ctrl+0")
        self.full_spectrum_action.triggered.connect(self._show_full_spectrum)
        self.nav_toolbar.addAction(self.full_spectrum_action)

    def _refresh_zoom_icons(self):
        """Re-renders this app's own zoom/full-spectrum toolbar icons for
        the current theme -- called after _build_zoom_buttons has run;
        a no-op before that (e.g. the initial _apply_theme call in
        __init__, which runs before _build_zoom_buttons), since those
        icons are already built with the correct initial color."""
        if not hasattr(self, "zoom_in_action"):
            return
        dark = self._theme == "dark"
        self.zoom_in_action.setIcon(_magnifier_icon("+", dark))
        self.zoom_out_action.setIcon(_magnifier_icon("-", dark))
        self.full_spectrum_action.setIcon(_full_spectrum_icon(dark))

    def _build_calibration_toolbar_buttons(self):
        self.nav_toolbar.addSeparator()
        dark = self._theme == "dark"

        self.calibration_load_action = QAction(_calibration_icon(dark), "Load Calibration...", self)
        self.calibration_load_action.triggered.connect(self._open_calibration_dialog)
        self.nav_toolbar.addAction(self.calibration_load_action)

        self.calibration_toggle_action = QAction(
            _calibration_active_icon(False, dark), "Calibration Active", self
        )
        self.calibration_toggle_action.setCheckable(True)
        self.calibration_toggle_action.setEnabled(self._calibration is not None)
        self.calibration_toggle_action.toggled.connect(self._on_calibration_toggle_action)
        self.nav_toolbar.addAction(self.calibration_toggle_action)

    def _refresh_calibration_icons(self):
        """Re-renders this app's own calibration toolbar icons for the
        current theme -- mirrors _refresh_zoom_icons; a no-op before
        _build_calibration_toolbar_buttons has run (e.g. the initial
        _apply_theme call in __init__)."""
        if not hasattr(self, "calibration_load_action"):
            return
        dark = self._theme == "dark"
        self.calibration_load_action.setIcon(_calibration_icon(dark))
        self.calibration_toggle_action.setIcon(
            _calibration_active_icon(self.calibration_toggle_action.isChecked(), dark)
        )

    def _on_calibration_toggle_action(self, checked):
        self.calibration_toggle_action.setIcon(
            _calibration_active_icon(checked, self._theme == "dark")
        )
        if self._calibration is None or checked == self._calibration_active:
            return
        self._apply_calibration_change(self._calibration, checked)

    def _warn_if_calibration_folds(self, calibration):
        """Warns when `calibration` reverses direction inside the loaded
        spectra's channel range, which makes the energy axis fold back on
        itself: two channels then share one energy, and converting an
        energy to a channel has two answers rather than one.

        Only reachable with a quadratic. It is worth interrupting for
        because nothing else about such a calibration looks wrong -- it
        still passes through every assigned point, so the coefficients
        and the residuals can both look reasonable while Go To, the
        keV-space fit parameters and the axis labels quietly disagree
        about which channel an energy means. A mistyped energy or a peak
        assigned to the wrong line is enough to produce one.

        Deliberately silent when the turning point lies OUTSIDE the data:
        a parabola has one everywhere, and a curve that only bends beyond
        the last channel is an ordinary, perfectly usable calibration.
        """
        turning = turning_point(calibration)
        if turning is None or not self.spectra:
            return
        # The calibration is a function of the detector channel, so the
        # range that matters is the channels the spectra cover.
        max_channel = max(self._last_channel(spectrum) for spectrum in self.spectra)
        max_channel = int(round(max_channel))
        if not (0.0 <= turning <= max_channel):
            return
        QMessageBox.warning(
            self, "Calibration",
            f"This calibration reverses direction at channel {turning:.1f}, "
            f"which is inside the loaded data (0-{max_channel}).\n\n"
            "Above and below that channel the energy axis runs opposite "
            "ways, so two different channels share the same energy and "
            "converting an energy back to a channel is ambiguous. Go To "
            "and any energy you type into the Fit Parameters panel may "
            "resolve to the wrong side.\n\n"
            "A quadratic that turns inside the data usually means one "
            "assigned energy is wrong, or that the points do not support "
            "a quadratic -- check the residuals, or fit a line instead.",
        )

    def _build_fit_mode_buttons(self):
        self.fit_button = QAction("Fit", self)
        self.fit_button.setShortcut("Ctrl+F")
        self.fit_button.setEnabled(False)
        self.fit_button.triggered.connect(self.fit_controller.run_fit)
        self.addAction(self.fit_button)

        self.clear_fit_button = QAction("Clear", self)
        self.clear_fit_button.setShortcut("Ctrl+C")
        self.clear_fit_button.triggered.connect(self.fit_controller.clear)
        self.addAction(self.clear_fit_button)

        self.integrate_button = QAction("Integrate", self)
        self.integrate_button.setShortcut("Ctrl+I")
        self.integrate_button.setEnabled(False)
        self.integrate_button.triggered.connect(self.fit_controller.run_integration)
        self.addAction(self.integrate_button)

        self.background_preview_button = QAction("Preview Background Fit", self)
        self.background_preview_button.setShortcut("Ctrl+B")
        self.background_preview_button.triggered.connect(self.fit_controller.toggle_background_preview)
        self.addAction(self.background_preview_button)

    def _on_canvas_click(self, event):
        self.fit_controller.on_click(event)

    def _update_fit_mode_availability(self):
        active = active_spectrum(self.spectra)
        available = active is not None and active.visible
        self.fit_button.setEnabled(available and self.fit_controller.state.ready_to_fit())
        self.integrate_button.setEnabled(available and self.fit_controller.state.ready_to_integrate())

    def _update_operations_availability(self):
        active = active_spectrum(self.spectra)
        self.multiply_action.setEnabled(active is not None)
        self.rebin_action.setEnabled(active is not None)
        self.save_spectrum_action.setEnabled(active is not None)
        self.close_spectrum_action.setEnabled(active is not None)
        # A spectrum computed in memory -- an Add/Subtract result, a
        # matrix cut or projection, sorted singles -- has no file behind it
        # to re-read. Until 7.0.1 Reload was simply greyed out for it, so
        # F5 did nothing and said nothing; it now stays available and says
        # plainly that the spectrum was made here (see
        # _reload_active_spectrum). A file spectrum whose file has gone is
        # still greyed out, as before.
        self.reload_spectrum_action.setEnabled(
            active is not None and (
                getattr(active, "made_here", False)
                or os.path.exists(active.path.split("::", 1)[0]))
        )
        # Saving needs something to save; loading only needs somewhere to
        # put it.
        self.save_fits_action.setEnabled(
            active is not None and bool(fit_persist.savable(active.fits))
        )
        self.load_fits_action.setEnabled(active is not None)
        # Needs at least two fitted peaks, since that is the fewest a line
        # can be drawn through.
        self.calibrate_from_peaks_action.setEnabled(
            len(self.fitted_peak_choices()) >= 2
        )
        # Finds and fits its own peaks, so a spectrum is all it needs.
        self.auto_calibrate_action.setEnabled(active is not None)
        visible_count = sum(1 for s in self.spectra if s.visible)
        self.normalize_action.setEnabled(visible_count >= 2)
        self.align_action.setEnabled(visible_count >= 2)
        self.undo_alignment_action.setEnabled(bool(self._alignment_undo))
        self.add_alignment_region_action.setEnabled(active is not None)
        self.clear_alignment_regions_action.setEnabled(bool(self._alignment_regions))
        self.add_action.setEnabled(len(self.spectra) >= 2)
        self.subtract_action.setEnabled(len(self.spectra) >= 2)

    def _on_scroll(self, event):
        if event.inaxes != self.axes or event.xdata is None:
            return
        # Gentler than the toolbar buttons, and proportional to how
        # far the wheel actually turned -- see wheel_zoom_factor.
        self._zoom_x(wheel_zoom_factor(event), center=event.xdata)

    def _zoom_x(self, factor, center=None):
        visible = [s for s in self.spectra if s.visible]
        if not visible:
            return
        xlim = self.axes.get_xlim()
        display_lo, display_hi = self._full_display_limits(visible)
        display_lo, display_hi = min(display_lo, display_hi), max(display_lo, display_hi)
        # Anchored on `center`, clamped to the data, orientation
        # preserved -- see calibration_view.zoomed_limits, which the
        # matrix panel's projection shares so the two cannot drift.
        new_xlim = zoomed_limits(xlim, factor, center, display_lo, display_hi)
        self.axes.set_xlim(new_xlim)
        self._autoscale_y(new_xlim)
        # draw_idle, not draw: this is the one redraw path a user can
        # trigger in a burst -- a mouse wheel emits events far faster
        # than a full canvas render completes. draw() renders each one
        # synchronously, so N wheel ticks cost N full renders and the
        # view visibly lags behind the wheel; draw_idle() coalesces the
        # burst into a single render at the next event-loop pass.
        #
        # Measured on Windows, one render is ~22 ms of the ~21 ms zoom
        # step -- i.e. the arithmetic here is free and rendering is the
        # entire cost. That is tolerable on a GPU-accelerated desktop
        # and is NOT on a software renderer (WSLg passes no GPU through
        # at all), which is where the lag was reported.
        self.canvas.draw_idle()
        self.nav_toolbar.push_current()

    @staticmethod
    def _last_channel(spectrum):
        """The detector channel of the spectrum's last bin."""
        return to_channel(axis_of(spectrum), len(spectrum.data) - 1)

    def _remap_marks(self, old_axis, new_axis):
        """Re-express the in-progress fit marks from bins on `old_axis`
        to bins on `new_axis`, keeping them on the same detector channels."""
        def move(b):
            return None if b is None else float(to_index(new_axis, to_channel(old_axis, b)))

        state = self.fit_controller.state
        state.bg_regions = [(move(lo), move(hi)) for lo, hi in state.bg_regions]
        state.pending_bg_click = move(state.pending_bg_click)
        if state.fit_region is not None:
            state.fit_region = (move(state.fit_region[0]), move(state.fit_region[1]))
        state.pending_fit_click = move(state.pending_fit_click)
        state.peak_positions = [move(p) for p in state.peak_positions]
        # The table's values are in the old bins too; the next fit starts
        # from the marks (7.5.0).
        self.fit_controller._reset_parameters_panel()
        self.fit_controller._redraw_progress()

    def _follow_active(self, previous):
        """After a change of the active spectrum from `previous`: carry the
        marks over to the new one's bins, or drop them when they lie outside
        it (7.5.0 for a spectrum added or closed; the list's radio buttons
        call _remap_marks themselves)."""
        current = active_spectrum(self.spectra)
        if previous is None or current is None or previous is current or same_axis(
                axis_of(previous), axis_of(current)):
            return
        self._remap_marks(axis_of(previous), axis_of(current))
        state = self.fit_controller.state
        marks = [b for region in state.bg_regions for b in region]
        marks += [b for b in (state.pending_bg_click, state.pending_fit_click)
                  if b is not None]
        marks += list(state.fit_region or ()) + list(state.peak_positions)
        if any(not -0.5 <= b <= len(current.data) - 0.5 for b in marks):
            self.fit_controller.reset_marks()

    # Show Full Spectrum (Ctrl+0). It, _pan_to, _autoscale_y and
    # _full_display_limits come from calibration_view.SpectrumViewMixin,
    # shared with the matrix panel's projection view (7.1.0).
    _show_full_spectrum = SpectrumViewMixin._show_full_view
