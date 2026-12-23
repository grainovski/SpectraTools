import os
import time

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import QEvent, Qt, QThread, Signal
from PySide6.QtGui import QAction
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from fit_mode import FitModeController, HeldKeyFilter
from matrix_cut import (
    compute_projection, projection_variance, symmetrized_projection_variance,
)
from matrix_rebin import (
    RebinError, binning_suffix, binning_text, check_factors, rebin_dense,
    rebinned_axis, rebinned_shape,
)
from matrix_variance import as_cell_variance, estimate_bytes as variance_bytes
from matrix_symmetrize import (
    SIGNED_NEEDS_IDENTITY, SymmetrizeError, check_symmetrizable,
    holds_whole_counts, symmetrize,
)
from mtx_io import load_mtx
from peak_fit import channel_indices
from calibration_view import (
    CalibrationViewMixin,
    SpectrumViewMixin,
    wheel_zoom_factor,
    zoomed_limits,
)
from channel_axis import to_channel, to_index
from dialog_utils import ANOTHER_JOB_RUNNING
from goto_view import GoToMixin
from spectrum import (
    LoadedSpectrum, next_color, pan_button_is_active,
)
from theme import refresh_builtin_toolbar_icons, style_axes, style_nav_toolbar_palette
from value_format import count_text
import system_memory

# The projection trace's colour in dark theme. Pinned rather than taken
# from next_color(0, "dark"), which is TV's yellow: this panel has always
# drawn its projection in this blue, and 5.2.6's colour change was asked to
# leave dark theme alone. Light theme follows the ramp -- see
# MatrixPanel._projection_color.
DARK_PROJECTION_COLOR = "#1f77b4"

CUT_REGION_COLOR = "tab:red"
CUT_REGION_ALPHA = 0.25
BG_REGION_COLOR = "tab:green"
BG_REGION_ALPHA = 0.3
ZOOM_FACTOR = 1.5

#: What a Rebin... result needs beyond its matrix and variance (the
#: panel's own share; see listmode_output_dialog.OPEN_OVERHEAD_BYTES).
REBIN_OVERHEAD_BYTES = 128 * 2**20

#: Why a matrix with a per-cell variance is folded only as it stands.
VARIANCE_NEEDS_IDENTITY = (
    "This matrix carries a per-cell variance (P + w² R, from Sort List-Mode "
    "γγ Data), which can only be carried through the fold as it stands: "
    "rebinning Y onto X's scale moves whole counts at random. It is folded "
    "exactly as S = M + Mᵀ, with the variance V + Vᵀ, which is right only "
    "when its axes already share one scale -- true for a Sort List-Mode "
    "result sorted with the gain match, whose X channel was gain-matched "
    "onto Y.")

#: Why a signed or fractional matrix (no variance) is folded only as it
#: stands -- the library's own note, so the panel and Symmetrize itself say
#: the same thing. A result sorted with the gain match skipped is refused
#: before it is shown (GAIN_SKIPPED_NO_SYMMETRIZE).
SIGNED_IDENTITY_NOTE = SIGNED_NEEDS_IDENTITY

#: Why Symmetrize... refuses a Sort List-Mode result whose gain match was
#: skipped (step 3): its X is CH1 on CH1's own scale and its Y is CH0, and
#: such a matrix (it carries a variance or signed counts) can only be
#: folded as it stands, which would add cell (i, j) to cell (j, i) across
#: two different energy scales.
GAIN_SKIPPED_NO_SYMMETRIZE = (
    "This matrix was sorted with the gain match skipped (step 3 of Sort "
    "List-Mode γγ Data), so its X and Y axes (two detectors, each on its "
    "own gain) are on different energy scales. Symmetrizing it would fold it exactly as "
    "S = M + Mᵀ, adding counts at different energies together. Sort the "
    "run again with the gain match (step 3: Find and pair), then "
    "symmetrize that result.")


def gain_skipped_in(meta):
    """Whether a SpectraTools JSON's metadata block (or None) records a
    sort whose gain match was skipped: ``"gain": "skipped"``."""
    return isinstance(meta, dict) and meta.get("gain") == "skipped"

#: Added to the signed note (matrix_symmetrize.SIGNED_NEEDS_IDENTITY) when
#: the subtracted matrix also carries a per-cell variance: the fold takes
#: it along (_SymmetrizeWorker / _symmetrize_with: CellVariance.folded,
#: and matrix_cut's diagonal term for cuts and projections).
VARIANCE_FOLDED_TOO = (
    "Its per-cell variance (P + w² R) is folded with it, as V + Vᵀ: on the "
    "diagonal, where S holds 2 M_ii, cuts and projections count 4 V_ii.")


def _axis_width(axis):
    return 1.0 if axis is None else float(axis.width)


class MatrixCutState:
    """Tracks in-progress cut-region/background-region marks on a
    matrix's working projection -- any number of cut (gate) regions and
    any number of background regions (unlike fit_mode.py's FitModeState,
    which caps background regions at 2; TV's own philosophy is "the more
    background you mark, the better"). Two-click pairing, modeled on
    FitModeState (fit_mode.py:29-159)."""

    def __init__(self):
        self.reset()

    def reset(self):
        # A LIST, like bg_regions -- a cut may be gated on several regions
        # at once, which is how a cascade is gated on more than one of its
        # members. compute_cut sums them with the cut-line count
        # accumulating across them.
        self.cut_regions = []
        self._pending_cut_click = None
        self.bg_regions = []
        self._pending_bg_click = None

    def add_cut_click(self, x):
        if self._pending_cut_click is None:
            self._pending_cut_click = x
            return False
        lo, hi = sorted((self._pending_cut_click, x))
        # Appends rather than replaces. This used to assign, so marking a
        # second gate silently discarded the first -- compute_cut had
        # accepted several all along.
        self.cut_regions.append((lo, hi))
        self._pending_cut_click = None
        return True

    def add_bg_click(self, x):
        if self._pending_bg_click is None:
            self._pending_bg_click = x
            return False
        lo, hi = sorted((self._pending_bg_click, x))
        self.bg_regions.append((lo, hi))
        self._pending_bg_click = None
        return True


_CUT_KEYS = {Qt.Key.Key_C: "cut", Qt.Key.Key_G: "gate_bg"}


class MatrixCutController(HeldKeyFilter):
    """Held-key + click marker placement for the matrix panel's
    projection view -- hold C for the cut region, hold G for a
    background region (not B -- reserved for the main window's own
    fit-marking system, which a later task adds to this same window).
    The held-key rule is fit_mode.HeldKeyFilter's, shared with fit mode."""

    def __init__(self, panel):
        super().__init__(panel.canvas)
        self.panel = panel
        self.state = MatrixCutState()
        self._artists = []
        panel.canvas.mpl_connect("button_press_event", self.on_click)

    def resolve_held_key(self, event):
        # Armed by bare keys only (HeldKeyFilter) -- Ctrl+C (Clear) and
        # Ctrl+G (Go To) share these letters.
        return _CUT_KEYS.get(event.key())

    def on_click(self, event):
        if event.inaxes != self.panel.axes or event.xdata is None or event.button != 1:
            return
        channel_x = self.panel.display_to_channel(event.xdata)
        if self._held_key == "cut":
            self.state.add_cut_click(channel_x)
        elif self._held_key == "gate_bg":
            self.state.add_bg_click(channel_x)
        else:
            return
        self._redraw_markers()
        self.panel._update_activate_button()

    def clear(self, redraw=True):
        """Drops every cut/background mark. `redraw=False` skips the
        canvas draw for callers that are about to replot anyway --
        _on_axis_changed swaps the projection underneath us, so the
        default draw here would paint the OLD projection's axes for one
        frame before _plot_data() immediately clears and replaces it.
        The Clear Marks button, by contrast, has nothing following it
        and needs the draw."""
        self.state.reset()
        self._redraw_markers(redraw=redraw)
        self.panel._update_activate_button()

    def _redraw_markers(self, redraw=True):
        for artist in self._artists:
            try:
                artist.remove()
            except NotImplementedError:
                pass
        self._artists = []

        axes = self.panel.axes
        to_display = self.panel.channel_to_display
        state = self.state

        if state._pending_cut_click is not None:
            self._artists.append(
                axes.axvline(
                    to_display(state._pending_cut_click),
                    color=CUT_REGION_COLOR, linestyle="--", linewidth=1,
                )
            )
        for lo, hi in state.cut_regions:
            self._artists.append(
                axes.axvspan(
                    to_display(lo), to_display(hi), color=CUT_REGION_COLOR, alpha=CUT_REGION_ALPHA
                )
            )

        if state._pending_bg_click is not None:
            self._artists.append(
                axes.axvline(
                    to_display(state._pending_bg_click),
                    color=BG_REGION_COLOR, linestyle="--", linewidth=1,
                )
            )
        for lo, hi in state.bg_regions:
            self._artists.append(
                axes.axvspan(
                    to_display(lo), to_display(hi), color=BG_REGION_COLOR, alpha=BG_REGION_ALPHA
                )
            )
        if redraw:
            self.panel.canvas.draw()


class _SymmetrizeWorker(QThread):
    """Folds a matrix off the GUI thread. A gain-matched 8192x8192 fold
    took 8.6 s, which on the GUI thread is a window that cannot repaint --
    the same reason matrix loading moved to main_window._MatrixLoadWorker.

    Signals are deliberately not called `finished`: QThread already has
    one, and a custom signal of that name silently shadows it.
    """

    progressed = Signal(int, int)
    succeeded = Signal(object)
    failed = Signal(str)

    def __init__(self, matrix, a, b, parent=None, variance=None):
        super().__init__(parent)
        self._matrix, self._a, self._b = matrix, a, b
        self._variance = variance
        #: The outcome, set on the worker thread and read by the panel
        #: after wait() -- not from the queued signals, which have not been
        #: delivered by then (v7.0.1 audit). Exactly one is set.
        self.result = None
        self.error = None

    def run(self):
        # Looked up at call time, so a test can substitute the module's
        # `symmetrize`. Nothing may escape run(): an exception here would
        # end the thread with no way to tell the user.
        # The source matrix is dropped as soon as the fold is done: a
        # 16384^2 float matrix is 2 GiB, and a reference held here kept it
        # alive after its panel was closed.
        matrix, self._matrix = self._matrix, None
        variance, self._variance = self._variance, None
        try:
            result = symmetrize(matrix, self._a, self._b,
                                progress=self.progressed.emit)
            # The variance folds like the counts: V + Vᵀ (only the
            # identity fold reaches here with one; see the panel).
            result = tuple(result) + (
                None if variance is None else variance.folded(),)
        except SymmetrizeError as exc:
            self.error = str(exc)
        except MemoryError:
            self.error = ("Not enough memory to symmetrize this matrix: it "
                          "needs about three copies of it at once.")
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"
        else:
            self.result = result
        finally:
            del matrix, variance
        if self.error is not None:
            self.failed.emit(self.error)
        else:
            self.succeeded.emit(self.result)


class MatrixPanel(CalibrationViewMixin, SpectrumViewMixin, GoToMixin, QMainWindow):
    """A separate top-level window for TV-style matrix gate/cut
    analysis. Loads a matrix and computes both its X and Y
    projections up front (this app has the whole matrix in memory,
    unlike TV which required opening a second, transposed matrix file
    for the other axis). The user picks which projection to work on,
    marks a cut region and background regions on it (Task 4), and
    activates the cut to hand a resulting spectrum off to the main
    window. Coexists with MainWindow -- activating one disables, but
    does not close, the other (wired in Task 6)."""

    def __init__(self, main_window, path, matrix=None, symmetric_diagonal=None, axes=None,
                 variance=None, gain_skipped=False):
        super().__init__()
        self.main_window = main_window
        self.path = path
        # True for a Sort List-Mode result sorted with the gain match
        # skipped (from Open result, or a SpectraTools JSON whose metadata
        # says "gain": "skipped"), and for what Rebin... makes of one: its
        # X is CH1 on its own scale, so Symmetrize... refuses it.
        self.gain_skipped = bool(gain_skipped)
        # A Rebin... or Symmetrize... job is running (dialog_utils.Job):
        # a close then leaves the panel's deletion to the end of the job,
        # whose continuation (7.1.1: a flow resumed from the job's
        # finished) still runs this panel's code.
        self._busy = False
        self._closed = False
        # The ChannelAxis of X and of Y (None = one bin per channel). Set
        # for a ROOT matrix, whose bins can each span many ADC channels --
        # see channel_axis. Everything that shows a channel number, and
        # every projection and cut handed on, goes through these.
        x_axis, y_axis = axes if axes is not None else (None, None)
        self.channel_axes = {"x": x_axis, "y": y_axis}
        # Set only on a matrix built by Symmetrize...: D = diag(M') of the
        # S = M' + M'.T it holds. Its diagonal cells hold the same events
        # twice, and every cut passes D on so their variance comes out
        # right -- see matrix_cut._diagonal_extra.
        self.symmetric_diagonal = (
            None if symmetric_diagonal is None else np.asarray(symmetric_diagonal))
        # `matrix` lets a caller hand in an already-decoded matrix
        # instead of paying for the decode here, on the GUI thread.
        # main_window's Open Matrix flow does exactly that, loading in a
        # worker thread so the window keeps painting; passing None keeps
        # the original synchronous behaviour, which every direct
        # construction (including the tests) still relies on.
        self.matrix = load_mtx(path) if matrix is None else matrix
        # The per-cell variance (7.0.1), when the matrix has one: Var =
        # P + w² R of a random-subtracted sort, from Open result or a
        # SpectraTools JSON, and what Rebin... and Symmetrize... make of
        # it. A matrix_variance.CellVariance -- a scipy CSR array where it
        # is sparse (a 16384² sort result), dense otherwise. Projections
        # and cuts then take their variance from it instead of the counts;
        # None (.mtx, ROOT, CoMPASS, 7.0.0 JSON) leaves them as they were.
        self.variance = (None if variance is None
                         else as_cell_variance(variance, np.shape(self.matrix)))
        self.projections = {
            "x": compute_projection(self.matrix, "x"),
            "y": compute_projection(self.matrix, "y"),
        }
        self.projection_variances = {}
        if self.variance is not None:
            symmetrized = self.symmetric_diagonal is not None
            self.projection_variances = {
                a: projection_variance(self.variance, a, symmetrized=symmetrized)
                for a in ("x", "y")}
        elif self.symmetric_diagonal is not None:
            self.projection_variances = {
                a: symmetrized_projection_variance(
                    self.projections[a], self.symmetric_diagonal)
                for a in ("x", "y")}
        self.working_axis = "x"
        self._rebuild_spectra()
        # A list, not a single attribute -- MatrixHeatmapWindow is a
        # parentless, non-modal top-level window, so under Qt's ownership
        # rules the Python-side reference is what keeps it alive. A
        # single attribute would get overwritten (and the previous
        # window's only reference dropped, making it eligible for
        # garbage collection and liable to vanish) if "Show Heatmap..."
        # is clicked again while an earlier heatmap window is still open.
        self._heatmap_windows = []

        suffix = " (symmetrized)" if self.symmetric_diagonal is not None else ""
        self.setWindowTitle(f"Matrix -- {os.path.basename(path)}{suffix}")
        self.resize(800, 500)

        self.figure = Figure()
        self.axes = self.figure.add_subplot(111)
        self.canvas = FigureCanvasQTAgg(self.figure)
        from main_window import _TrimmedNavigationToolbar  # local: avoids a circular import with main_window.py

        self.nav_toolbar = _TrimmedNavigationToolbar(self.canvas, self, coordinates=False)
        self.nav_toolbar.addSeparator()

        self.zoom_in_action = QAction("Zoom In (+)", self)
        self.zoom_in_action.setShortcut("Ctrl+=")
        self.zoom_in_action.triggered.connect(lambda: self._zoom_x(1 / ZOOM_FACTOR))
        self.nav_toolbar.addAction(self.zoom_in_action)

        self.zoom_out_action = QAction("Zoom Out (-)", self)
        self.zoom_out_action.setShortcut("Ctrl+-")
        self.zoom_out_action.triggered.connect(lambda: self._zoom_x(ZOOM_FACTOR))
        self.nav_toolbar.addAction(self.zoom_out_action)

        self.goto_action = QAction("Go To...", self)
        # Same key as the main window's: a projection is a spectrum view and
        # the gesture must not differ between the two.
        self.goto_action.setShortcut("Ctrl+G")
        self.goto_action.triggered.connect(self.open_goto_dialog)
        self.nav_toolbar.addAction(self.goto_action)

        self.log_scale_action = QAction("Log scale Y", self)
        # Same key and behaviour as the main window's View-menu toggle --
        # the one view control that had no counterpart here, despite the
        # rule the rest of this toolbar already follows: a projection is a
        # spectrum view and must not behave differently.
        self.log_scale_action.setShortcut("Ctrl+Y")
        self.log_scale_action.setCheckable(True)
        self.log_scale_action.toggled.connect(self._on_log_scale_toggled)
        self.nav_toolbar.addAction(self.log_scale_action)

        self.full_view_action = QAction("Full View", self)
        self.full_view_action.setShortcut("Ctrl+0")
        self.full_view_action.triggered.connect(self._show_full_view)
        self.nav_toolbar.addAction(self.full_view_action)

        self.canvas.mpl_connect("scroll_event", self._on_scroll)
        self._pan_last_px = None
        self.canvas.mpl_connect("button_press_event", self._on_pan_press)
        self.canvas.mpl_connect("button_release_event", self._on_pan_release)
        self.canvas.mpl_connect("motion_notify_event", self._on_mouse_move)

        self.axis_selector = QComboBox()
        self.axis_selector.addItem("X projection", "x")
        self.axis_selector.addItem("Y projection", "y")
        self.axis_selector.currentIndexChanged.connect(self._on_axis_changed)

        self.heatmap_button = QPushButton("Show Heatmap...")
        self.heatmap_button.clicked.connect(self._open_heatmap)

        self.activate_cut_button = QPushButton("Activate Cut")
        self.activate_cut_button.setEnabled(False)
        self.activate_cut_button.setShortcut("Ctrl+Alt+C")
        self.activate_cut_button.clicked.connect(self._activate_cut)

        self.send_projection_button = QPushButton("Send Projection")
        self.send_projection_button.setToolTip(
            "Add the projection shown (X or Y) to the main window as a "
            "spectrum, with its variance and channel axis")
        self.send_projection_button.clicked.connect(
            lambda _checked=False: self._send_projection())

        self.clear_marks_button = QPushButton("Clear Marks")
        self.clear_marks_button.clicked.connect(self._clear_marks)

        self.calibrate_button = QPushButton("Calibrate...")
        self.calibrate_button.setShortcut("Ctrl+L")
        self.calibrate_button.clicked.connect(self._open_calibration_dialog)

        self.symmetrize_button = QPushButton("Symmetrize...")
        self.symmetrize_button.setToolTip(
            "Build a symmetric matrix S = M + Mᵀ in a new window, with Y "
            "first put on X's scale")
        self.symmetrize_button.clicked.connect(self._open_symmetrize_dialog)

        self.rebin_button = QPushButton("Rebin...")
        self.rebin_button.setToolTip(
            "Sum blocks of bins, X and Y by their own factors, into a new "
            "matrix in a new window")
        self.rebin_button.clicked.connect(self._open_rebin_dialog)

        # Says where the error bars of projections and cuts come from.
        self.variance_label = QLabel("Variance: P + w²R")
        self.variance_label.setToolTip(
            "This matrix carries its per-cell variance (P + w² R of the "
            "random subtraction). Projections and cuts take their error bars "
            "from it instead of from the counts.")
        self.variance_label.setVisible(self.variance is not None)

        if self.symmetric_diagonal is not None:
            # X and Y are identical by construction, so offering both would
            # only invite the question of which one to use.
            self.axis_selector.setEnabled(False)
            self.axis_selector.setToolTip(
                "Symmetrized: the X and Y projections are identical")
            self.symmetrize_button.setEnabled(False)
            self.symmetrize_button.setToolTip("This matrix is already symmetrized")

        top_bar = QHBoxLayout()
        top_bar.addWidget(QLabel("Working on:"))
        top_bar.addWidget(self.axis_selector)
        top_bar.addStretch()
        top_bar.addWidget(self.clear_marks_button)
        top_bar.addWidget(self.calibrate_button)
        top_bar.addWidget(self.activate_cut_button)
        top_bar.addWidget(self.send_projection_button)
        top_bar.addWidget(self.heatmap_button)
        top_bar.addWidget(self.symmetrize_button)
        top_bar.addWidget(self.rebin_button)
        top_bar.addWidget(self.variance_label)

        container = QWidget()
        layout = QVBoxLayout(container)
        layout.addLayout(top_bar)
        layout.addWidget(self.nav_toolbar)
        # Stretch 1: all spare height goes to the plot. Without it a
        # maximized panel shared the height among the button row, the
        # toolbar and the plot, leaving the buttons floating in a gap
        # (7.0.3).
        layout.addWidget(self.canvas, 1)
        self.setCentralWidget(container)

        self.cut_controller = MatrixCutController(self)

        self.fit_controller = FitModeController(self)
        self.fit_controller.build_results_panel()
        self.fit_controller.build_parameters_panel()

        self.fit_button = QAction("Fit", self)
        self.fit_button.setShortcut("Ctrl+F")
        self.fit_button.setEnabled(False)
        self.fit_button.triggered.connect(self.fit_controller.run_fit)
        self.addAction(self.fit_button)

        self.clear_fit_button = QAction("Clear", self)
        self.clear_fit_button.setShortcut("Ctrl+C")
        self.clear_fit_button.triggered.connect(self._clear_everything)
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

        # FitModeController.__init__ only wires up the canvas's keyboard
        # (held-key) event filter -- it deliberately leaves connecting its
        # on_click to the canvas's button_press_event to the owning
        # window, exactly as main_window.py itself does
        # (self.canvas.mpl_connect("button_press_event", self._on_canvas_click),
        # where _on_canvas_click just delegates to fit_controller.on_click).
        # Without this, b/r/p marking would silently do nothing: MatrixCutController's
        # own on_click (connected above, in its own __init__) only handles its
        # "cut"/"gate_bg" held-key states and returns immediately for anything
        # else, so nothing else on this canvas would ever route a click to
        # fit_controller.on_click.
        self.canvas.mpl_connect("button_press_event", self.fit_controller.on_click)

        self._plot_data()
        # _plot_data() above already styles self.axes correctly via
        # self.main_window._theme (see style_axes call in _plot_data),
        # but this panel's own nav_toolbar has never had its palette or
        # built-in icons touched at all up to this point -- without this
        # call, a panel opened while the app is ALREADY in dark theme
        # would still start out with light-mode Home/Pan/Save icons
        # (Qt's untouched default palette) until the next theme toggle
        # happened to sweep it up. See _refresh_theme below. (It harmlessly
        # re-styles self.axes and redraws a second time too -- not split
        # into a toolbar-only path to avoid a third code path for what's
        # a cheap, one-time-at-construction cost.)
        self._refresh_theme()

    def _rebuild_spectra(self):
        """Wraps the current working-axis projection as a single
        LoadedSpectrum so FitModeController (duck-typed against this
        window, see the fit-integration task) can operate on it exactly
        as it does on MainWindow's own spectra list. Always exactly one
        entry, always active and visible -- there is no concept of
        multiple or hidden "spectra" in this window.

        The colour comes from _projection_color, and has to stay a strict
        "#RRGGBB" hex string rather than a matplotlib named colour like
        "tab:blue" (which this once read): FitModeController.draw_committed_fits
        unconditionally derives its fit/background-line colours from
        spectrum.color via theme.fit_drawing_colors, whose _hex_to_rgb01
        raises ValueError on a named colour. That call is reached whenever a
        fit is drawn here, so a named colour would be a crash waiting for
        the first fit rather than a cosmetic difference."""
        data = self.projections[self.working_axis]
        # .path must stay path-shaped, not a free-form label: fit_export.auto_log_path
        # and fit_mode.py's "Export Fit Report" default filename both derive a stem via
        # os.path.splitext(os.path.basename(...)) -- a label like "gg.mtx x projection"
        # gets misparsed as stem "gg" with extension ".mtx x projection", losing the
        # axis entirely, and its empty os.path.dirname sends auto-log writes to the
        # process's cwd instead of next to this real matrix file.
        root, ext = os.path.splitext(self.path)
        path = f"{root}_{self.working_axis}_projection{ext}"
        spectrum = LoadedSpectrum(path, data, color=self._projection_color(),
                                  variance=self.projection_variances.get(self.working_axis))
        spectrum.axis = self.channel_axes[self.working_axis]
        spectrum.active = True
        self.spectra = [spectrum]

    def _calibration_default_path(self):
        return self._calibration_path_for(self.path)

    def _projection_color(self):
        """A projection is a spectrum, so in light theme it takes the first
        colour off the same ramp the main window's first spectrum gets.
        Dark theme keeps the blue this panel has always drawn -- 5.2.6
        changed the light palette only."""
        if self._theme == "dark":
            return DARK_PROJECTION_COLOR
        return next_color(0, self._theme)

    @property
    def _calibration(self):
        return self.main_window._calibration

    @_calibration.setter
    def _calibration(self, value):
        self.main_window._calibration = value

    @property
    def _calibration_active(self):
        return self.main_window._calibration_active

    @_calibration_active.setter
    def _calibration_active(self, value):
        self.main_window._calibration_active = value

    @property
    def _theme(self):
        # FitModeController.draw_committed_fits reads self.main_window._theme
        # via getattr(..., "light") -- without this property, that always
        # silently falls back to "light" when "main_window" is actually this
        # panel (MatrixPanel has no _theme attribute of its own), regardless
        # of the app's real active theme. Delegating, same pattern as
        # _calibration/_calibration_active above, keeps fit/integration
        # overlay colors correctly matched to the real theme in dark mode.
        return self.main_window._theme

    def _refresh_theme(self):
        """Re-applies the current theme to this panel's own plot axes
        and its own nav_toolbar's palette/built-in icons, then redraws.
        Called from main_window._apply_theme's loop over every open
        MatrixPanel, the same way main_window._apply_calibration_change
        already loops over main_window._matrix_panels to push a
        calibration change out to each one -- needed because this panel
        builds its own separate Figure/Axes and its own separate
        NavigationToolbar2QT, entirely independent of MainWindow's own,
        so neither one follows a theme change made anywhere else on its
        own (confirmed empirically: both this toolbar's built-in icon
        bytes and this panel's axes facecolor stayed byte-for-byte
        unchanged across a MainWindow theme toggle before this fix).

        The projection trace IS re-coloured here, which is why this
        replots rather than restyling the axes and redrawing: since 5.2.6
        the light theme's first colour is red while dark theme keeps this
        panel's long-standing blue, so a theme toggle has to move the
        trace. preserve_view=True keeps the current x range, and the
        replot's nav_toolbar.update()/push_current() is the same zoom-
        history reset that MainWindow._on_theme_toggled already performs by
        calling its own _plot_data(preserve_view=True)."""
        style_nav_toolbar_palette(self.nav_toolbar, self._theme)
        refresh_builtin_toolbar_icons(self.nav_toolbar)
        self.spectra[0].color = self._projection_color()
        self._plot_data(preserve_view=True)


    def _apply_calibration_change(self, new_calibration, new_active):
        # Delegates to main_window's own _apply_calibration_change rather
        # than reimplementing a subset of it. That method already: (a)
        # round-trips ITS OWN view through channel space computed from
        # the OLD calibration before overwriting it, so the same
        # detector region stays in view there under the new calibration;
        # (b) updates its own toolbar/menu calibration indicators and
        # refreshes its Fit Parameters panel; (c) redraws every panel in
        # main_window._matrix_panels -- which includes this one, in real
        # usage (MatrixPanel is only ever constructed via
        # main_window._open_matrix_panel, which registers it there).
        #
        # But that delegated call knows nothing about THIS panel's own
        # zoom state, so this panel's own view is captured and
        # round-tripped here, following the exact same pattern -- and for
        # the exact same reason: channel_bounds MUST be computed from
        # old_xlim BEFORE main_window._apply_calibration_change runs,
        # since that call is what overwrites the shared calibration state
        # (self._calibration/_calibration_active are properties
        # delegating straight to main_window's) that display_to_channel
        # reads. Computing channel_bounds after that call would silently
        # interpret old_xlim's numbers under the NEW calibration instead
        # of the OLD one they actually came from -- the exact bug already
        # found and fixed once in Task 3's code review (see
        # main_window._apply_calibration_change's own docstring/comment).
        # The final self._plot_data(xlim_override=...) is a deliberate,
        # cheap belt-and-suspenders redraw of this panel's own canvas at
        # the round-tripped bounds, not reliant on the
        # main_window._matrix_panels registration loop for correctness.
        old_xlim = self.axes.get_xlim()
        channel_bounds = (self.display_to_channel(old_xlim[0]), self.display_to_channel(old_xlim[1]))
        self.main_window._apply_calibration_change(new_calibration, new_active)
        new_xlim = (self.channel_to_display(channel_bounds[0]), self.channel_to_display(channel_bounds[1]))
        self._plot_data(xlim_override=new_xlim)
        self.fit_controller.refresh_parameters_panel_calibration()

    def _on_scroll(self, event):
        if event.inaxes != self.axes or event.xdata is None:
            return
        # Gentler than the toolbar buttons, and proportional to how
        # far the wheel actually turned -- see wheel_zoom_factor.
        self._zoom_x(wheel_zoom_factor(event), center=event.xdata)

    def _zoom_x(self, factor, center=None):
        spectrum = self.spectra[0]
        xlim = self.axes.get_xlim()
        max_channel = len(spectrum.data) - 1
        display_lo = self.channel_to_display(0)
        display_hi = self.channel_to_display(max_channel)
        display_lo, display_hi = min(display_lo, display_hi), max(display_lo, display_hi)
        # Shared with the main window -- see calibration_view.zoomed_limits.
        new_xlim = zoomed_limits(xlim, factor, center, display_lo, display_hi)
        self.axes.set_xlim(new_xlim)
        self._autoscale_y(new_xlim)
        # draw_idle for the same reason as main_window._zoom_x: a mouse
        # wheel emits events faster than a full render completes, so
        # drawing synchronously makes the view lag the wheel by one full
        # render per tick. Coalesced into one instead.
        self.canvas.draw_idle()
        self.nav_toolbar.push_current()

    def _pan_button_is_active(self, event):
        """Whether this press starts a drag-pan.

        Shares the main window's rule (spectrum.pan_button_is_active) --
        the projection view is a spectrum view and must not behave
        differently. BOTH controllers are passed: this panel carries cut
        marking (C/G) as well as fit marking, and either one holding a key
        must stop a drag from moving the view mid-mark.
        """
        return pan_button_is_active(
            event, self.axes, self.nav_toolbar,
            (self.cut_controller, self.fit_controller),
        )

    def _on_mouse_move(self, event):
        """Pan during a drag; otherwise show the cursor position in the
        status bar the way the main window does -- channel, energy when a
        calibration is active, and the counts of the projection shown.
        This handler used to be _pan_to alone, so the projection view had
        no readout at all."""
        if self._pan_last_px is not None:
            self._pan_to(event)
            return
        # A fit or integration message is showing; let it run its time,
        # exactly as main_window._on_mouse_move does.
        if time.monotonic() < self.fit_controller._status_message_until:
            return
        if event.inaxes != self.axes or event.xdata is None or not self.spectra:
            self.statusBar().clearMessage()
            return
        # The bin under the cursor, and the detector channel shown for it.
        channel = int(round(self.display_to_channel(event.xdata)))
        raw = int(round(float(self.display_to_raw(event.xdata))))
        if self._calibration_active:
            parts = [f"Channel: {raw}  Energy: {event.xdata:.2f} keV"]
        else:
            parts = [f"Channel: {raw}"]
        data = self.spectra[0].data
        label = self.axis_selector.currentText()
        if 0 <= channel < len(data):
            parts.append(f"{label}: {count_text(data[channel])}")
        else:
            parts.append(f"{label}: -")
        self.statusBar().showMessage("  |  ".join(parts))

    # _pan_to, _show_full_view and _autoscale_y: calibration_view.
    # SpectrumViewMixin, shared with the main window (7.1.0). The
    # projection is this panel's one spectrum, always active and visible.

    def _on_log_scale_toggled(self, checked):
        self._plot_data(preserve_view=True)

    def _on_axis_changed(self, index):
        self.working_axis = self.axis_selector.itemData(index)
        self._rebuild_spectra()
        # redraw=False: _plot_data() below clears the axes and repaints
        # from scratch, so a draw here would only render the outgoing
        # projection for one discarded frame.
        self.cut_controller.clear(redraw=False)
        self.fit_controller.reset_marks()
        self._plot_data()

    def _plot_data(self, preserve_view=False, xlim_override=None):
        saved_xlim = self.axes.get_xlim() if preserve_view else None
        self.axes.clear()
        style_axes(self.axes, self.main_window._theme)
        spectrum = self.spectra[0]
        # Cached read-only channel axis, as in main_window._plot_data.
        channels = channel_indices(len(spectrum.data))
        x = self.channel_to_display(channels)
        # No linewidth override: a projection is a spectrum and must be drawn
        # exactly as the main window draws one, which means matplotlib's own
        # default (1.5). This used to pass 0.8, so the same data looked
        # noticeably fainter here than in the main window -- a difference with
        # no reason behind it, and one that made the two views hard to compare
        # side by side.
        self.axes.plot(x, spectrum.data, drawstyle="steps-mid", color=spectrum.color)
        # Resolved before drawing so off-view fits can be skipped, then
        # applied below in its original place -- see main_window's
        # _plot_data for why it cannot simply be read back from the axes
        # inside the draw call.
        if xlim_override is not None:
            xlim = xlim_override
        elif saved_xlim is not None:
            xlim = saved_xlim
        else:
            xlim = (self.channel_to_display(0), self.channel_to_display(len(spectrum.data) - 1))
        self.fit_controller.draw_committed_fits(spectrum, view_xlim=xlim)
        self.fit_controller.update_results_list()
        self.draw_goto_marker()
        self.axes.set_xlabel("Energy (keV)" if self._calibration_active else f"{self.working_axis.upper()} channel")
        self.axes.set_ylabel("Counts")
        self.axes.set_yscale("log" if self.log_scale_action.isChecked() else "linear")
        self.axes.set_xlim(xlim)
        self._autoscale_y(xlim)
        self.fit_controller.redraw_marks_after_replot()
        # The cut and background marks too: they stay set, and Activate Cut
        # goes on using them (7.5.0).
        self.cut_controller._redraw_markers(redraw=False)
        self.canvas.draw()
        # Our custom zoom bypasses the toolbar's usual box-zoom/pan path,
        # matching main_window.py's own _plot_data -- without this the
        # Home button wouldn't know about this view, and after an axis
        # switch or calibration change would reapply a now-nonsensical
        # old view (a different projection's or a different calibration's
        # raw xlim/ylim numbers) instead of resetting the history.
        self.nav_toolbar.update()
        self.nav_toolbar.push_current()
        self._update_fit_mode_availability()

    def _update_fit_mode_availability(self):
        self.fit_button.setEnabled(self.fit_controller.state.ready_to_fit())
        self.integrate_button.setEnabled(self.fit_controller.state.ready_to_integrate())

    def _clear_marks(self):
        self.cut_controller.clear()

    def _clear_everything(self):
        """Ctrl+C in a matrix panel.

        Does what the Clear Marks button does to the cut and background
        marks, AND what Ctrl+C has always done to fit marks and committed
        fits. Previously it only did the latter, so cut/background marks
        survived it -- and because a replot drops their artists without
        redrawing them, they could vanish from the plot while the state
        still held them and Activate Cut stayed enabled. One key now
        leaves the panel genuinely clear.

        redraw=False on the cut clear because fit_controller.clear()
        replots the whole panel immediately afterwards; drawing twice
        would only paint a frame nobody sees.
        """
        self.cut_controller.clear(redraw=False)
        self.fit_controller.clear()

    def _update_activate_button(self):
        self.activate_cut_button.setEnabled(bool(self.cut_controller.state.cut_regions))

    def _activate_cut(self):
        from matrix_cut import compute_cut_with_variance

        state = self.cut_controller.state
        # The variance travels with the cut so a fit on it is weighted by
        # the real uncertainty rather than sqrt(counts) -- see
        # compute_cut_with_variance for why the two differ.
        result, variance = compute_cut_with_variance(
            self.matrix, self.working_axis, state.cut_regions, state.bg_regions,
            diagonal_twice=self.symmetric_diagonal,
            # The matrix's own per-cell variance when it has one (7.0.1):
            # Var(net) = Var(cut) + f² Var(bg) summed from it.
            cell_variance=self.variance,
        )
        # Path-shaped, not a free-form label -- same rationale and same
        # fix shape as _rebuild_spectra's own path construction above.
        # The region bounds used to be embedded as raw .1f floats right
        # after a literal ".mtx" (e.g. "gpff.mtx y cut [3004.4, 3859.9]"),
        # and fit_export.auto_log_path's os.path.splitext(os.path.basename(...))
        # truncates at the LAST '.' in that string -- which was always
        # one of the region bounds' own decimal points (confirmed by two
        # stray "..._3859_fits.jsonl"/"..._3766_fits.jsonl" files this
        # bug left in the repo root). Merely rounding the bounds to drop
        # their decimal points is not enough by itself: with no dot left
        # in the region numbers, self.path's OWN ".mtx" dot becomes the
        # new last dot, which would make EVERY cut on the same matrix
        # collapse onto the identical auto-log file (verified:
        # splitext("gpff.mtx y cut [3004, 3860]") -> stem "gpff",
        # silently dropping the entire cut descriptor and colliding
        # different cuts' fit logs together). Keeping the real extension
        # at the very end of the constructed path -- exactly like
        # _rebuild_spectra -- avoids both failure modes: the only dot
        # left in the basename is the genuine trailing extension, so
        # splitext parses it correctly no matter what self.path's own
        # stem contains.
        root, ext = os.path.splitext(self.path)
        # Named for the SPAN the gates cover, plus how many there are when
        # it is more than one. Two different gate sets can share a span --
        # one wide gate against two narrow ones at its ends -- so the count
        # is what stops their auto-log files colliding. Still no decimal
        # point anywhere in the constructed stem, which is the constraint
        # the comment above exists for.
        gates = state.cut_regions
        suffix = f"_x{len(gates)}" if len(gates) > 1 else ""
        # min/max over ALL gate bounds, not first-marked/last-marked: the
        # list is in marking order, so gates[0]/gates[-1] named the same
        # logical cut differently depending on which gate was clicked
        # first, scattering its auto-log across two files. In detector
        # channels, the numbers the user marked against.
        gate_axis = self.channel_axes[self.working_axis]
        span_lo = to_channel(gate_axis, min(lo for lo, _hi in gates))
        span_hi = to_channel(gate_axis, max(hi for _lo, hi in gates))
        path = (
            f"{root}_{self.working_axis}_cut_"
            f"{round(span_lo)}_{round(span_hi)}{suffix}{ext}"
        )
        # The cut lies along the OTHER axis (gating on X gives a spectrum
        # of Y), so it carries that axis's channel scale.
        other = "y" if self.working_axis == "x" else "x"
        self.main_window._add_combined_spectrum(
            path, result, variance=variance, axis=self.channel_axes[other])

    def _send_projection(self):
        """Send Projection: the projection selected in the axis box goes to
        the main window as a spectrum of its own, with the variance and the
        channel axis it has here. Named like the projection shown in this
        window -- path-shaped, so the only dot is the real extension (see
        _activate_cut); a second send is suffixed by _add_combined_spectrum."""
        try:
            axis = self.working_axis
            root, ext = os.path.splitext(self.path)
            variance = self.projection_variances.get(axis)
            self.main_window._add_combined_spectrum(
                f"{root}_{axis}_projection{ext}",
                np.array(self.projections[axis]),
                variance=None if variance is None else np.array(variance),
                axis=self.channel_axes[axis])
        except Exception as exc:
            QMessageBox.critical(self, "Send Projection",
                                 f"{type(exc).__name__}: {exc}")

    def _binning_mismatch(self):
        """The reason Symmetrize refuses a matrix whose X and Y are binned
        differently (Rebin... with unequal factors, or a ROOT matrix whose
        axes have different bin widths), or None. S = M + Mᵀ adds cell
        (i, j) to cell (j, i), which only means something when bin i of X
        and bin i of Y span the same number of channels."""
        wx = _axis_width(self.channel_axes["x"])
        wy = _axis_width(self.channel_axes["y"])
        if abs(wx - wy) <= 1e-9 * max(wx, wy):
            return None
        return (f"X and Y are binned differently ({wx:g} and {wy:g} channels "
                f"per bin), so the matrix cannot be mirrored onto itself. "
                f"Rebin the original matrix with the same factor on X and Y "
                f"first, then symmetrize that.")

    def _open_symmetrize_dialog(self):
        """Symmetrize...: refuse with the reason, or ask how Y is put on X's
        scale and build the symmetric matrix in a new panel. Returns the
        dialog_utils.Flow (its value: the new panel, or None); the panel
        opens from the fold's finished (7.1.1), after this returns."""
        from dialog_utils import start_flow
        return start_flow(self._symmetrize_flow(), error_parent=self,
                          error_title="Symmetrize Matrix")

    def _symmetrize_flow(self):
        if self.gain_skipped:
            QMessageBox.information(self, "Cannot symmetrize", GAIN_SKIPPED_NO_SYMMETRIZE)
            return None
        mismatch = self._binning_mismatch()
        if mismatch is not None:
            QMessageBox.information(self, "Cannot symmetrize", mismatch)
            return None
        try:
            shared_scale = self._shared_scale_map()
            check_symmetrizable(self.matrix)
        except SymmetrizeError as exc:
            QMessageBox.information(self, "Cannot symmetrize", str(exc))
            return None
        from symmetrize_dialog import SymmetrizeDialog

        whole = holds_whole_counts(self.matrix)
        extra = {}
        if self.variance is not None:
            # A variance only survives the identity fold. A signed matrix
            # gets the signed note with the variance's fold added to it.
            extra = {"identity_note": VARIANCE_NEEDS_IDENTITY if whole
                     else f"{SIGNED_IDENTITY_NOTE} {VARIANCE_FOLDED_TOO}"}
            whole = False
        elif not whole:
            extra = {"identity_note": SIGNED_IDENTITY_NOTE}
        dialog = SymmetrizeDialog(
            self, self.projections["x"], self.projections["y"],
            axes=(self.channel_axes["x"], self.channel_axes["y"]),
            whole_counts=whole, identity=shared_scale, **extra)
        accepted = dialog.exec()
        mapping = dialog.mapping
        # Parented to this panel: deleted once read, or every Symmetrize...
        # left a dialog (and its projections) behind for the panel's life.
        dialog.deleteLater()
        if not accepted or mapping is None:
            return None
        if self.variance is not None and tuple(mapping) != (0.0, 1.0):
            QMessageBox.information(self, "Cannot symmetrize", VARIANCE_NEEDS_IDENTITY)
            return None
        result, error = yield from self._run_symmetrize(*mapping)
        if error == ANOTHER_JOB_RUNNING:
            return None         # refused, and already said so (dialog_utils.Job)
        if self._closed:
            # Closed while folding (closing the main window closes every
            # panel): open nothing, and finish the deferred delete.
            self.deleteLater()
            return None
        if error is not None:
            QMessageBox.warning(self, "Could not symmetrize", error)
            return None
        return self._open_symmetrized(*result)

    def _run_symmetrize(self, a, b):
        """Fold in a worker thread behind a progress dialog; a step of a
        flow: result, error = yield from self._run_symmetrize(a, b).

        Returns ((S, D, lost, V or None), None) or (None, error message).
        The same shape as main_window._load_matrix_with_progress: the
        outcome is read from the worker after it has finished, and the
        dialog can be neither escaped nor closed while it runs
        (dialog_utils.Job).
        """
        from dialog_utils import Job

        worker = _SymmetrizeWorker(self.matrix, a, b, self, variance=self.variance)
        self._busy = True
        try:
            # Deletes the worker and the dialog afterwards: the worker holds
            # the folded matrix (2 GiB at 16384 x 16384) until it is read.
            ran = yield Job(self, "Symmetrize Matrix", "Symmetrizing...", worker)
        finally:
            self._busy = False
        if not ran:
            # Another job is running (7.1.0); the user has been told.
            worker.result = None
            return None, ANOTHER_JOB_RUNNING
        result, error = worker.result, worker.error
        worker.result = None
        if error is None and result is None:
            error = "The fold ended without a result."
        return result, error

    def _shared_scale_map(self):
        """(a, b) of "both axes already share one scale", in bins: the
        same channel is the same bin only when both axes start at the same
        channel, which a ROOT matrix's need not (7.5.0). A shifted fold
        moves counts, so a matrix with a variance or signed counts, which
        only the exact fold may touch, is refused (SymmetrizeError)."""
        x, y = self.channel_axes["x"], self.channel_axes["y"]
        shift = float(to_index(x, to_channel(y, 0.0)))
        if abs(shift) < 1e-9:
            return 0.0, 1.0
        if self.variance is not None or not holds_whole_counts(self.matrix):
            raise SymmetrizeError(
                f"The X and Y axes start at different channels (Y {shift:g} "
                f"bins from X), so the matrix cannot be mirrored onto itself "
                f"cell by cell, which is the only way to symmetrize a matrix "
                f"with a variance or with signed or fractional counts.")
        return shift, 1.0

    def _symmetrize_with(self, a, b):
        """Fold this matrix into S = M' + M'.T (Y mapped by x = a + b*y),
        synchronously, and open it in a new panel. The seam tests use: no
        thread, no modal loop. Returns the new panel. Refuses (SymmetrizeError)
        what the dialog path refuses: unequal binnings, and a matrix with a
        variance under any map but the identity."""
        if self.gain_skipped:
            raise SymmetrizeError(GAIN_SKIPPED_NO_SYMMETRIZE)
        mismatch = self._binning_mismatch()
        if mismatch is not None:
            raise SymmetrizeError(mismatch)
        if self.variance is not None and (a, b) != (0.0, 1.0):
            raise SymmetrizeError(VARIANCE_NEEDS_IDENTITY)
        folded = None if self.variance is None else self.variance.folded()
        return self._open_symmetrized(*symmetrize(self.matrix, a, b), folded)

    def _open_symmetrized(self, matrix, diagonal, lost, variance=None):
        """Open the folded matrix in a new panel; report dropped counts.
        `variance` is the folded V + Vᵀ when this matrix carries one."""
        # The real extension stays last, for the same reason as the cut
        # and projection paths: fit_export.auto_log_path splits on the last
        # dot of the basename.
        root, ext = os.path.splitext(self.path)
        # Y was put on X's scale, so both axes of S are X's.
        x_axis = self.channel_axes["x"]
        extra = {} if variance is None else {"variance": variance}
        panel = self.main_window._open_matrix_panel(
            f"{root}_sym{ext}", matrix=matrix, symmetric_diagonal=diagonal,
            axes=(x_axis, x_axis), **extra)
        if lost:
            total = int(self.matrix.sum())
            QMessageBox.information(
                panel, "Symmetrized",
                f"{lost} counts ({100.0 * lost / total:.2f}% of {total}) fell "
                f"outside the matrix once Y was put on X's scale, and were "
                f"left out.")
        return panel

    # ------------------------------------------------------------ Rebin...
    def _rebin_problem(self, fx, fy):
        """Why (fx, fy) cannot be applied to this matrix, or None: a bad
        factor, unequal factors on a symmetrized matrix, or not enough
        memory for the result (matrix, plus its variance when it has one)."""
        try:
            fx, fy = check_factors(np.shape(self.matrix), fx, fy)
        except RebinError as exc:
            return str(exc)
        if self.symmetric_diagonal is not None and fx != fy:
            return ("This matrix is symmetrized, so it can only be rebinned "
                    "with the same factor on X and Y (it then stays symmetric).")
        ny, nx = rebinned_shape(np.shape(self.matrix), fx, fy)
        needed = ny * nx * 8 + REBIN_OVERHEAD_BYTES
        if self.variance is not None:
            needed += variance_bytes((ny, nx), min(self.variance.nnz, ny * nx))
        return system_memory.shortfall_message(
            f"Rebinning to {nx:,} x {ny:,} cells", needed)

    def _rebin_arrays(self, fx, fy, progress=None, source=None):
        """(rebinned matrix, counts left out, rebinned variance or None).
        `source` is (matrix, variance) to rebin instead of this panel's own:
        the worker is handed them before it starts, so a panel closed
        while it runs (which releases its matrix) cannot pull them away."""
        matrix, variance = source if source is not None else (self.matrix, self.variance)
        rebinned, left_out = rebin_dense(matrix, fx, fy, progress=progress)
        variance = None if variance is None else variance.rebinned(fx, fy)
        return rebinned, left_out, variance

    def _open_rebin_dialog(self):
        """Rebin...: ask for the X and Y factors, rebin on a worker thread
        behind a progress dialog, and open the result in a new panel.
        Returns the dialog_utils.Flow (its value: the new panel, or None);
        the panel opens from the job's finished (7.1.1), after this
        returns."""
        from dialog_utils import start_flow
        return start_flow(self._rebin_flow(), error_parent=self,
                          error_title="Rebin Matrix")

    def _rebin_flow(self):
        try:
            from listmode_session import progress_job
            from rebin_dialog import RebinDialog

            dialog = RebinDialog(
                self, np.shape(self.matrix),
                axes=(self.channel_axes["x"], self.channel_axes["y"]),
                symmetrized=self.symmetric_diagonal is not None)
            accepted = dialog.exec()
            factors = dialog.factors
            # Parented to this panel: deleted once read, or every Rebin...
            # left a dialog behind for the panel's life.
            dialog.deleteLater()
            if not accepted or factors is None:
                return None
            fx, fy = factors
            problem = self._rebin_problem(fx, fy)
            if problem:
                QMessageBox.warning(self, "Cannot rebin", problem)
                return None
            source = (self.matrix, self.variance)
            self._busy = True
            try:
                # Not a list-mode sort job: quitting abandons it (sort_job).
                result, error = yield from progress_job(
                    self, "Rebin Matrix", "Rebinning the matrix…",
                    lambda progress: self._rebin_arrays(fx, fy, progress, source),
                    sort_job=False)
            finally:
                self._busy = False
                del source
            if error == ANOTHER_JOB_RUNNING:
                return None     # refused, and already said so (dialog_utils.Job)
            if self._closed:
                # Closed while rebinning (closing the main window closes
                # every panel): open nothing, and finish the deferred delete.
                self.deleteLater()
                return None
            if error is not None:
                QMessageBox.warning(self, "Could not rebin", error)
                return None
            return self._open_rebinned(fx, fy, *result)
        except Exception as exc:  # a slot must never swallow it
            QMessageBox.critical(self, "Rebin Matrix", f"{type(exc).__name__}: {exc}")
            return None

    def _rebin_with(self, fx, fy):
        """Rebin synchronously and open the result: the seam tests use.
        Raises RebinError for what the dialog path would refuse."""
        problem = self._rebin_problem(fx, fy)
        if problem:
            raise RebinError(problem)
        return self._open_rebinned(fx, fy, *self._rebin_arrays(fx, fy))

    def _open_rebinned(self, fx, fy, matrix, left_out, variance):
        """The rebinned matrix in a new panel, each axis on its own
        rebinned ChannelAxis. A symmetrized source (equal factors only)
        gives a symmetrized result: its D is diag(S')/2, as for any
        S = M + Mᵀ. Counts left out in a remainder are reported."""
        root, ext = os.path.splitext(self.path)
        axes = (rebinned_axis(self.channel_axes["x"], fx),
                rebinned_axis(self.channel_axes["y"], fy))
        diagonal = None
        if self.symmetric_diagonal is not None:
            d = np.diag(matrix)
            diagonal = d // 2 if d.dtype.kind in "iu" else d / 2.0
        extra = {} if variance is None else {"variance": variance}
        if self.gain_skipped:
            extra["gain_skipped"] = True
        panel = self.main_window._open_matrix_panel(
            f"{root}{binning_suffix(fx, fy)}{ext}", matrix=matrix,
            symmetric_diagonal=diagonal, axes=axes, **extra)
        if left_out:
            QMessageBox.information(
                panel, "Rebinned",
                f"Rebinned {binning_text(fx, fy)}. The last bins of an axis "
                f"that do not fill a whole new bin were left out; they held "
                f"{left_out:g} counts.")
        return panel

    def _open_heatmap(self):
        from matrix_heatmap import MatrixHeatmapWindow

        window = MatrixHeatmapWindow(self.matrix, self.path, self.main_window._theme, self,
                                     axes=(self.channel_axes["x"], self.channel_axes["y"]))
        self._heatmap_windows.append(window)
        window.show()

    def showEvent(self, event):
        super().showEvent(event)
        # Same rationale as MainWindow.showEvent: hold-C/hold-G marking
        # depends on the canvas holding keyboard focus, and the top bar's
        # combo box/buttons are focusable widgets that can claim initial
        # focus on some window managers before the user has ever hovered
        # the canvas (figure_enter_event alone wouldn't cover that case).
        self.canvas.setFocus()

    def _on_activated(self):
        self.main_window.setEnabled(False)
        # Generalizes MainWindow._on_activated's own loop to the
        # multi-panel case: with two or more matrix panels open,
        # activating this one must disable every OTHER panel too, not
        # just MainWindow -- otherwise two panels could end up enabled
        # simultaneously, breaking the "activating one disables the
        # other" guarantee for anything beyond exactly one panel.
        for panel in self.main_window._matrix_panels:
            if panel is not self:
                panel.setEnabled(False)
        self.setEnabled(True)

    def changeEvent(self, event):
        super().changeEvent(event)
        if event.type() == QEvent.Type.WindowActivate:
            self._on_activated()

    def closeEvent(self, event):
        # Same parentless-top-level-window concern as MainWindow.closeEvent:
        # a MatrixHeatmapWindow left open would keep the app from quitting
        # even after this panel (and MainWindow) are both closed.
        for window in list(self._heatmap_windows):
            window.close()
        super().closeEvent(event)
        if self in self.main_window._matrix_panels:
            self.main_window._matrix_panels.remove(self)
        # Only fall back to re-enabling MainWindow if nothing else in the
        # exclusivity group is currently enabled. With a single panel this
        # is always true (MainWindow was the one disabled), but with two
        # or more panels open, closing a PANEL THAT WASN'T THE ACTIVE ONE
        # must not steal focus-exclusivity away from whichever window
        # (MainWindow or another panel) is actually still active.
        others_enabled = self.main_window.isEnabled() or any(
            panel.isEnabled() for panel in self.main_window._matrix_panels
        )
        if not others_enabled:
            self.main_window.setEnabled(True)

        # Release the decoded matrix explicitly.
        #
        # Closing a window does not destroy it. This panel is a
        # parentless top-level widget, so Qt never owned it, and the Qt
        # signal connections made in __init__ capture `self` in closures
        # that outlive the close -- the object stays reachable and its
        # matrix stays resident. Measured before this: opening and
        # closing the same 8192x8192 matrix three times left three live
        # panels holding 1.6 GB between them, growing without bound for
        # as long as the session lasts. The _matrix_panels bookkeeping
        # above was already correct; it is the payload that lingered.
        #
        # Dropping the references here rather than relying on the widget
        # being collected: whether the panel itself is freed depends on
        # Qt/Python ownership details that are easy to regress, while an
        # explicit release frees the memory that actually matters either
        # way. Safe because every reader of self.matrix
        # (_rebuild_spectra, _activate_cut, the heatmap) is a user action
        # on an OPEN panel, and this panel is hidden and de-registered by
        # the time we get here. The heatmap windows closed above hold
        # their own reference to the same array, which is why they are
        # closed first.
        self.matrix = None
        self.projections = {}
        self.variance = None
        self.projection_variances = {}
        # And destroy the panel itself (7.0.1): closing only hid it, and
        # every closed panel kept its canvas, toolbar and figure -- about
        # 7 MB of native memory each -- for the rest of the session. It is
        # out of main_window._matrix_panels by now, which is the only list
        # that holds panels. While a Rebin... or Symmetrize... job is
        # still running, the deletion waits for it: the job's
        # continuation is this panel's code (7.1.1; dialog_utils.Job has
        # taken the worker out of the panel, so deleting the panel could
        # not stop the thread, but the continuation would then run on a
        # deleted panel).
        self._closed = True
        if not self._busy:
            self.deleteLater()
