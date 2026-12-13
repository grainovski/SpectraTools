"""The gain-shift review of step 3 (7.0.2): one row per later file.

Opened from step 3's "Later files: gain shift" box. It sorts each later
file's singles (once; they are cached on the session), measures the
shift of both detectors against the first file with gain_shift, and
shows the result before anything is sorted:

* a table -- per file, how far each reference line moved in each
  detector, the straight line that puts it back, and the status -- with
  a Use box per file (a file whose measurement failed cannot be ticked;
  it is sorted uncorrected) and Remove file, which drops the file from
  the sort altogether;
* a plot of the shift at each line against the file number, CH0 above
  CH1, so a steady drift and a jump look different at a glance.

Nothing here is applied until the step is left with Next and step 5
sorts; Remove file takes effect at once (the session's file list is
changed and the step-5 results are forgotten).
"""

import os

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

import gain_shift
import plot_zoom
from dialog_utils import start_flow
from listmode_session import pairs_cache_budget, progress_job
from theme import style_axes


def sort_later_singles(session, paths, progress):
    """{path: Singles} of the later files at `paths`, sorted with step 1's
    flags and channels (the function step 5 uses, singles only). Runs on
    a worker; `progress(done, total)` counts files."""
    return sort_later_files(session, paths, progress)[0]


def sort_later_files(session, paths, progress, pairs_budget=0):
    """({path: Singles}, {path: listmode_sort.PackedPairs}) of the later
    files at `paths`, sorted with step 1's choices on a worker.

    7.3.0 audit, P5: while `pairs_budget` bytes are left, a file is
    paired in the same pass as its singles and its pairs are kept
    (packed) for step 5, which then need not read the file again -- 28%
    less time over steps 3 and 5. A file whose pairs do not fit is
    dropped from the cache and every file after it is sorted singles-only,
    as before; step 5 reads those again. The singles are the same either
    way (one SinglesAccumulator, sort_singles_and_pairs)."""
    from listmode_output_dialog import _sort_further_file
    from listmode_sort import pack_pairs

    by_path = {f.path: f for f in session.more_files}
    out, pairs_out = {}, {}
    left = int(pairs_budget)
    key = session.pairing_key()
    for k, path in enumerate(paths):
        progress(k, len(paths))
        lm = by_path[path].listmode
        if left > 0:
            singles, pairs = _sort_further_file(session, lm, None)
            packed = pack_pairs(pairs, key)
            del pairs
            if packed.nbytes <= left:
                pairs_out[path] = packed
                left -= packed.nbytes
            else:
                left = 0
            del packed
        else:
            singles, _none = _sort_further_file(session, lm, None, pairs=False)
        out[path] = singles
    progress(len(paths), len(paths))
    return out, pairs_out


def sort_and_measure(session, gain, paths, cached, sensitivity, cutoff, progress,
                     pairs_budget=0, mode=gain_shift.GAIN_PAIRS):
    """({path: Singles} newly sorted, {path: PackedPairs} newly cached,
    {path: FileShift}) for the later files at `paths`: the singles not in
    `cached` are sorted (step 1's flags and channels; their pairs too,
    within `pairs_budget` bytes -- sort_later_files), then every file is
    measured against `gain`.
    Runs on a worker (7.1.0: measuring took ~12 s per file at the lowest
    sensitivity, on the GUI thread, with nothing on screen); it only
    reads the session, and the caller stores both results on the GUI
    thread. `progress(done, total)` counts files sorted plus files
    measured.

    `mode` (7.4.1) is the reference: gain_shift.GAIN_PAIRS, the gain
    match's included pairs, or gain_shift.FIRST_FILE, the peaks found in
    file 1's own singles (session.singles), built once here; it raises
    gain_shift.GainShiftError when file 1's singles are not sorted or show
    too few peaks."""
    if mode == gain_shift.FIRST_FILE:
        reference = gain_shift.first_file_reference(
            session.path, session.singles, gain, x_channel=session.x_channel,
            y_channel=session.y_channel, nchan=int(session.nchan),
            sensitivity=sensitivity, cutoff=cutoff)
    else:
        reference = gain_shift.pairs_reference(gain)
    to_sort = [p for p in paths if p not in cached]
    total = len(to_sort) + len(paths)
    sorted_, pairs = {}, {}
    if to_sort:
        sorted_, pairs = sort_later_files(session, to_sort,
                                          lambda done, _n: progress(done, total),
                                          pairs_budget)
    singles = dict(cached)
    singles.update(sorted_)
    measured = {}
    for k, path in enumerate(paths):
        progress(len(to_sort) + k, total)
        measured[path] = gain_shift.measure_file(
            path, singles[path], gain, x_channel=session.x_channel,
            y_channel=session.y_channel, nchan=int(session.nchan),
            sensitivity=sensitivity, cutoff=cutoff, reference=reference)
    progress(total, total)
    return sorted_, pairs, measured


class GainShiftDialog(QDialog):
    """Review of the later files' gain shifts; a modal child of step 3."""

    COLUMNS = ("Use", "File", "CH0 shift at lines (ch)", "CH0 correction",
               "CH1 shift at lines (ch)", "CH1 correction", "Status")

    def __init__(self, step_dialog):
        super().__init__(step_dialog)
        self.step = step_dialog
        self.session = step_dialog.session
        self._theme = step_dialog._theme
        self._updating = False
        self.setWindowTitle("Gain-Shift Tracking — Later Files")
        # Modal to step 3 only (7.0.3): setModal(True) made it application-
        # modal, freezing the main window while the table was open.
        self.setWindowModality(Qt.WindowModality.WindowModal)
        self.resize(1250, 800)
        layout = QVBoxLayout(self)
        self.intro = QLabel(step_dialog._ch(_intro_text(
            step_dialog.shift_reference_mode(), step_dialog.file1_tie_text())))
        self.intro.setWordWrap(True)
        layout.addWidget(self.intro)
        self.status = QLabel("")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.table = QTableWidget(0, len(self.COLUMNS))
        self.table.setHorizontalHeaderLabels([step_dialog._ch(c) for c in self.COLUMNS])
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.itemChanged.connect(self._on_item_changed)
        layout.addWidget(self.table, 1)
        self.figure = Figure(figsize=(11.0, 4.5))
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.y_axes = self.figure.add_subplot(1, 2, 1)
        self.x_axes = self.figure.add_subplot(1, 2, 2)
        self.toolbar = plot_zoom.add_toolbar(self, self.canvas, self._theme)
        layout.addWidget(self.toolbar)
        layout.addWidget(self.canvas, 1)
        buttons = QHBoxLayout()
        self.remeasure_button = QPushButton("Measure all again")
        self.remeasure_button.setToolTip(
            "Measure every later file again with step 3's current sensitivity "
            "and low-channel cutoff (the singles are not sorted again).")
        self.remeasure_button.clicked.connect(self._on_remeasure_clicked)
        self.remove_button = QPushButton("Remove file from the sort")
        self.remove_button.clicked.connect(self._on_remove_clicked)
        self.close_button = QPushButton("Close")
        self.close_button.setDefault(True)
        self.close_button.clicked.connect(self.accept)
        buttons.addWidget(self.remeasure_button)
        buttons.addWidget(self.remove_button)
        buttons.addStretch(1)
        buttons.addWidget(self.close_button)
        layout.addLayout(buttons)
        self.refresh()

    # ---------------------------------------------------------- measuring

    def measure_missing_flow(self):
        """Measure the later files with no measurement against the
        current gain match (step 3 runs it inside its own flow)."""
        missing = self.step.unmeasured_files()
        if missing:
            return (yield from self.measure_flow(paths=missing))
        self.refresh()
        return True

    def measure(self, paths=None, all_files=False):
        """Sort what is not cached and measure `paths` (all later files
        with all_files). Returns a dialog_utils.Flow whose value is True
        when every measurement ran (a file whose peaks cannot be paired
        still counts: it is shown failed). The results are stored from
        the job's finished (7.1.1), after this returns."""
        return start_flow(self.measure_flow(paths, all_files), error_parent=self,
                          error_title="Gain-Shift Tracking")

    def measure_flow(self, paths=None, all_files=False):
        s = self.session
        if all_files or paths is None:
            paths = [f.path for f in s.more_files]
        gain = self.step.gain
        if gain is None:
            self.status.setText("There is no gain match to measure against.")
            return False
        paths = list(paths)
        cached = dict(s.shift_singles)
        n_sort = sum(1 for p in paths if p not in cached)
        label = (f"Sorting the singles of {n_sort} later file(s) and measuring "
                 f"{len(paths)}..." if n_sort else
                 f"Measuring the gain shift of {len(paths)} later file(s)...")
        sensitivity = float(self.step.sensitivity.value())
        cutoff = float(self.step.cutoff.value())
        # The reference on screen in step 3 (7.4.1), on the session too, so
        # the stored keys and every later check agree.
        mode = self.step.shift_reference_mode()
        self.step._store_shift_reference()
        # What is left of the pairs cache's budget (P5), after dropping
        # files no longer in the sort.
        s.keep_cached_pairs_of(f.path for f in s.more_files)
        pairs_budget = max(0, pairs_cache_budget() - s.cached_pairs_bytes())
        # Sorting AND measuring on the worker (7.1.0); the results are
        # stored here, on the GUI thread, once it is done.
        # Before the review window is shown (measure_missing_flow runs ahead of
        # exec) the progress dialog belongs to step 3, which is on screen.
        parent = self if self.isVisible() else self.step
        result, error = yield from progress_job(
            parent, "Gain-Shift Tracking", label,
            lambda progress: sort_and_measure(s, gain, paths, cached,
                                              sensitivity, cutoff, progress,
                                              pairs_budget, mode))
        if error:
            self.status.setText(f"The later files could not be read or measured: {error}")
            self.refresh()
            return False
        sorted_, pairs, measured = result
        s.shift_singles.update(sorted_)
        s.shift_pairs.update(pairs)
        s.gain_shifts.update(measured)
        self.status.setText(f"{len(paths)} file(s) measured.")
        self.refresh()
        return True

    # ------------------------------------------------------------ editing

    def set_use(self, row, use):
        """Tick or untick file `row`'s Use box, as a click would."""
        self.table.item(row, 0).setCheckState(
            Qt.CheckState.Checked if use else Qt.CheckState.Unchecked)

    def _on_item_changed(self, item):
        if self._updating or item.column() != 0:
            return
        files = self.session.more_files
        row = item.row()
        if not 0 <= row < len(files):
            return
        shift = self.session.gain_shifts.get(files[row].path)
        if shift is not None and shift.ok:
            shift.use = item.checkState() == Qt.CheckState.Checked
        self.refresh()

    def _on_remeasure_clicked(self):
        # Guarded (7.1.0): an exception escaping a slot only reaches the
        # console, and the button looks as if it did nothing.
        try:
            self.measure(all_files=True)
        except Exception as exc:   # noqa: BLE001 -- shown to the user
            _warn(self, "Could not measure the later files", exc)

    def _on_remove_clicked(self):
        try:
            rows = {i.row() for i in self.table.selectedIndexes()}
            if rows:
                self.remove_file(min(rows))
        except Exception as exc:   # noqa: BLE001 -- shown to the user
            _warn(self, "Could not remove the file", exc)

    def remove_file(self, row):
        """Drop later file `row` from the sort, at once."""
        s = self.session
        if not 0 <= row < len(s.more_files):
            return False
        removed = s.more_files.pop(row)
        s.gain_shifts.pop(removed.path, None)
        s.shift_singles.pop(removed.path, None)
        s.shift_pairs.pop(removed.path, None)
        s.invalidate_from(5)
        self.status.setText(f"{os.path.basename(removed.path)} removed from the sort.")
        self.refresh()
        return True

    # ------------------------------------------------------------ display

    def refresh(self):
        self._fill_table()
        self._redraw()
        self.remove_button.setEnabled(bool(self.session.more_files))
        self.remeasure_button.setEnabled(bool(self.session.more_files)
                                         and self.step.gain is not None)

    def _fill_table(self):
        s = self.session
        ch = self.step._ch
        key = self.step.shift_key()
        stale = ("Not measured against file 1 with these settings"
                 if self.step.shift_reference_mode() == gain_shift.FIRST_FILE
                 else "Not measured against this gain match")
        self._updating = True
        try:
            self.table.setRowCount(len(s.more_files))
            for row, f in enumerate(s.more_files):
                shift = s.gain_shifts.get(f.path)
                current = shift is not None and shift.key == key
                use = QTableWidgetItem("")
                flags = Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable
                if current and shift.ok:
                    flags |= Qt.ItemFlag.ItemIsUserCheckable
                use.setFlags(flags)
                use.setCheckState(Qt.CheckState.Checked if current and shift.applied
                                  else Qt.CheckState.Unchecked)
                self.table.setItem(row, 0, use)
                if not current:
                    cells = ("", "", "", "", stale)
                else:
                    cells = (_shifts_text(shift.y), _map_text(shift.y, ch("CH0")),
                             _shifts_text(shift.x), _map_text(shift.x, ch("CH1")),
                             shift.status(ch("CH1"), ch("CH0")))
                name = QTableWidgetItem(f"{row + 2}: {os.path.basename(f.path)}")
                name.setToolTip(f.path)
                self.table.setItem(row, 1, name)
                for col, text in enumerate(cells, start=2):
                    item = QTableWidgetItem(text)
                    item.setToolTip(text)
                    self.table.setItem(row, col, item)
        finally:
            self._updating = False

    def _redraw(self):
        with plot_zoom.keep_x_zoom(self.toolbar):
            self._draw_plots()

    def _draw_plots(self):
        s = self.session
        ch = self.step._ch
        key = self.step.shift_key()
        for axes, name, attr in ((self.y_axes, ch("CH0"), "y"),
                                 (self.x_axes, ch("CH1"), "x")):
            axes.clear()
            style_axes(axes, self._theme)
            axes.set_title(f"{name}: shift at each line", fontsize=9)
            axes.set_xlabel("file", fontsize=8)
            axes.set_ylabel("first file − this file (channels)", fontsize=8)
            axes.axhline(0.0, color="gray", lw=0.8)
            series = {}
            for row, f in enumerate(s.more_files):
                shift = s.gain_shifts.get(f.path)
                if shift is None or shift.key != key:
                    continue
                axis = getattr(shift, attr)
                for centre, d in axis.shifts_at_lines():
                    series.setdefault(round(centre), []).append((row + 2, d))
            for k, (centre, points) in enumerate(sorted(series.items())):
                pts = [(1, 0.0)] + points
                xs, ys = zip(*pts)
                axes.plot(xs, ys, "o-", color=f"C{k % 10}", ms=5,
                          label=f"line at ch {centre}")
            n = len(s.more_files) + 1
            axes.set_xlim(0.5, n + 0.5)
            axes.set_xticks(np.arange(1, n + 1))
            if series:
                axes.legend(fontsize=7)
        self.figure.tight_layout()
        self.canvas.draw_idle()


def _intro_text(mode, file1=None):
    """The window's intro for reference `mode` (gain_shift.GAIN_PAIRS or
    FIRST_FILE). `file1` says how file 1 itself is tied to the
    calibration run's gain match (GainMatchDialog.file1_tie_text, 7.4.1:
    by re-anchoring, or assumed)."""
    if file1 is None:
        file1 = ("File 1 itself is assumed to share the calibration run's "
                 "detector gains; nothing checks that.")
    tail = ("A positive shift means the line sits lower in that file than in "
            "the reference. A file whose lines cannot be found or paired is "
            "sorted uncorrected unless you remove it.")
    if mode == gain_shift.FIRST_FILE:
        return (
            "The gain match comes from a calibration run, so the reference is "
            "file 1's own lines: the peaks found in file 1's CH0 and CH1 singles "
            "(step 3's sensitivity and low-channel cutoff). Each later file is "
            "put onto file 1's scales before it is sorted: its peaks at those "
            "lines are found and a straight line per detector maps them onto "
            "where file 1 has them; then the calibration run's gain match is "
            "applied. " + file1 + " " + tail)
    return (
        "Each later file is put onto the scale of the gain match's lines "
        "before it is sorted (the first file's with This run): its CH0 and "
        "CH1 peaks at the lines of the included pairs are found and a "
        "straight line per detector maps them onto where the gain match "
        "has them. " + tail)


def _warn(parent, what, exc):
    """A slot's unexpected failure, shown rather than lost."""
    QMessageBox.warning(parent, "Gain-Shift Tracking",
                        f"{what}:\n\n{type(exc).__name__}: {exc}")


def _shifts_text(axis):
    if not axis.ok and not axis.pairs:
        return ""
    return ", ".join(f"{d:+.1f} @ {c:.0f}" for c, d in axis.shifts_at_lines())


def _map_text(axis, name):
    if not axis.ok:
        return "—"
    a, b = axis.shift.coefficients[:2]
    return f"{a:+.2f} + {b:.5f}·{name}"
