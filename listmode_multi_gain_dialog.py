"""Step 3 of Sort List-Mode gamma-gamma Data with three or more detectors
(7.5.0): gain matching every detector onto the reference.

The same match as with two detectors, made for all of them at once
(listmode_multi.match_all) and shown as one table, a row per detector:
its map, its pairs, its scatter and what is worth knowing about it. Review... opens
the two-detector step 3 for one row, with everything that step offers
(pairs to tick, order, cutoff, plots, saved coefficients), and takes its
outcome back into the table. A detector may be left on its own scale
(Skip); the matrix must then not be symmetrized.

The plot below shows every detector's singles on the reference's scale:
the same line should sit at the same place in all of them.

With several files, each later file's gain shift can be tracked, every
detector against the same detector in the first file.
"""

import os

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog,
    QGroupBox, QHBoxLayout, QHeaderView, QLabel, QMessageBox, QPushButton,
    QSpinBox, QTableWidget, QTableWidgetItem, QVBoxLayout,
)

import listmode_multi
import peak_search
import plot_zoom
import theme
from bundled_sources import bundled_source_files
from dialog_utils import pick_source_file, start_flow
from gain_match_dialog import DEFAULT_LOW_CUTOFF, mapped_histogram
from histogram_io import ParseError
from listmode_io import channel_label
from listmode_session import (
    REVIEW, ListModeSession, StepDialog, pairs_cache_budget, progress_job,
    step_title,
)
from listmode_singles_dialog import detector_colors
from settings import Settings
from sou_io import load_sou

COLUMNS = ("Detector", "Skip", "Pairs used", "Order", "c0", "c1", "c2",
           "rms (ch)", "Remarks", "")
C_NAME, C_SKIP, C_PAIRS, C_ORDER, C_C0, C_C1, C_C2, C_RMS, C_NOTE, C_REVIEW = range(10)


def review_session(session, detector):
    """A two-detector session for Review...: `detector` (X) and the
    reference (Y), with this step's peak source, settings and map."""
    s = session
    state = s.multi_gain_state
    sub = ListModeSession(
        path=s.path, listmode=s.listmode, run_info=s.run_info,
        exclude_flags=set(s.exclude_flags), x_channel=int(detector),
        y_channel=int(s.y_channel), max_dt_ps=s.max_dt_ps, nchan=s.nchan)
    sub.singles = s.singles
    sub.gain = s.gains.get(int(detector))
    sub.gain_skipped = int(detector) in s.gain_skips
    sub.shift_sensitivity = state.get("sensitivity")
    sub.shift_cutoff = state.get("cutoff")
    sub.gain_anchor_box = bool(state.get("anchor", True))
    spectra = state.get("calibration")
    if spectra is not None and state.get("use_calibration"):
        sub.calibration_spectra = (
            listmode_multi._padded(spectra[int(detector)], s.nchan),
            listmode_multi._padded(spectra[int(s.y_channel)], s.nchan))
        sub.calibration_description = state.get("description")
    return sub


def store_review(session, review, detector):
    """Review... left with Next: its map (or skip) becomes `detector`'s."""
    d = int(detector)
    gains, notes = dict(session.gains), dict(session.gain_notes)
    skips = set(session.gain_skips)
    if review.gain_skipped:
        gains.pop(d, None)
        skips.add(d)
    elif review.gain is not None:
        if review.gain is not session.gains.get(d):
            notes[d] = "reviewed"
        gains[d] = review.gain
        skips.discard(d)
    session.gains, session.gain_notes, session.gain_skips = gains, notes, skips
    session.gain_skipped = bool(skips)
    session.invalidate_from(5)


class MultiGainDialog(StepDialog):
    """Step 3 for several detectors. Writes ``session.gains``,
    ``gain_skips``, ``gain_notes`` and ``multi_gain_state`` as it goes
    (Review... leaves this dialog and comes back to a fresh one)."""

    def __init__(self, session, parent=None):
        super().__init__(session, step_title(3, "Gain Matching"), parent)
        self._theme = getattr(parent, "_theme", "light")
        self._settings = Settings()
        self._filling = False
        self.detectors = tuple(session.detectors)
        self.reference = self.detectors[0]
        self.source_lines = None
        self.source_path = None
        self._calibration = None        # {detector: counts} or None
        self._description = None
        self._build()
        self.load_from_session()

    # ---------------------------------------------------------------- UI
    def _build(self):
        ref = channel_label(self.reference)
        intro = QLabel(
            f"The data hold {len(self.detectors)} detectors. Each is mapped onto "
            f"{ref}'s ADC channel scale by a polynomial fitted to peaks both see; "
            f"{ref} is not changed. Match all, check the table and the plot, and "
            f"use Review… for a detector whose pairs or order need a choice.")
        intro.setWordWrap(True)
        self.body.addWidget(intro)

        row = QHBoxLayout()
        source_box = QGroupBox("Peaks from")
        sl = QVBoxLayout(source_box)
        self.run_combo = QComboBox()
        self.run_combo.addItem("This run", False)
        self.run_combo.activated.connect(self._on_run_changed)
        sl.addWidget(self.run_combo)
        self.load_button = QPushButton("Calibration run (SData)…")
        self.load_button.setToolTip(
            "Sort another CoMPASS list-mode file, with the same detectors and "
            "excluded flags, and take the peaks from it.")
        self.load_button.clicked.connect(self._on_load_clicked)
        sl.addWidget(self.load_button)
        self.anchor_check = QCheckBox("Re-anchor the maps to this run's own lines")
        self.anchor_check.setChecked(True)
        self.anchor_check.setToolTip(
            "A straight line on top of each calibration map, fitted to the lines "
            "the detector and the reference both show in file 1, as with two "
            "detectors. Applied by Match all.")
        self.anchor_check.toggled.connect(self._store_state)
        sl.addWidget(self.anchor_check)
        row.addWidget(source_box, 1)

        match_box = QGroupBox("Match")
        ml = QVBoxLayout(match_box)
        line = QHBoxLayout()
        line.addWidget(QLabel("Source file:"))
        self.source_combo = QComboBox()
        self.source_combo.setToolTip(
            "Optional. With a .sou file the peaks are identified and paired by "
            "energy; without one they are paired by position.")
        self.source_combo.activated.connect(self._on_source_activated)
        line.addWidget(self.source_combo, 1)
        ml.addLayout(line)
        line = QHBoxLayout()
        line.addWidget(QLabel("Sensitivity:"))
        self.sensitivity = QDoubleSpinBox()
        self.sensitivity.setRange(2.0, 30.0)
        self.sensitivity.setSingleStep(0.5)
        self.sensitivity.setDecimals(1)
        self.sensitivity.setSuffix(" sigma")
        self.sensitivity.setValue(peak_search.DEFAULT_SENSITIVITY)
        line.addWidget(self.sensitivity)
        line.addWidget(QLabel("Low-channel cutoff:"))
        self.cutoff = QSpinBox()
        self.cutoff.setRange(0, max(0, int(self.session.nchan) - 1))
        self.cutoff.setValue(min(DEFAULT_LOW_CUTOFF, self.cutoff.maximum()))
        self.cutoff.setSuffix(f" ch ({ref})")
        line.addWidget(self.cutoff)
        ml.addLayout(line)
        self.match_button = QPushButton("Match all detectors")
        self.match_button.clicked.connect(self._on_match_clicked)
        ml.addWidget(self.match_button)
        row.addWidget(match_box, 2)
        self.body.addLayout(row)

        self.status = QLabel("")
        self.status.setWordWrap(True)
        self.status.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse)
        self.body.addWidget(self.status)

        self.table = QTableWidget(len(self.detectors), len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(C_NOTE, QHeaderView.ResizeMode.Stretch)
        self.table.setMinimumHeight(130)
        self.table.itemChanged.connect(self._on_item_changed)
        self.body.addWidget(self.table, 1)

        self.figure = Figure(figsize=(9.0, 3.6))
        self.figure.set_layout_engine("tight")
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.canvas.setMinimumHeight(240)
        self.axes = self.figure.add_subplot(1, 1, 1)
        self.toolbar = plot_zoom.add_toolbar(self, self.canvas, self._theme)
        self.body.addWidget(self.toolbar)
        self.body.addWidget(self.canvas, 2)

        self.shift_box = QGroupBox()
        shl = QVBoxLayout(self.shift_box)
        line = QHBoxLayout()
        self.track_check = QCheckBox(
            "Track the gain shift of the later files against file 1 (every "
            "detector corrected per file)")
        self.track_check.toggled.connect(self._on_track_toggled)
        line.addWidget(self.track_check, 1)
        self.measure_button = QPushButton("Measure")
        self.measure_button.clicked.connect(self._on_measure_clicked)
        line.addWidget(self.measure_button)
        shl.addLayout(line)
        self.shift_table = QTableWidget(0, 2 + len(self.detectors))
        self.shift_table.setHorizontalHeaderLabels(
            ["File", "Use"] + [f"{channel_label(d)}: shift (ch)" for d in self.detectors])
        self.shift_table.verticalHeader().setVisible(False)
        self.shift_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.shift_table.setMinimumHeight(90)
        self.shift_table.setMaximumHeight(170)
        self.shift_table.itemChanged.connect(self._on_use_changed)
        shl.addWidget(self.shift_table)
        self.shift_status = QLabel("")
        self.shift_status.setWordWrap(True)
        shl.addWidget(self.shift_status)
        self.body.addWidget(self.shift_box)
        self.shift_box.setTitle(f"Later files ({len(self.session.more_files)}): gain shift")
        self.shift_box.setVisible(bool(self.session.more_files))
        self._fill_source_combo()
        self.sensitivity.valueChanged.connect(self._on_search_changed)
        self.cutoff.valueChanged.connect(self._on_search_changed)

    # ------------------------------------------------------------ session
    def load_from_session(self):
        s = self.session
        state = dict(s.multi_gain_state)
        self._filling = True
        try:
            if "sensitivity" in state:
                self.sensitivity.setValue(float(state["sensitivity"]))
                self.cutoff.setValue(int(state["cutoff"]))
                self.anchor_check.setChecked(bool(state["anchor"]))
            if state.get("calibration") is not None:
                self._set_calibration(state["calibration"], state["description"],
                                      bool(state.get("use_calibration")))
            if state.get("source_path"):
                self.load_source(state["source_path"])
            self.track_check.setChecked(bool(s.track_gain_shift))
            if state.get("status"):
                self.status.setText(state["status"])
        finally:
            self._filling = False
        self._store_state()
        self.refresh()

    def _store_state(self, *_):
        if self._filling:
            return
        self.session.multi_gain_state = {
            "sensitivity": float(self.sensitivity.value()),
            "cutoff": int(self.cutoff.value()),
            "anchor": self.anchor_check.isChecked(),
            "calibration": self._calibration,
            "description": self._description,
            "use_calibration": self.use_calibration(),
            "source_path": self.source_path,
            "status": self.status.text(),
        }
        self.anchor_check.setVisible(self.use_calibration())

    def apply_to_session(self):
        s = self.session
        self._store_state()
        missing = [channel_label(d) for d in self.detectors[1:]
                   if d not in s.gains and d not in s.gain_skips]
        if missing:
            return (f"No gain match yet for {', '.join(missing)}. Match all "
                    f"detectors, use Review…, or tick Skip for a detector to "
                    f"leave it on its own scale.")
        s.track_gain_shift = self.track_check.isChecked() and bool(s.more_files)
        if s.track_gain_shift and self.unmeasured_files():
            return ("Gain-shift tracking is on, but not every later file has been "
                    "measured against this gain match. Press Measure, or turn "
                    "tracking off.")
        s.gain = None
        s.gain_skipped = bool(s.gain_skips)
        return None

    def _set_gains(self, gains, notes, skips):
        """New maps: always new objects, so the controller sees a change,
        and whatever step 5 sorted with the old ones is forgotten."""
        s = self.session
        s.gains, s.gain_notes, s.gain_skips = dict(gains), dict(notes), set(skips)
        s.gain_skipped = bool(s.gain_skips)
        s.invalidate_from(5)

    # -------------------------------------------------------- peak source
    def use_calibration(self):
        return bool(self.run_combo.currentData()) and self._calibration is not None

    def _set_calibration(self, spectra, description, use=True):
        self._calibration, self._description = spectra, description
        while self.run_combo.count() > 1:
            self.run_combo.removeItem(1)
        self.run_combo.addItem(description, True)
        self.run_combo.setCurrentIndex(1 if use else 0)

    def _on_run_changed(self, _index):
        self._store_state()
        self._draw()

    def _on_load_clicked(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Calibration Run (list mode)", "",
            "CoMPASS list-mode files (*.root);;All files (*)")
        if path:
            self.load_calibration(path)

    def load_calibration(self, path):
        """Sort a calibration run's singles on a worker. Returns a
        dialog_utils.Flow whose value is True on success."""
        return start_flow(self._calibration_flow(path), error_parent=self,
                          error_title="Calibration Run")

    def _calibration_flow(self, path):
        import listmode_io
        import listmode_sort

        s = self.session

        def work(progress):
            total = max(1, listmode_io.num_entries(path))
            acc = listmode_sort.SinglesAccumulator(
                s.sorted_channels, nchan=s.nchan, exclude_flags=s.exclude_values)
            done = 0
            for chunk in listmode_io.iter_events(path):
                acc.add(chunk)
                done += len(chunk.channel)
                progress(done, total)
            return acc.singles()

        singles, error = yield from progress_job(
            self, "Calibration Run", f"Sorting {os.path.basename(path)}…", work)
        if error is None:
            empty = [channel_label(d) for d in self.detectors if not singles[d].any()]
            if empty:
                error = f"it has no events on {', '.join(empty)}"
        if error:
            self.status.setText(f"The calibration run could not be used: {error}")
            return False
        self._set_calibration(singles, f"calibration run {os.path.basename(path)}")
        self.status.setText("Calibration run sorted. Press Match all detectors.")
        self._store_state()
        self._draw()
        return True

    # ------------------------------------------------------------- source
    def _fill_source_combo(self):
        self.source_combo.clear()
        self.source_combo.addItem("None (pair by position)", None)
        for path in bundled_source_files():
            self.source_combo.addItem(os.path.basename(path), path)
        if self.source_path and self.source_combo.findData(self.source_path) < 0:
            self.source_combo.addItem(os.path.basename(self.source_path), self.source_path)
        self.source_combo.addItem("Browse...", "browse")
        index = self.source_combo.findData(self.source_path) if self.source_path else 0
        self.source_combo.setCurrentIndex(max(0, index))

    def _on_source_activated(self, index):
        data = self.source_combo.itemData(index)
        if data == "browse":
            data = pick_source_file(self, self._settings)
            if not data:
                self._fill_source_combo()
                return
        self.load_source(data)
        self._store_state()

    def load_source(self, path):
        """Pair by the energies of the .sou at `path`; by position with
        None. Returns True on success; a failure keeps what was."""
        lines = None
        if path is not None:
            try:
                lines = load_sou(path)
            except ParseError as exc:
                self.status.setText(str(exc))
                self._fill_source_combo()
                return False
        self.source_lines, self.source_path = lines, path
        self._fill_source_combo()
        return True

    # ----------------------------------------------------------- matching
    def _on_match_clicked(self, _checked=False):
        self.match_all()

    def match_all(self):
        """Match every detector on a worker. Returns a dialog_utils.Flow
        whose value is True when every detector was matched."""
        return start_flow(self._match_flow(), error_parent=self,
                          error_title="Gain Matching")

    def _match_flow(self):
        s = self.session
        calibration = self.use_calibration()
        spectra = self._calibration if calibration else s.singles
        if spectra is None:
            self.status.setText("There are no singles to find peaks in.")
            return False
        anchor = s.singles if calibration and self.anchor_check.isChecked() else None
        sensitivity, cutoff = float(self.sensitivity.value()), float(self.cutoff.value())
        source = self._description if calibration else (
            f"this run ({os.path.basename(str(s.path))})")
        lines, nchan = self.source_lines, int(s.nchan)

        def work(progress):
            return listmode_multi.match_all(
                spectra, self.detectors, sensitivity, cutoff, nchan,
                source_lines=lines, source=source, anchor_spectra=anchor,
                progress=progress)

        outcome, error = yield from progress_job(
            self, "Gain Matching", f"Matching {len(self.detectors) - 1} detectors…", work)
        if error is not None:
            self.status.setText(f"The detectors could not be matched: {error}")
            return False
        gains, notes = outcome
        # A skip is the user's own choice and stays; its new map is kept
        # beside it, ready for when the box is unticked.
        self._set_gains(gains, notes, s.gain_skips)
        failed = [channel_label(d) for d in self.detectors[1:] if d not in gains]
        self.status.setText(
            f"{len(gains)} of {len(self.detectors) - 1} detectors matched."
            + (f" Not matched: {', '.join(failed)} (see Remarks)." if failed else ""))
        self._store_state()
        self.refresh()
        return not failed

    def review(self, detector):
        """Leave for the two-detector step on `detector`; the controller
        shows this table again afterwards."""
        if self._another_job_running():
            return
        self._store_state()
        self.session.track_gain_shift = self.track_check.isChecked()
        self.step_result = (REVIEW, int(detector))
        self.done(0)

    # -------------------------------------------------------------- table
    def refresh(self):
        self._fill_table()
        self._fill_shifts()
        self._draw()

    def _fill_table(self):
        s = self.session
        self._filling = True
        try:
            for row, d in enumerate(self.detectors):
                gain = s.gains.get(d)
                skipped = d in s.gain_skips
                texts = [channel_label(d)] + [""] * 9
                if row == 0:
                    texts[C_NOTE] = "gain reference, not changed"
                elif skipped:
                    texts[C_NOTE] = "skipped: stays on its own scale"
                elif gain is None:
                    texts[C_NOTE] = s.gain_notes.get(d) or "not matched yet"
                else:
                    used = sum(p.included for p in gain.pairs)
                    c = list(gain.coefficients) + [None]
                    texts[C_PAIRS] = f"{used} of {len(gain.pairs)}"
                    texts[C_ORDER] = str(gain.order)
                    texts[C_C0], texts[C_C1] = f"{c[0]:.3f}", f"{c[1]:.6f}"
                    texts[C_C2] = "" if c[2] is None else f"{c[2]:.4g}"
                    texts[C_RMS] = f"{gain.rms:.3f}" if np.isfinite(gain.rms) else ""
                    texts[C_NOTE] = s.gain_notes.get(d, "")
                    if gain.anchor is not None:
                        texts[C_NOTE] = "; ".join(t for t in (
                            texts[C_NOTE], f"re-anchored to {len(gain.anchor.pairs)} "
                                           f"lines of file 1") if t)
                for col, text in enumerate(texts):
                    item = QTableWidgetItem(text)
                    item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
                    if col == C_NOTE:
                        item.setToolTip(text)
                    if col == C_SKIP and row:
                        item.setFlags(Qt.ItemFlag.ItemIsEnabled
                                      | Qt.ItemFlag.ItemIsUserCheckable)
                        item.setCheckState(Qt.CheckState.Checked if skipped
                                           else Qt.CheckState.Unchecked)
                    self.table.setItem(row, col, item)
                if row and self.table.cellWidget(row, C_REVIEW) is None:
                    button = QPushButton("Review…")
                    button.clicked.connect(lambda _c=False, d=d: self.review(d))
                    self.table.setCellWidget(row, C_REVIEW, button)
        finally:
            self._filling = False

    def set_skipped(self, detector, skipped):
        s = self.session
        skips = set(s.gain_skips)
        (skips.add if skipped else skips.discard)(int(detector))
        self._set_gains(s.gains, s.gain_notes, skips)
        self.refresh()

    def _on_item_changed(self, item):
        if self._filling or item.column() != C_SKIP or item.row() == 0:
            return
        try:
            self.set_skipped(self.detectors[item.row()],
                             item.checkState() == Qt.CheckState.Checked)
        except Exception as exc:  # a slot must never swallow it
            QMessageBox.warning(self, self.windowTitle(), f"{type(exc).__name__}: {exc}")

    # --------------------------------------------------------------- plot
    def _draw(self):
        s = self.session
        ax = self.axes
        with plot_zoom.keep_x_zoom(self.toolbar):
            ax.clear()
            spectra = self._calibration if self.use_calibration() else s.singles
            colors = detector_colors(self.detectors)
            if spectra is not None:
                for d in self.detectors:
                    counts = np.asarray(spectra[d], dtype=float)
                    gain = None if d in s.gain_skips else s.gains.get(d)
                    if d != self.reference and gain is None:
                        x, y, tail = np.arange(counts.size), counts, " (own scale)"
                    elif gain is None:
                        x, y, tail = np.arange(counts.size), counts, " (reference)"
                    else:
                        x, y = mapped_histogram(gain, counts)
                        tail = ""
                    ax.plot(x, y, drawstyle="steps-mid", linewidth=0.7,
                            color=colors[d], label=channel_label(d) + tail)
            ax.set_xlim(0, int(s.nchan) - 1)
            ax.set_yscale("log", nonpositive="clip")
            ax.set_ylim(bottom=0.5)
            ax.set_xlabel(f"{channel_label(self.reference)} channel")
            ax.set_ylabel("Counts per channel")
            theme.style_axes(ax, self._theme)
            legend = ax.legend(loc="upper right", fontsize=7)
            for text in legend.get_texts():
                text.set_color(ax.xaxis.label.get_color())
            legend.get_frame().set_facecolor(ax.get_facecolor())
        self.canvas.draw_idle()

    # -------------------------------------------------------- gain shifts
    def _on_search_changed(self, _value):
        self._store_state()
        self._fill_shifts()

    def _on_track_toggled(self, _checked):
        if not self._filling:
            self.session.track_gain_shift = self.track_check.isChecked()
            self.session.invalidate_from(5)
            self._fill_shifts()

    def unmeasured_files(self):
        s = self.session
        key = listmode_multi.current_shifts_key(s)
        return [f.path for f in s.more_files
                if getattr(s.detector_shifts.get(f.path), "key", None) != key]

    def _on_measure_clicked(self, _checked=False):
        self.measure_shifts()

    def measure_shifts(self):
        """Sort the later files' singles (once) and measure every
        detector's shift. Returns a dialog_utils.Flow."""
        return start_flow(self._measure_flow(), error_parent=self,
                          error_title="Gain-Shift Tracking")

    def _measure_flow(self):
        from gain_shift_dialog import sort_later_files
        s = self.session
        self._store_state()
        paths = [f.path for f in s.more_files]
        cached = {p: s.shift_singles[p] for p in paths if p in s.shift_singles}
        to_sort = [p for p in paths if p not in cached]
        sensitivity, cutoff = float(self.sensitivity.value()), float(self.cutoff.value())
        budget = max(0, pairs_cache_budget() - s.cached_pairs_bytes())

        def work(progress):
            sorted_, pairs = {}, {}
            if to_sort:
                sorted_, pairs = sort_later_files(
                    s, to_sort, lambda d, n: progress(d, 2 * max(n, 1)), budget)
            singles = {**cached, **sorted_}
            shifts = listmode_multi.measure_shifts(
                s, {p: singles[p] for p in paths}, sensitivity, cutoff,
                progress=lambda d, n: progress(n + d, 2 * max(n, 1)))
            return sorted_, pairs, shifts

        outcome, error = yield from progress_job(
            self, "Gain-Shift Tracking", f"Measuring {len(paths)} later file(s)…", work)
        if error is not None:
            self.shift_status.setText(f"Could not measure the later files: {error}")
            return False
        sorted_, pairs, shifts = outcome
        s.shift_singles.update(sorted_)
        s.shift_pairs.update(pairs)
        for path, new in shifts.items():
            old = s.detector_shifts.get(path)
            if old is not None:
                new.use = old.use
        s.detector_shifts = shifts
        s.invalidate_from(5)
        self._fill_shifts()
        return True

    def _fill_shifts(self):
        s = self.session
        table = self.shift_table
        track = self.track_check.isChecked()
        self.measure_button.setEnabled(track)
        table.setVisible(track)
        if not s.more_files:
            return
        if not track:
            self.shift_status.setText("Not tracked: the later files are sorted "
                                      "with the first file's gain match as they are.")
            return
        stale = set(self.unmeasured_files())
        failed = 0
        self._filling = True
        try:
            table.setRowCount(len(s.more_files))
            for row, f in enumerate(s.more_files):
                shifts = None if f.path in stale else s.detector_shifts.get(f.path)
                texts = [os.path.basename(f.path), ""]
                tips = [f.path, "Untick to sort this file uncorrected."]
                for d in self.detectors:
                    axis = None if shifts is None else shifts.axes.get(d)
                    if axis is None:
                        texts.append("not measured")
                        tips.append("")
                    elif not axis.ok:
                        failed += 1
                        texts.append("failed, not corrected")
                        tips.append(axis.reason or "")
                    else:
                        texts.append(f"{axis.largest_shift():.2f} max")
                        a, b = axis.shift.coefficients[:2]
                        tips.append(f"channel_file1 = {a:+.3f} + {b:.6f} · channel; "
                                    + ", ".join(f"{dx:+.2f} at {c:.0f}"
                                                for c, dx in axis.shifts_at_lines()))
                for col, (text, tip) in enumerate(zip(texts, tips)):
                    item = QTableWidgetItem(text)
                    item.setToolTip(tip)
                    item.setFlags(Qt.ItemFlag.ItemIsEnabled)
                    if col == 1 and shifts is not None:
                        item.setFlags(Qt.ItemFlag.ItemIsEnabled
                                      | Qt.ItemFlag.ItemIsUserCheckable)
                        item.setCheckState(Qt.CheckState.Checked if shifts.use
                                           else Qt.CheckState.Unchecked)
                    table.setItem(row, col, item)
            table.resizeColumnsToContents()
        finally:
            self._filling = False
        self.shift_status.setText(
            f"{len(stale)} of {len(s.more_files)} later file(s) not measured yet."
            if stale else "Every later file is measured." + (
                f" {failed} detector(s) could not be and stay uncorrected; "
                f"hover for the reason." if failed else ""))

    def _on_use_changed(self, item):
        if self._filling or item.column() != 1:
            return
        shifts = self.session.detector_shifts.get(
            self.session.more_files[item.row()].path)
        if shifts is not None:
            shifts.use = item.checkState() == Qt.CheckState.Checked
            self.session.invalidate_from(5)
