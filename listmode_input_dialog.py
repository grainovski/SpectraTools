"""Step 1 of Sort List-Mode gamma-gamma Data: choose and describe the input.

Everything the later steps rest on is decided here: which file, which
events are thrown away by their Flags value, which detector is X and
which is Y, and how far apart in time two events may be and still form
a pair. The dialog shows what the file actually holds (stream, counts
per channel, timestamp tick, time order, the run's info.txt) before any
of that is chosen, because each choice is only sensible against those
facts -- a pairing range that is not a whole number of timestamp ticks,
for instance, leaves the outermost time-difference bin half empty.

Two kinds of file are called out instead of silently accepted:

* FILTERED: CoMPASS's software coincidence has already removed the pairs
  a random window needs. Warned about, not refused, because the user may
  want to look at it anyway.
* Not time-sorted: the pairing refuses such input, so Next is refused
  here, where the reason can be explained, rather than after a sort.

Several files can be sorted together into one summed matrix (v7 plan,
Task 9). The FIRST file is the reference: every setting here, and steps
2-4, are chosen on it, and the File box and the Flags table describe it
(plus totals over all files). Every file is read and described when it
is added; one that cannot be sorted with the first -- another stream, a
different timestamp tick, not time-sorted, or without one of the chosen
channels -- is refused with its name and the reason.

Under the Files table, the counting-rate panel (7.3.0,
listmode_rate_panel) plots the file selected there -- the first file
when none is -- from the events the Flags table keeps.
"""

import os
from contextlib import contextmanager
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout,
    QGridLayout, QGroupBox, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QMessageBox,
    QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

import listmode_io
from dialog_utils import start_flow
from listmode_io import channel_label
from listmode_rate_panel import RatePanel
from listmode_session import InputFile, StepDialog, progress_job, step_title
from listmode_sort import MAX_DETECTORS

FILE_FILTER = "CoMPASS list-mode data (*.root);;All files (*)"

#: Largest pairing range offered, in ns. The pair count grows linearly
#: with the range, and 100 us is already far beyond any prompt peak.
MAX_DT_LIMIT_NS = 100_000.0

FILTERED_WARNING = (
    "This is CoMPASS's FILTERED stream. CoMPASS's software coincidence has "
    "already removed essentially all pairs away from the prompt peak, so a "
    "random window has nothing to measure and the random subtraction "
    "cannot work. Use the UNFILTERED file (SData_<run>.root in the "
    "UNFILTERED folder) instead.")

UNSORTED_ERROR = (
    "The events in this file are not in time order. Pairing needs "
    "time-sorted events (CoMPASS's time sorting of the list output), so "
    "this file cannot be used as it is.")

NO_TIMESTAMPS_ERROR = (
    "Every timestamp in this file is zero, so no time differences can be "
    "formed.")

# Flags table columns. "All files" is shown only with several files.
COL_EXCLUDE, COL_VALUE, COL_COUNT, COL_MEANING, COL_ALL = range(5)

#: The X detector combo's entry for "every detector with every other one".
ALL_DETECTORS = -1

# Files table columns.
FCOL_FILE, FCOL_ENTRIES, FCOL_LIVE = range(3)


def file_incompatibility(first, other, channels=()):
    """Why `other` (a ListModeFile) cannot be sorted together with
    `first`, or None. Both must be the same stream, with the same
    timestamp tick; `other` must be time-sorted and have events on every
    channel in `channels` (the X and Y detectors chosen)."""
    if other.stream != first.stream:
        return (f"it is a {other.stream} stream and the first file is "
                f"{first.stream}")
    if not other.granularity_ps:
        return "all its timestamps are zero"
    mine, its = _tick(first, channels), _tick(other, channels)
    if its != mine:
        return (f"its timestamp granularity is {format_ps(its)}"
                f", the first file's is "
                f"{'unknown' if not mine else format_ps(mine)}")
    if not other.is_sorted:
        return "its events are not in time order"
    missing = [c for c in channels if c not in other.events_per_channel]
    if missing:
        return "it has no events on " + " or ".join(
            listmode_io.channel_label(c) for c in missing)
    return None


def _tick(listmode, channels):
    """The tick of the time differences of `channels` in `listmode`: their
    own grid (ListModeFile.time_grid), so a finer channel that is not
    sorted does not matter; the whole file's when none are given."""
    if channels and hasattr(listmode, "time_grid"):
        return listmode.time_grid(channels)[0]
    return listmode.granularity_ps


def incompatible_message(name, reason):
    return f"{name} cannot be sorted together with the first file: {reason}."


def same_file_key(path):
    """What makes two paths the same file here: the resolved path,
    case-folded where the file system ignores case (os.path.normcase)."""
    return os.path.normcase(os.path.realpath(str(path)))


def duplicate_message(name):
    """Why a file already listed is not added again (7.0.1: it used to be,
    and its events were sorted twice, doubling every count)."""
    return (f"{name} is already in the list and was not added again: each "
            f"file is sorted once.")


def snap_max_dt_ps(value_ps, granularity_ps):
    """`value_ps` rounded to the nearest whole number of timestamp ticks,
    and at least one tick.

    The time-difference spectrum is binned at the tick, so a range that
    ends part-way through a tick makes the outermost bin only partly
    populated, and a random window reaching it under-measures (v7 plan,
    carried over from Task 2's review). With no known tick the value is
    only rounded to a whole picosecond.
    """
    value_ps = int(round(float(value_ps)))
    if not granularity_ps:
        return max(1, value_ps)
    g = int(granularity_ps)
    return max(g, int(round(value_ps / g)) * g)


def format_ps(ps):
    """A time in ps as ns (or us for whole microseconds), exact."""
    ps = int(ps)
    if ps % 1_000_000 == 0 and ps >= 1_000_000:
        return f"{ps // 1_000_000:,} µs"
    if ps % 1000 == 0:
        return f"{ps // 1000:,} ns"
    return f"{ps / 1000:,.3f} ns"


def _format_seconds(s):
    return "—" if s is None else f"{s:,.3f} s"


def _read_failure(path, error):
    """A read error that names the file: the reader's own text when it
    already does, else '<name> could not be read: <text>'."""
    name = os.path.basename(str(path))
    if name and name in str(error):
        return str(error)
    return f"{name} could not be read: {error}"


def _live_totals(files):
    """Each channel's live time summed over `files` (InputFile), from
    their info.txt; 'unknown' when any file lacks it for a channel. The
    subrun files of one run share its info.txt, which gives the whole
    run's live time, so each info.txt is counted once (7.5.0)."""
    infos = [f.run_info for f in files]
    missing = sum(1 for ri in infos if ri is None)
    if missing:
        return (f"unknown ({missing} file{'s' if missing > 1 else ''} without "
                f"<run>_info.txt)")
    infos = list({str(ri.path): ri for ri in infos}.values())
    channels = sorted(set().union(*(ri.channels for ri in infos)))
    parts = []
    for c in channels:
        values = [ri.channels[c].live_time_s if c in ri.channels else None
                  for ri in infos]
        parts.append(f"{channel_label(c)}: " + ("unknown" if any(v is None for v in values)
                                   else f"{_format_seconds(sum(values))} live"))
    return ", ".join(parts) or "—"


class ListModeInputDialog(StepDialog):
    """Step 1: file, flag exclusion, detector assignment, pairing range.

    The file being looked at is held on the dialog (``self.listmode``)
    and reaches the session only through ``apply_to_session``, so a file
    opened and then abandoned with Cancel leaves the session untouched.
    """

    # While > 0, _update_rate_panel only notes that the panel is stale
    # (_rate_updates_held); the one redraw happens when it drops to 0.
    _rate_hold = 0
    _rate_stale = False

    def __init__(self, session, parent=None, initial_path=None,
                 open_path=None, open_paths=None):
        super().__init__(session, step_title(1, "Input"), parent, first=True)
        self._theme = getattr(parent, "_theme", "light")
        self._initial_path = initial_path
        # File > Open of SData files: read them as soon as the dialog
        # shows the session (load_from_session), so the user lands on
        # step 1 with the files already described, not on an empty picker.
        self._open_paths = (list(open_paths) if open_paths
                            else [open_path] if open_path else None)
        self.listmode = None
        self.run_info = None
        self.path = None
        self.more = []              # InputFile of the 2nd, 3rd... file
        self._shown_paths = []      # the Files table's paths, normalised
        self.setMinimumWidth(640)

        # File row: the first (reference) file.
        row = QHBoxLayout()
        row.addWidget(QLabel("List-mode file:"))
        self.path_edit = QLineEdit()
        self.path_edit.setReadOnly(True)
        self.path_edit.setPlaceholderText("SData_<run>.root")
        row.addWidget(self.path_edit, 1)
        self.browse_button = QPushButton("Browse…")
        self.browse_button.setToolTip(
            "Choose one or more list-mode files; they replace the list.")
        self.browse_button.clicked.connect(self._browse)
        row.addWidget(self.browse_button)
        self.add_button = QPushButton("Add files…")
        self.add_button.setToolTip(
            "Add further list-mode files, sorted with the first one's "
            "settings into the same matrix.")
        self.add_button.clicked.connect(self._browse_add)
        row.addWidget(self.add_button)
        self.body.addLayout(row)

        # Every file of the sort; the first is the reference.
        files_box = QGroupBox("Files (the first is the reference)")
        files_box.setToolTip(
            "Every setting here, and steps 2-4, are chosen on the first "
            "file; step 5 sorts all files with them into one summed matrix.")
        files_layout = QHBoxLayout(files_box)
        self.files_table = QTableWidget(0, 3)
        self.files_table.setHorizontalHeaderLabels(
            ["File", "Entries", "Live time"])
        self.files_table.verticalHeader().setVisible(False)
        self.files_table.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows)
        self.files_table.setSelectionMode(
            QAbstractItemView.SelectionMode.SingleSelection)
        self.files_table.setEditTriggers(
            QAbstractItemView.EditTrigger.NoEditTriggers)
        fheader = self.files_table.horizontalHeader()
        fheader.setSectionResizeMode(FCOL_FILE, QHeaderView.ResizeMode.Stretch)
        for col in (FCOL_ENTRIES, FCOL_LIVE):
            fheader.setSectionResizeMode(
                col, QHeaderView.ResizeMode.ResizeToContents)
        self.files_table.setMinimumHeight(70)
        self.files_table.setMaximumHeight(130)
        self.files_table.itemSelectionChanged.connect(self._on_file_selected)
        files_layout.addWidget(self.files_table, 1)
        file_buttons = QVBoxLayout()
        self.first_button = QPushButton("Make first")
        self.first_button.setToolTip(
            "Make the selected file the reference, on which the settings "
            "and steps 2-4 are chosen.")
        self.first_button.clicked.connect(self._make_selected_first)
        self.remove_button = QPushButton("Remove")
        self.remove_button.setToolTip("Take the selected file off the list.")
        self.remove_button.clicked.connect(self._remove_selected)
        file_buttons.addWidget(self.first_button)
        file_buttons.addWidget(self.remove_button)
        file_buttons.addStretch(1)
        files_layout.addLayout(file_buttons)
        self.body.addWidget(files_box)

        # Counting rate of the selected file (7.3.0).
        self.rate_panel = RatePanel(self._theme)
        self.body.addWidget(self.rate_panel)

        self.error_label = QLabel()
        self.error_label.setWordWrap(True)
        self.warning_label = QLabel()
        self.warning_label.setWordWrap(True)
        colour = "#ff6b6b" if self._theme == "dark" else "#b00020"
        for label in (self.error_label, self.warning_label):
            label.setStyleSheet(f"color: {colour}; font-weight: bold;")
            label.setTextInteractionFlags(
                Qt.TextInteractionFlag.TextSelectableByMouse)
            label.hide()
        self.body.addWidget(self.error_label)
        self.body.addWidget(self.warning_label)

        # What the file holds. Short fields share a row, so the box takes
        # five rows rather than nine (7.3.0: room for the rate panel on a
        # 1080-pixel screen); the long ones span the full width.
        info_box = QGroupBox("File")
        grid = QGridLayout(info_box)
        grid.setVerticalSpacing(4)
        self.info_labels = {}
        rows = ((("tree", "Tree / stream:"), ("sorted", "Time order:")),
                (("entries", "Entries:"),
                 ("granularity", "Timestamp granularity:")),
                (("channels", "Events per channel:"),),
                (("run", "Run:"), ("start", "Start:"), ("stop", "Stop:")),
                (("live", "Live time:"),))
        for r, fields in enumerate(rows):
            for k, (key, text) in enumerate(fields):
                label = QLabel("—")
                label.setTextInteractionFlags(
                    Qt.TextInteractionFlag.TextSelectableByMouse)
                grid.addWidget(QLabel(text), r, 2 * k)
                # The last field of a row takes the rest of it.
                span = 1 if k < len(fields) - 1 else 6 - 2 * k - 1
                grid.addWidget(label, r, 2 * k + 1, 1, span)
                self.info_labels[key] = label
        for col in (1, 3, 5):
            grid.setColumnStretch(col, 1)
        self.body.addWidget(info_box)

        # Flags.
        flags_box = QGroupBox("Flags (tick a value to exclude its events)")
        flags_layout = QHBoxLayout(flags_box)
        self.flags_table = QTableWidget(0, 5)
        self.flags_table.setHorizontalHeaderLabels(
            ["Exclude", "Flags", "Events", "Meaning", "All files"])
        self.flags_table.verticalHeader().setVisible(False)
        self.flags_table.setSelectionMode(
            QAbstractItemView.SelectionMode.NoSelection)
        self.flags_table.setEditTriggers(
            QAbstractItemView.EditTrigger.NoEditTriggers)
        header = self.flags_table.horizontalHeader()
        for col in (COL_EXCLUDE, COL_VALUE, COL_COUNT):
            header.setSectionResizeMode(
                col, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(COL_MEANING, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(COL_ALL,
                                    QHeaderView.ResizeMode.ResizeToContents)
        self.flags_table.setColumnHidden(COL_ALL, True)
        self.flags_table.setMinimumHeight(110)
        self.flags_table.itemChanged.connect(self._on_flag_item_changed)
        flags_layout.addWidget(self.flags_table)
        self.body.addWidget(flags_box)

        # Detectors and pairing range.
        pair_box = QGroupBox("Pairing")
        pair_form = QFormLayout(pair_box)
        # Three or more detectors in the data (7.5.0): which of them to
        # sort, all of them unless the user says otherwise.
        self.detectors_widget = QWidget()
        self.detectors_grid = QGridLayout(self.detectors_widget)
        self.detectors_grid.setContentsMargins(0, 0, 0, 0)
        self.detector_checks = {}
        self.detectors_label = QLabel("Detectors to sort:")
        pair_form.addRow(self.detectors_label, self.detectors_widget)
        self.x_combo = QComboBox()
        self.y_combo = QComboBox()
        self.x_combo.currentIndexChanged.connect(self._update_channel_check)
        self.y_combo.currentIndexChanged.connect(self._update_channel_check)
        pair_form.addRow("X detector (matrix x axis):", self.x_combo)
        pair_form.addRow("Y detector (matrix y axis, gain reference):",
                         self.y_combo)
        self.align_check = QCheckBox(
            "Align the detectors' times (whole timestamp ticks)")
        self.align_check.setToolTip(
            "Each detector has its own cable and electronics delay. With this "
            "ticked, every detector pair's prompt peak in the first file gives "
            "the detectors' time offsets against the reference; they are taken "
            "off before pairing, in every file, so that one prompt window fits "
            "all detector pairs. Step 2 lists them.")
        self.align_check.setChecked(bool(session.align_times))
        pair_form.addRow("", self.align_check)
        self.channel_label = QLabel()
        self.channel_label.setStyleSheet(f"color: {colour};")
        self.channel_label.hide()
        pair_form.addRow("", self.channel_label)
        self.max_dt_spin = QDoubleSpinBox()
        self.max_dt_spin.setDecimals(3)
        self.max_dt_spin.setRange(0.001, MAX_DT_LIMIT_NS)
        self.max_dt_spin.setSuffix(" ns")
        self.max_dt_spin.setValue(session.max_dt_ps / 1000.0)
        self.max_dt_spin.editingFinished.connect(self._snap_spin)
        pair_form.addRow("Maximum |Δt| = |t(X) − t(Y)|:", self.max_dt_spin)
        # On its own row and wrapping: beside the spin box, in the form's
        # field column, the note was cut off at the dialog's usual ~700 px
        # width (Task 5 review).
        self.dt_note = QLabel()
        self.dt_note.setWordWrap(True)
        pair_form.addRow("", self.dt_note)
        self.body.addWidget(pair_box)

        self._show_file()

    # ------------------------------------------------------------ session
    def load_from_session(self):
        s = self.session
        self.path = s.path
        self.listmode = s.listmode
        self.run_info = s.run_info
        self.more = list(s.more_files) if s.listmode is not None else []
        self.max_dt_spin.setValue(s.max_dt_ps / 1000.0)
        self._show_file(exclude=s.exclude_flags if s.listmode else None)
        if s.listmode is not None:
            if s.detectors:
                self._tick_detectors(s.detectors)
            self._select_channel(self.x_combo,
                                 ALL_DETECTORS if s.multi else s.x_channel)
            self._select_channel(self.y_combo, s.y_channel)
        self.align_check.setChecked(bool(s.align_times))
        self._snap_spin()
        if self._open_paths and s.listmode is None:
            paths, self._open_paths = self._open_paths, None
            self.open_paths(paths)

    def apply_to_session(self):
        if self.listmode is None:
            return "Choose a list-mode file (SData_<run>.root) first."
        problem = self._file_problem()
        if problem:
            return problem
        x, y = self.x_combo.currentData(), self.y_combo.currentData()
        if x is None or y is None:
            return ("The file needs events on two channels to form pairs; "
                    "it has events on "
                    f"{len(self.listmode.events_per_channel)}.")
        if x == y:
            return "The X and Y detectors must be different channels."
        problem = self.files_problem()
        if problem:
            return problem
        if x == ALL_DETECTORS and len(self.ticked_detectors()) > MAX_DETECTORS:
            return f"At most {MAX_DETECTORS} detectors can be sorted together."
        s = self.session
        s.path = str(self.path)
        s.listmode = self.listmode
        s.run_info = self.run_info
        s.more_files = list(self.more)
        s.exclude_flags = self.excluded_flag_values()
        s.y_channel = int(y)
        if x == ALL_DETECTORS:
            from listmode_multi import detector_order
            s.detectors = detector_order(self.ticked_detectors(), y)
            s.x_channel = s.detectors[1]
        else:
            s.detectors = ()
            s.x_channel = int(x)
        s.align_times = self.align_check.isChecked()
        s.max_dt_ps = self.max_dt_ps()
        return None

    # ------------------------------------------------------------- values
    def excluded_flag_values(self):
        """The Flags VALUES ticked for exclusion, as a set of ints."""
        out = set()
        for row in range(self.flags_table.rowCount()):
            item = self.flags_table.item(row, COL_EXCLUDE)
            if item.checkState() == Qt.CheckState.Checked:
                out.add(int(item.data(Qt.ItemDataRole.UserRole)))
        return out

    def set_flag_excluded(self, value, excluded):
        for row in range(self.flags_table.rowCount()):
            item = self.flags_table.item(row, COL_EXCLUDE)
            if int(item.data(Qt.ItemDataRole.UserRole)) == int(value):
                item.setCheckState(Qt.CheckState.Checked if excluded
                                   else Qt.CheckState.Unchecked)
                return
        raise KeyError(f"No flags value 0x{int(value):X} in the table")

    def granularity_ps(self):
        """The tick of the time differences of the detectors chosen."""
        if self.listmode is None:
            return None
        return _tick(self.listmode, self._channels())

    def max_dt_ps(self):
        """The spin box's value in ps, snapped to the timestamp tick."""
        return snap_max_dt_ps(self.max_dt_spin.value() * 1000.0,
                              self.granularity_ps())

    # --------------------------------------------------------------- file
    def _start_folder(self):
        for candidate in (self.path, self._initial_path):
            if candidate:
                p = Path(candidate)
                return str(p if p.is_dir() else p.parent)
        try:
            from settings import Settings
            return Settings().last_folder()
        except Exception:
            return ""

    def _pick_files(self, caption):
        paths, _ = QFileDialog.getOpenFileNames(
            self, caption, self._start_folder(), FILE_FILTER)
        if paths:
            try:
                from settings import Settings
                Settings().set_last_folder(os.path.dirname(paths[0]))
            except Exception:
                pass
        return list(paths)

    def _browse(self):
        """Browse…: one or more files, which replace the list (the first
        one picked is the reference)."""
        try:
            paths = self._pick_files("Open List-Mode Data")
            if paths:
                self.open_paths(paths)
        except Exception as exc:  # a slot must never swallow it
            QMessageBox.warning(self, self.windowTitle(),
                                f"{type(exc).__name__}: {exc}")

    def _browse_add(self):
        """Add files…: further files after those already listed."""
        try:
            paths = self._pick_files("Add List-Mode Data")
            if paths:
                self.add_paths(paths)
        except Exception as exc:  # a slot must never swallow it
            QMessageBox.warning(self, self.windowTitle(),
                                f"{type(exc).__name__}: {exc}")

    def _read(self, paths):
        """[(ListModeFile or None, RunInfo or None, error or None)] for
        `paths`, read on the worker thread; one bad file does not stop
        the others. A step of a flow (yield from)."""
        paths = [str(p) for p in paths]

        def work(progress):
            out = []
            for i, p in enumerate(paths):
                progress(i, len(paths))
                try:
                    out.append((listmode_io.open_listmode(p),
                                listmode_io.read_run_info(p), None))
                except MemoryError:
                    out.append((None, None, "Not enough memory for this step."))
                except Exception as exc:
                    out.append((None, None, str(exc) or type(exc).__name__))
            return out

        if len(paths) == 1:
            title = "Reading list-mode file"
            label = f"Reading {os.path.basename(paths[0])}…"
        else:
            title = "Reading list-mode files"
            label = f"Reading {len(paths)} list-mode files…"
        result, error = yield from progress_job(self, title, label, work)
        if error is not None:
            return [(None, None, error)] * len(paths)
        return result

    def open_path(self, path):
        """Read and describe `path`, which becomes the only file. A file
        that cannot be read is reported in the dialog, never raised; the
        previous file is then forgotten so Next cannot go ahead with
        something not shown. Returns a dialog_utils.Flow (open_paths)."""
        return self.open_paths([path])

    def open_paths(self, paths):
        """Read `paths`, which replace the list; the first readable one is
        the reference. Files that cannot be read, or cannot be sorted
        with the first, are left out and named in the dialog with the
        reason. Returns a dialog_utils.Flow whose value is True when every
        file was taken: the files are read on a worker, and shown from its
        finished (7.1.1), after this returns."""
        return start_flow(self._open_paths_flow(paths), error_parent=self,
                          error_title=self.windowTitle())

    def _open_paths_flow(self, paths):
        paths = [str(p) for p in paths]
        if not paths:
            return False
        errors, unique, seen = [], [], set()
        for path in paths:
            key = same_file_key(path)
            if key in seen:
                errors.append(duplicate_message(os.path.basename(path)))
            else:
                seen.add(key)
                unique.append(path)
        paths = unique
        read = yield from self._read(paths)
        first, more = None, []
        for path, (lm, info, error) in zip(paths, read):
            if error is not None:
                errors.append(_read_failure(path, error))
            elif first is None:
                first = (path, lm, info)
                if path != paths[0]:
                    # The file picked first could not be read: say which
                    # one is the reference now, never silently.
                    errors.append(
                        f"{os.path.basename(paths[0])} could not be read, so "
                        f"{os.path.basename(path)} is now the first file "
                        f"(the reference).")
            else:
                reason = file_incompatibility(first[1], lm)
                if reason:
                    errors.append(incompatible_message(
                        os.path.basename(path), reason))
                else:
                    more.append(InputFile(lm, info))
        if first is None:
            self.path = paths[0]
            self.listmode = None
            self.run_info = None
            self.more = []
            self._show_file(error="\n".join(errors))
            return False
        self.path, self.listmode, self.run_info = first
        self.more = more
        self._show_file(error="\n".join(errors) or None)
        self._snap_spin()
        return not errors

    def add_paths(self, paths):
        """Read `paths` and add them after the files already listed; each
        one that cannot be read or sorted with the first file is refused
        with its name and the reason. Returns a dialog_utils.Flow whose
        value is True when every file was added (see open_paths). With no
        file yet this is open_paths."""
        if self.listmode is None:
            return self.open_paths(paths)
        return start_flow(self._add_paths_flow(paths), error_parent=self,
                          error_title=self.windowTitle())

    def _add_paths_flow(self, paths):
        paths = [str(p) for p in paths]
        if not paths:
            return False
        errors, fresh = [], []
        seen = {same_file_key(p) for p in self.file_paths()}
        for path in paths:
            key = same_file_key(path)
            if key in seen:
                errors.append(duplicate_message(os.path.basename(path)))
            else:
                seen.add(key)
                fresh.append(path)
        paths = fresh
        if not paths:
            self._refresh(error="\n".join(errors))
            return False
        read = yield from self._read(paths)
        for path, (lm, info, error) in zip(paths, read):
            if error is not None:
                errors.append(_read_failure(path, error))
                continue
            reason = file_incompatibility(self.listmode, lm, self._channels())
            if reason:
                errors.append(incompatible_message(os.path.basename(path), reason))
            else:
                self.more.append(InputFile(lm, info))
        self._refresh(error="\n".join(errors) or None)
        return not errors

    # ---------------------------------------------------------- file list
    def files(self):
        """Every listed file as InputFile, the reference first."""
        if self.listmode is None:
            return []
        return [InputFile(self.listmode, self.run_info)] + list(self.more)

    def file_paths(self):
        if self.listmode is None:
            return []
        return [str(self.path)] + [f.path for f in self.more]

    def make_first(self, index):
        """Make file `index` (0 = the current first) the reference; the
        others keep their order after it."""
        files = self.files()
        if not 0 < index < len(files):
            return
        paths = self.file_paths()
        chosen = files.pop(index)
        path = paths.pop(index)
        self.path, self.listmode, self.run_info = path, chosen.listmode, chosen.run_info
        self.more = files
        self._refresh()

    def remove_file(self, index):
        """Take file `index` off the list. Removing the first makes the
        next one the reference."""
        files = self.files()
        if not 0 <= index < len(files):
            return
        if index == 0:
            if not self.more:
                self.listmode = None
                self.run_info = None
                self.path = None
                self._show_file()
                self._snap_spin()
                return
            nxt = self.more.pop(0)
            self.path, self.listmode, self.run_info = nxt.path, nxt.listmode, nxt.run_info
        else:
            del self.more[index - 1]
        self._refresh()

    def _selected_row(self):
        rows = self.files_table.selectionModel().selectedRows()
        return rows[0].row() if rows else -1

    def rate_file_index(self):
        """Which file the counting-rate panel shows: the one selected in
        the Files table, the first when none is; -1 with no file."""
        n = len(self.files())
        row = self._selected_row()
        return row if 0 <= row < n else (0 if n else -1)

    @contextmanager
    def _rate_updates_held(self):
        """Redraw the counting-rate panel once, at the end, however many
        times the code inside asks for it. Refilling step 1 asks several
        times (each detector combo set, the channel check, the display)
        and a redraw costs ~60 ms (7.3.0 audit, P6)."""
        self._rate_hold += 1
        try:
            yield
        finally:
            self._rate_hold -= 1
        if self._rate_hold == 0 and self._rate_stale:
            self._update_rate_panel()

    def _update_rate_panel(self):
        """Redraw the counting-rate panel for the file rate_file_index,
        the Flags ticks and the detectors chosen (once, at the end, inside
        _rate_updates_held)."""
        if self._rate_hold:
            self._rate_stale = True
            return
        self._rate_stale = False
        files = self.files()
        i = self.rate_file_index()
        if i < 0:
            self.rate_panel.set_data(None)
            return
        f = files[i]
        path = self.path if i == 0 else f.path
        self.rate_panel.set_data(
            getattr(f.listmode, "rate", None), path=path,
            run_id=None if f.run_info is None else f.run_info.run_id,
            all_rates=[getattr(g.listmode, "rate", None) for g in files],
            exclude=self.excluded_flag_values(),
            x_channel=self.x_combo.currentData(),
            y_channel=self.y_combo.currentData(),
            detectors=(self.ticked_detectors()
                       if self.x_combo.currentData() == ALL_DETECTORS else ()))

    def _on_file_selected(self):
        try:
            self._update_rate_panel()
        except Exception as exc:  # a slot must never swallow it
            QMessageBox.warning(self, self.windowTitle(),
                                f"{type(exc).__name__}: {exc}")

    def _on_flag_item_changed(self, item):
        try:
            if item.column() == COL_EXCLUDE:
                self._update_rate_panel()
        except Exception as exc:  # a slot must never swallow it
            QMessageBox.warning(self, self.windowTitle(),
                                f"{type(exc).__name__}: {exc}")

    def _make_selected_first(self):
        try:
            self.make_first(self._selected_row())
        except Exception as exc:  # a slot must never swallow it
            QMessageBox.warning(self, self.windowTitle(),
                                f"{type(exc).__name__}: {exc}")

    def _remove_selected(self):
        try:
            self.remove_file(self._selected_row())
        except Exception as exc:  # a slot must never swallow it
            QMessageBox.warning(self, self.windowTitle(),
                                f"{type(exc).__name__}: {exc}")

    def _channels(self):
        if self.x_combo.currentData() == ALL_DETECTORS:
            return self.ticked_detectors()
        return tuple(c for c in (self.x_combo.currentData(),
                                 self.y_combo.currentData()) if c is not None)

    def files_problem(self):
        """Why the further files cannot be sorted with the first and the
        chosen detectors, naming each file; None when they all can."""
        if self.listmode is None:
            return None
        problems = []
        for f in self.more:
            reason = file_incompatibility(self.listmode, f.listmode,
                                          self._channels())
            if reason:
                problems.append(incompatible_message(
                    os.path.basename(f.path), reason))
        return "\n".join(problems) or None

    def _refresh(self, error=None):
        """Redisplay after the list changed, keeping the flag ticks and
        the detectors chosen (a flag value new to the list gets its
        default tick)."""
        with self._rate_updates_held():
            self._refresh_held(error)

    def _refresh_held(self, error):
        state = {}
        for row in range(self.flags_table.rowCount()):
            item = self.flags_table.item(row, COL_EXCLUDE)
            state[int(item.data(Qt.ItemDataRole.UserRole))] = (
                item.checkState() == Qt.CheckState.Checked)
        x, y = self.x_combo.currentData(), self.y_combo.currentData()
        unticked = {c for c, b in self.detector_checks.items() if not b.isChecked()}
        counts = self._flag_counts_all()
        defaults = listmode_io.default_excluded_flags(counts)
        exclude = {v for v in counts if state.get(v, v in defaults)}
        self._show_file(error=error, exclude=exclude)
        if unticked & set(self.detector_checks):
            self._tick_detectors(set(self.detector_checks) - unticked)
        if x is not None and y is not None and x != y \
                and self.x_combo.findData(x) >= 0 and self.y_combo.findData(y) >= 0:
            self._select_channel(self.x_combo, x)
            self._select_channel(self.y_combo, y)
            self._update_warnings()
        self._snap_spin()

    def _flag_counts_all(self):
        total = {}
        for f in self.files():
            for v, n in f.listmode.flag_counts.items():
                total[int(v)] = total.get(int(v), 0) + int(n)
        return dict(sorted(total.items()))

    def _file_problem(self):
        lm = self.listmode
        if lm is None:
            return None
        if not lm.is_sorted:
            return UNSORTED_ERROR
        if not lm.granularity_ps:
            return NO_TIMESTAMPS_ERROR
        return None

    # ------------------------------------------------------------ display
    def _show_file(self, error=None, exclude=None):
        """Fill every field from self.listmode / self.run_info. `exclude`
        is the set of flag values to tick; None means the defaults."""
        with self._rate_updates_held():
            self._show_file_held(error, exclude)

    def _show_file_held(self, error, exclude):
        lm = self.listmode
        self.path_edit.setText("" if self.path is None else str(self.path))
        self.error_label.setVisible(bool(error))
        self.error_label.setText(error or "")

        files = self.files()
        several = len(files) > 1
        info = self.info_labels
        if lm is None:
            for label in info.values():
                label.setText("—")
        else:
            info["tree"].setText(f"{lm.tree_name} ({lm.stream})")
            entries = f"{lm.n_entries:,}"
            if several:
                entries += (f" (all {len(files)} files: "
                            f"{sum(f.listmode.n_entries for f in files):,})")
            info["entries"].setText(entries)
            channels = ", ".join(
                f"{channel_label(c)}: {n:,}" for c, n in sorted(
                    lm.events_per_channel.items())) or "none"
            if several:
                totals = {}
                for f in files:
                    for c, n in f.listmode.events_per_channel.items():
                        totals[c] = totals.get(c, 0) + int(n)
                channels += " (all files: " + ", ".join(
                    f"{channel_label(c)}: {n:,}"
                    for c, n in sorted(totals.items())) + ")"
            info["channels"].setText(channels)
            info["granularity"].setText(
                "unknown (all timestamps are zero)" if not lm.granularity_ps
                else f"{format_ps(lm.granularity_ps)} "
                     f"({lm.granularity_ps:,} ps)")
            info["sorted"].setText("time-sorted" if lm.is_sorted
                                   else "NOT time-sorted")
            ri = self.run_info
            if ri is None:
                for key in ("run", "start", "stop", "live"):
                    info[key].setText("no <run>_info.txt found beside the "
                                      "stream folders" if key == "run"
                                      else "—")
            else:
                info["run"].setText(ri.run_id or "—")
                info["start"].setText(ri.start or "—")
                info["stop"].setText(ri.stop or "—")
                info["live"].setText(", ".join(
                    f"{channel_label(c)}: {_format_seconds(ch.live_time_s)} live, "
                    f"{_format_seconds(ch.real_time_s)} real"
                    for c, ch in sorted(ri.channels.items())) or "—")
                if len({ch.board for ch in ri.channels.values()}) > 1:
                    # info.txt names its boards, the data number them.
                    info["live"].setText(info["live"].text() + " (boards B0, B1... taken "
                                         "in the order the info.txt lists them)")
            if several:
                info["live"].setText(
                    f"{info['live'].text()}; all runs in the {len(files)} files: "
                    f"{_live_totals(files)}")

        self._fill_files()
        self._fill_flags(exclude)
        # Next stays enabled: apply_to_session says why it refuses,
        # which a greyed-out button would not.
        self._fill_channels()
        self._update_rate_panel()

    def _update_warnings(self):
        lm = self.listmode
        warnings = []
        if lm is not None and lm.stream == "FILTERED":
            warnings.append(FILTERED_WARNING)
        problem = self._file_problem()
        if problem:
            warnings.append(problem)
        problem = self.files_problem()
        if problem:
            warnings.append(problem)
        given = self.file_paths()
        paths = [os.path.normcase(os.path.abspath(p)) for p in given]
        twice = sorted({os.path.basename(g) for g, p in zip(given, paths)
                        if paths.count(p) > 1})
        if twice:
            warnings.append(
                "Listed more than once, so its events are counted that many "
                "times: " + ", ".join(twice) + ".")
        self.warning_label.setText("\n\n".join(warnings))
        self.warning_label.setVisible(bool(warnings))

    def _fill_files(self):
        """Rebuild the Files table. The file selected stays selected
        while it is still listed (wherever it moved); otherwise nothing
        is, and the counting-rate panel shows the first file."""
        table = self.files_table
        keep = self._shown_path(self._selected_row())
        paths = [os.path.normcase(os.path.abspath(str(p)))
                 for p in self.file_paths()]
        table.blockSignals(True)
        try:
            self._fill_files_rows()
            table.clearSelection()
            if keep is not None and keep in paths:
                table.selectRow(paths.index(keep))
        finally:
            table.blockSignals(False)

    def _shown_path(self, row):
        """The normalised path of the file at `row` when the table was
        last filled (the list may have changed since); None for -1."""
        shown = self._shown_paths
        return shown[row] if 0 <= row < len(shown) else None

    def _fill_files_rows(self):
        table = self.files_table
        self._shown_paths = [os.path.normcase(os.path.abspath(str(p)))
                             for p in self.file_paths()]
        table.setRowCount(0)
        for i, f in enumerate(self.files()):
            path = self.path if i == 0 else f.path
            ri = f.run_info
            if ri is None or not ri.channels:
                live = "no <run>_info.txt"
            else:
                live = ", ".join(f"{channel_label(c)} {_format_seconds(ch.live_time_s)}"
                                 for c, ch in sorted(ri.channels.items()))
            texts = {FCOL_FILE: f"{i + 1}. {os.path.basename(str(path))}"
                                + ("  (reference)" if i == 0 else ""),
                     FCOL_ENTRIES: f"{f.listmode.n_entries:,}",
                     FCOL_LIVE: live}
            table.insertRow(i)
            for col, text in texts.items():
                item = QTableWidgetItem(text)
                item.setToolTip(str(path) if col == FCOL_FILE else text)
                if col == FCOL_ENTRIES:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight
                                          | Qt.AlignmentFlag.AlignVCenter)
                table.setItem(i, col, item)
        several = table.rowCount() > 1
        self.first_button.setEnabled(several)
        self.remove_button.setEnabled(table.rowCount() > 0)

    def _fill_flags(self, exclude):
        table = self.flags_table
        table.blockSignals(True)        # itemChanged: the rate panel
        try:
            self._fill_flags_rows(exclude)
        finally:
            table.blockSignals(False)
        # No taller than its rows need (7.3.0): the empty space below a
        # few rows went to the table, not to the rate panel or the Files.
        table.setMaximumHeight(max(table.minimumHeight(), self._table_height(
            table, max(table.rowCount(), 2))))

    @staticmethod
    def _table_height(table, rows):
        """Height showing the header and `rows` rows without scrolling."""
        header = table.horizontalHeader().sizeHint().height()
        row = table.verticalHeader().defaultSectionSize()
        return header + rows * row + 2 * table.frameWidth() + 2

    def _fill_flags_rows(self, exclude):
        lm = self.listmode
        first_counts = {} if lm is None else lm.flag_counts
        counts = self._flag_counts_all()
        if exclude is None:
            exclude = listmode_io.default_excluded_flags(counts)
        exclude = {int(v) for v in exclude}
        table = self.flags_table
        table.setColumnHidden(COL_ALL, len(self.files()) < 2)
        table.setRowCount(0)
        for value, total in sorted(counts.items()):
            count = first_counts.get(value, 0)
            row = table.rowCount()
            table.insertRow(row)
            box = QTableWidgetItem()
            box.setFlags(Qt.ItemFlag.ItemIsUserCheckable
                         | Qt.ItemFlag.ItemIsEnabled)
            box.setCheckState(Qt.CheckState.Checked if int(value) in exclude
                              else Qt.CheckState.Unchecked)
            box.setData(Qt.ItemDataRole.UserRole, int(value))
            table.setItem(row, COL_EXCLUDE, box)
            for col, text in ((COL_VALUE, f"0x{int(value):X}"),
                              (COL_COUNT, f"{int(count):,}"),
                              (COL_MEANING, "; ".join(
                                  listmode_io.describe_flags(value))
                               or "no flag set"),
                              (COL_ALL, f"{int(total):,}")):
                item = QTableWidgetItem(text)
                item.setFlags(Qt.ItemFlag.ItemIsEnabled)
                if col in (COL_COUNT, COL_ALL):
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight
                                          | Qt.AlignmentFlag.AlignVCenter)
                table.setItem(row, col, item)

    def _fill_channels(self):
        lm = self.listmode
        channels = [] if lm is None else sorted(lm.events_per_channel)
        self._fill_detectors(channels)
        self._fill_combos(channels)
        # Defaults: X = CH1, Y = CH0 (CoMPASS's orientation), else the
        # first two channels present.
        if len(channels) >= 2:
            x = 1 if 1 in channels else channels[1]
            y = 0 if 0 in channels and x != 0 else next(
                c for c in channels if c != x)
            self._select_channel(self.x_combo,
                                 ALL_DETECTORS if len(channels) > 2 else x)
            self._select_channel(self.y_combo, y)
        self._update_channel_check()

    # ------------------------------------------- three or more detectors
    def _fill_detectors(self, channels):
        """One ticked box per detector the first file has events of; shown
        with three or more of them (7.5.0). The data say how many there
        are; the user is never asked."""
        for box in self.detector_checks.values():
            self.detectors_grid.removeWidget(box)
            box.hide()
            box.deleteLater()
        self.detector_checks = {}
        for k, c in enumerate(channels):
            box = QCheckBox(channel_label(c))
            box.setToolTip(f"{self.listmode.events_per_channel[c]:,} events")
            box.setChecked(True)
            box.toggled.connect(self._on_detector_toggled)
            self.detectors_grid.addWidget(box, k // 8, k % 8)
            self.detector_checks[int(c)] = box
        several = len(channels) > 2
        self.detectors_widget.setVisible(several)
        self.detectors_label.setVisible(several)

    def ticked_detectors(self):
        return tuple(c for c, box in self.detector_checks.items() if box.isChecked())

    def _tick_detectors(self, detectors):
        """Tick exactly `detectors` (those the file has)."""
        wanted = {int(d) for d in detectors}
        for c, box in self.detector_checks.items():
            box.blockSignals(True)
            box.setChecked(c in wanted)
            box.blockSignals(False)
        self._on_detector_toggled()

    def _on_detector_toggled(self, *_):
        try:
            keep = self.x_combo.currentData(), self.y_combo.currentData()
            ticked = list(self.ticked_detectors())
            self._fill_combos(ticked)
            for combo, c in zip((self.x_combo, self.y_combo), keep):
                if c is not None:
                    self._select_channel(combo, c)
            x, y = self.x_combo.currentData(), self.y_combo.currentData()
            if x == y and len(ticked) > 1:
                # The detector shown before was unticked, or two are left:
                # the first two, X the later one, as for two detectors.
                other = next(c for c in reversed(ticked) if c != y)
                self._select_channel(self.x_combo, other)
            self._update_channel_check()
        except Exception as exc:  # a slot must never swallow it
            QMessageBox.warning(self, self.windowTitle(),
                                f"{type(exc).__name__}: {exc}")

    def _fill_combos(self, channels):
        lm = self.listmode
        for combo in (self.x_combo, self.y_combo):
            combo.blockSignals(True)
            combo.clear()
            if combo is self.x_combo and len(channels) > 2:
                combo.addItem(f"All {len(channels)} detectors, every pair",
                              ALL_DETECTORS)
            for c in channels:
                combo.addItem(
                    f"{channel_label(c)} ({lm.events_per_channel[c]:,} events)",
                    int(c))
            combo.blockSignals(False)

    @staticmethod
    def _select_channel(combo, channel):
        i = combo.findData(int(channel))
        if i >= 0:
            combo.setCurrentIndex(i)

    def _update_channel_check(self, *_):
        x, y = self.x_combo.currentData(), self.y_combo.currentData()
        self.align_check.setVisible(x == ALL_DETECTORS)
        text = ""
        if self.listmode is not None:
            if x is None or y is None or len(
                    self.listmode.events_per_channel) < 2:
                text = "Pairing needs events on two channels."
            elif x == y:
                text = "X and Y must be different detectors."
        self.channel_label.setText(text)
        self.channel_label.setVisible(bool(text))
        # Other detectors can have another tick (7.5.0).
        self._snap_spin()
        # A further file may lack a channel just chosen.
        self._update_warnings()
        # The ratio is CH(X)/CH(Y). Also a slot (the combos' index).
        try:
            self._update_rate_panel()
        except Exception as exc:  # a slot must never swallow it
            QMessageBox.warning(self, self.windowTitle(),
                                f"{type(exc).__name__}: {exc}")

    def _snap_spin(self):
        g = self.granularity_ps()
        snapped = self.max_dt_ps()
        if g:
            self.max_dt_spin.setSingleStep(g / 1000.0)
            self.max_dt_spin.setMinimum(g / 1000.0)
            self.dt_note.setText(
                f"= ±{format_ps(snapped)}, a whole number of "
                f"{format_ps(g)} timestamp ticks")
        else:
            self.dt_note.setText("")
        self.max_dt_spin.setValue(snapped / 1000.0)
