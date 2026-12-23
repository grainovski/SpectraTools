"""Shared state and plumbing for the Sort List-Mode gamma-gamma operation.

The operation is a chain of five dialogs (input, singles, gain matching,
time windows, sort and save) run one after another by
listmode_operation. This module is the contract between them, so that
each dialog can be written and tested on its own:

* ``ListModeSession`` holds every choice and every intermediate result.
  A dialog reads its starting state from the session in
  ``load_from_session`` and writes the user's choices back in
  ``apply_to_session``. Going Back therefore shows what was chosen
  before, and nothing reaches disk until the last step.
* ``StepDialog`` is the common base: Back / Next / Cancel buttons and the
  ``step_result`` the controller reads once the step has closed. The
  controller is a flow (dialog_utils.start_flow) that yields the step to
  wait for it (7.1.1).
* ``progress_job`` runs slow work (reading, pairing, sorting, writing)
  on a worker thread behind a modal progress dialog, the same shape as
  MainWindow._load_matrix_with_progress, and turns any exception into an
  error message instead of letting it vanish inside a Qt slot
  (reference: Qt silent failures). It is a step of a flow:
  ``result, error = yield from progress_job(...)``.

Nothing here knows about the main window. The controller is given two
callables for that, stored on the session: ``send_spectra`` (add 1-D
spectra to the main window) and ``open_matrix`` (open a matrix panel).
"""

from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from PySide6.QtCore import QThread, Qt, Signal
from PySide6.QtWidgets import (
    QApplication, QDialog, QHBoxLayout, QMessageBox, QPushButton,
    QVBoxLayout,
)


# What a StepDialog reports once it has closed (step_result).
NEXT = "next"
BACK = "back"
CANCEL = "cancel"
#: step_result (REVIEW, detector): step 3 of several detectors asks the
#: controller for the two-detector gain step on that detector (7.5.0).
REVIEW = "review"

DEFAULT_MAX_DT_PS = 2_000_000  # +-2 us, the plan's default pairing range

#: The most step 3 keeps of the later files' pairs (7.3.0 audit, P5). At
#: the default +-2 us a 6M-event CoMPASS subrun has ~77k pairs, 0.6 MB
#: packed, so an 18-file run fits many times over; at +-50 us it has
#: ~1.6M, 12.6 MB packed (38 MB unpacked), so only two files fit and the
#: rest are read again in step 5, which is what every file cost before.
#: 32 MiB, not more: at +-2 us that holds every file of the 18-file
#: Co60_021226 run (9.5 MB, -16% wall time), while at +-50 us a 128 MiB
#: cache bought only -4.6% for +118 MB of peak memory.
PAIRS_CACHE_CAP = 32 * 2**20


def pairs_cache_budget():
    """Bytes step 3 may spend caching later files' pairs: PAIRS_CACHE_CAP,
    or an eighth of the memory available now if that is less (a cache
    must never be the thing that drives the machine into swap). The cap
    alone when the OS cannot be asked."""
    import system_memory
    available = system_memory.available_bytes()
    if available is None:
        return PAIRS_CACHE_CAP
    return max(0, min(PAIRS_CACHE_CAP, int(available) // 8))

#: The operation's name, which every step's window title starts with.
OPERATION_TITLE = "Sort List-Mode γγ Data"

#: How many steps the operation has, as the titles count them.
STEP_COUNT = 5


def step_title(step, name):
    """The window title of step `step` (1-5): one form for all five, e.g.
    "Sort List-Mode γγ Data — Step 3 of 5: Gain Matching" (7.0.1; before,
    the five steps wrote it four different ways)."""
    return f"{OPERATION_TITLE} — Step {int(step)} of {STEP_COUNT}: {name}"


#: ListModeSession.shift_key's default: the session's own gain (None is a
#: gain too -- "no gain match").
_SESSION_GAIN = object()


@dataclass
class InputFile:
    """One further list-mode file of a several-file sort: its description
    (listmode_io.ListModeFile) and its run's info.txt (RunInfo or None).
    Only numbers, no open handle, like ListModeFile itself."""
    listmode: Any
    run_info: Any = None

    @property
    def path(self):
        return str(self.listmode.path)


@dataclass
class ListModeSession:
    """Everything the five steps choose or compute, in step order.

    Fields are filled in as the user advances; a field that a later step
    needs and an earlier step has not set yet is None. When an earlier
    step changes something a later result depends on, the controller
    calls ``invalidate_from(step)`` so stale results are never reused.
    """

    # Hand-offs to the main window (set by the controller; may be None
    # in tests). send_spectra(list of (name, numpy array)) and
    # open_matrix(name, matrix, axes), with variance=<CellVariance> added
    # as a keyword when the matrix has one (7.0.1). The gain-matched
    # singles (7.0.1) call send_spectra(spectra, replace=<tag>,
    # note=<text>): the main window first removes what this session sent
    # under the same tag, then adds these and shows the note.
    send_spectra: Optional[Callable] = None
    open_matrix: Optional[Callable] = None

    # Step 1: input.
    path: Optional[str] = None
    listmode: Any = None            # listmode_io.ListModeFile
    run_info: Any = None            # listmode_io.RunInfo or None
    exclude_flags: set = field(default_factory=set)  # flag VALUES to drop
    x_channel: int = 1              # X = CH1 (CoMPASS orientation)
    y_channel: int = 0              # Y = CH0, the gain reference
    max_dt_ps: int = DEFAULT_MAX_DT_PS
    nchan: int = 16384
    # Step 1, three or more detectors (7.5.0): every detector of the sort,
    # the gain reference first (== y_channel), the others in order of
    # their id. Empty, or two long, for the X / Y sort of two detectors;
    # `multi` tells which. x_channel is then only the first of the others.
    detectors: tuple = ()
    # Take each detector's time offset, measured on the first file's
    # prompt peaks, off its timestamps before pairing (several detectors).
    align_times: bool = True
    # Step 1, several files: the files sorted together with the one above
    # (InputFile each, in order). `path` / `listmode` / `run_info` stay
    # the FIRST file, the reference: steps 2-4 and every setting are
    # chosen on it, and step 5 sorts all files with those settings into
    # one summed matrix. Empty for an ordinary one-file sort.
    more_files: list = field(default_factory=list)

    # Computed after step 1 by the controller (one pass over the file).
    singles: Any = None             # listmode_sort.Singles
    pairs: Any = None               # listmode_sort.Pairs

    # Step 3: gain matching. None = not matched yet; the dialog may also
    # store an identity choice explicitly (gain_skipped = True).
    gain: Any = None                # gain_match.GainMatch
    gain_skipped: bool = False
    # (below, above): X singles counts the gain map sent off the channel
    # range when step 3 was last left with Next and its gain-matched
    # singles went to the main window (7.0.1); None before that.
    gain_matched_dropped: Optional[tuple] = None
    # What those singles were made from, (gain, gain_skipped, singles) as
    # objects: leaving step 3 again with the same choice (Back from step
    # 4, then Next) does not send them again.
    gain_matched_sent_for: Optional[tuple] = None
    # Step 3, several files (7.0.2): track the gain shift of each later
    # file against the first. `gain_shifts` maps a later file's path to
    # its gain_shift.FileShift (measured against the gain match whose
    # gain_shift.reference_key it records); `shift_singles` caches each
    # later file's singles (listmode_sort.Singles) so a re-measurement
    # with another sensitivity need not read the file again.
    track_gain_shift: bool = False
    gain_shifts: dict = field(default_factory=dict)
    shift_singles: dict = field(default_factory=dict)
    # 7.3.0 audit, P5: the pairs step 3 made in the same pass as a later
    # file's singles (listmode_sort.PackedPairs, keyed by path, each with
    # the pairing_key it was made with), so step 5 need not read the file
    # again. Only up to pairs_cache_budget() in all; a file left out is
    # read again in step 5, as before. Same lifetime as shift_singles.
    shift_pairs: dict = field(default_factory=dict)
    # 7.4.1: what the shifts are measured against, set by step 3 from the
    # peak source on screen -- gain_shift.GAIN_PAIRS (the gain match's
    # included pairs; This run) or gain_shift.FIRST_FILE (file 1's own
    # peaks; Calibration run) -- with the sensitivity and low-channel
    # cutoff (CH0 channels) those peaks are searched with. shift_key()
    # turns them into the key a measurement must carry to be current.
    # False when the gain match's pairs were not found in this run's own
    # singles (loaded coefficients), so the later files' gain shifts are
    # measured against file 1's lines instead of the pairs' (7.5.0).
    gain_pairs_found_here: bool = True
    shift_reference: str = "gain pairs"     # == gain_shift.GAIN_PAIRS
    shift_sensitivity: Optional[float] = None
    shift_cutoff: Optional[float] = None
    # 7.4.1: the calibration run step 3 takes the peaks from, kept so that
    # Back to step 3 (a fresh dialog) shows it again: its padded
    # (CH1 counts, CH0 counts) and its description. None while the peaks
    # come from this run. `gain_anchor_box` is the state of the step's
    # "Re-anchor the map to this run's own lines" box. All three are
    # written by step 3's Next, beside `gain`.
    calibration_spectra: Optional[tuple] = None
    calibration_description: Optional[str] = None
    gain_anchor_box: bool = True

    # Step 3, three or more detectors (7.5.0): each detector's map onto the
    # reference (detector id -> GainMatch), the detectors the user keeps on
    # their own scale, and what the step shows again on a later visit
    # (listmode_multi_gain_dialog). `gain` stays None; `gain_skipped` is
    # True when any detector is skipped, since the axes are then mixed.
    gains: dict = field(default_factory=dict)
    gain_skips: set = field(default_factory=set)
    gain_notes: dict = field(default_factory=dict)
    multi_gain_state: dict = field(default_factory=dict)
    # Gain shifts of the later files: path -> listmode_multi.FileShifts.
    detector_shifts: dict = field(default_factory=dict)

    # Step 4: time windows, in ps, inclusive; widths and weight from
    # listmode_sort.window_weight.
    prompt_window: Optional[tuple] = None
    random_windows: list = field(default_factory=list)
    weight: Optional[float] = None
    n_prompt_bins: Optional[int] = None
    n_random_bins: Optional[int] = None

    # Step 5: results.
    prompt_matrix: Any = None       # listmode_sort.SparseMatrix
    result_matrix: Any = None       # float S = P - w R
    # Var(S) = P + w**2 R per cell (listmode_sort.subtraction_variance),
    # float SparseMatrix over P's and R's cells, summed over files (7.0.1).
    result_variance: Any = None
    dropped: int = 0                # pairs mapped off the matrix edge
    written: list = field(default_factory=list)  # paths written
    # Several files: the singles summed over all files
    # (listmode_sort.Singles), for step 5's Send summed singles.
    summed_singles: Any = None
    # (below, above) of the summed gain-matched singles step 5 sent
    # (several files, 7.0.1); None before that.
    summed_gain_matched_dropped: Optional[tuple] = None

    # Step 5: the output options the user chose (folder, base name,
    # formats, dense factor), so that Back and a later visit show them
    # again. A dict written by the output dialog whenever an option
    # changes; it records the input path it was made for, and the dialog
    # falls back to the defaults for another file (a base name made from
    # one run's ID must not be offered for the next run). None = defaults.
    output_options: Optional[dict] = None

    @property
    def multi(self):
        """True when the sort takes three or more detectors (7.5.0)."""
        return len(self.detectors) > 2

    @property
    def sorted_channels(self):
        """Every detector whose singles the sort keeps, ascending."""
        from listmode_sort import detector_channels
        if self.multi:
            return tuple(sorted(int(d) for d in self.detectors))
        return detector_channels(self.x_channel, self.y_channel)

    @property
    def time_offsets(self):
        """The time offsets (ps) of `detectors` in use: those the first
        file's pairs were made with, None before they are."""
        return getattr(self.pairs, "offsets", None)

    @property
    def paths(self):
        """The paths of every file to sort, the reference first."""
        first = [] if self.path is None else [str(self.path)]
        return first + [f.path for f in self.more_files]

    def shift_key(self, gain=_SESSION_GAIN):
        """The gain_shift.reference_key a current measurement carries:
        against `gain` (default: the session's) with the reference step 3
        chose (shift_reference, shift_sensitivity, shift_cutoff; FIRST_FILE
        is file 1 = `path`). Every key comparison goes through here."""
        import gain_shift
        if gain is _SESSION_GAIN:
            gain = self.gain
        if self.shift_reference == gain_shift.FIRST_FILE:
            return gain_shift.reference_key(gain, gain_shift.FIRST_FILE, self.path,
                                            self.shift_sensitivity, self.shift_cutoff)
        return gain_shift.reference_key(gain)

    def tracked_shift(self, path):
        """The gain_shift.FileShift to apply to later file `path` in the
        sort, or None to sort it as it is.

        None when tracking is off or gain matching was skipped. With
        tracking on, a file with no measurement, or one measured against
        another gain match, raises: sorting it silently uncorrected would
        be the very thing the user asked to avoid (7.0.2)."""
        if not self.track_gain_shift or self.gain_skipped:
            return None
        import gain_shift
        shift = self.gain_shifts.get(str(path))
        if shift is None or shift.key != self.shift_key():
            raise gain_shift.GainShiftError(
                f"The gain shift of {path} has not been measured against the "
                f"current gain match; go back to step 3 and measure it, or "
                f"turn tracking off there.")
        return shift if shift.applied else None

    @property
    def granularity_ps(self):
        """The tick the time differences of the sorted detectors lie on
        (ListModeFile.time_grid), which is what the dt bins must be."""
        return None if self.listmode is None else self.time_grid()[0]

    def time_grid(self, listmode=None):
        """(tick, phases) of the sorted detectors, reference first, in the
        first file or in `listmode` (7.5.0)."""
        lm = self.listmode if listmode is None else listmode
        detectors = self.detectors if self.multi else (self.y_channel, self.x_channel)
        if not hasattr(lm, "time_grid"):    # a stand-in with only the tick
            return lm.granularity_ps, tuple(0 for _ in detectors)
        return lm.time_grid(detectors)

    @property
    def exclude_values(self):
        """The excluded flag VALUES as a frozenset, which is what
        listmode_sort's ``exclude_flags`` should be given. Never OR them
        into a bit mask: the default excluded values contain 0xC80, whose
        0x800 bit would then drop every good 0x800 event as well."""
        return frozenset(int(v) for v in self.exclude_flags)

    def forget_later_file_sorts(self):
        """Drop step 3's per-file cache: each later file's singles and
        its gain shift measured on them. Both were sorted with step 1's
        exclusions, so they go when those change (invalidate_from(1)
        does this for a change that reaches the first file too). So do
        the pairs made with the singles (P5)."""
        self.shift_singles = {}
        self.gain_shifts = {}
        self.shift_pairs = {}
        self.detector_shifts = {}

    def pairing_key(self):
        """Every step-1 choice a later file's pairs depend on. Step 5
        uses cached pairs only under an equal key, whatever route
        changed a choice without clearing the cache (P5)."""
        return (int(self.max_dt_ps), int(self.x_channel), int(self.y_channel),
                self.exclude_values, tuple(self.detectors), self.time_offsets)

    def cached_pairs(self, path):
        """The listmode_sort.Pairs step 3 made for later file `path` with
        the current step-1 choices, or None (not cached, or stale)."""
        packed = self.shift_pairs.get(str(path))
        if packed is None or packed.key != self.pairing_key():
            return None
        return packed.unpack()

    def keep_cached_pairs_of(self, paths):
        """Drop the cached pairs of files no longer in the sort: unlike
        the singles they can be MBs each, and they count against the
        budget (P5)."""
        keep = {str(p) for p in paths}
        self.shift_pairs = {p: v for p, v in self.shift_pairs.items() if p in keep}

    def cached_pairs_bytes(self):
        return sum(v.nbytes for v in self.shift_pairs.values())

    def invalidate_from(self, step):
        """Forget results computed at or after `step` (1-5).

        Changing the input (step 1) makes the singles, the pairs and a
        gain match fitted to those singles stale. A gain loaded from a
        sidecar or fitted to a separate calibration run would survive in
        principle, but one rule is easier to trust than two: the user can
        reload the sidecar in one click.

        The step-4 time windows go too when step 1 changes (7.0.1): they
        were placed on the first file's time spectrum, and a new first
        file -- or a new detector assignment or pairing range, which
        changes that spectrum -- gets them re-placed at the defaults for
        its own data. A change to the later files only (invalidate_from(5))
        keeps them, since steps 2-4 look at the first file alone.
        """
        if step <= 1:
            self.singles = None
            self.pairs = None
            self.prompt_window = None
            self.random_windows = []
            # Sorted with step 1's flags and channels (7.0.2); the pairs
            # with its pairing range too (P5).
            self.shift_singles = {}
            self.shift_pairs = {}
        if step <= 2:
            self.gain = None
            self.gain_skipped = False
            # Measured against the gain match's pairs (7.0.2).
            self.gain_shifts = {}
            self.gains = {}
            self.gain_skips = set()
            self.gain_notes = {}
            self.multi_gain_state = {}
            self.detector_shifts = {}
            # Sorted with step 1's flags, channels and channel count, like
            # the gain match made from it (7.4.1).
            self.calibration_spectra = None
            self.calibration_description = None
        if step <= 4:
            self.weight = None
            self.n_prompt_bins = None
            self.n_random_bins = None
        if step <= 5:
            # Also what adding or removing a later file (not the first)
            # invalidates: steps 2-4 only ever look at the first file.
            self.prompt_matrix = None
            self.result_matrix = None
            self.result_variance = None
            self.dropped = 0
            self.written = []
            self.summed_singles = None


#: The step dialog on screen now, if any (StepDialog.start_wait sets it): lets
#: the main window bring an open sort to the front instead of starting a
#: second one.
_active_step = None


def active_step():
    """The step dialog being shown now, or None."""
    return _active_step


#: The largest share of the screen a step opens at.
SCREEN_SHARE = 0.9


def fit_to_screen(window):
    """Open `window` at its natural size, but no larger than SCREEN_SHARE
    of the available screen. Qt's own first-show sizing (adjustSize)
    caps a top-level at TWO THIRDS of the screen, which squeezed step 3
    -- natural height ~1000 px -- until its plots, the one stretchable
    part, were a strip 116 px high (7.0.3, "this is also unusable")."""
    screen = window.screen() or QApplication.primaryScreen()
    # A window that chose its own size (resize() before showing) keeps it,
    # capped to the screen; otherwise its natural size.
    hint = (window.size() if window.testAttribute(Qt.WidgetAttribute.WA_Resized)
            else window.sizeHint())
    if screen is None or not hint.isValid():
        window.adjustSize()
        return
    avail = screen.availableGeometry()
    least = window.minimumSizeHint()
    width = max(min(hint.width(), int(avail.width() * SCREEN_SHARE)), least.width())
    height = max(min(hint.height(), int(avail.height() * SCREEN_SHARE)), least.height())
    window.resize(width, height)


def place_over(window, owner):
    """Size the top-level `window` for the screen (fit_to_screen) and
    centre it over `owner` (a parentless window otherwise opens wherever
    the window manager puts it, far from the main window it belongs to).
    No centring when there is no visible owner."""
    fit_to_screen(window)
    if owner is None or not owner.isVisible():
        return
    frame = owner.frameGeometry()
    geometry = window.frameGeometry()
    geometry.moveCenter(frame.center())
    window.move(geometry.topLeft())


class StepDialog(QDialog):
    """Base for the five steps: Back / Next / Cancel and step_result.

    Subclasses build their content into ``self.body`` (a QVBoxLayout),
    implement ``load_from_session`` and ``apply_to_session``, and may
    rename the Next button (the last step says "Sort and Save"). Next
    first asks ``next_pressed``, which may keep the dialog open (step 5
    sorts and saves on its first press and only moves on at the second),
    then calls ``apply_to_session``; if that returns an error message the
    dialog stays open and shows it, otherwise the dialog closes with NEXT.
    An exception from either hook is shown, never swallowed.

    The main window stays usable while a step is open (7.0.3, the user's
    "allow the main window to be used while the sorting window is
    active"). So a step is a PARENTLESS, non-modal top-level, like the
    matrix panels: an owned window would sit permanently above the main
    window on Windows, and anything window-modal to it (the progress
    dialogs, the gain-shift review) would block its owner chain -- the
    main window -- as well. `parent` (the main window) is kept as
    ``main_window``: the step is placed over it, and the subclasses read
    their theme from it.

    Nothing waits for a step in a local event loop (7.1.1): the
    controller's flow yields the step (start_wait shows it) and goes on
    from its ``finished`` signal. Until 7.1.0 exec() waited in a local
    loop, and a modal dialog the user opened from another window while
    the step was open held that loop -- and the next step -- until the
    dialog was closed. exec() is therefore refused.
    """

    def __init__(self, session, title, parent=None, first=False):
        super().__init__(None)
        self.main_window = parent
        self.session = session
        self.step_result = CANCEL
        self.setWindowTitle(title)
        self.setWindowModality(Qt.WindowModality.NonModal)
        outer = QVBoxLayout(self)
        self.body = QVBoxLayout()
        outer.addLayout(self.body, 1)
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        self.back_button = QPushButton("< Back")
        self.back_button.setEnabled(not first)
        self.next_button = QPushButton("Next >")
        self.next_button.setDefault(True)
        self.cancel_button = QPushButton("Cancel")
        buttons.addWidget(self.back_button)
        buttons.addWidget(self.next_button)
        buttons.addWidget(self.cancel_button)
        outer.addLayout(buttons)
        self.back_button.clicked.connect(self._on_back)
        self.next_button.clicked.connect(self._on_next)
        self.cancel_button.clicked.connect(self.reject)

    # Subclass hooks ------------------------------------------------------
    def load_from_session(self):
        """Show the session's current state."""

    def apply_to_session(self):
        """Write the user's choices to the session. Return None on
        success or a message saying what is wrong."""
        return None

    def next_pressed(self):
        """Called first when Next is pressed. Return True to go on
        (apply_to_session, then close with NEXT) or False to stay on this
        step, having done whatever the press means here. A press that
        starts a job (step 5's Sort and Save) starts it as a flow and
        returns False; the job's continuation does the rest (7.1.1)."""
        return True

    # Showing -------------------------------------------------------------
    def start_wait(self, resume):
        """A flow waits for this step (dialog_utils.start_flow): show it
        over the main window WITHOUT blocking any other window, and call
        ``resume(result)`` (the QDialog result) once it has closed. No
        local event loop: what comes after the step runs from its
        ``finished``, in whichever event loop is running then (7.1.1)."""
        global _active_step
        place_over(self, self.main_window)

        def on_finished(_code=None):
            global _active_step
            try:
                self.finished.disconnect(on_finished)
            except (RuntimeError, TypeError):
                pass
            if _active_step is self:
                _active_step = None
            resume(self.result())

        self.finished.connect(on_finished)
        _active_step = self
        self.show()
        # Shown by a continuation while the user works in a modal dialog
        # of another window (7.1.1): do not pull the focus from it.
        if QApplication.activeModalWidget() is None:
            self.raise_()
            self.activateWindow()
        if not self.isVisible():
            on_finished()            # could not be shown: nothing to wait for

    def exec(self):
        raise RuntimeError(
            "A step is not exec()'d (7.1.1): yield it from a flow "
            "(dialog_utils.start_flow), which shows it and goes on when "
            "it closes.")

    # Buttons -------------------------------------------------------------
    def _another_job_running(self):
        """True, having told the user so, when a job is running in
        another window (dialog_utils.refuse_if_busy). Asked by Next only:
        leaving a step may start a job (step 1 pairs the events, step 3
        gain-matches the singles, step 5 sorts and saves), which would be
        refused half-way -- the step gone, its job not run. Refusing the
        press keeps the step as it was. (Until 7.1.0 Back was refused too,
        because the next step's local loop would have been held under the
        other job's; nothing waits in a local loop since 7.1.1, and going
        Back starts no job.) Cancel (and the window's close button, and
        the main window closing the step) is not refused: it starts
        nothing.

        This step's OWN jobs cannot be running here: their progress
        dialog is modal to this step, so its buttons take no clicks."""
        from dialog_utils import refuse_if_busy
        return refuse_if_busy(self, self.windowTitle())

    def _on_back(self):
        self.step_result = BACK
        self.done(QDialog.DialogCode.Rejected)

    def _on_next(self):
        if self._another_job_running():
            return
        try:
            if not self.next_pressed():
                return
            problem = self.apply_to_session()
        except Exception as exc:  # never let a slot swallow it
            problem = f"{type(exc).__name__}: {exc}"
        if problem:
            QMessageBox.warning(self, self.windowTitle(), problem)
            return
        self.step_result = NEXT
        self.done(QDialog.DialogCode.Accepted)

    def reject(self):
        # Escape and the window's close button arrive here too.
        if self.step_result not in (BACK, NEXT):
            self.step_result = CANCEL
        super().reject()


class _Worker(QThread):
    """Runs ``fn(progress)`` and keeps its outcome on itself
    (``result`` / ``error``), which progress_job reads once the thread
    has finished. Not via queued signals: those are only delivered when
    the GUI thread's event loop next runs, and may not have been when the
    flow reads the outcome (v7.0.1 audit: the steps then went on with
    neither a result nor an error)."""

    progressed = Signal(int, int)

    def __init__(self, fn, parent=None):
        super().__init__(parent)
        self._fn = fn
        self.result = None
        self.error = None

    def run(self):
        # Nothing may escape run(): an exception here would be printed to
        # stderr and the step would go on without a result or an error.
        try:
            self.result = self._fn(
                lambda done, total: self.progressed.emit(int(done), int(total)))
        except MemoryError:
            self.error = "Not enough memory for this step."
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}" if not str(exc) else str(exc)
        finally:
            self._fn = None


def progress_job(parent, title, label, fn, sort_job=True):
    """Run ``fn(progress)`` on a worker thread behind a modal progress
    dialog; a flow's step (dialog_utils.start_flow), used as
    ``result, error = yield from progress_job(...)``. Exactly one of
    result and error_message is None.

    While another job is running nothing is run (dialog_utils.Job has
    told the user) and the error is dialog_utils.ANOTHER_JOB_RUNNING,
    which callers report like any other failure.

    ``sort_job`` (True for the list-mode sort's own jobs) counts the job
    in dialog_utils.sort_job_depth(), which the main window will not quit
    in the middle of; a matrix panel's Rebin... passes False.

    ``fn`` receives ``progress(done, total)``, which it may call from the
    worker thread as often as it likes (it only emits a signal). With no
    calls the bar stays at 0, which is honest for work of unknown length.
    There is no Cancel: the sorting and writing steps have no unwind
    path, and a half-written file would be worse than waiting. Nor can
    Escape or the dialog's close button end the wait early
    (dialog_utils.BusyProgressDialog).

    Until 7.1.1 this was run_with_progress, which waited in a local event
    loop: a modal dialog opened meanwhile from another window held the
    finished job's result back until it was closed.
    """
    from dialog_utils import ANOTHER_JOB_RUNNING, Job

    worker = _Worker(fn, parent)
    ran = yield Job(parent, title, label, worker, sort_job=sort_job)
    if not ran:
        worker._fn = None
        return None, ANOTHER_JOB_RUNNING
    result, error = worker.result, worker.error
    worker.result = None   # the worker is deleteLater'd; drop its payload now
    return result, error
