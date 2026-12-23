"""Controller of the Sort List-Mode gamma-gamma operation.

Runs the five step dialogs (input, singles, gain matching, time windows,
sort and save) one after another around a single ListModeSession, so
that Back shows every earlier choice again and Cancel at any step simply
drops the session: nothing reaches disk before the last step.

The only computation done here is the one between step 1 and step 2:
sorting the singles and forming the pairs. It belongs to neither dialog
(the input dialog only describes the file, the singles dialog only shows
the result) and it is the one result that depends on everything step 1
chooses, so the controller is the natural place to decide when it is
stale. A pure Back/Next must not re-read the file; a changed file, flag
selection, detector assignment or pairing range must.

The step dialogs of steps 3-5 live in modules written separately and
are imported only when their step is reached, so this module (and its
tests, which use stub steps) does not depend on them.
"""

from PySide6.QtWidgets import QMessageBox, QWidget

from dialog_utils import start_flow
from listmode_session import (
    BACK, CANCEL, NEXT, REVIEW, ListModeSession, progress_job,
)

TITLE = "Sort List-Mode γγ Data"

#: Index (0-based) of the input step in the step list; the singles and
#: pairs are sorted when the user leaves this step with Next.
INPUT_STEP = 0

#: Index (0-based) of the gain-matching step; leaving it with Next sends
#: the gain-matched singles to the main window (7.0.1).
GAIN_STEP = 2


# ----------------------------------------------------------------------
# Default steps. Each is a factory (session, parent) -> StepDialog,
# created fresh for every visit.
# ----------------------------------------------------------------------

def _singles_step(session, parent):
    from listmode_singles_dialog import ListModeSinglesDialog
    return ListModeSinglesDialog(session, parent)


def _gain_step(session, parent):
    if session.multi:
        from listmode_multi_gain_dialog import MultiGainDialog
        return MultiGainDialog(session, parent)
    from gain_match_dialog import GainMatchDialog
    return GainMatchDialog(session, parent)


def _time_window_step(session, parent):
    from time_window_dialog import TimeWindowDialog
    return TimeWindowDialog(session, parent)


def _output_step(session, parent):
    from listmode_output_dialog import ListModeOutputDialog
    return ListModeOutputDialog(session, parent)


def default_steps(initial_path=None, open_path=None, open_paths=None):
    """The five step factories, in order. The input step is a closure so
    it can be given the folder to start the file picker in and, for
    File > Open of SData files, the file (`open_path`) or files
    (`open_paths`, the first one the reference) to open on its first
    visit only (a later visit shows what the session holds, which may be
    other files the user chose since)."""
    if open_paths and len(open_paths) == 1:
        open_path, open_paths = open_paths[0], None
    pending = [open_path] if open_path else []
    pending_many = [list(open_paths)] if open_paths else []
    first = open_path or (open_paths[0] if open_paths else None)

    def _input_step(session, parent):
        from listmode_input_dialog import ListModeInputDialog
        return ListModeInputDialog(
            session, parent, initial_path=initial_path or first,
            open_path=pending.pop() if pending else None,
            open_paths=pending_many.pop() if pending_many else None)

    return [_input_step, _singles_step, _gain_step, _time_window_step,
            _output_step]


# ----------------------------------------------------------------------
# The singles + pairs job
# ----------------------------------------------------------------------

def input_key(session):
    """Everything step 1 chooses that the singles and pairs depend on.
    Two equal keys mean a sort done for one is valid for the other.
    Only the FIRST file is in it: steps 2-4 look at that file alone.
    So of the excluded flag values only those the first file holds
    count: a later file can bring a value the first lacks (ticked by
    default if it is pile-up or saturation), and that must not throw
    away the first file's sort, gain match and windows."""
    return (session.path, first_file_exclusions(session), session.x_channel,
            session.y_channel, int(session.max_dt_ps), int(session.nchan),
            tuple(session.detectors), bool(session.align_times),
            getattr(session.listmode, "stamp", None))


def first_file_exclusions(session):
    """The excluded flag values that select events of the first file:
    exclude_values intersected with the first file's flag values (all of
    them when the file's flag values are not known)."""
    values = session.exclude_values
    counts = getattr(session.listmode, "flag_counts", None)
    if counts is None:
        return values
    return frozenset(v for v in values if v in {int(c) for c in counts})


def more_files_key(session):
    """The further files of a several-file sort, in order, and the full
    set of excluded flag values (which may select events of a later file
    only). A change here alone -- a later file added or removed, or an
    exclusion only a later file is affected by -- makes only step 5's
    results stale, never the first file's singles, pairs, gain or
    windows."""
    return (tuple((f.path, getattr(f.listmode, "stamp", None))
                  for f in session.more_files), session.exclude_values)


def _counted(chunks, progress, done, total):
    """Pass chunks through, reporting entries read so far. Progress is
    counted in file entries (before exclusion), which is what n_entries
    is and so what the bar can honestly be a fraction of."""
    for chunk in chunks:
        done += len(chunk.channel)
        progress(done, total)
        yield chunk


def sort_singles_and_pairs(session, progress=lambda done, total: None,
                           listmode=None, with_singles=True):
    """(Singles, Pairs) for the session's step-1 choices, of the first
    file -- or of `listmode` (a ListModeFile), which is how step 5 sorts
    each further file of a several-file sort with the same choices.

    One pass over the file (7.1.0; it used to be read twice): every chunk
    goes through a SinglesAccumulator on its way to the pairing, which
    gives the very same singles and pairs as two separate passes and
    took 27% less time on a 13M-event file (3.3 s -> 2.4 s). `with_singles` False pairs
    only and returns (None, Pairs) -- step 5's route for a later file
    whose singles step 3 has already sorted. Runs on the worker thread,
    so it only reads the session; the caller stores the results on the
    main thread.
    """
    import listmode_io
    import listmode_sort

    lm = session.listmode if listmode is None else listmode
    source = lm if lm is not None else session.path
    if source is None:
        raise listmode_sort.SortError("No list-mode file has been chosen.")
    n = lm.n_entries if lm is not None else 0
    total = max(1, n)
    exclude = session.exclude_values
    # Several detectors: the first file is read again when its prompt peaks
    # ask for time offsets, so its bar counts the entries twice.
    measure = session.multi and listmode is None and session.align_times
    if measure:
        total *= 2
    chunks = _counted(listmode_io.iter_events(source), progress, 0, total)
    acc = None
    if with_singles:
        acc = listmode_sort.SinglesAccumulator(
            session.sorted_channels, nchan=session.nchan, exclude_flags=exclude)
        chunks = acc.feed(chunks)
    # A constant offset between the detectors' clocks smaller than a tick
    # (ListModeFile.time_grid) is taken off, each file's own, so that every
    # dt lies on the tick grid the windows count bins on (7.5.0).
    tick, phases = ((None, (0,) * max(2, len(session.detectors)))
                    if lm is None or not lm.granularity_ps
                    else session.time_grid(lm))
    if session.multi:
        # A later file takes the offsets the first file was aligned with:
        # the time windows are placed once, on the first file.
        alignment = (None if listmode is None
                     else getattr(session.pairs, "alignment", None))
        whole = (0,) * len(phases) if alignment is None else alignment.offsets
        offsets = tuple(o + p for o, p in zip(whole, phases))
        pairs = listmode_sort.pair_detectors(
            chunks, session.max_dt_ps, session.detectors, exclude_flags=exclude,
            offsets=offsets)
        if measure and tick:
            import listmode_multi
            found = listmode_multi.align_times(pairs, tick,
                                               session.max_dt_ps)
            if any(found.offsets):
                del pairs
                pairs = listmode_sort.pair_detectors(
                    _counted(listmode_io.iter_events(source), progress, n, total),
                    session.max_dt_ps, session.detectors, exclude_flags=exclude,
                    offsets=tuple(o + p for o, p in zip(found.offsets, phases)))
            pairs = pairs._replace(alignment=found)
        return (None if acc is None else acc.singles()), pairs
    if any(phases):
        shifted = listmode_sort.pair_detectors(
            chunks, session.max_dt_ps, (session.y_channel, session.x_channel),
            exclude_flags=exclude, offsets=phases)
        return (None if acc is None else acc.singles()), listmode_sort.Pairs(
            shifted.dt, shifted.ex, shifted.ey)
    pairs = listmode_sort.pair_events(
        chunks, session.max_dt_ps, x_channel=session.x_channel,
        y_channel=session.y_channel, exclude_flags=exclude)
    return (None if acc is None else acc.singles()), pairs


def _run_sort_job(session, parent):
    """Sort singles and pairs behind a progress dialog; a step of a flow
    (``error = yield from _run_sort_job(...)``). Returns None on success
    or the error message (already shown to the user)."""
    result, error = yield from progress_job(
        parent, TITLE, "Sorting singles and pairing events…",
        lambda progress: sort_singles_and_pairs(session, progress))
    if error is not None:
        QMessageBox.warning(parent, TITLE,
                            f"Could not sort the list-mode data:\n\n{error}")
        return error
    session.singles, session.pairs = result
    return None


def send_gain_matched_singles(session, parent):
    """Step 3 left with Next (7.0.1, the user's "sort singles CH0 and CH1
    after gain matching which display directly on the main spectrum
    window"): the Y channel's singles and the X channel's mapped onto Y's
    scale count by count -- the dither the sort uses, seeded -- go to the
    main window at once, replacing the earlier ones of the same run and
    channels, from this session or an earlier one; with the
    gain skipped, X raw. The X counts the map sends off either end are
    reported (the note in the main window's status bar, and
    session.gain_matched_dropped).

    Returns True when sent. Nothing is sent without a main window to send
    to, singles, or a gain choice. A failure is shown and the operation
    goes on: the singles are a convenience, not a step. A step of a flow
    (``yield from``), like _run_sort_job.
    """
    from listmode_output_dialog import (
        GAIN_MATCHED_TAG, gain_matched_singles, gain_matched_tag,
    )

    if session.send_spectra is None or session.singles is None:
        return False
    if session.gain is None and not session.gain_skipped and not session.gains:
        return False
    # Several detectors: a new match replaces the whole `gains` dict, so
    # the dict stands for the maps as the GainMatch does for one.
    made_from = (session.gains if session.multi else session.gain,
                 bool(session.gain_skipped), session.singles)
    previous = session.gain_matched_sent_for
    if (previous is not None and previous[0] is made_from[0]
            and previous[1] == made_from[1] and previous[2] is made_from[2]):
        return False  # the same singles and gain as last time: already there
    matched, error = yield from progress_job(
        parent, TITLE, "Gain-matching the singles…",
        lambda progress: gain_matched_singles(session, session.singles))
    if error is None:
        try:
            session.send_spectra(
                matched.spectra, replace=gain_matched_tag(session, GAIN_MATCHED_TAG),
                note=matched.note())
        except Exception as exc:  # never let it end the operation
            error = f"{type(exc).__name__}: {exc}"
    if error is not None:
        QMessageBox.warning(parent, TITLE,
                            f"Could not add the gain-matched singles to the "
                            f"main window:\n\n{error}")
        return False
    session.gain_matched_dropped = (matched.below, matched.above)
    session.gain_matched_sent_for = made_from
    return True


# ----------------------------------------------------------------------
# The controller
# ----------------------------------------------------------------------

def _job_anchor(parent):
    """The parent of what runs BETWEEN two steps (sorting the pairs after
    step 1, gain-matching the singles after step 3): a hidden, parentless
    widget over the main window. The progress dialog is window-modal to
    its parent, so with the main window as the parent it would block the
    main window for the whole job; with this it blocks nothing, and still
    opens over the main window (7.0.3, main window usable during a sort).
    It is only a parent: the wait itself is the flow's (7.1.1), not a
    local event loop."""
    anchor = QWidget(None)
    if parent is not None and hasattr(parent, "geometry"):
        anchor.setGeometry(parent.geometry())
    return anchor


def _show_step(factory, session, parent):
    """Create one step dialog, show it and dispose of it once it has
    closed; return its step_result. A step of a flow: it yields the
    dialog, and the flow goes on from the dialog's finished (7.1.1). A
    fresh dialog per visit is what makes load_from_session the single
    source of what a step shows."""
    dialog = factory(session, parent)
    try:
        dialog.load_from_session()
        yield dialog
        return dialog.step_result
    finally:
        dialog.deleteLater()


def _review_detector(session, parent, detector):
    """Step 3 for several detectors, Review...: the two-detector step 3 on
    `detector` and the reference, and its outcome put back. A step of a
    flow. Next takes the map (or the skip) over, Back and Cancel leave
    what there was. The controller then shows the step's table again."""
    from listmode_multi_gain_dialog import review_session, store_review
    review = review_session(session, detector)

    def factory(sub, owner):
        from gain_match_dialog import GainMatchDialog
        from listmode_io import channel_label
        dialog = GainMatchDialog(sub, owner)
        dialog.setWindowTitle(
            f"{dialog.windowTitle()} — {channel_label(detector)} onto "
            f"{channel_label(session.y_channel)}")
        dialog.next_button.setText("Use this match")
        dialog.back_button.setText("< All detectors")
        dialog.cancel_button.hide()
        return dialog

    result = yield from _show_step(factory, review, parent)
    if result == NEXT:
        store_review(session, review, detector)
    return result


def listmode_flow(parent, send_spectra=None, open_matrix=None,
                  initial_path=None, steps=None, open_path=None,
                  session=None, open_paths=None):
    """The whole operation as a flow (a generator for
    dialog_utils.start_flow); it returns the finished session, or None
    if the user cancelled (or a step failed, which is reported first).
    See run_listmode_operation for the arguments."""
    if session is None:
        session = ListModeSession()
    if send_spectra is not None:
        session.send_spectra = send_spectra
    if open_matrix is not None:
        session.open_matrix = open_matrix
    if steps is None:
        steps = default_steps(initial_path, open_path, open_paths)
    steps = list(steps)
    index = 0
    anchor = _job_anchor(parent)
    try:
        while 0 <= index < len(steps):
            before = input_key(session) if index == INPUT_STEP else None
            before_more = (more_files_key(session) if index == INPUT_STEP
                           else None)
            result = yield from _show_step(steps[index], session, parent)
            if result == CANCEL:
                return None
            if isinstance(result, tuple) and result[0] == REVIEW:
                review = yield from _review_detector(session, parent, result[1])
                if review == CANCEL and getattr(parent, "_closed", False):
                    return None     # the main window is closing its windows
                continue            # the step again, showing the outcome
            if result == BACK:
                index = max(0, index - 1)
                continue
            if result != NEXT:  # anything unexpected counts as Cancel
                return None
            if index == INPUT_STEP:
                if input_key(session) != before:
                    session.invalidate_from(1)
                elif more_files_key(session) != before_more:
                    # An exclusion only a later file holds leaves the
                    # first file's results alone, but step 3's cache of
                    # each later file's singles and gain shift was sorted
                    # with the old exclusions: forget it, so step 3 has
                    # them measured again (7.3.0 audit, N1). A list change
                    # with the same exclusions keeps it (only the new
                    # files are measured).
                    if session.exclude_values != before_more[1]:
                        session.forget_later_file_sorts()
                    # A removed file's cached pairs go at once (P5).
                    session.keep_cached_pairs_of(
                        f.path for f in session.more_files)
                    session.invalidate_from(5)
                if session.singles is None or session.pairs is None:
                    if (yield from _run_sort_job(session, anchor)) is not None:
                        continue  # stay on step 1
            if index == GAIN_STEP:
                yield from send_gain_matched_singles(session, anchor)
            index += 1
    except Exception as exc:  # never swallowed
        QMessageBox.critical(parent, TITLE,
                             f"{type(exc).__name__}: {exc}")
        return None
    finally:
        anchor.deleteLater()
    return session


def run_listmode_operation(parent, send_spectra=None, open_matrix=None,
                           initial_path=None, steps=None, open_path=None,
                           session=None, open_paths=None, on_done=None):
    """Start the whole operation and return its dialog_utils.Flow at once
    (7.1.1; it used to return only once the operation had ended). The
    flow's ``value`` is the finished session, or None if the user
    cancelled (or a step failed, which is reported first); ``on_done``
    (flow) is called when it ends, however it ends.

    `send_spectra` and `open_matrix` are the main window's hand-offs,
    stored on the session for the steps that use them. `steps` replaces
    the step factories (tests use stubs); by default they are the five
    dialogs of the plan, with the input step starting its file picker at
    `initial_path` and, when `open_path` is given, opening that file
    straight away (`open_paths`: several files, the first the reference).
    `session` lets the caller supply the session to run
    in (the main window does, so its hand-offs can read the run's path);
    the hand-offs given here are then stored on it.
    """
    return start_flow(
        listmode_flow(parent, send_spectra=send_spectra, open_matrix=open_matrix,
                      initial_path=initial_path, steps=steps, open_path=open_path,
                      session=session, open_paths=open_paths),
        on_done=on_done, error_parent=parent, error_title=TITLE)
