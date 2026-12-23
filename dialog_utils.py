"""Shared window behaviour: bringing one to the front, and closing it.

Two things that both follow from this app opening several non-modal
windows at once -- the calibration plot, the energy assignment dialog, the
efficiency window, a matrix panel and its heatmap can all be on screen
together, overlapping.

Reopening a window the user may already have closed.

Every reopenable window here is stored on an attribute of its owner AND
created with WA_DeleteOnClose. Both decisions are deliberate: the
attribute is what lets the window be reopened or replaced, and the
delete-on-close is what stops a second calibration leaving the first
window on screen showing different coefficients.

Together they leave a trap. When the user closes the window, Qt destroys
the C++ object while the attribute goes on holding the Python wrapper.
The next open reaches for that wrapper to close the "previous" window,
and touching a wrapper whose C++ object is gone raises RuntimeError.

That exception is raised inside a Qt slot. In a --windowed build there is
no stderr for the traceback to reach, so nothing is printed, nothing is
logged, and the window simply never appears again -- see
`test_dialog_utils.py`, which pins the behaviour, and the v5.2.1 audit,
where an exception leaving a Qt slot hid a defect the same way.
"""

import gc

from PySide6.QtCore import QEvent, QObject, Qt, QTimer, Slot
from PySide6.QtWidgets import (
    QApplication, QFileDialog, QMessageBox, QProgressDialog, QWidget,
)
from shiboken6 import isValid

from bundled_sources import bundled_sources_dir


class BusyProgressDialog(QProgressDialog):
    """A progress dialog with no Cancel that the user cannot dismiss
    either: Escape and the window's close button are ignored until the
    work behind it has finished (``finish``).

    A plain QProgressDialog without a Cancel button still closes on
    Escape or its title-bar X. Before 7.0.1 that ended the wait early:
    the caller then blocked the GUI in QThread.wait() for the rest of the
    job, and the worker's queued result was never delivered, so the step
    went on with no result and no error (v7.0.1 audit). Its Job closes
    it once the job's worker has finished.
    """

    def __init__(self, title, label, parent=None):
        super().__init__(label, None, 0, 100, parent)
        self._finished = False
        self.setWindowTitle(title)
        self.setWindowModality(Qt.WindowModality.WindowModal)
        self.setMinimumDuration(0)
        self.setAutoClose(False)
        self.setAutoReset(False)
        self.setValue(0)

    def finish(self):
        """The work is done: let the dialog close, and close it."""
        self._finished = True
        self.close()

    def reject(self):
        # Escape (and QDialog's own close handling) arrive here.
        if self._finished:
            super().reject()

    def closeEvent(self, event):
        if not self._finished:
            event.ignore()
            return
        super().closeEvent(event)


#: How many jobs are running now (0 or 1 since 7.1.0: a second job is
#: refused while one runs, see refuse_if_busy). The main window can be
#: used while a list-mode sort runs (7.0.3), so other windows can ask for
#: a job while one is running.
_busy_depth = 0

#: How many of those are a list-mode SORT's jobs (pairing, sorting,
#: writing -- Job(sort_job=True), which listmode_session.progress_job
#: asks for by default). The main window must not quit in the middle of
#: one: the worker thread cannot be stopped and goes on writing files.
#: Other jobs (a matrix panel's Rebin..., Open Matrix) are abandoned on
#: close, so they do not count.
_sort_job_depth = 0

#: Shown when a job is asked for while another one is still running.
ANOTHER_JOB_RUNNING = ("Another job is still running. Wait for it to "
                       "finish, then try again.")


def busy_depth():
    """How many jobs are running now (0 when none)."""
    return _busy_depth


def sort_job_depth():
    """How many list-mode sort jobs are running now (0 when none)."""
    return _sort_job_depth


def refuse_if_busy(parent, title):
    """True, having told the user so, when a job is running now; False
    when a new one may start.

    One job at a time (7.1.0). Then the reason was that each job waited
    in a local event loop and a second job's loop held the first one's
    result back. Since 7.1.1 no job waits in a local loop (see
    start_flow); a second job is still refused because two workers would
    compete for memory and CPU -- folding or rebinning a 16k x 16k matrix
    takes several GiB on its own -- and the sort's steps rely on it: a
    step change refused here keeps the step as it was, rather than going
    on with its job refused half-way."""
    if _busy_depth <= 0:
        return False
    QMessageBox.information(parent, title, ANOTHER_JOB_RUNNING)
    return True


# ----------------------------------------------------------------------
# Flows: waiting for a job or a step without a local event loop (7.1.1)
# ----------------------------------------------------------------------
#
# Until 7.1.0 every job (run_busy) and every Sort List-Mode step
# (StepDialog.exec) waited in a local QEventLoop. Since 7.0.3 the other
# windows stay usable meanwhile, so the user could open an ordinary modal
# dialog -- File > Open's picker, Rebin's factors, a message box -- on top
# of such a wait. Local loops return last-in first-out: the finished
# job's progress dialog then sat at 100%, and the next step, the matrix
# panel or the result waited, until the user closed that unrelated
# dialog.
#
# A flow is a generator that yields what it waits for (a Job, or a
# StepDialog) and is sent the outcome. start_flow runs it up to its first
# wait and returns; the rest runs from the job's or the step's
# ``finished`` signal, in whatever event loop is running then -- a modal
# dialog's included -- so nothing is ever stuck under another loop.

#: Flows that have started and not ended; held here so that nothing but
#: a Qt connection refers to a waiting generator.
_live_flows = set()

#: Jobs whose worker is running (or has finished and is being wound up).
_running_jobs = set()


class Job(QObject):
    """A wait request for a flow: run the QThread `worker` behind a
    BusyProgressDialog (window-modal to `parent`, and it cannot be
    dismissed); the flow is resumed with True once the worker has
    finished, or with False when the job was refused because another one
    is running (refuse_if_busy has told the user; the worker is
    deleteLater'd unrun, its outcome attributes as its constructor left
    them).

    The flow reads the outcome from the worker itself (attributes its
    run() set), never from queued signals, which may not have been
    delivered when the flow resumes. `worker` may have a
    ``progressed(done, total)`` signal; the bar follows it.

    ``sort_job`` counts the job in sort_job_depth(), which the main
    window will not quit in the middle of.

    The worker is taken out of its Qt parent while it runs: the window
    that asked for it may be closed and deleted meanwhile (a step the
    main window closes, a matrix panel), and deleting a running QThread
    aborts the process. It is deleteLater'd once it has finished.
    """

    #: The flow resumes straight from _on_finished, not from a timer:
    #: that slot is a queued call made by the event loop, so the stack is
    #: already flat, and resuming there leaves no moment in which the
    #: progress dialog has gone (and the window behind it takes clicks)
    #: while the job's continuation has not run yet.
    resume_directly = True

    def __init__(self, parent, title, label, worker, sort_job=False):
        super().__init__(None)
        self.parent_widget = parent
        self.title = title
        self.label = label
        self.worker = worker
        self.sort_job = bool(sort_job)
        self._dialog = None
        self._resume = None

    def __repr__(self):
        return f"<Job {self.title!r}>"

    def start_wait(self, resume):
        global _busy_depth, _sort_job_depth
        worker = self.worker
        if refuse_if_busy(self.parent_widget, self.title):
            worker.deleteLater()
            resume(False)
            return
        worker.setParent(None)
        self._dialog = BusyProgressDialog(self.title, self.label, self.parent_widget)
        self._resume = resume
        if hasattr(worker, "progressed"):
            worker.progressed.connect(self._on_progress)
        # Queued, and to this object (which lives on the GUI thread):
        # QThread.finished is emitted on the worker thread.
        worker.finished.connect(self._on_finished, Qt.ConnectionType.QueuedConnection)
        # Collect now, on this thread: a cycle holding a parentless Qt
        # object that the collector happens to break on the worker thread
        # would destroy that object there, which aborts Qt.
        gc.collect()
        self._dialog.show()
        _busy_depth += 1
        if self.sort_job:
            _sort_job_depth += 1
        _running_jobs.add(self)
        worker.start()

    @Slot(int, int)
    def _on_progress(self, done, total):
        dialog = self._dialog
        if total > 0 and dialog is not None and isValid(dialog):
            dialog.setValue(max(0, min(100, int(done * 100 / total))))

    @Slot()
    def _on_finished(self):
        global _busy_depth, _sort_job_depth
        resume, self._resume = self._resume, None
        if resume is None:
            return                      # already wound up
        self.worker.wait()
        _busy_depth -= 1
        if self.sort_job:
            _sort_job_depth -= 1
        dialog, self._dialog = self._dialog, None
        # The dialog's parent may have been deleted meanwhile, and the
        # dialog with it.
        if dialog is not None and isValid(dialog):
            dialog.finish()
            dialog.deleteLater()
        # deleteLater only posts: the flow reads the worker's outcome as
        # soon as it resumes below, before the deletion can be delivered.
        self.worker.deleteLater()
        _running_jobs.discard(self)
        resume(True)


def running_jobs():
    """The jobs whose worker is running now."""
    return list(_running_jobs)


def wait_for_running_jobs():
    """Block until every running job's worker thread has ended. For the
    end of the application (main.py): a QThread destroyed while it still
    runs aborts the process, and since 7.1.1 nothing else waits for a
    job's worker once the event loop has stopped -- before, the job's
    local loop did."""
    for job in list(_running_jobs):
        job.worker.wait()


class Flow:
    """A started flow (start_flow). ``done`` is True once the generator
    has ended; ``value`` is what it returned and ``error`` the exception
    that ended it, if one did (that exception has been shown to the
    user). A Flow has no truth value -- ``if flow:`` raises TypeError --
    so code that tested a blocking call's True/False before 7.1.1 cannot
    silently test the handle instead."""

    def __init__(self, generator, on_done, error_parent, error_title):
        self._gen = generator
        self._on_done = on_done
        self._error_parent = error_parent
        self._error_title = error_title or "SpectraTools"
        self.done = False
        self.value = None
        self.error = None
        #: What the flow waits for now (a Job, a step), or None.
        self.waiting_on = None
        #: A step's resume has been scheduled and has not run yet.
        self.resume_pending = False

    def __bool__(self):
        raise TypeError("a Flow has no truth value: wait for it and read "
                        ".value (it runs on after the call that started it)")

    def __repr__(self):
        state = "done" if self.done else f"waiting on {self.waiting_on!r}"
        return f"<Flow {state}>"

    # Driving --------------------------------------------------------------
    def _resumed(self, outcome):
        self.resume_pending = False
        # The continuation may now run while another window sits in a
        # modal dialog (that is the point of flows): whatever it shows --
        # the next step, a matrix panel -- must not cover the dialog the
        # user is working in.
        modal = QApplication.activeModalWidget()
        try:
            self._advance(outcome)
        finally:
            if modal is not None and isValid(modal) and modal.isVisible():
                modal.raise_()
                modal.activateWindow()

    def _advance(self, value, exc=None):
        while True:
            self.waiting_on = None
            try:
                if exc is not None:
                    request = self._gen.throw(exc)
                else:
                    request = self._gen.send(value)
            except StopIteration as stop:
                self._finish(stop.value, None)
                return
            except Exception as error:  # noqa: BLE001 -- shown in _finish
                self._finish(None, error)
                return
            value, exc = None, None
            start = getattr(request, "start_wait", None)
            if start is None:
                exc = TypeError(f"a flow yielded {request!r}, which is "
                                f"neither a job nor a step")
                continue
            box = {"state": "starting"}

            def resume(outcome, _box=box, _request=request):
                state = _box["state"]
                if state == "starting":           # ended at once
                    _box["state"] = "resumed"
                    _box["value"] = outcome
                elif state == "waiting":
                    _box["state"] = "resumed"
                    if getattr(_request, "resume_directly", False):
                        self._resumed(outcome)
                    else:
                        # From a timer, never from inside the signal: a
                        # step's finished is emitted from inside its
                        # button's slot, which is still running.
                        self.resume_pending = True
                        QTimer.singleShot(0, lambda: self._resumed(outcome))
                # Any later call is ignored: one wait, one outcome.

            self.waiting_on = request
            try:
                start(resume)
            except Exception as error:  # noqa: BLE001 -- thrown into the flow
                box["state"] = "failed"
                exc = error
                continue
            if box["state"] == "resumed":
                value = box["value"]
                continue
            box["state"] = "waiting"
            return

    def _finish(self, value, error):
        self.done = True
        self.value = value
        self.error = error
        self.waiting_on = None
        self._gen = None
        _live_flows.discard(self)
        # on_done first: it clears what the flow held (e.g. the main
        # window's "a sort is open") before an error box waits for a click.
        if self._on_done is not None:
            try:
                self._on_done(self)
            except Exception as exc:  # noqa: BLE001 -- shown below
                if error is None:
                    error = exc
                    self.error = exc
        if error is not None:
            # Never swallowed: an exception leaving a slot reaches only
            # stderr, which a --windowed build does not have.
            parent = self._error_parent
            if parent is not None and not isValid(parent):
                parent = None
            QMessageBox.critical(parent, self._error_title,
                                 f"{type(error).__name__}: {error}")


def start_flow(generator, on_done=None, error_parent=None, error_title=None):
    """Run the generator `generator` as a flow and return its Flow.

    The generator yields what it waits for -- a Job, or a StepDialog
    (anything with ``start_wait(resume)``) -- and is sent the outcome (a
    Job: True if it ran; a step: its QDialog result). It runs at once up
    to its first wait that does not end at once; everything after runs
    later, from the job's or the step's finished, in whatever event loop
    is running then (see the notes above Job). ``on_done(flow)`` is
    called when it ends, however it ends. An exception that ends it is
    shown in a critical message box over `error_parent` titled
    `error_title`, and kept in ``flow.error``."""
    flow = Flow(generator, on_done, error_parent, error_title)
    _live_flows.add(flow)
    flow._advance(None)
    return flow


def unsettled_flows():
    """The flows waiting on a job, or about to resume: what a test must
    wait for before it may assert (a flow waiting on an open step waits
    for the user)."""
    return [f for f in _live_flows
            if f.resume_pending or isinstance(f.waiting_on, Job)]


class RaiseOnClickFilter(QObject):
    """Bring a window to the front when it is clicked anywhere.

    Nothing in this app used to ask the window manager to reorder its
    windows, so a half-covered plot stayed half-covered however often it
    was clicked.

    This filter is necessary but not sufficient, and the difference cost
    two releases. Asking is only heeded for windows the window manager is
    free to move: a widget parent makes a window Win32-OWNED by its
    parent, and Windows keeps an owned window above its owner whatever it
    is asked -- measured, including with the Qt window type changed, which
    does not affect ownership. Windows that have to stack freely must not
    be parented to each other; see energy_assign_dialog.

    Installed on the QApplication rather than overridden per window,
    because a click almost never reaches the window itself: a matplotlib
    canvas, a button, a table cell or a text field consumes it first, so
    per-window mousePressEvent would catch only clicks on bare background
    -- which is not what "click anywhere" means.

    The filter never consumes the event. It returns False always, so the
    click goes on to do whatever it was going to do; raising is on top of
    that, not instead of it.
    """

    def eventFilter(self, obj, event):
        if event.type() == QEvent.Type.MouseButtonPress:
            window = window_to_raise(
                obj if isinstance(obj, QWidget) else None,
                QApplication.activePopupWidget())
            if window is not None:
                window.raise_()
                window.activateWindow()
        return False


def window_to_raise(widget, popup=None):
    """The top-level window a click on `widget` should bring to the front,
    or None if the click should change no stacking.

    Split out from the event filter because everything worth getting wrong
    is in here, and this can be tested by calling it.

    Returns None when:

    * there is no widget, or it has no window (events do reach objects
      that are not widgets at all);
    * a popup is open. A menu, a combo box drop-down and a completer are
      all separate windows, and raising the window underneath one closes
      it. `popup` is QApplication.activePopupWidget(), passed in rather
      than read here so a test can set it.

    It deliberately does NOT skip a window that is already active. That
    looks like a free optimisation and is the opposite: the reported bug
    had the dialog ACTIVE and still underneath, so "active" does not imply
    "on top", and skipping active windows would decline to raise exactly
    the window the user clicked to bring forward. The cost is one
    window-manager call per click, at human speed.
    """
    if widget is None or popup is not None:
        return None
    window = widget.window()
    return window


def release(dialog):
    """Delete a modal dialog that has been read (7.5.0). One with a parent
    otherwise lives, hidden, until that parent closes, with every spectrum
    it was given. Deleted when control returns to the event loop, so a
    message box opened meanwhile does not hurry it."""
    delete = getattr(dialog, "deleteLater", None)
    if delete is not None:
        delete()


def close_previous(previous):
    """Close and release `previous`, tolerating it already being gone.

    Returns True if it was still alive and has now been closed, False if
    there was none or the user had already closed it. No caller needs the
    answer -- it is returned so a test can tell those two cases apart.
    """
    if previous is None:
        return False
    try:
        previous.close()
        previous.deleteLater()
    except RuntimeError:
        # WA_DeleteOnClose destroyed the C++ object already. A Python
        # wrapper outliving it is the normal end of a dialog's life, not
        # a fault worth reporting.
        return False
    return True


def pick_source_file(parent, settings):
    """Ask for a `.sou` source file; returns its path, or "" if cancelled.

    One Load Source dialog for every place that takes a source (the
    energy assignment and automatic calibration dialogs, list-mode step
    3). It opens on the folder a source was last loaded from
    (`settings.last_source_folder()`), else on the sources packaged with
    the app, so a fresh install can calibrate without first having to
    find source files of its own. `settings` may be None. The caller
    remembers the folder (`set_last_source_folder`) once the file has
    actually loaded, so a file that fails to parse does not move it.
    """
    directory = settings.last_source_folder() if settings is not None else ""
    if not directory:
        directory = bundled_sources_dir() or ""
    path, _ = QFileDialog.getOpenFileName(
        parent, "Load Source", directory, "Source files (*.sou);;All files (*)"
    )
    return path
