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
from contextlib import contextmanager

from PySide6.QtCore import QEvent, QEventLoop, QObject, Qt
from PySide6.QtWidgets import QApplication, QMessageBox, QProgressDialog, QWidget


class BusyProgressDialog(QProgressDialog):
    """A progress dialog with no Cancel that the user cannot dismiss
    either: Escape and the window's close button are ignored until the
    work behind it has finished (``finish``).

    A plain QProgressDialog without a Cancel button still closes on
    Escape or its title-bar X. Before 7.0.1 that ended the wait early:
    the caller then blocked the GUI in QThread.wait() for the rest of the
    job, and the worker's queued result was never delivered, so the step
    went on with no result and no error (v7.0.1 audit).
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


#: How many run_busy waits are in progress now (0 or 1 since 7.1.0: a
#: second job is refused while one runs, see run_busy). The main window
#: can be used while a list-mode sort runs (7.0.3), so other windows can
#: ask for a job while one is running.
_busy_depth = 0

#: How many of those are a list-mode SORT's jobs (pairing, sorting,
#: writing -- listmode_session.run_with_progress counts them). The main
#: window must not quit in the middle of one: the worker thread cannot be
#: stopped and goes on writing files. Other jobs (a matrix panel's
#: Rebin..., Open Matrix) are abandoned on close, so they do not count.
_sort_job_depth = 0

#: Shown when a job is asked for while another one is still running.
ANOTHER_JOB_RUNNING = ("Another job is still running. Wait for it to "
                       "finish, then try again.")


def busy_depth():
    """How many run_busy jobs are running now (0 when none)."""
    return _busy_depth


def sort_job_depth():
    """How many list-mode sort jobs are running now (0 when none)."""
    return _sort_job_depth


@contextmanager
def counting_sort_job():
    """Count the run_busy call inside as a list-mode sort job."""
    global _sort_job_depth
    _sort_job_depth += 1
    try:
        yield
    finally:
        _sort_job_depth -= 1


def refuse_if_busy(parent, title):
    """True, having told the user so, when a job is running now; False
    when a new one may start.

    Why a second job is refused rather than run: each job waits in a
    local event loop, and local loops can only return in the reverse of
    the order they started (LIFO). A job started while another one's wait
    is open therefore holds the first one's wait open until it ends --
    before 7.1.0 a matrix that had finished loading kept its progress
    dialog (and the main window blocked) until a sort started meanwhile
    had finished; a Rebin... started first did not open its panel until
    the sort was cancelled (7.0.4 stability audit)."""
    if _busy_depth <= 0:
        return False
    QMessageBox.information(parent, title, ANOTHER_JOB_RUNNING)
    return True


def run_busy(parent, title, label, worker):
    """Run the QThread `worker` behind a BusyProgressDialog and return
    True once it has finished. The caller reads the outcome from the
    worker itself (attributes its run() set), never from queued signals,
    which are not delivered until the event loop next runs.

    `worker` may have a ``progressed(done, total)`` signal; the bar
    follows it. The wait is a local event loop that only the worker's
    own ``finished`` ends, so nothing the user does can cut it short;
    the dialog and the worker are deleteLater'd afterwards.

    While another job is running the worker is not started: the user is
    told ANOTHER_JOB_RUNNING (refuse_if_busy) and False is returned, with
    the worker deleteLater'd unrun -- its outcome attributes are as its
    constructor left them.
    """
    if refuse_if_busy(parent, title):
        worker.deleteLater()
        return False
    dialog = BusyProgressDialog(title, label, parent)

    def on_progress(done, total):
        if total > 0:
            dialog.setValue(max(0, min(100, int(done * 100 / total))))

    if hasattr(worker, "progressed"):
        worker.progressed.connect(on_progress)
    loop = QEventLoop()
    worker.finished.connect(loop.quit)
    # Collect now, on this thread: a cycle holding a parentless Qt object
    # that the collector happens to break on the worker thread would
    # destroy that object there, which aborts Qt.
    global _busy_depth
    gc.collect()
    dialog.show()
    _busy_depth += 1
    try:
        worker.start()
        if not worker.isFinished():
            loop.exec()
        worker.wait()
    finally:
        _busy_depth -= 1
    dialog.finish()
    dialog.deleteLater()
    worker.deleteLater()
    return True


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
