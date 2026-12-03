"""7.1.0: a job is never started while another job's wait is open.

Each job (dialog_utils.run_busy) waits in a local event loop, and local
loops return last-in first-out. Since 7.0.3 the main window, the matrix
panels and the list-mode steps can all be used while one of them runs a
job, so a second job used to start INSIDE the first one's wait and hold
it open (7.0.4 stability audit):

* Open Matrix, then Sort and Save on step 5 while it loads: the matrix
  had loaded but its progress dialog stayed, and the main window took no
  clicks, until the sort job ended;
* a matrix panel's Rebin..., then a sort started from the main window:
  the rebin's progress dialog stayed and its new panel did not open until
  the sort was cancelled.

Now the second job is refused with ANOTHER_JOB_RUNNING, and so are a
step's Back and Next (which would start the next step's wait inside the
job's). Every test runs the realistic case in both orders where both are
possible, with a control (`guarded=False`: refuse_if_busy switched off,
i.e. the 7.0.4 code) that shows the old nesting.

Clicks on the step go to its WINDOW (QTest on a QWindow), where modality
applies; see test_listmode_modeless.
"""

import time

import numpy as np
import pytest
from PySide6.QtCore import QEventLoop, Qt, QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox

import dialog_utils
import listmode_operation
import main_window
import matrix_panel
import rebin_dialog
from dialog_utils import ANOTHER_JOB_RUNNING
from listmode_session import StepDialog, run_with_progress
from main_window import MainWindow

now = time.monotonic


def _window_click(widget):
    window = widget.window()
    point = widget.mapTo(window, widget.rect().center())
    QTest.mouseClick(window.windowHandle(), Qt.MouseButton.LeftButton,
                     Qt.KeyboardModifier.NoModifier, point)
    QApplication.processEvents()


@pytest.fixture
def popups(monkeypatch):
    seen = []
    for name in ("warning", "information", "critical"):
        monkeypatch.setattr(QMessageBox, name, staticmethod(
            lambda *a, _n=name, **k: seen.append((_n, a[2] if len(a) > 2 else ""))))
    monkeypatch.setattr(QMessageBox, "question", staticmethod(
        lambda *a, **k: seen.append(("question", a[2] if len(a) > 2 else ""))
        or QMessageBox.StandardButton.No))
    return seen


@pytest.fixture(params=[True, False], ids=["guarded", "control-7.0.4"])
def guarded(request, monkeypatch):
    if not request.param:
        monkeypatch.setattr(dialog_utils, "refuse_if_busy", lambda *a, **k: False)
    return request.param


def _at(ms, fn, errors):
    def go():
        try:
            fn()
        except Exception as exc:  # pragma: no cover - reported by the test
            errors.append(exc)
    QTimer.singleShot(ms, go)


def _spin(ms):
    loop = QEventLoop()
    QTimer.singleShot(ms, loop.quit)
    loop.exec()


@pytest.fixture
def window(qapp, monkeypatch, tmp_path):
    w = MainWindow()
    w.show()
    QApplication.processEvents()
    monkeypatch.setattr(QFileDialog, "getOpenFileName", staticmethod(
        lambda *a, **k: (str(tmp_path / "m.mtx"), "")))
    yield w
    w._listmode_running = False
    w.close()
    w.deleteLater()


def _slow_matrix_load(monkeypatch, secs, log):
    class SlowLoad(main_window._MatrixLoadWorker):
        def run(self):
            time.sleep(secs)
            self.matrix = np.ones((16, 16))
            log["matrix_loaded"] = now()
    monkeypatch.setattr(main_window, "_MatrixLoadWorker", SlowLoad)


def _stub_steps(monkeypatch, state, step_class=StepDialog):
    monkeypatch.setattr(listmode_operation, "default_steps", lambda *a, **k: [
        lambda s, p: state.setdefault("step", step_class(s, "Stub step", p))])


def _open_matrix(window, log):
    start = now()
    window._open_matrix_dialog()
    log["matrix_wait"] = now() - start
    log["matrix_returned"] = now()


# ----------------------------------------------------------------------
# run_busy itself
# ----------------------------------------------------------------------

def test_a_job_asked_for_during_another_is_refused(qapp, popups, guarded):
    log = {}

    def second():
        log["second"] = run_with_progress(
            None, "Second", "…", lambda p: time.sleep(1.2) or "second ran")
    QTimer.singleShot(100, second)
    start = now()
    first = run_with_progress(None, "First", "…", lambda p: time.sleep(0.4) or 1)
    elapsed = now() - start
    assert first == (1, None)
    if guarded:
        assert log["second"] == (None, ANOTHER_JOB_RUNNING)
        assert popups == [("information", ANOTHER_JOB_RUNNING)]
        assert elapsed < 0.9
    else:
        # The first job's wait was held open by the second's.
        assert log["second"] == ("second ran", None)
        assert elapsed > 1.1
    assert dialog_utils.busy_depth() == 0
    # Once nothing runs, a job runs again.
    assert run_with_progress(None, "Third", "…", lambda p: 3) == (3, None)


def test_a_refused_run_busy_returns_false_and_never_starts_the_worker(qapp, popups):
    from listmode_session import _Worker

    started = []

    def inner():
        w = _Worker(lambda p: started.append(1))
        started.append(dialog_utils.run_busy(None, "Inner", "…", w))
    QTimer.singleShot(50, inner)
    run_with_progress(None, "Outer", "…", lambda p: time.sleep(0.3))
    assert started == [False]


def test_only_the_sorts_own_jobs_count_as_sort_jobs(qapp):
    seen = []
    QTimer.singleShot(50, lambda: seen.append(dialog_utils.sort_job_depth()))
    run_with_progress(None, "Sort", "…", lambda p: time.sleep(0.3))
    QTimer.singleShot(50, lambda: seen.append(dialog_utils.sort_job_depth()))
    run_with_progress(None, "Rebin", "…", lambda p: time.sleep(0.3), sort_job=False)
    assert seen == [1, 0]
    assert dialog_utils.sort_job_depth() == 0


# ----------------------------------------------------------------------
# Audit case b: Open Matrix and step 5's Sort and Save
# ----------------------------------------------------------------------

def _sort_and_save_step(state, secs):
    class Step5(StepDialog):
        def next_pressed(self):
            state["job_started"] = now()
            state["job"] = run_with_progress(
                self, "Sort and Save", "Sorting…", lambda p: time.sleep(secs) or "saved")
            state["job_returned"] = now()
            return False
    return Step5


def test_open_matrix_then_sort_and_save(window, popups, monkeypatch, guarded):
    state, errors = {}, []
    _slow_matrix_load(monkeypatch, 0.6, state)
    _stub_steps(monkeypatch, state, _sort_and_save_step(state, 1.5))
    _at(100, lambda: _open_matrix(window, state), errors)
    _at(350, lambda: _window_click(state["step"].next_button), errors)
    _at(2600, lambda: state["step"].reject(), errors)
    window._open_listmode_operation()
    assert errors == []
    if guarded:
        # Sort and Save refused (the step stays); the matrix opens on time.
        assert "job_started" not in state
        assert ("information", ANOTHER_JOB_RUNNING) in popups
        assert state["matrix_wait"] < 1.2
        assert state["matrix_returned"] - state["matrix_loaded"] < 0.3
    else:
        # The loaded matrix waited for the whole sort job.
        assert state["job"] == ("saved", None)
        assert state["matrix_returned"] >= state["job_returned"]
        assert state["matrix_returned"] - state["matrix_loaded"] > 0.8
    assert len(window._matrix_panels) == 1
    assert not [p for p in popups if p[0] == "warning"]


def test_sort_and_save_then_open_matrix(window, popups, monkeypatch, guarded):
    state, errors = {}, []
    _slow_matrix_load(monkeypatch, 1.5, state)
    _stub_steps(monkeypatch, state, _sort_and_save_step(state, 0.5))
    _at(100, lambda: _window_click(state["step"].next_button), errors)
    _at(300, lambda: _open_matrix(window, state), errors)
    _at(2400, lambda: state["step"].reject(), errors)
    window._open_listmode_operation()
    assert errors == []
    assert state["job"] == ("saved", None)
    job_wait = state["job_returned"] - state["job_started"]
    if guarded:
        # Open Matrix refused, without a "Could not open matrix" warning;
        # the sort job returns on time.
        assert popups == [("information", ANOTHER_JOB_RUNNING)]
        assert "matrix_loaded" not in state
        assert window._matrix_panels == []
        assert job_wait < 1.0
    else:
        # The finished sort job waited for the matrix to load.
        assert state["job_returned"] >= state["matrix_returned"]
        assert job_wait > 1.2
        assert len(window._matrix_panels) == 1


# ----------------------------------------------------------------------
# Audit case d: a matrix panel's Rebin... and a sort
# ----------------------------------------------------------------------

@pytest.fixture
def slow_rebin(monkeypatch):
    log = {}

    def exec_(self):
        self.set_factors(2, 2)
        return 1
    monkeypatch.setattr(rebin_dialog.RebinDialog, "exec", exec_)
    real = matrix_panel.rebin_dense

    def slow(*a, **k):
        time.sleep(log.get("secs", 1.0))
        log["rebinned"] = now()
        return real(*a, **k)
    monkeypatch.setattr(matrix_panel, "rebin_dense", slow)
    return log


def _rebin(panel, log):
    start = now()
    log["new_panel"] = panel._open_rebin_dialog()
    log["rebin_wait"] = now() - start
    log["rebin_returned"] = now()


def test_rebin_then_a_sort_from_the_main_window(window, popups, monkeypatch,
                                                slow_rebin, guarded):
    state, errors = {}, []
    _stub_steps(monkeypatch, state)
    panel = window._open_matrix_panel("C:/runs/m.mtx", matrix=np.ones((64, 64)))
    _at(100, lambda: _rebin(panel, slow_rebin), errors)
    _at(300, lambda: state.setdefault("sort", window._open_listmode_operation()), errors)
    _at(2300, lambda: state["step"].reject() if "step" in state else None, errors)
    _spin(2800)
    assert errors == []
    assert isinstance(slow_rebin["new_panel"], matrix_panel.MatrixPanel)
    if guarded:
        # The sort is refused; the rebinned panel opens on time.
        assert "step" not in state
        assert popups == [("information", ANOTHER_JOB_RUNNING)]
        assert slow_rebin["rebin_returned"] - slow_rebin["rebinned"] < 0.3
    else:
        # The rebinned panel waited until the sort was cancelled.
        assert "step" in state
        assert slow_rebin["rebin_returned"] - slow_rebin["rebinned"] > 0.8
    assert window._listmode_running is False


def test_a_rebin_during_an_idle_sort_step_runs(window, popups, monkeypatch, slow_rebin):
    # The other order with no sort job running: the step's wait is the
    # OUTER loop, so the rebin's returns first -- nothing to refuse.
    state, errors = {}, []
    slow_rebin["secs"] = 0.4
    _stub_steps(monkeypatch, state)
    panel = window._open_matrix_panel("C:/runs/m.mtx", matrix=np.ones((64, 64)))
    _at(200, lambda: _rebin(panel, slow_rebin), errors)
    _at(1200, lambda: state["step"].reject(), errors)
    window._open_listmode_operation()
    assert errors == []
    assert popups == []
    assert isinstance(slow_rebin["new_panel"], matrix_panel.MatrixPanel)
    assert slow_rebin["rebin_wait"] < 0.8


def test_a_rebin_during_a_sort_job_is_refused(window, popups, monkeypatch,
                                              slow_rebin, guarded):
    state, errors = {}, []
    slow_rebin["secs"] = 1.5
    _stub_steps(monkeypatch, state, _sort_and_save_step(state, 0.5))
    panel = window._open_matrix_panel("C:/runs/m.mtx", matrix=np.ones((64, 64)))
    _at(100, lambda: _window_click(state["step"].next_button), errors)
    _at(300, lambda: _rebin(panel, slow_rebin), errors)
    _at(2400, lambda: state["step"].reject(), errors)
    window._open_listmode_operation()
    assert errors == []
    job_wait = state["job_returned"] - state["job_started"]
    if guarded:
        # Refused without a "Could not rebin" warning; the job is on time.
        assert slow_rebin["new_panel"] is None
        assert popups == [("information", ANOTHER_JOB_RUNNING)]
        assert job_wait < 1.0
    else:
        assert isinstance(slow_rebin["new_panel"], matrix_panel.MatrixPanel)
        assert job_wait > 1.2


def test_symmetrize_during_another_job_is_refused_quietly(window, popups):
    panel = window._open_matrix_panel("C:/runs/m.mtx", matrix=np.ones((16, 16)))
    seen = []
    QTimer.singleShot(50, lambda: seen.append(panel._run_symmetrize(0.0, 1.0)))
    run_with_progress(window, "Job", "…", lambda p: time.sleep(0.3))
    assert seen == [(None, ANOTHER_JOB_RUNNING)]
    assert popups == [("information", ANOTHER_JOB_RUNNING)]


# ----------------------------------------------------------------------
# A step's buttons while another window's job runs
# ----------------------------------------------------------------------

@pytest.mark.parametrize("button", ["next_button", "back_button"])
def test_next_and_back_wait_for_another_windows_job(window, popups, guarded, button):
    from listmode_session import CANCEL, ListModeSession

    step = StepDialog(ListModeSession(), "Step", window)
    step.back_button.setEnabled(True)
    seen = {}

    def during_job():
        _window_click(getattr(step, button))
        seen["visible"] = step.isVisible()
        seen["result"] = step.step_result

    def job_then_cancel():
        QTimer.singleShot(150, during_job)
        start = now()
        run_with_progress(window, "Job", "…", lambda p: time.sleep(0.5))
        seen["job_wait"] = now() - start
        step.reject()          # Cancel: never refused
    QTimer.singleShot(50, job_then_cancel)
    step.exec()
    if guarded:
        assert seen["visible"] is True
        assert popups == [("information", ANOTHER_JOB_RUNNING)]
    else:
        # The step vanished; its wait could only end after the job's.
        assert seen["visible"] is False
        assert seen["result"] != CANCEL
    assert seen["job_wait"] < 1.0
    step.deleteLater()


def test_cancel_is_not_refused_while_another_job_runs(window, popups):
    from listmode_session import CANCEL, ListModeSession

    step = StepDialog(ListModeSession(), "Step", window)
    seen = {}

    def during_job():
        _window_click(step.cancel_button)
        seen["visible"] = step.isVisible()
    QTimer.singleShot(50, lambda: (QTimer.singleShot(100, during_job),
                                   run_with_progress(window, "Job", "…",
                                                     lambda p: time.sleep(0.4))))
    step.exec()
    assert seen["visible"] is False
    assert step.step_result == CANCEL
    assert popups == []
    step.deleteLater()


# ----------------------------------------------------------------------
# Quitting (item 2): only a sort's own job blocks it
# ----------------------------------------------------------------------

def test_quit_with_a_sort_open_and_a_matrix_loading_asks(window, popups, monkeypatch):
    state, errors = {}, []
    _slow_matrix_load(monkeypatch, 0.6, state)
    _stub_steps(monkeypatch, state)

    def try_quit():
        state["depths"] = (dialog_utils.busy_depth(), dialog_utils.sort_job_depth())
        window.close()
    _at(100, lambda: _open_matrix(window, state), errors)
    _at(300, try_quit, errors)
    _at(1200, lambda: state["step"].reject(), errors)
    window._open_listmode_operation()
    assert errors == []
    assert state["depths"] == (1, 0)
    # The usual question (answered No), not "still running".
    assert popups == [("question", "A list-mode sort is open. Cancel it and quit?")]


def test_quit_during_a_sort_job_is_refused(window, popups, monkeypatch):
    state, errors = {}, []
    _stub_steps(monkeypatch, state, _sort_and_save_step(state, 0.6))
    _at(100, lambda: _window_click(state["step"].next_button), errors)
    _at(300, window.close, errors)
    _at(1200, lambda: state["step"].reject(), errors)
    window._open_listmode_operation()
    assert errors == []
    assert len(popups) == 1 and "still running" in popups[0][1]
    assert window.isVisible()
