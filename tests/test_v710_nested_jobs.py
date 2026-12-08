"""7.1.0: a job is never started while another job runs.

Until 7.1.1 each job (dialog_utils.run_busy) waited in a local event
loop, and local loops return last-in first-out. Since 7.0.3 the main
window, the matrix panels and the list-mode steps can all be used while
one of them runs a job, so a second job used to start INSIDE the first
one's wait and hold it open (7.0.4 stability audit):

* Open Matrix, then Sort and Save on step 5 while it loads: the matrix
  had loaded but its progress dialog stayed, and the main window took no
  clicks, until the sort job ended;
* a matrix panel's Rebin..., then a sort started from the main window:
  the rebin's progress dialog stayed and its new panel did not open until
  the sort was cancelled.

7.1.0 refused the second job with ANOTHER_JOB_RUNNING, and a step's Back
and Next as well (they would start the next step's wait inside the
job's). That guard stays -- one job at a time -- and every test runs the
realistic case in both orders where both are possible.

7.1.1 removed the local loops altogether (dialog_utils.start_flow): a
job's or a step's continuation runs from its finished signal, so nothing
can be held under another wait. The control (`guarded=False`:
refuse_if_busy switched off) used to show the old nesting; it now shows
that, with the guard off, the second job simply runs beside the first
and NEITHER is held back -- what 7.1.0's control showed held is now on
time. Back is no longer refused (it starts no job, and no longer ends a
local loop); Next still is.

Clicks on the step go to its WINDOW (QTest on a QWindow), where modality
applies; see test_listmode_modeless.

"On time" is asserted CAUSALLY, not against a stopwatch: each test
records when the thing that would release a held result happened (the
other job's work ending, or the step being closed) and requires the
result to have arrived BEFORE it. A held result can only arrive after its
release, on any machine; an unheld one arrives well before it, because
every release is scheduled with room to spare. Until 2026-12 these were
fixed limits (0.3-1.2 s) that a slower machine (RIGHOME-II) missed by
0.1-0.3 s with nothing held -- shown by moving the release later: the
result did not move with it.
"""

import time

import numpy as np
import pytest
from PySide6.QtCore import Qt, QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox

import dialog_utils
import listmode_operation
import main_window
import matrix_panel
import rebin_dialog
from dialog_utils import ANOTHER_JOB_RUNNING, Job, start_flow
from flows import run_flow, settle, show_step, spin, wait_flow, wait_until
from listmode_session import BACK, NEXT, StepDialog, progress_job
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


@pytest.fixture(params=[True, False], ids=["guarded", "control-unguarded"])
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


def _reject_at(ms, state, errors):
    """Close the stub step at `ms`, recording when (state["rejected"]):
    the release of anything a step could hold. Recorded even when the
    step was never opened (the sort refused)."""
    def reject():
        state["rejected"] = now()
        if "step" in state:
            state["step"].reject()
    _at(ms, reject, errors)


@pytest.fixture
def window(qapp, monkeypatch, tmp_path):
    w = MainWindow()
    w.show()
    QApplication.processEvents()
    monkeypatch.setattr(QFileDialog, "getOpenFileName", staticmethod(
        lambda *a, **k: (str(tmp_path / "m.mtx"), "")))
    # When each matrix panel opened (Open Matrix, Rebin...): 7.1.1's calls
    # return at once, so this is what "the result arrived" means now.
    w.opened_at = []
    real = w._open_matrix_panel

    def opening(*a, **k):
        panel = real(*a, **k)
        w.opened_at.append(now())
        return panel
    w._open_matrix_panel = opening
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
    log["matrix_asked"] = now()
    log["matrix_flow"] = window._open_matrix_dialog()


def _sort_ended(window):
    wait_until(lambda: window._listmode_running is False, what="the sort to end")
    settle()


# ----------------------------------------------------------------------
# One job at a time
# ----------------------------------------------------------------------

def test_a_job_asked_for_during_another_is_refused(qapp, popups, guarded):
    log = {}

    def second_work(p):
        time.sleep(2.0)
        log["second_done"] = now()
        return "second ran"

    def second():
        log["second"] = start_flow(progress_job(None, "Second", "…", second_work))
    QTimer.singleShot(100, second)
    first = run_flow(progress_job(None, "First", "…", lambda p: time.sleep(0.4) or 1))
    first_back = now()
    assert first == (1, None)
    if guarded:
        assert wait_flow(log["second"]) == (None, ANOTHER_JOB_RUNNING)
        assert popups == [("information", ANOTHER_JOB_RUNNING)]
    else:
        assert wait_flow(log["second"]) == ("second ran", None)
        # The first job's result is on time: back before the second job's
        # work ended (7.1.0's control: the second job's wait held it
        # until then).
        assert first_back < log["second_done"]
    assert dialog_utils.busy_depth() == 0
    # Once nothing runs, a job runs again.
    assert run_flow(progress_job(None, "Third", "…", lambda p: 3)) == (3, None)


def test_a_refused_job_returns_false_and_never_starts_the_worker(qapp, popups):
    from listmode_session import _Worker

    started, log = [], {}

    def wait_for(job):
        ran = yield job
        return ran

    def inner():
        w = _Worker(lambda p: started.append(1))
        log["inner"] = start_flow(wait_for(Job(None, "Inner", "…", w)))
    QTimer.singleShot(50, inner)
    run_flow(progress_job(None, "Outer", "…", lambda p: time.sleep(0.3)))
    assert wait_flow(log["inner"]) is False
    assert started == []


def test_only_the_sorts_own_jobs_count_as_sort_jobs(qapp):
    seen = []
    QTimer.singleShot(50, lambda: seen.append(dialog_utils.sort_job_depth()))
    run_flow(progress_job(None, "Sort", "…", lambda p: time.sleep(0.3)))
    QTimer.singleShot(50, lambda: seen.append(dialog_utils.sort_job_depth()))
    run_flow(progress_job(None, "Rebin", "…", lambda p: time.sleep(0.3), sort_job=False))
    assert seen == [1, 0]
    assert dialog_utils.sort_job_depth() == 0


# ----------------------------------------------------------------------
# Audit case b: Open Matrix and step 5's Sort and Save
# ----------------------------------------------------------------------

def _sort_and_save_step(state, secs):
    class Step5(StepDialog):
        def next_pressed(self):
            state["job_started"] = now()

            def work(p):
                time.sleep(secs)
                state["job_done"] = now()
                return "saved"

            def job():
                state["job"] = yield from progress_job(
                    self, "Sort and Save", "Sorting…", work)
                state["job_returned"] = now()
            start_flow(job())
            return False
    return Step5


def test_open_matrix_then_sort_and_save(window, popups, monkeypatch, guarded):
    state, errors = {}, []
    _slow_matrix_load(monkeypatch, 0.6, state)
    _stub_steps(monkeypatch, state, _sort_and_save_step(state, 2.0))
    _at(100, lambda: _open_matrix(window, state), errors)
    _at(350, lambda: _window_click(state["step"].next_button), errors)
    _reject_at(3200, state, errors)
    window._open_listmode_operation()
    _sort_ended(window)
    assert errors == []
    # The matrix opens on time either way: before the step was closed, and
    # (unguarded) before the sort job's work ended (7.1.0's control: it
    # waited for the whole sort job).
    opened = window.opened_at[0]
    assert state["matrix_loaded"] < opened < state["rejected"]
    if not guarded:
        assert opened < state["job_done"]
    if guarded:
        # Sort and Save refused (the step stays).
        assert "job_started" not in state
        assert ("information", ANOTHER_JOB_RUNNING) in popups
    else:
        assert state["job"] == ("saved", None)
    assert len(window._matrix_panels) == 1
    assert not [p for p in popups if p[0] == "warning"]


def test_sort_and_save_then_open_matrix(window, popups, monkeypatch, guarded):
    state, errors = {}, []
    _slow_matrix_load(monkeypatch, 1.5, state)
    _stub_steps(monkeypatch, state, _sort_and_save_step(state, 0.5))
    _at(100, lambda: _window_click(state["step"].next_button), errors)
    _at(300, lambda: _open_matrix(window, state), errors)
    _reject_at(3400, state, errors)
    window._open_listmode_operation()
    _sort_ended(window)
    assert errors == []
    assert state["job"] == ("saved", None)
    # The sort job returns on time either way: before the step was closed,
    # and (unguarded) before the matrix had loaded (7.1.0's control: it
    # waited for the matrix to load).
    assert state["job_done"] < state["job_returned"] < state["rejected"]
    if guarded:
        # Open Matrix refused, without a "Could not open matrix" warning.
        assert popups == [("information", ANOTHER_JOB_RUNNING)]
        assert "matrix_loaded" not in state
        assert window._matrix_panels == []
    else:
        assert state["job_returned"] < state["matrix_loaded"]
        assert len(window._matrix_panels) == 1
        # The matrix opens once loaded, not held until the step closed.
        assert state["matrix_loaded"] < window.opened_at[0] < state["rejected"]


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
    log["rebin_asked"] = now()
    log["flow"] = panel._open_rebin_dialog()


def _rebin_result(window, log):
    """The new panel once the rebin's flow has ended, and when it opened."""
    new_panel = wait_flow(log["flow"])
    return new_panel, (window.opened_at[-1] if new_panel is not None else None)


def test_rebin_then_a_sort_from_the_main_window(window, popups, monkeypatch,
                                                slow_rebin, guarded):
    state, errors = {}, []
    _stub_steps(monkeypatch, state)
    panel = window._open_matrix_panel("C:/runs/m.mtx", matrix=np.ones((64, 64)))
    _at(100, lambda: _rebin(panel, slow_rebin), errors)
    _at(300, lambda: state.setdefault("sort", window._open_listmode_operation()), errors)
    _reject_at(3000, state, errors)
    spin(3500)
    _sort_ended(window)
    assert errors == []
    new_panel, opened = _rebin_result(window, slow_rebin)
    assert isinstance(new_panel, matrix_panel.MatrixPanel)
    # The rebinned panel opens on time either way: before the sort was
    # cancelled (7.1.0's control: only once it was).
    assert slow_rebin["rebinned"] < opened < state["rejected"]
    if guarded:
        # The sort is refused.
        assert "step" not in state
        assert popups == [("information", ANOTHER_JOB_RUNNING)]
    else:
        assert "step" in state
    assert window._listmode_running is False


def test_a_rebin_during_an_idle_sort_step_runs(window, popups, monkeypatch, slow_rebin):
    # The other order with no sort job running: nothing to refuse.
    state, errors = {}, []
    slow_rebin["secs"] = 0.4
    _stub_steps(monkeypatch, state)
    panel = window._open_matrix_panel("C:/runs/m.mtx", matrix=np.ones((64, 64)))
    _at(200, lambda: _rebin(panel, slow_rebin), errors)
    _reject_at(2200, state, errors)
    window._open_listmode_operation()
    _sort_ended(window)
    assert errors == []
    assert popups == []
    new_panel, opened = _rebin_result(window, slow_rebin)
    assert isinstance(new_panel, matrix_panel.MatrixPanel)
    # Not held by the idle step: open before it was closed.
    assert slow_rebin["rebinned"] < opened < state["rejected"]


def test_a_rebin_during_a_sort_job_is_refused(window, popups, monkeypatch,
                                              slow_rebin, guarded):
    state, errors = {}, []
    slow_rebin["secs"] = 1.5
    _stub_steps(monkeypatch, state, _sort_and_save_step(state, 0.5))
    panel = window._open_matrix_panel("C:/runs/m.mtx", matrix=np.ones((64, 64)))
    _at(100, lambda: _window_click(state["step"].next_button), errors)
    _at(300, lambda: _rebin(panel, slow_rebin), errors)
    _reject_at(3200, state, errors)
    window._open_listmode_operation()
    _sort_ended(window)
    assert errors == []
    # The job is on time either way: back before the step was closed, and
    # (unguarded) before the rebin's work ended (7.1.0's control: held by
    # the rebin's wait until then).
    assert state["job_done"] < state["job_returned"] < state["rejected"]
    new_panel, _opened = _rebin_result(window, slow_rebin)
    if guarded:
        # Refused without a "Could not rebin" warning.
        assert new_panel is None
        assert popups == [("information", ANOTHER_JOB_RUNNING)]
    else:
        assert isinstance(new_panel, matrix_panel.MatrixPanel)
        assert state["job_returned"] < slow_rebin["rebinned"]


def test_symmetrize_during_another_job_is_refused_quietly(window, popups):
    panel = window._open_matrix_panel("C:/runs/m.mtx", matrix=np.ones((16, 16)))
    seen = []
    QTimer.singleShot(50, lambda: seen.append(run_flow(panel._run_symmetrize(0.0, 1.0))))
    run_flow(progress_job(window, "Job", "…", lambda p: time.sleep(0.3)))
    assert seen == [(None, ANOTHER_JOB_RUNNING)]
    assert popups == [("information", ANOTHER_JOB_RUNNING)]


# ----------------------------------------------------------------------
# A step's buttons while another window's job runs
# ----------------------------------------------------------------------

@pytest.mark.parametrize("button", ["next_button", "back_button"])
def test_next_waits_for_another_windows_job_and_back_does_not(window, popups,
                                                              guarded, button):
    from listmode_session import ListModeSession

    step = StepDialog(ListModeSession(), "Step", window)
    step.back_button.setEnabled(True)
    flow = start_flow(show_step(step))
    seen = {}

    def during_job():
        _window_click(getattr(step, button))
        seen["visible"] = step.isVisible()
        seen["result"] = step.step_result

    QTimer.singleShot(150, during_job)
    # The job is not held by the step: a held job could never return here,
    # because the step is only closed below, after it -- so a 10 s timeout
    # (20x the job) fails a held job on any machine without timing a fast one.
    run_flow(progress_job(window, "Job", "…", lambda p: time.sleep(0.5)), timeout=10.0)
    if step.isVisible():
        step.reject()          # Cancel: never refused
    wait_flow(flow)
    if button == "next_button" and guarded:
        # Next would start the next step's job, which would be refused.
        assert seen["visible"] is True
        assert popups == [("information", ANOTHER_JOB_RUNNING)]
    else:
        # Back (7.1.1: no longer refused), and Next unguarded: the step
        # closes at once, and the job is not held by it.
        assert seen["visible"] is False
        assert seen["result"] == (NEXT if button == "next_button" else BACK)
        assert popups == []
    step.deleteLater()


def test_cancel_is_not_refused_while_another_job_runs(window, popups):
    from listmode_session import CANCEL, ListModeSession

    step = StepDialog(ListModeSession(), "Step", window)
    flow = start_flow(show_step(step))
    seen = {}

    def during_job():
        _window_click(step.cancel_button)
        seen["visible"] = step.isVisible()
    QTimer.singleShot(100, during_job)
    run_flow(progress_job(window, "Job", "…", lambda p: time.sleep(0.4)))
    wait_flow(flow)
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
    _sort_ended(window)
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
    _sort_ended(window)
    assert errors == []
    assert len(popups) == 1 and "still running" in popups[0][1]
    assert window.isVisible()
