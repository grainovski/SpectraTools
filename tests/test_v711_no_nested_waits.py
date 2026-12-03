"""7.1.1: a modal dialog opened while a job runs, or while a step is
open, no longer holds the job's result or the next step back.

Until 7.1.0 every job waited in a local event loop (dialog_utils.run_busy)
and every Sort List-Mode step in another (StepDialog.exec). Since 7.0.3
the other windows stay usable meanwhile, so the user could open an
ordinary modal dialog (a file picker, Rebin's factors, a message box) on
top of that wait. Its exec() loop then sat ON the job's loop; local loops
return last-in first-out, so the finished job's progress dialog stayed at
100% and its continuation (the matrix panel, the next step) waited until
the user closed that unrelated dialog.

Now nothing waits in a local loop: what comes after a job or a step runs
from its ``finished`` signal, in whatever event loop is running -- the
modal dialog's included.

Each test drives an entry point that exists before and after 7.1.1 and
records what is on screen WHILE the modal dialog is still open; on the
7.1.0 code each of them fails (the failures are recorded in the 7.1.1
report). The entry point either blocks (7.1.0) or returns at once
(7.1.1), so the tests spin the event loop afterwards until the modal
dialog has been closed.
"""

import time

import numpy as np
import pytest
from PySide6.QtCore import QEventLoop, Qt, QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (
    QApplication, QDialog, QFileDialog, QMessageBox, QWidget,
)

import listmode_operation
import listmode_session
import main_window
from listmode_session import StepDialog, active_step
from main_window import MainWindow


def _window_click(widget):
    """A click through the window system, where modality applies."""
    window = widget.window()
    point = widget.mapTo(window, widget.rect().center())
    QTest.mouseClick(window.windowHandle(), Qt.MouseButton.LeftButton,
                     Qt.KeyboardModifier.NoModifier, point)
    QApplication.processEvents()


def _spin_until(condition, timeout=10.0):
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        loop = QEventLoop()
        QTimer.singleShot(20, loop.quit)
        loop.exec()


def _at(ms, fn, errors):
    def go():
        try:
            fn()
        except Exception as exc:  # pragma: no cover - reported by the test
            errors.append(exc)
    QTimer.singleShot(ms, go)


def _busy_dialogs():
    import dialog_utils
    return [w for w in QApplication.topLevelWidgets()
            if isinstance(w, dialog_utils.BusyProgressDialog) and w.isVisible()]


class _Modal:
    """An ordinary modal dialog, exec'd from a timer `at` ms from now and
    closed `hold` ms later; `during()` is called just before it closes,
    i.e. while it is certainly still open."""

    def __init__(self, parent, at, hold, during, errors, window_modal=False):
        self.closed = False
        self.seen = {}

        def open_():
            if window_modal:
                box = QDialog(parent)
                box.setWindowModality(Qt.WindowModality.WindowModal)
            else:
                box = QMessageBox(parent)
                box.setText("An unrelated question")
            self.box = box

            def close():
                try:
                    self.seen["modal_open"] = box.isVisible()
                    during(self.seen)
                finally:
                    box.done(0)
            _at(hold, close, errors)
            box.exec()
            self.closed = True
            box.deleteLater()
        _at(at, open_, errors)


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


@pytest.fixture
def other_window(qapp):
    """Another top-level window (a stand-in for a matrix panel) to open
    the unrelated modal dialog from."""
    w = QWidget()
    w.resize(300, 200)
    w.show()
    QApplication.processEvents()
    yield w
    w.close()
    w.deleteLater()


def test_open_matrix_finishes_while_another_windows_message_box_is_open(
        window, other_window, monkeypatch):
    errors, log = [], {}

    class SlowLoad(main_window._MatrixLoadWorker):
        def run(self):
            time.sleep(0.4)
            self.matrix = np.ones((16, 16))
            log["loaded"] = time.monotonic()
    monkeypatch.setattr(main_window, "_MatrixLoadWorker", SlowLoad)

    def during(seen):
        seen["panels"] = len(window._matrix_panels)
        seen["busy"] = len(_busy_dialogs())
    modal = _Modal(other_window, 100, 1100, during, errors)
    window._open_matrix_dialog()
    _spin_until(lambda: modal.closed and len(window._matrix_panels) == 1)
    assert errors == []
    assert modal.seen["modal_open"] is True
    # The panel opened, and the progress dialog went, while the message
    # box was still open (7.1.0: 0 panels and the dialog still at 100%).
    assert modal.seen["panels"] == 1
    assert modal.seen["busy"] == 0


def _cancel_later(state, errors, ms=2500):
    """Cancel whatever step is still open `ms` from now. On the 7.1.0
    code the entry point only returns once the sort has ended, so without
    this a failing run would hang on step 2; the test waits for it to
    fire, so it never fires during a later test."""
    def cancel():
        for step in state.get("steps", []):
            try:
                if step.isVisible():
                    step.reject()
            except RuntimeError:
                pass        # an earlier step, already deleted
        state["cancel_fired"] = True
    _at(ms, cancel, errors)


def _stub_steps(monkeypatch, state, n=2):
    """`n` plain steps; leaving the first sorts (a quick stand-in for the
    pairing job unless a test replaces it). A warning or critical message
    box is recorded instead of shown: shown, it would wait for a click
    that never comes."""
    monkeypatch.setattr(listmode_operation, "sort_singles_and_pairs",
                        lambda session, progress=None, **kw: ("singles", "pairs"))
    for name in ("warning", "critical"):
        monkeypatch.setattr(QMessageBox, name, staticmethod(
            lambda *a, _n=name, **k: state.setdefault("popups", []).append(
                (_n, a[2] if len(a) > 2 else ""))))

    def factory(k):
        def make(session, parent):
            step = StepDialog(session, f"Stub step {k + 1}", parent, first=k == 0)
            state.setdefault("steps", []).append(step)
            return step
        return make
    monkeypatch.setattr(listmode_operation, "default_steps",
                        lambda *a, **k: [factory(i) for i in range(n)])


def test_the_next_step_appears_while_another_windows_dialog_is_open(
        window, monkeypatch):
    state, errors = {}, []
    _stub_steps(monkeypatch, state)

    def during(seen):
        step = active_step()
        seen["step"] = None if step is None else step.windowTitle()
        seen["visible"] = step is not None and step.isVisible()
    # A dialog modal to the main window only, so step 1 still takes the
    # click on Next.
    modal = _Modal(window, 100, 900, during, errors, window_modal=True)
    _cancel_later(state, errors)
    _at(400, lambda: _window_click(state["steps"][0].next_button), errors)
    window._open_listmode_operation()
    _spin_until(lambda: modal.closed and len(state.get("steps", [])) == 2)
    assert errors == []
    assert "popups" not in state
    assert modal.seen["modal_open"] is True
    # Step 2 was on screen while the dialog was open (7.1.0: none, step
    # 1's wait was held under the dialog's).
    assert modal.seen["step"] == "Stub step 2"
    assert modal.seen["visible"] is True
    _spin_until(lambda: "cancel_fired" in state
                and window._listmode_running is False)


def test_the_sort_job_hands_on_to_step_2_while_a_message_box_is_open(
        window, monkeypatch):
    state, errors = {}, []
    _stub_steps(monkeypatch, state)

    def slow_sort(session, progress=None, **kw):
        time.sleep(0.4)
        state["sorted"] = time.monotonic()
        return "singles", "pairs"
    monkeypatch.setattr(listmode_operation, "sort_singles_and_pairs", slow_sort)

    def during(seen):
        step = active_step()
        seen["step"] = None if step is None else step.windowTitle()
        seen["busy"] = len(_busy_dialogs())
        seen["singles"] = state["steps"][0].session.singles
    _at(100, lambda: _window_click(state["steps"][0].next_button), errors)
    # The sort job starts at Next; the message box opens while it runs.
    modal = _Modal(window, 250, 1000, during, errors)
    _cancel_later(state, errors)
    window._open_listmode_operation()
    _spin_until(lambda: modal.closed and len(state.get("steps", [])) == 2)
    assert errors == []
    assert "popups" not in state
    assert modal.seen["modal_open"] is True
    assert "sorted" in state
    # The job's result was stored, its progress dialog closed and step 2
    # shown, all while the message box was still open.
    assert modal.seen["singles"] == "singles"
    assert modal.seen["busy"] == 0
    assert modal.seen["step"] == "Stub step 2"
    _spin_until(lambda: "cancel_fired" in state
                and window._listmode_running is False)
