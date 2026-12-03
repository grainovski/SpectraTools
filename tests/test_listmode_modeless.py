"""7.0.3: the main window can be used while the list-mode sort is open
(the user's "allow the main window to be used while the sorting window is
active").

Clicks are sent to the WINDOW (QTest on a QWindow goes through Qt's
window-system path, where modality blocks input). QTest on a QWidget
delivers straight to the widget and ignores modality, so it would pass
against an application-modal dialog too -- the control below pins that
the click used here really is blocked by one.
"""

import time

import pytest
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QCloseEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDialog, QPushButton

import dialog_utils
import listmode_operation
from flows import run_flow, show_step
from listmode_session import (
    ListModeSession, StepDialog, active_step, progress_job,
)


def _window_click(widget):
    window = widget.window()
    point = widget.mapTo(window, widget.rect().center())
    QTest.mouseClick(window.windowHandle(), Qt.MouseButton.LeftButton,
                     Qt.KeyboardModifier.NoModifier, point)
    QApplication.processEvents()


@pytest.fixture
def main_button(qapp):
    button = QPushButton("main window")
    button.resize(200, 80)
    button.show()
    QApplication.processEvents()
    button.hits = []
    button.clicked.connect(lambda: button.hits.append(1))
    yield button
    button.close()
    button.deleteLater()


def _run(dialog, during):
    def go():
        try:
            during(dialog)
        finally:
            dialog.reject()
    QTimer.singleShot(50, go)
    if isinstance(dialog, StepDialog):
        run_flow(show_step(dialog))     # 7.1.1: a step is waited for by a flow
    else:
        dialog.exec()


def test_control_an_application_modal_dialog_blocks_the_click(main_button):
    dialog = QDialog(main_button)
    dialog.setModal(True)
    _run(dialog, lambda d: _window_click(main_button))
    assert main_button.hits == []
    dialog.deleteLater()


def test_the_main_window_takes_clicks_while_a_step_is_open(main_button):
    seen = {}
    step = StepDialog(ListModeSession(), "Step", main_button)

    def during(d):
        seen["active"] = active_step()
        seen["parent"] = d.parent()
        _window_click(main_button)
    _run(step, during)
    assert main_button.hits == [1]
    assert seen["active"] is step          # the main window can find it
    assert seen["parent"] is None          # parentless: not kept above
    assert step.main_window is main_button
    assert active_step() is None           # cleared once it closed
    step.deleteLater()


def test_a_job_inside_a_step_blocks_the_step_but_not_the_main_window(main_button):
    step = StepDialog(ListModeSession(), "Step", main_button)
    step_hits = []
    button = QPushButton("in the step")
    step.body.addWidget(button)
    button.clicked.connect(lambda: step_hits.append(1))

    def during(d):
        QTimer.singleShot(200, lambda: (_window_click(main_button),
                                        _window_click(button)))
        result, error = run_flow(progress_job(d, "Job", "Working…",
                                              lambda progress: time.sleep(0.6) or 7))
        assert (result, error) == (7, None)
    _run(step, during)
    assert main_button.hits == [1]
    assert step_hits == []
    step.deleteLater()


@pytest.mark.parametrize("anchored", [True, False])
def test_a_job_between_steps_does_not_block_the_main_window(main_button, anchored):
    # Between two steps (pairing after step 1) there is no step on screen;
    # the job's parent is a hidden anchor. The main window as the parent
    # (the control) blocks it for the whole job.
    parent = listmode_operation._job_anchor(main_button) if anchored else main_button
    QTimer.singleShot(200, lambda: _window_click(main_button))
    result, error = run_flow(progress_job(parent, "Job", "Working…",
                                          lambda progress: time.sleep(0.6) or 3))
    assert (result, error) == (3, None)
    assert main_button.hits == ([1] if anchored else [])
    if anchored:
        parent.deleteLater()


def test_busy_depth_counts_a_running_job(qapp):
    seen = []
    run_flow(progress_job(None, "Job", "Working…",
                          lambda progress: time.sleep(0.2)))
    QTimer.singleShot(50, lambda: seen.append(dialog_utils.busy_depth()))
    run_flow(progress_job(None, "Job", "Working…",
                          lambda progress: time.sleep(0.4)))
    assert seen == [1]
    assert dialog_utils.busy_depth() == 0


def test_the_gain_shift_review_is_modal_to_step_3_only():
    import gain_shift_dialog
    source = open(gain_shift_dialog.__file__, encoding="utf-8").read()
    assert "setWindowModality(Qt.WindowModality.WindowModal)" in source
    assert "self.setModal(True)" not in source


# ------------------------------------------------------------ main window

@pytest.fixture
def window(qapp, monkeypatch):
    from main_window import MainWindow
    shown = []
    from PySide6.QtWidgets import QMessageBox
    monkeypatch.setattr(QMessageBox, "information", staticmethod(
        lambda *a, **k: shown.append(("information", a[2] if len(a) > 2 else ""))))
    monkeypatch.setattr(QMessageBox, "question", staticmethod(
        lambda *a, **k: shown.append(("question", a[2] if len(a) > 2 else ""))
        or QMessageBox.StandardButton.No))
    w = MainWindow()
    w.shown = shown
    yield w
    w._listmode_running = False
    monkeypatch.setattr(dialog_utils, "_busy_depth", 0)
    monkeypatch.setattr(dialog_utils, "_sort_job_depth", 0)
    w.close()
    w.deleteLater()


def test_a_second_sort_is_not_started_while_one_is_open(window, monkeypatch):
    started = []
    monkeypatch.setattr(listmode_operation, "run_listmode_operation",
                        lambda *a, **k: started.append(1))
    window._listmode_running = True
    assert window._open_listmode_operation() is None
    assert started == []
    assert window.shown and "already open" in window.shown[0][1]


def test_the_flag_is_cleared_after_a_sort(window, monkeypatch):
    # 7.1.1: the operation is a flow that ends after the call returns; the
    # flag is cleared by its on_done, whenever that comes.
    ended = []
    monkeypatch.setattr(listmode_operation, "run_listmode_operation",
                        lambda *a, on_done=None, **k: ended.append(on_done) or "flow")
    assert window._open_listmode_operation() == "flow"
    assert window._listmode_running is True       # still open
    ended[0]("flow")
    assert window._listmode_running is False


def test_quitting_waits_for_a_running_sort_job(window, monkeypatch):
    monkeypatch.setattr(dialog_utils, "_busy_depth", 1)
    monkeypatch.setattr(dialog_utils, "_sort_job_depth", 1)
    window._listmode_running = True
    event = QCloseEvent()
    window.closeEvent(event)
    assert not event.isAccepted()
    assert "still running" in window.shown[-1][1]


def test_another_job_without_a_sort_does_not_stop_quitting(window, monkeypatch):
    # A matrix panel's Rebin... is abandoned on close, as before 7.0.3
    # (test_v701_audit_fixes pins what happens to it).
    monkeypatch.setattr(dialog_utils, "_busy_depth", 1)
    event = QCloseEvent()
    window.closeEvent(event)
    assert event.isAccepted()
    assert window.shown == []


def test_another_job_with_a_sort_open_asks_instead_of_refusing(window, monkeypatch):
    # 7.1.0: a matrix panel's Rebin... (not a sort job) while a sort is
    # open no longer reads "A list-mode sort is still running": the usual
    # question is asked, and the panel copes with closing mid-job.
    monkeypatch.setattr(dialog_utils, "_busy_depth", 1)
    window._listmode_running = True
    event = QCloseEvent()
    window.closeEvent(event)            # the fixture answers No
    assert not event.isAccepted()
    assert window.shown == [("question", "A list-mode sort is open. Cancel it and quit?")]


def test_quitting_with_an_open_sort_asks_first(window):
    window._listmode_running = True
    event = QCloseEvent()
    window.closeEvent(event)            # the fixture answers No
    assert not event.isAccepted()
    assert window.shown[-1][0] == "question"
