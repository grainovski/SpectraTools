"""Waiting for a dialog_utils flow in a test (7.1.1).

Jobs and Sort List-Mode steps no longer block the call that starts them:
it returns a dialog_utils.Flow at once, and the rest runs from the job's
or the step's finished signal. A test that asserts on the outcome must
run the event loop until the flow has ended first -- these helpers do,
and fail loudly (rather than hang) when it does not end.
"""

import time

from PySide6.QtCore import QEventLoop, QTimer

import dialog_utils


def spin(ms=10):
    """Run the event loop for `ms` milliseconds."""
    loop = QEventLoop()
    QTimer.singleShot(ms, loop.quit)
    loop.exec()


def wait_until(condition, timeout=120.0, what="the condition"):
    """Run the event loop until condition() is true."""
    deadline = time.monotonic() + timeout
    while not condition():
        if time.monotonic() > deadline:
            raise AssertionError(f"timed out waiting for {what}")
        spin(10)


def wait_flow(flow, timeout=120.0):
    """Run the event loop until `flow` has ended; return its value. An
    exception that ended the flow is raised here (the flow has shown it
    in a message box too)."""
    assert isinstance(flow, dialog_utils.Flow), f"not a Flow: {flow!r}"
    wait_until(lambda: flow.done, timeout, f"{flow!r} to end")
    if flow.error is not None:
        raise flow.error
    return flow.value


def run_flow(generator, timeout=120.0):
    """Start `generator` as a flow and wait for it (wait_flow)."""
    return wait_flow(dialog_utils.start_flow(generator), timeout)


def settle(timeout=120.0):
    """Run the event loop until no flow waits on a job or is about to
    resume (dialog_utils.unsettled_flows)."""
    wait_until(lambda: not dialog_utils.unsettled_flows(), timeout,
               "every job and its continuation to end")


def show_step(step):
    """A flow that shows the step `step` and returns its QDialog result."""
    result = yield step
    return result
