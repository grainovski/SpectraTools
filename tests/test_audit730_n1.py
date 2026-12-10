"""7.3.0 audit, N1: an exclusion change that selects events of a later
file only must forget that file's step-3 cache.

Step 3 (gain-shift tracking) caches each later file's singles
(session.shift_singles) and its measured gain shift (session.gain_shifts),
both sorted with step 1's Flags exclusions. A change to an exclusion that
only a later file holds goes through invalidate_from(5), which keeps steps
2-4 (they look at the first file alone) -- but it used to keep those two
caches as well, so step 5 summed singles sorted under the old exclusion
and corrected the file with a shift measured on them."""

from types import SimpleNamespace

import pytest

import listmode_operation
from flows import wait_flow
from listmode_session import BACK, NEXT, InputFile, ListModeSession, StepDialog

FIRST_FILE_FLAGS = {0: 100}          # the first file holds flag value 0 only
LATER_ONLY_FLAG = 0x8000             # a value only the later file holds


@pytest.fixture
def fake_job(monkeypatch):
    state = {"calls": 0}

    def fake(parent, title, label, fn):
        state["calls"] += 1
        return ("singles", "pairs"), None
        yield  # noqa: unreachable -- makes this a generator
    monkeypatch.setattr(listmode_operation, "progress_job", fake)
    return state


def _run(on_input, answers):
    """Drive the five steps with stubs; step 3 (index 2) fills the step-3
    cache for b.root on its first visit only. Returns (session, visits)."""
    visits = []
    filled = {"done": False}

    def make(index):
        class Stub(StepDialog):
            def __init__(self, session, parent=None):
                super().__init__(session, f"Step {index}", parent, first=index == 0)

            def start_wait(self, resume):
                visits.append(index)
                s = self.session
                if index == 0:
                    on_input(s, len(visits))
                if index == 2 and not filled["done"]:
                    filled["done"] = True
                    s.gain = "gain"
                    s.shift_singles = {"b.root": "singles sorted before"}
                    s.gain_shifts = {"b.root": "shift measured before"}
                self.step_result = answers.pop(0)
                resume(0)
        return Stub

    s = wait_flow(listmode_operation.run_listmode_operation(
        None, steps=[make(i) for i in range(5)]))
    return s, visits


def _first_visit(session):
    session.path = "a.root"
    session.listmode = SimpleNamespace(flag_counts=dict(FIRST_FILE_FLAGS))
    session.more_files = [InputFile(SimpleNamespace(path="b.root"), None)]


def test_a_later_file_only_exclusion_change_forgets_its_step3_cache(qapp, fake_job):
    def on_input(session, visit):
        if visit == 1:
            _first_visit(session)
        elif visit == 5:                 # back from step 3 (via 2): tick 0x8000
            session.exclude_flags = {LATER_ONLY_FLAG}

    s, visits = _run(on_input, [NEXT, NEXT, BACK, BACK, NEXT, NEXT, NEXT, NEXT, NEXT])
    assert visits == [0, 1, 2, 1, 0, 1, 2, 3, 4]
    assert fake_job["calls"] == 1        # the first file was NOT re-sorted
    assert s.gain == "gain"              # steps 2-4 kept (first file unchanged)
    # ... but the later file's singles and shift were made under the old
    # exclusion, so they must be measured again in step 3.
    assert s.shift_singles == {}
    assert s.gain_shifts == {}


def test_adding_a_later_file_keeps_the_other_files_step3_cache(qapp, fake_job):
    """Control: a list change with the SAME exclusions leaves the cache of
    a file that is still listed alone (step 3 measures only the new one)."""
    def on_input(session, visit):
        if visit == 1:
            _first_visit(session)
        elif visit == 5:
            session.more_files = session.more_files + [
                InputFile(SimpleNamespace(path="c.root"), None)]

    s, visits = _run(on_input, [NEXT, NEXT, BACK, BACK, NEXT, NEXT, NEXT, NEXT, NEXT])
    assert visits == [0, 1, 2, 1, 0, 1, 2, 3, 4]
    assert s.shift_singles == {"b.root": "singles sorted before"}
    assert s.gain_shifts == {"b.root": "shift measured before"}


def test_session_forgets_later_file_sorts():
    s = ListModeSession(shift_singles={"b": 1}, gain_shifts={"b": 2})
    s.forget_later_file_sorts()
    assert s.shift_singles == {} and s.gain_shifts == {}
