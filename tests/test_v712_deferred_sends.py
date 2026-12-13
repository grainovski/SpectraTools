"""7.1.2: what a list-mode sort sends to the main window waits while a
modal dialog is open.

Since 7.1.1 a job's continuation runs in whatever event loop is running,
a modal dialog's included -- that is what stops a dialog holding a job's
result back. It also means the gain-matched singles sent on leaving step
3 (or step 5) could reach the main window while one of its own dialogs
was open. A send with a tag first removes the spectra the previous send
of that tag added, so the spectrum list changed under the dialog. Add /
Subtract (CombineDialog) keeps the list it was opened with, so a user who
chose the singles there got a result built from the singles just
replaced -- "A.txt + gm_Y.txt" from the old gm_Y.txt -- while the list
already showed the new gm_Y.txt under the same name (measured on 7.1.1:
101 per channel, where the list's A + gm_Y was 1001).

Now a send that arrives while any modal dialog is open is kept and
applied, in order, once no modal dialog is open any more.
"""

import time

import numpy as np
import pytest
from PySide6.QtCore import QEventLoop, QTimer
from PySide6.QtWidgets import QApplication

from combine_dialog import CombineDialog
from main_window import MainWindow

N = 16


class _Session:
    """What _listmode_output_path reads: the run's written files."""

    def __init__(self, folder):
        self.written = [str(folder / "run.json")]


def _spin_until(condition, timeout=10.0):
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        loop = QEventLoop()
        QTimer.singleShot(20, loop.quit)
        loop.exec()


@pytest.fixture
def window(qapp):
    w = MainWindow()
    w.show()
    QApplication.processEvents()
    yield w
    w.close()
    w.deleteLater()


def _names(window):
    return [s.path.rsplit("\\", 1)[-1].rsplit("/", 1)[-1] for s in window.spectra]


def test_add_dialog_never_uses_singles_already_replaced(window, tmp_path):
    session, sent = _Session(tmp_path), {}
    # The first gain-matched singles, then a spectrum of the user's.
    window._add_listmode_spectra([("gm Y", np.full(N, 100.0))], session,
                                 replace="gm", sent=sent)
    window._add_combined_spectrum(str(tmp_path / "A.txt"), np.full(N, 1.0))
    old_gm = window.spectra[0]
    seen = {}

    def in_dialog():
        dialog = QApplication.activeModalWidget()
        assert isinstance(dialog, CombineDialog)
        dialog._combo_a.setCurrentIndex(dialog._combo_a.findText("A.txt"))
        dialog._combo_b.setCurrentIndex(dialog._combo_b.findText("gm_Y.txt"))
        # What a sort's flow does when step 3 is left meanwhile: the new
        # gain-matched singles replace the old ones.
        window._add_listmode_spectra([("gm Y", np.full(N, 1000.0))], session,
                                     replace="gm", sent=sent)
        # At OK, the gm_Y.txt in the list is still the one the user chose.
        seen["old_still_there"] = any(s is old_gm for s in window.spectra)
        seen["count"] = len(window.spectra)
        dialog._on_accept()

    QTimer.singleShot(100, in_dialog)
    window._open_add_dialog()                     # returns once OK closed it
    assert seen == {"old_still_there": True, "count": 2}, seen
    added = [s for s in window.spectra if "A.txt + gm_Y.txt" in s.path]
    assert len(added) == 1, _names(window)
    np.testing.assert_array_equal(added[0].data, np.full(N, 101.0))
    # Then the singles arrive: the old set replaced by the new, once.
    _spin_until(lambda: not any(s is old_gm for s in window.spectra))
    gm = [s for s in window.spectra if _names(window)[window.spectra.index(s)] == "gm_Y.txt"]
    assert len(gm) == 1, _names(window)
    np.testing.assert_array_equal(gm[0].data, np.full(N, 1000.0))


def test_sends_arriving_while_a_dialog_is_open_are_applied_in_order(window, tmp_path):
    session, sent = _Session(tmp_path), {}
    window._add_combined_spectrum(str(tmp_path / "A.txt"), np.full(N, 1.0))
    window._add_combined_spectrum(str(tmp_path / "B.txt"), np.full(N, 2.0))
    seen = {}

    def in_dialog():
        dialog = QApplication.activeModalWidget()
        for value in (5.0, 6.0, 7.0):
            window._add_listmode_spectra([("gm Y", np.full(N, value))], session,
                                         replace="gm", sent=sent)
        window._add_listmode_spectra([("singles X", np.full(N, 3.0))], session)
        seen["count"] = len(window.spectra)
        dialog.reject()

    QTimer.singleShot(100, in_dialog)
    window._open_add_dialog()
    assert seen["count"] == 2                      # nothing changed while open
    _spin_until(lambda: len(window.spectra) == 4)
    gm = [s for s in window.spectra if "gm_Y" in s.path]
    assert len(gm) == 1
    np.testing.assert_array_equal(gm[0].data, np.full(N, 7.0))   # the last one
    assert any("singles_X" in s.path for s in window.spectra)


def test_a_send_with_no_dialog_open_is_applied_at_once(window, tmp_path):
    session, sent = _Session(tmp_path), {}
    window._add_listmode_spectra([("gm Y", np.full(N, 4.0))], session,
                                 replace="gm", sent=sent)
    assert len(window.spectra) == 1                # no event loop needed
    np.testing.assert_array_equal(window.spectra[0].data, np.full(N, 4.0))


def test_sends_still_waiting_when_the_window_closes_are_dropped(window, tmp_path):
    session, seen = _Session(tmp_path), {}

    def in_dialog():
        dialog = QApplication.activeModalWidget()
        window._add_listmode_spectra([("gm Y", np.full(N, 4.0))], session)
        seen["pending"] = len(window._pending_listmode_sends)
        window._closed = True                     # what closeEvent sets
        dialog.reject()

    window._add_combined_spectrum(str(tmp_path / "A.txt"), np.full(N, 1.0))
    window._add_combined_spectrum(str(tmp_path / "B.txt"), np.full(N, 2.0))
    QTimer.singleShot(100, in_dialog)
    window._open_add_dialog()
    assert seen["pending"] == 1
    _spin_until(lambda: not window._pending_sends_timer.isActive()
                and not window._pending_listmode_sends, timeout=5)
    assert len(window.spectra) == 2               # nothing added after close


def test_a_send_with_an_axis_reaches_the_spectrum(window, tmp_path):
    """7.4.1: (name, counts, axis) sets the spectrum's axis; (name, counts)
    leaves it None."""
    from channel_axis import rebinned
    session = _Session(tmp_path)
    ax = rebinned(None, 2)
    window._add_listmode_spectra(
        [("rb", np.full(N // 2, 1.0), ax), ("plain", np.full(N, 1.0))], session)
    rb, plain = window.spectra[-2:]
    assert rb.axis == ax and plain.axis is None


def test_a_deferred_send_keeps_its_axis(window, tmp_path):
    """7.4.1: a (name, counts, axis) send that waits for a modal dialog
    still reaches the spectrum with its axis."""
    from channel_axis import rebinned
    session, ax, seen = _Session(tmp_path), rebinned(None, 2), {}
    window._add_combined_spectrum(str(tmp_path / "A.txt"), np.full(N, 1.0))
    window._add_combined_spectrum(str(tmp_path / "B.txt"), np.full(N, 2.0))

    def in_dialog():
        dialog = QApplication.activeModalWidget()
        window._add_listmode_spectra(
            [("rb", np.full(N // 2, 1.0), ax)], session)
        seen["waiting"] = len(window.spectra)
        dialog.reject()

    QTimer.singleShot(100, in_dialog)
    window._open_add_dialog()
    assert seen["waiting"] == 2
    _spin_until(lambda: len(window.spectra) == 3)
    assert window.spectra[-1].axis == ax
