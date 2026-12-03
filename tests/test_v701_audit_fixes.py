"""v7.0.1 audit fixes: the progress waits that Escape or a close cut short,
panels and dialogs left behind, a JSON matrix that is not one, damaged
list-mode files, and Symmetrize on a sort whose gain match was skipped.

Each test drives the path a user takes (the menu, the panel's buttons,
step 1 and step 5's dialogs) and was checked to fail on 7.0.1's code
before these fixes.
"""

import os
import threading
import time
from pathlib import Path

import numpy as np
import pytest
import shiboken6
from PySide6.QtCore import QEvent, Qt, QTimer
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import QApplication, QMessageBox, QProgressDialog, QWidget

import matrix_panel
import rebin_dialog
import symmetrize_dialog
from flows import run_flow, settle, wait_flow
from listmode_session import progress_job
from main_window import MainWindow

FIXTURES = Path(__file__).resolve().parent / "fixtures"
SDATA = FIXTURES / "compass" / "SData_listmode_na22_30s.root"


@pytest.fixture
def popups(monkeypatch):
    seen = []
    for name in ("warning", "information", "critical"):
        monkeypatch.setattr(QMessageBox, name, staticmethod(
            lambda *a, _n=name, **k: seen.append((_n, a[2] if len(a) > 2 else ""))))
    return seen


def _flush_deletes(qapp):
    import gc

    for _ in range(3):
        qapp.processEvents()
        qapp.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        gc.collect()


class _WhenBusy:
    """Calls `action(progress_dialog)` once, as soon as a progress dialog
    is the active modal window -- what a user pressing Escape, or clicking
    a close button, while the bar runs does."""

    def __init__(self, action):
        self.action = action
        self.done = False
        self.seen = {}
        self.timer = QTimer()
        self.timer.setInterval(10)
        self.timer.timeout.connect(self._tick)
        self.timer.start()

    def _tick(self):
        w = QApplication.activeModalWidget()
        if self.done or not isinstance(w, QProgressDialog):
            return
        self.done = True
        self.timer.stop()
        self.action(w, self.seen)


def _escape_and_close(dialog, seen):
    QApplication.sendEvent(dialog, QKeyEvent(
        QEvent.Type.KeyPress, Qt.Key.Key_Escape, Qt.KeyboardModifier.NoModifier))
    dialog.close()                                     # the title-bar X
    seen["still_shown"] = dialog.isVisible()


def _slow(fn, seconds=0.5):
    def slow(*a, **k):
        time.sleep(seconds)
        return fn(*a, **k)
    return slow


# ----------------------------------------------------------------------
# 1. A progress wait cannot be cut short
# ----------------------------------------------------------------------

def test_escape_and_close_do_not_end_a_progress_wait(qapp):
    """Escape or the close button used to end the wait at once: the step
    then got (None, None) -- neither a result nor an error -- and crashed."""
    parent = QWidget()
    parent.show()
    robot = _WhenBusy(_escape_and_close)
    result = run_flow(progress_job(parent, "t", "working",
                                   lambda progress: (time.sleep(0.5), "done")[1]))
    assert robot.done and robot.seen["still_shown"] is True
    assert result == ("done", None)

    robot = _WhenBusy(_escape_and_close)

    def boom(progress):
        time.sleep(0.5)
        raise ValueError("bad window")
    assert run_flow(progress_job(parent, "t", "working", boom)) == (None, "bad window")
    assert robot.done
    _flush_deletes(qapp)
    assert not parent.findChildren(QProgressDialog)    # deleted once done
    parent.close()


def test_garbage_is_collected_on_the_gui_thread_before_the_worker_starts(
        qapp, monkeypatch):
    """A cycle holding a parentless Qt object, broken by the collector on
    the worker thread, destroys that object there and aborts Qt. So the
    progress wait collects first, on this thread."""
    import dialog_utils

    calls = []
    real = dialog_utils.gc.collect
    monkeypatch.setattr(dialog_utils.gc, "collect", lambda *a: calls.append(
        ("collect", threading.current_thread() is threading.main_thread())) or real(*a))

    def work(progress):
        calls.append(("work", None))
        return 1
    assert run_flow(progress_job(None, "t", "working", work)) == (1, None)
    assert calls[0] == ("collect", True) and ("work", None) in calls


def test_escape_during_open_matrix_still_opens_it(qapp, monkeypatch, popups):
    import main_window

    path = str(FIXTURES / "compass" / "co60_EvsE.json")
    monkeypatch.setattr(main_window, "load_json_matrix_full",
                        _slow(main_window.load_json_matrix_full))
    from PySide6.QtWidgets import QFileDialog
    monkeypatch.setattr(QFileDialog, "getOpenFileName",
                        staticmethod(lambda *a, **k: (path, "")))
    window = MainWindow()
    window.show()
    robot = _WhenBusy(_escape_and_close)
    wait_flow(window._open_matrix_dialog())
    assert robot.done and robot.seen["still_shown"] is True
    assert popups == []
    (panel,) = window._matrix_panels
    assert panel.matrix is not None and panel.matrix.sum() > 0
    panel.close()
    window.close()


def test_escape_during_symmetrize_still_opens_the_result(qapp, monkeypatch, popups):
    rng = np.random.default_rng(2)
    m = rng.integers(0, 20, size=(40, 40))
    monkeypatch.setattr(matrix_panel, "symmetrize", _slow(matrix_panel.symmetrize))

    def exec_(self):
        self.mapping = (0.0, 1.0)
        return 1
    monkeypatch.setattr(symmetrize_dialog.SymmetrizeDialog, "exec", exec_)
    window = MainWindow()
    window.show()
    panel = window._open_matrix_panel("C:/runs/m.mtx", matrix=m)
    robot = _WhenBusy(_escape_and_close)
    panel.symmetrize_button.click()
    settle()
    assert robot.done and robot.seen["still_shown"] is True
    assert popups == []
    assert len(window._matrix_panels) == 2
    np.testing.assert_array_equal(window._matrix_panels[1].matrix, m + m.T)
    for p in list(window._matrix_panels):
        p.close()
    window.close()


def test_closing_the_main_window_during_a_rebin_opens_nothing(qapp, monkeypatch, popups):
    """MainWindow.closeEvent closes every top-level, the panel included,
    while its Rebin... worker runs. That used to end the wait with no
    result: a 'TypeError' box, or a new panel opened after everything was
    closed (which keeps the app from quitting)."""
    rng = np.random.default_rng(4)
    m = rng.integers(0, 20, size=(64, 64))
    monkeypatch.setattr(matrix_panel, "rebin_dense", _slow(matrix_panel.rebin_dense))

    def exec_(self):
        self.set_factors(2, 2)
        return 1
    monkeypatch.setattr(rebin_dialog.RebinDialog, "exec", exec_)
    window = MainWindow()
    window.show()
    panel = window._open_matrix_panel("C:/runs/m.mtx", matrix=m)
    robot = _WhenBusy(lambda dialog, seen: window.close())
    assert wait_flow(panel._open_rebin_dialog()) is None
    assert robot.done
    assert popups == []
    assert window._matrix_panels == []
    assert [w for w in QApplication.topLevelWidgets() if w.isVisible()] == []
    _flush_deletes(qapp)
    assert not shiboken6.isValid(panel)


# ----------------------------------------------------------------------
# 3. Closed panels and used dialogs are destroyed
# ----------------------------------------------------------------------

def test_a_closed_panel_and_its_dialogs_are_destroyed(qapp, monkeypatch, popups):
    rng = np.random.default_rng(6)
    m = rng.integers(0, 20, size=(32, 32))

    def exec_(self):
        self.set_factors(2, 2)
        return 1
    monkeypatch.setattr(rebin_dialog.RebinDialog, "exec", exec_)
    monkeypatch.setattr(symmetrize_dialog.SymmetrizeDialog, "exec", lambda self: 0)
    window = MainWindow()
    panel = window._open_matrix_panel("C:/runs/m.mtx", matrix=m)
    rebinned = wait_flow(panel._open_rebin_dialog())
    panel.symmetrize_button.click()                   # the dialog, cancelled
    settle()
    _flush_deletes(qapp)
    assert not panel.findChildren(rebin_dialog.RebinDialog)
    assert not panel.findChildren(symmetrize_dialog.SymmetrizeDialog)
    assert not panel.findChildren(QProgressDialog)
    rebinned.close()
    panel.close()
    _flush_deletes(qapp)
    assert not shiboken6.isValid(panel) and not shiboken6.isValid(rebinned)
    assert window._matrix_panels == []
    # The main window still works with its panels gone.
    window._on_activated()
    window.close()


# ----------------------------------------------------------------------
# 5. A JSON whose "data" is not a matrix
# ----------------------------------------------------------------------

def test_a_json_with_null_data_is_reported_not_reread(qapp, monkeypatch, tmp_path, popups):
    import main_window

    p = tmp_path / "null_data.json"
    p.write_text('{"data": null}')
    from PySide6.QtWidgets import QFileDialog
    monkeypatch.setattr(QFileDialog, "getOpenFileName",
                        staticmethod(lambda *a, **k: (str(p), "")))
    reread = []
    monkeypatch.setattr(matrix_panel, "load_mtx", lambda *a: reread.append(a))
    window = MainWindow()
    wait_flow(window._open_matrix_dialog())
    assert window._matrix_panels == [] and reread == []
    ((kind, text),) = popups
    assert kind == "warning" and "null_data.json" in text
    window.close()


# ----------------------------------------------------------------------
# 6. A damaged list-mode file, in step 1
# ----------------------------------------------------------------------

@pytest.mark.parametrize("damage", ["truncated", "flipped"])
def test_a_damaged_sdata_file_is_named_in_one_readable_line(qapp, tmp_path, damage):
    from listmode_input_dialog import ListModeInputDialog
    from listmode_session import ListModeSession

    data = SDATA.read_bytes()
    if damage == "truncated":
        data = data[:-5000]
    else:
        data = data[:200000] + bytes(b ^ 0x5A for b in data[200000:210000]) + data[210000:]
    bad = tmp_path / "SData_bad.root"
    bad.write_bytes(data)
    d = ListModeInputDialog(ListModeSession())
    assert wait_flow(d.open_path(str(bad))) is False
    text = d.error_label.text()
    assert text.startswith("SData_bad.root could not be read: the file is damaged "
                           "or incomplete ("), text
    assert "\n" not in text and len(text) < 260, text
    d.deleteLater()


# ----------------------------------------------------------------------
# 9. Symmetrize refuses a sort whose gain match was skipped
# ----------------------------------------------------------------------

G, MAX, NCHAN = 10_000, 2_000_000, 64


def _gain_session(tmp_path, gain):
    """A sort session on synthetic pairs, its gain matched or skipped (the
    same shape as test_matrix_rebin_variance._session)."""
    from types import SimpleNamespace

    from gain_match import GainMatch
    from listmode_session import ListModeSession
    from listmode_sort import Pairs, window_weight

    rng = np.random.default_rng(3)
    n_p, n_r = 4000, 6000
    k = MAX // G
    dt = np.concatenate([rng.choice([-G, 0, G], size=n_p, p=[0.05, 0.9, 0.05]),
                         rng.integers(-k, k + 1, size=n_r) * G]).astype(np.int64)
    ex = np.concatenate([rng.choice([10, 30, 50], size=n_p),
                         rng.integers(0, NCHAN, size=n_r)]).astype(np.int64)
    ey = np.concatenate([rng.choice([12, 33], size=n_p),
                         rng.integers(0, NCHAN, size=n_r)]).astype(np.int64)
    run = tmp_path / "Run_A"
    (run / "UNFILTERED").mkdir(parents=True)
    s = ListModeSession(path=str(run / "UNFILTERED" / "SData_Run_A.root"),
                        max_dt_ps=MAX, nchan=NCHAN)
    s.listmode = SimpleNamespace(granularity_ps=G)
    s.pairs = Pairs(dt, ex, ey)
    if gain:
        s.gain = GainMatch([1.5, 0.93], nchan=NCHAN)
    else:
        s.gain_skipped = True
    prompt, randoms = (-G, G), [(-MAX, -500_000), (500_000, MAX)]
    s.prompt_window, s.random_windows = prompt, list(randoms)
    s.weight, s.n_prompt_bins, s.n_random_bins = window_weight(prompt, randoms, G, MAX)
    return s


@pytest.mark.parametrize("gain", [False, True])
def test_symmetrize_after_a_gain_skipped_sort_is_refused(
        qapp, monkeypatch, tmp_path, popups, gain):
    """Open result, a Rebin... of it, and the written JSON opened from the
    File menu: with the gain match skipped, X is CH1 on its own scale, so
    the identity fold would add counts at different energies together."""
    from PySide6.QtWidgets import QFileDialog

    from listmode_output_dialog import ListModeOutputDialog

    monkeypatch.setattr(symmetrize_dialog.SymmetrizeDialog, "exec", lambda self: 1)
    s = _gain_session(tmp_path, gain)
    window = MainWindow()
    s.open_matrix = lambda name, matrix, axes, variance=None: window._open_listmode_matrix(
        name, matrix, axes, s, variance=variance)
    d = ListModeOutputDialog(s)
    d.folder_edit.setText(str(tmp_path))
    assert wait_flow(d.sort_and_save())
    assert d.open_result() == "full"
    panels = [window._matrix_panels[-1]]
    panels.append(panels[0]._rebin_with(2, 2))
    written = [p for p, _size in d.outcome.written if p.suffix == ".json"][0]
    monkeypatch.setattr(QFileDialog, "getOpenFileName",
                        staticmethod(lambda *a, **k: (str(written), "")))
    wait_flow(window._open_matrix_dialog())
    panels.append(window._matrix_panels[-1])
    for panel in panels:
        popups.clear()
        before = len(window._matrix_panels)
        panel.symmetrize_button.click()
        settle()
        if gain:                                       # control: folded
            assert len(window._matrix_panels) == before + 1, popups
            assert not window._matrix_panels[-1].gain_skipped
        else:
            assert len(window._matrix_panels) == before
            assert popups == [("information", matrix_panel.GAIN_SKIPPED_NO_SYMMETRIZE)]
            with pytest.raises(matrix_panel.SymmetrizeError):
                panel._symmetrize_with(0.0, 1.0)
    for p in list(window._matrix_panels):
        p.close()
    window.close()
    d.deleteLater()


def test_the_identity_notes_do_not_say_every_sort_was_gain_matched():
    for note in (matrix_panel.VARIANCE_NEEDS_IDENTITY, matrix_panel.SIGNED_IDENTITY_NOTE):
        assert "sorted with the gain match" in note
        assert "true for a Sort List-Mode result, whose" not in note


# ----------------------------------------------------------------------
# 10. na22.sou keeps the annihilation line out of efficiency fits
# ----------------------------------------------------------------------

def test_na22_sou_deweights_the_annihilation_line_like_na24():
    """511 keV's yield depends on where the positrons stop, so na24.sou
    gives it an intensity error of 100000 (10x the intensity): the
    efficiency point it makes weighs nothing. na22.sou gave 0.0, which made
    511 the one point with no intensity uncertainty at all -- weighted
    hardest of all. Intensities: ENSDF via NNDC NuDat 3, annihilation
    179.91(18) %, 1274.537 keV 99.940(14) %, the strongest set to 10000."""
    from bundled_sources import bundled_source_files
    from caleneff_export import build_rows
    from sou_io import load_sou

    paths = {os.path.basename(p): p for p in bundled_source_files()}
    na22 = load_sou(paths["na22.sou"])
    na24 = load_sou(paths["na24.sou"])
    ann22 = [l for l in na22 if abs(l.energy - 511.0) < 0.1]
    ann24 = [l for l in na24 if abs(l.energy - 511.0) < 0.1]
    assert len(ann22) == len(ann24) == 1
    assert ann22[0].intensity_err / ann22[0].intensity == \
        ann24[0].intensity_err / ann24[0].intensity == 10.0
    assert na22[0].intensity / na22[1].intensity == pytest.approx(179.91 / 99.940, rel=1e-4)
    # Through the efficiency rows (what the in-app fit and the CalEnEff
    # export both use): 511 is 1000 % uncertain, 1274 keeps its own.
    rows, skipped = build_rows(
        [(100.0, 0.1, 5000.0, 80.0, 511.0), (250.0, 0.1, 2000.0, 50.0, 1274.537)], na22)
    assert skipped == 0
    by_energy = {round(r.energy): r for r in rows}
    assert by_energy[511].intensity_pct_err / by_energy[511].intensity_pct == 10.0
    assert by_energy[1275].intensity_pct_err / by_energy[1275].intensity_pct < 1e-3


def test_a_slow_remembered_folder_does_not_stall_step5(monkeypatch, tmp_path):
    """A remembered step-5 folder on a network share that does not answer
    is given up on within FOLDER_CHECK_SECONDS; a reachable one is used."""
    import listmode_output_dialog as lod
    from settings import Settings

    Settings().set_listmode_output_folder(str(tmp_path))
    # Control: a folder that answers at once is remembered.
    assert lod.remembered_folder() == tmp_path

    real_is_dir = Path.is_dir

    def slow_is_dir(self):
        if self == tmp_path:
            time.sleep(3.0)
        return real_is_dir(self)

    monkeypatch.setattr(Path, "is_dir", slow_is_dir)
    start = time.perf_counter()
    folder = lod.remembered_folder()
    elapsed = time.perf_counter() - start
    assert folder is None
    assert elapsed < lod.FOLDER_CHECK_SECONDS + 1.0, elapsed
