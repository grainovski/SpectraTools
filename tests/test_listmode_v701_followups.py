"""v7.0.1 sections B and D, driven through the real UI.

B: the step titles in one form; the gain dialog's formula notation
following the chosen channels; the cursor readout on float matrices;
Reload Spectrum (F5) on spectra made in the program; step-4 windows
re-placed when the first file changes and kept when only later files do;
na22.sou bundled and usable by step 3's source route.

D: when step 3 is left with Next, the Y singles and the X singles mapped
onto Y's scale COUNT BY COUNT with the sort's dither (seeded) appear in
the main window; Back + a changed gain replaces them; a two-file sort adds
the summed ones; with the gain skipped X is raw.

The step dialogs are the real ones; only exec() is replaced by a driver
doing what the user would do (as in test_listmode_main_window). The data
are the committed 30-s Na-22 fixture, so nothing here skips. Every key
number has a must-fail control beside it.
"""

import os
import shutil
from pathlib import Path

import numpy as np
import pytest
from matplotlib.backend_bases import MouseEvent

import listmode_io
from gain_match import GainMatch
from gain_match_dialog import GainMatchDialog
from listmode_input_dialog import ListModeInputDialog
from listmode_output_dialog import (
    SINGLES_SEED_OFFSET, ListModeOutputDialog, channel_name,
)
from listmode_session import ListModeSession, StepDialog, step_title
from listmode_singles_dialog import ListModeSinglesDialog
from main_window import MainWindow
from matrix_symmetrize import DEFAULT_SEED
from time_window_dialog import TimeWindowDialog, default_windows
from flows import settle, wait_flow

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "compass"
FIXTURE = FIXTURES / "SData_listmode_na22_30s.root"
FIXTURE_INFO = FIXTURES / "listmode_na22_30s_info.txt"
RUN = "listmode_na22_30s"
NCHAN = 16384
REPO = Path(__file__).resolve().parent.parent


# ----------------------------------------------------------------------
# Fixtures and the driver
# ----------------------------------------------------------------------

@pytest.fixture
def na22(tmp_path):
    """The fixture laid out as CoMPASS lays out a run:
    <tmp>/na22/UNFILTERED/SData_<run>.root with <run>_info.txt above it."""
    folder = tmp_path / "na22" / "UNFILTERED"
    folder.mkdir(parents=True)
    path = folder / FIXTURE.name
    shutil.copyfile(FIXTURE, path)
    shutil.copyfile(FIXTURE_INFO, tmp_path / "na22" / FIXTURE_INFO.name)
    return str(path)


@pytest.fixture
def na22_copy(tmp_path):
    """The same events as a second run, na22b (no info.txt)."""
    folder = tmp_path / "na22b" / "UNFILTERED"
    folder.mkdir(parents=True)
    path = folder / "SData_na22b.root"
    shutil.copyfile(FIXTURE, path)
    return str(path)


@pytest.fixture
def no_popups(monkeypatch):
    """Every message box recorded, never shown; Yes to every question."""
    seen = []

    def record(kind, answer=None):
        def f(*a, **k):
            seen.append((kind, a[2] if len(a) > 2 else ""))
            return answer
        return f

    from PySide6.QtWidgets import QMessageBox
    for name in ("warning", "information", "critical"):
        monkeypatch.setattr(QMessageBox, name, staticmethod(record(name)))
    monkeypatch.setattr(QMessageBox, "question", staticmethod(
        record("question", QMessageBox.StandardButton.Yes)))
    return seen


def nxt(d):
    d.next_button.click()
    settle()                    # a job the press started (7.1.1)


def back(d):
    d.back_button.click()


def cancel(d):
    d.cancel_button.click()


class Script:
    """Drives each step (StepDialog.start_wait, see _drive): per dialog class, a queue of actions run
    in visit order; each does what the user would and presses a button.
    Records every visit's class and window title, and the session."""

    def __init__(self, **actions):
        self.actions = {k: list(v) for k, v in actions.items()}
        self.visits = []
        self.titles = []
        self.session = None

    def __call__(self, dialog):
        name = type(dialog).__name__
        self.visits.append(name)
        self.titles.append(dialog.windowTitle())
        self.session = dialog.session
        queue = self.actions.get(name)
        action = queue.pop(0) if queue else nxt
        action(dialog)
        return 0


def _drive(monkeypatch, script):
    """7.1.1: the flow's wait for a step is driven at once; what the step
    started on showing (step 1 reads its files) and what the script's
    presses started (jobs) are waited for first."""
    def start_wait(self, resume):
        settle()
        script(self)
        settle()
        resume(self.result())
    monkeypatch.setattr(StepDialog, "start_wait", start_wait)


def find_pairs(d):
    """Step 3: Find and pair peaks on this run's singles, then Next."""
    assert wait_flow(d.find_and_pair()), d.status.text()
    nxt(d)


def skip_gain(d):
    d.skip_check.setChecked(True)
    nxt(d)


def _independent_singles(path, exclude, channel):
    """Raw singles of `channel` straight from the events, numpy only."""
    out = np.zeros(NCHAN, dtype=np.int64)
    for chunk in listmode_io.iter_events(path):
        keep = (chunk.channel == channel) & ~np.isin(chunk.flags, list(exclude))
        out += np.bincount(chunk.energy[keep].astype(np.int64), minlength=NCHAN)
    return out


def _independent_map(gain, raw, seed):
    """The sort's rule written out once more: every count listed in
    channel order, gain.apply on the events with one seeded stream, then
    binned; (histogram, below, above)."""
    events = np.repeat(np.arange(raw.size), raw)
    channels, ok = gain.apply(events, seed=seed, nchan=NCHAN)
    off = channels[~ok]
    return (np.bincount(channels[ok], minlength=NCHAN),
            int(np.count_nonzero(off < 0)), int(np.count_nonzero(off >= NCHAN)))


def _spectra(window):
    return {os.path.basename(s.path): s for s in window.spectra}


X_MATCHED = f"{RUN}_CH1_singles_gain-matched_to_CH0.txt"
Y_REF = f"{RUN}_CH0_singles_gain_reference.txt"
X_SKIPPED = f"{RUN}_CH1_singles_gain_match_skipped.txt"


# ----------------------------------------------------------------------
# B1: one title form for the five steps
# ----------------------------------------------------------------------

EXPECTED_TITLES = [
    "Sort List-Mode γγ Data — Step 1 of 5: Input",
    "Sort List-Mode γγ Data — Step 2 of 5: Singles",
    "Sort List-Mode γγ Data — Step 3 of 5: Gain Matching",
    "Sort List-Mode γγ Data — Step 4 of 5: Time Windows",
    "Sort List-Mode γγ Data — Step 5 of 5: Sort and Save",
]


def test_the_five_titles_have_one_form(qapp, monkeypatch, na22, no_popups):
    window = MainWindow()
    script = Script(GainMatchDialog=[skip_gain], ListModeOutputDialog=[cancel])
    _drive(monkeypatch, script)
    wait_flow(window._open_listmode_operation(open_path=na22))
    assert script.visits == ["ListModeInputDialog", "ListModeSinglesDialog",
                             "GainMatchDialog", "TimeWindowDialog",
                             "ListModeOutputDialog"]
    assert script.titles == EXPECTED_TITLES
    # Control: the 7.0.0 forms (an en dash, "1 of 5" without "Step", a
    # step 3 without "of 5") are gone, and the helper is what made them.
    assert not any("–" in t for t in script.titles)
    assert [step_title(i + 1, t.split(": ", 1)[1])
            for i, t in enumerate(EXPECTED_TITLES)] == EXPECTED_TITLES
    assert step_title(3, "Gain Matching") != "Sort List-Mode γγ Data – Step 3: Gain Matching"
    window.close()


# ----------------------------------------------------------------------
# B2: the formula notation follows the chosen channels
# ----------------------------------------------------------------------

def _gain_dialog(x, y):
    s = ListModeSession(x_channel=x, y_channel=y)
    s.gain = GainMatch([-31.5, 1.0068])
    return GainMatchDialog(s)


def test_plot_titles_and_fit_summary_name_the_chosen_channels(qapp):
    d = _gain_dialog(3, 2)
    assert d.residual_axes.get_title() == "Residuals ch2 - P(ch3)"
    assert d.map_axes.get_title() == "Map ch2 = P(ch3)"
    assert d.summary.text().startswith("ch2 = -31.5 +1.0068 ch3"), d.summary.text()
    texts = " | ".join([d.residual_axes.get_title(), d.map_axes.get_title(),
                        d.summary.text()])
    assert "ch0" not in texts and "ch1" not in texts, texts
    # Swapped channels: both names move in one pass.
    s = _gain_dialog(0, 1)
    assert s.map_axes.get_title() == "Map ch1 = P(ch0)"
    assert s.summary.text().startswith("ch1 = -31.5 +1.0068 ch0")
    # Control: the default assignment still reads as before.
    d0 = _gain_dialog(1, 0)
    assert d0.map_axes.get_title() == "Map ch0 = P(ch1)"
    assert d0.summary.text().startswith("ch0 = -31.5 +1.0068 ch1")


# ----------------------------------------------------------------------
# B3: the cursor readout of a float matrix
# ----------------------------------------------------------------------

def _readout(panel, x):
    px, py = panel.axes.transData.transform((x, 0.0))
    panel.canvas.callbacks.process(
        "motion_notify_event", MouseEvent("motion_notify_event", panel.canvas, px, py))
    return panel.statusBar().currentMessage()


def test_float_matrix_readout_is_rounded_integer_matrix_unchanged(qapp):
    window = MainWindow()
    m = np.zeros((64, 64), dtype=np.float64)
    m[5, 10] = -1.0 / 3.0            # X projection at 10: -0.33333333333333326
    m[7, 20] = 12.0
    m[1, 30] = 43382.53667
    panel = window._open_matrix_panel("float.json", matrix=m)
    message = _readout(panel, 10)
    assert "X projection: -0.333333" in message, message
    assert "-0.3333333333" not in message          # control: no repr noise
    assert "X projection: 12  " in _readout(panel, 20) + "  "
    assert "X projection: 43382.5" in _readout(panel, 30)
    # Integer matrix: every digit, exactly as before.
    mi = np.zeros((64, 64), dtype=np.int64)
    mi[:, 10] = 123456789
    pi = window._open_matrix_panel("int.json", matrix=mi)
    assert f"X projection: {64 * 123456789}" in _readout(pi, 10)
    panel.close()
    pi.close()
    window.close()


# ----------------------------------------------------------------------
# B4: Reload Spectrum on a spectrum made in the program
# ----------------------------------------------------------------------

def test_f5_on_made_here_spectra_says_so_even_when_a_same_named_file_exists(
        qapp, monkeypatch, tmp_path, no_popups):
    window = MainWindow()
    real = tmp_path / "real.txt"
    real.write_text("\n".join(["5"] * 40) + "\n", encoding="utf-8")
    window._load_files([str(real)])
    # A sum and sorted singles: path-shaped names. The singles' name is a
    # file that DOES exist (step 5 may write one there): still not reread.
    window._add_combined_spectrum(str(tmp_path / "real.txt + real.txt"), np.full(40, 10))
    clash = tmp_path / "Run_CH0_singles.txt"
    clash.write_text("\n".join(["999"] * 40) + "\n", encoding="utf-8")
    window._add_combined_spectrum(str(clash), np.arange(40))
    for spectrum in window.spectra[1:]:
        window._on_active_toggled(spectrum.path, True)
        window._update_operations_availability()
        assert window.reload_spectrum_action.isEnabled()
        before = len(no_popups)
        window.reload_spectrum_action.trigger()
        new = no_popups[before:]
        assert [k for k, _ in new] == ["information"], new
        assert "was made in SpectraTools" in new[0][1]
        assert "not read from a file" in new[0][1]
        assert os.path.basename(spectrum.path) in new[0][1]
    np.testing.assert_array_equal(window.spectra[2].data, np.arange(40))
    # Control: the file spectrum is reloaded, with no such message.
    window._on_active_toggled(str(real), True)
    real.write_text("\n".join(["7"] * 40) + "\n", encoding="utf-8")
    before = len(no_popups)
    window.reload_spectrum_action.trigger()
    assert no_popups[before:] == []
    np.testing.assert_array_equal(window.spectra[0].data[:40], np.full(40, 7))
    assert int(window.spectra[0].data.sum()) == 7 * 40
    window.close()


# ----------------------------------------------------------------------
# B5: the step-4 windows when the first file changes
# ----------------------------------------------------------------------

CUSTOM_PROMPT = (-30_000, 30_000)


def _set_custom_windows(d):
    _prompt, randoms = d.windows()
    d.set_windows(CUSTOM_PROMPT, randoms)
    nxt(d)


def _windows_of(store):
    """Record (windows shown, the defaults for this data), then Cancel."""
    def look(d):
        store.append((d.windows(), default_windows(d._centres, d._counts, d._g, d._max)))
        cancel(d)
    return look


def test_windows_replaced_when_the_first_file_changes(
        qapp, monkeypatch, na22, na22_copy, no_popups):
    seen = []

    def to_other_first_file(d):
        assert wait_flow(d.open_path(na22_copy))
        nxt(d)

    script = Script(
        ListModeInputDialog=[nxt, to_other_first_file],
        GainMatchDialog=[skip_gain, back, skip_gain],
        TimeWindowDialog=[_set_custom_windows, back, _windows_of(seen)],
        ListModeOutputDialog=[back],
        ListModeSinglesDialog=[nxt, back, nxt])
    _drive(monkeypatch, script)
    window = MainWindow()
    wait_flow(window._open_listmode_operation(open_path=na22))
    window.close()
    # input, singles, gain, windows (custom), output -> back to windows,
    # gain, singles, input; a new FIRST file -> singles, gain, windows:
    # the defaults for the new file.
    windows_visits = [i for i, v in enumerate(script.visits) if v == "TimeWindowDialog"]
    assert len(windows_visits) == 3, script.visits
    (shown, defaults), = seen
    assert shown == defaults
    assert shown[0] != CUSTOM_PROMPT                        # control
    assert script.session.path == na22_copy


def test_windows_kept_when_only_a_later_file_is_added(
        qapp, monkeypatch, na22, na22_copy, no_popups):
    seen = []

    def add_second_file(d):
        assert wait_flow(d.add_paths([na22_copy]))
        nxt(d)

    script = Script(
        ListModeInputDialog=[nxt, add_second_file],
        GainMatchDialog=[skip_gain, back, nxt],
        TimeWindowDialog=[_set_custom_windows, back, _windows_of(seen)],
        ListModeOutputDialog=[back],
        ListModeSinglesDialog=[nxt, back, nxt])
    _drive(monkeypatch, script)
    window = MainWindow()
    wait_flow(window._open_listmode_operation(open_path=na22))
    window.close()
    (shown, defaults), = seen
    assert shown[0] == CUSTOM_PROMPT
    assert defaults[0] != CUSTOM_PROMPT                     # control
    assert script.session.paths == [na22, na22_copy]


def test_invalidate_from_input_forgets_the_windows_later_files_keep_them():
    s = ListModeSession(prompt_window=(-1, 1), random_windows=[(5, 9)], weight=0.1)
    s.invalidate_from(5)
    assert s.prompt_window == (-1, 1) and s.random_windows == [(5, 9)]
    s.invalidate_from(1)
    assert s.prompt_window is None and s.random_windows == []


# ----------------------------------------------------------------------
# B7: na22.sou and step 3's source route
# ----------------------------------------------------------------------

def test_na22_sou_is_bundled_and_holds_the_two_lines():
    from bundled_sources import bundled_source_files
    from sou_io import load_sou

    paths = {os.path.basename(p): p for p in bundled_source_files()}
    lines = load_sou(paths["na22.sou"])
    assert [(l.energy, l.energy_err) for l in lines] == [(511.0, 0.0), (1274.537, 0.007)]
    # ENSDF (via the IAEA live chart): 179.91 % annihilation, 99.940(14) %
    # for 1274.537; strongest normalised to 10000.
    assert lines[0].intensity == 10000.0
    assert lines[1].intensity == pytest.approx(10000.0 * 99.94 / 179.91, abs=0.05)
    # Packaged with the rest: both builds take sources/ whole.
    spec = (REPO / "packaging" / "windows" / "SpectraTools.spec").read_text(encoding="utf-8")
    build = (REPO / "packaging" / "linux" / "build.sh").read_text(encoding="utf-8")
    assert "os.path.join(_root, 'sources'), 'sources'" in spec
    assert '"sources:sources"' in build


def test_step3_pairs_the_na22_fixture_by_energy_with_na22_sou(
        qapp, monkeypatch, na22, no_popups):
    got = {}

    def by_source(d):
        index = d.source_combo.findText("na22.sou")
        assert index > 0, [d.source_combo.itemText(i) for i in range(d.source_combo.count())]
        d.source_combo.setCurrentIndex(index)
        d._on_source_activated(index)
        assert d.source_lines is not None
        assert wait_flow(d.find_and_pair()), d.status.text()
        got["pairs"] = [(p.energy, p.included) for p in d.pairs]
        got["order"] = d.gain.order
        got["status"] = d.status.text()
        cancel(d)

    _drive(monkeypatch, Script(GainMatchDialog=[by_source]))
    window = MainWindow()
    wait_flow(window._open_listmode_operation(open_path=na22))
    window.close()
    assert got["pairs"] == [(511.0, True), (1274.537, True)], got
    assert got["order"] == 1
    assert "2 pairs found by energy" in got["status"]


# ----------------------------------------------------------------------
# D: gain-matched singles straight to the main window
# ----------------------------------------------------------------------

def _check_sent(window, session, gain):
    """The two spectra step 3 sent, against an independent computation."""
    spectra = _spectra(window)
    y = spectra[Y_REF].data
    x = spectra[X_MATCHED].data
    raw_y = _independent_singles(session.path, session.exclude_values, 0)
    raw_x = _independent_singles(session.path, session.exclude_values, 1)
    np.testing.assert_array_equal(y, raw_y)
    np.testing.assert_array_equal(session.singles[1], raw_x)
    want, below, above = _independent_map(gain, raw_x, DEFAULT_SEED + SINGLES_SEED_OFFSET)
    np.testing.assert_array_equal(x, want)
    assert int(x.sum()) + below + above == int(raw_x.sum())
    assert session.gain_matched_dropped == (below, above)
    # Controls: the raw X is not what was sent, and another seed (the
    # matrix's prompt stream) places counts differently.
    assert not np.array_equal(x, raw_x)
    other, _b, _a = _independent_map(gain, raw_x, DEFAULT_SEED)
    assert not np.array_equal(x, other)
    return below, above


def test_leaving_step3_sends_gain_matched_singles_and_back_replaces_them(
        qapp, monkeypatch, na22, tmp_path, no_popups):
    window = MainWindow()
    state = {}
    steep = GainMatch([0.0, 3.0], nchan=NCHAN)      # sends most of X off the top
    steep_path = tmp_path / "steep.json"
    steep.save(steep_path)

    def at_windows_first(d):
        state["first"] = set(_spectra(window))
        state["gain1"] = d.session.gain
        state["status1"] = window.statusBar().currentMessage()
        state["checked1"] = _check_sent(window, d.session, d.session.gain)
        back(d)

    def load_steep(d):
        assert d.load_coefficients(str(steep_path)), d.status.text()
        nxt(d)

    def at_windows_second(d):
        state["second"] = list(_spectra(window))
        state["checked2"] = _check_sent(window, d.session, d.session.gain)
        state["status2"] = window.statusBar().currentMessage()
        state["gain2"] = d.session.gain
        cancel(d)

    script = Script(GainMatchDialog=[find_pairs, load_steep],
                    TimeWindowDialog=[at_windows_first, at_windows_second])
    _drive(monkeypatch, script)
    wait_flow(window._open_listmode_operation(open_path=na22))

    assert script.visits == ["ListModeInputDialog", "ListModeSinglesDialog",
                             "GainMatchDialog", "TimeWindowDialog",
                             "GainMatchDialog", "TimeWindowDialog"]
    # Step 2's Send to main window was not pressed: these two are step 3's.
    assert state["first"] == {Y_REF, X_MATCHED}
    assert state["gain1"].order == 1
    below1, above1 = state["checked1"]
    assert above1 == 0                     # the fitted gain keeps X in range
    assert "gain-matched onto CH0's scale" in state["status1"]
    # Back, a changed gain, Next: replaced, not duplicated.
    assert sorted(state["second"]) == sorted([Y_REF, X_MATCHED])
    assert state["gain2"].coefficients == [0.0, 3.0]
    below2, above2 = state["checked2"]
    assert above2 > 0 and above2 > below2
    # The report names the exact count dropped off the top.
    assert f"sent {above2:,} CH1 counts above channel {NCHAN - 1}" in state["status2"], \
        state["status2"]
    assert not [m for m in no_popups if m[0] in ("warning", "critical")], no_popups
    window.close()


def test_back_and_next_without_a_change_does_not_resend(qapp, monkeypatch, na22, no_popups):
    window = MainWindow()
    sends = []
    original = window._add_listmode_spectra

    def counting(spectra, session, **kw):
        sends.append([n for n, _ in spectra])
        return original(spectra, session, **kw)

    window._add_listmode_spectra = counting
    script = Script(GainMatchDialog=[find_pairs, nxt],
                    TimeWindowDialog=[back, cancel])
    _drive(monkeypatch, script)
    wait_flow(window._open_listmode_operation(open_path=na22))
    assert len(sends) == 1, sends
    assert sorted(_spectra(window)) == sorted([Y_REF, X_MATCHED])
    window.close()


def test_skipped_gain_sends_the_raw_x_singles(qapp, monkeypatch, na22, no_popups):
    window = MainWindow()
    seen = {}

    def look(d):
        seen["names"] = sorted(_spectra(window))
        seen["status"] = window.statusBar().currentMessage()
        seen["session"] = d.session
        cancel(d)

    _drive(monkeypatch, Script(GainMatchDialog=[skip_gain], TimeWindowDialog=[look]))
    wait_flow(window._open_listmode_operation(open_path=na22))
    assert seen["names"] == sorted([Y_REF, X_SKIPPED])
    s = seen["session"]
    spectra = _spectra(window)
    raw_x = _independent_singles(s.path, s.exclude_values, 1)
    np.testing.assert_array_equal(spectra[X_SKIPPED].data, raw_x)
    np.testing.assert_array_equal(spectra[Y_REF].data,
                                  _independent_singles(s.path, s.exclude_values, 0))
    assert "gain matching was skipped" in seen["status"]
    assert s.gain_matched_dropped == (0, 0)
    window.close()


def test_two_file_sort_sends_the_summed_gain_matched_singles(
        qapp, monkeypatch, na22, na22_copy, tmp_path, no_popups):
    window = MainWindow()
    out = tmp_path / "out"
    out.mkdir()
    seen = {}

    def sort_and_finish(d):
        d.folder_edit.setText(str(out))
        d.mtx_check.setChecked(False)
        nxt(d)                                           # Sort and Save
        assert d.next_button.text() == "Finish", d.summary_label.text()
        seen["label"] = d.gain_matched_label.text()
        seen["status"] = window.statusBar().currentMessage()
        seen["session"] = d.session
        nxt(d)                                           # Finish

    _drive(monkeypatch, Script(GainMatchDialog=[find_pairs],
                               ListModeOutputDialog=[sort_and_finish]))
    wait_flow(window._open_listmode_operation(open_paths=[na22, na22_copy]))
    s = seen["session"]
    spectra = _spectra(window)
    y_sum = f"{RUN}_CH0_singles_gain_reference_2_files_summed.txt"
    x_sum = f"{RUN}_CH1_singles_gain-matched_to_CH0_2_files_summed.txt"
    assert set(spectra) == {Y_REF, X_MATCHED, y_sum, x_sum}, sorted(spectra)
    raw = {c: _independent_singles(na22, s.exclude_values, c)
           + _independent_singles(na22_copy, s.exclude_values, c) for c in (0, 1)}
    np.testing.assert_array_equal(spectra[y_sum].data, raw[0])
    want, below, above = _independent_map(s.gain, raw[1], DEFAULT_SEED + SINGLES_SEED_OFFSET)
    np.testing.assert_array_equal(spectra[x_sum].data, want)
    assert s.summed_gain_matched_dropped == (below, above)
    # Control: the sum is not twice the one-file map (each count has its
    # own u), and not the raw sum.
    assert not np.array_equal(spectra[x_sum].data, 2 * spectra[X_MATCHED].data)
    assert not np.array_equal(spectra[x_sum].data, raw[1])
    assert "Added to the main window:" in seen["label"]
    assert channel_name(1) in seen["label"] and "2 files summed" in seen["label"]
    assert "gain-matched onto CH0's scale" in seen["status"]
    assert not [m for m in no_popups if m[0] in ("warning", "critical")], no_popups
    window.close()


def test_map_histogram_matches_apply_whatever_the_chunk():
    """The pure map: equal to gain.apply on the expanded events, chunked
    or not, and every count accounted for."""
    g = GainMatch([-31.5, 1.0068], nchan=NCHAN)
    rng = np.random.default_rng(3)
    raw = rng.poisson(2.0, NCHAN)
    raw[:40] = 7                         # mapped below channel 0
    raw[-200:] = 9                       # mapped above the top
    want, below, above = _independent_map(g, raw, 99)
    for chunk in (1 << 22, 1000, 1):
        got, b, a = g.map_histogram(raw, seed=99, chunk=chunk)
        np.testing.assert_array_equal(got, want)
        assert (b, a) == (below, above)
    assert below > 0 and above > 0
    assert int(got.sum()) + below + above == int(raw.sum())
    # Control: another seed gives another histogram.
    other, _b, _a = g.map_histogram(raw, seed=100)
    assert not np.array_equal(other, want)


# ----------------------------------------------------------------------
# Real-app check: a second sort session of the same run replaces the
# automatic singles instead of adding "(2)" copies
# ----------------------------------------------------------------------

def send_raw_singles(d):
    """Step 2: Send to main window (the raw singles, untagged), then Next."""
    assert d.send_button.isEnabled()
    d.send_button.click()
    nxt(d)


def test_second_session_replaces_the_step3_singles_of_the_same_run(
        qapp, monkeypatch, na22, no_popups):
    window = MainWindow()
    run_folder = Path(na22).resolve().parent.parent
    # A file of the user's own under the very name the step-3 Y singles get.
    user_file = run_folder / Y_REF
    user_file.write_text("\n".join(["7"] * 50) + "\n", encoding="utf-8")
    window._load_files([str(user_file)])
    user = window.spectra[0]

    # Session 1: step 2's Send (raw, untagged), step 3's automatic send.
    _drive(monkeypatch, Script(ListModeSinglesDialog=[send_raw_singles],
                               GainMatchDialog=[find_pairs],
                               TimeWindowDialog=[cancel]))
    wait_flow(window._open_listmode_operation(open_path=na22))
    first = sorted(_spectra(window))
    raw = {f"{RUN}_CH0_singles.txt", f"{RUN}_CH1_singles.txt"}
    # The user's file holds the plain name, so session 1's Y got "(2)".
    assert first == sorted(raw | {Y_REF, f"{Y_REF} (2)", X_MATCHED}), first
    auto1 = [s for s in window.spectra
             if os.path.basename(s.path) in (f"{Y_REF} (2)", X_MATCHED)]

    # Session 2 of the same run, the same channels: Next past step 2.
    _drive(monkeypatch, Script(GainMatchDialog=[find_pairs],
                               TimeWindowDialog=[cancel]))
    wait_flow(window._open_listmode_operation(open_path=na22))
    second = sorted(_spectra(window))
    # Replaced, not added: no "(3)" for Y, no "(2)" for X.
    assert second == first, second
    assert not any(s in window.spectra for s in auto1)          # new objects
    # The user's file and step 2's raw singles are untouched.
    assert user in window.spectra and user.path == str(user_file)
    np.testing.assert_array_equal(user.data[:50], np.full(50, 7))
    assert raw <= set(_spectra(window))
    assert not [m for m in no_popups if m[0] in ("warning", "critical")], no_popups
    window.close()


def test_second_two_file_sort_replaces_the_summed_singles(
        qapp, monkeypatch, na22, na22_copy, tmp_path, no_popups):
    window = MainWindow()
    out = tmp_path / "out"
    out.mkdir()

    def sort_and_finish(d):
        d.folder_edit.setText(str(out))
        d.mtx_check.setChecked(False)
        nxt(d)                                           # Sort and Save
        assert d.next_button.text() == "Finish", d.summary_label.text()
        nxt(d)                                           # Finish

    y_sum = f"{RUN}_CH0_singles_gain_reference_2_files_summed.txt"
    x_sum = f"{RUN}_CH1_singles_gain-matched_to_CH0_2_files_summed.txt"
    for _ in range(2):
        _drive(monkeypatch, Script(GainMatchDialog=[find_pairs],
                                   ListModeOutputDialog=[sort_and_finish]))
        wait_flow(window._open_listmode_operation(open_paths=[na22, na22_copy]))
        assert sorted(_spectra(window)) == sorted([Y_REF, X_MATCHED, y_sum, x_sum]), \
            sorted(_spectra(window))
    # Control: a one-file session of the first run replaces its step-3
    # singles but not the two-file sums (another tail, another tag).
    _drive(monkeypatch, Script(GainMatchDialog=[find_pairs], TimeWindowDialog=[cancel]))
    wait_flow(window._open_listmode_operation(open_path=na22))
    assert sorted(_spectra(window)) == sorted([Y_REF, X_MATCHED, y_sum, x_sum])
    assert not [m for m in no_popups if m[0] in ("warning", "critical")], no_popups
    window.close()
