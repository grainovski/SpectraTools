"""Gain-shift tracking of a several-file sort (7.0.2).

The core (gain_shift) is checked against singles whose drift is known:
a later file made from the first one's lines moved by a known gain and
offset in each detector must come back with that map, a file identical
to the first with the identity, and a file without the lines must fail
rather than be fitted. A sort of two synthetic runs whose coincidence
lines sit at different channels then shows the correction where it
matters -- both files' coincidences land on one matrix cell -- with the
untracked sort as the control that must NOT put them together.
"""

from types import SimpleNamespace

import numpy as np
import pytest

import gain_match as G
import gain_match_dialog as D
import gain_shift as S
import listmode_io
import listmode_operation
from listmode_output_dialog import OutputChoice, sort_and_write
from listmode_session import InputFile, ListModeSession
from listmode_sort import sort_matrix, window_weight
from synthetic_sdata import coincidence_events, write_sdata
from test_gain_match_dialog import _spectrum
from flows import settle, wait_flow

NCHAN = 16384
#: The first file: CH0 = P(CH1) with this map; lines across the range.
TRUTH = [-20.0, 0.95]
C0 = [1600.0, 2700.0, 4300.0, 6400.0, 9100.0]
AREAS = [30000.0, 60000.0, 25000.0, 30000.0, 20000.0]


def _file_singles(c0, c1, seed):
    rng = np.random.default_rng(seed)
    f0 = 50.0 * np.sqrt(np.asarray(c0) / 2700.0)
    return {0: _spectrum(c0, f0, AREAS, rng), 1: _spectrum(c1, f0 / 0.95, AREAS, rng)}


def _ch1_of(c0):
    return (np.asarray(c0) - TRUTH[0]) / TRUTH[1]


@pytest.fixture(scope="module")
def first():
    """(singles, gain) of the first file."""
    singles = _file_singles(C0, _ch1_of(C0), seed=3)
    gain = G.gain_match(singles[1], singles[0], order=1)
    return singles, gain


#: A later file's drift: its channel = (reference - a) / b, so the map
#: back is reference = a + b * channel.
D0_TRUTH = (12.0, 0.994)
D1_TRUTH = (-25.0, 1.011)


def _drifted(seed=4):
    c0 = (np.asarray(C0) - D0_TRUTH[0]) / D0_TRUTH[1]
    c1 = (_ch1_of(C0) - D1_TRUTH[0]) / D1_TRUTH[1]
    return _file_singles(c0, c1, seed)


# ---------------------------------------------------------------- core


def test_a_known_drift_is_measured_in_both_detectors(first):
    _singles, gain = first
    shift = S.measure_file("later.root", _drifted(), gain, nchan=NCHAN, cutoff=300)
    assert shift.ok and shift.use and shift.applied
    for axis, truth in ((shift.y, D0_TRUTH), (shift.x, D1_TRUTH)):
        a, b = axis.shift.coefficients
        assert b == pytest.approx(truth[1], abs=1e-3)
        # the map is right where it matters, at the lines
        for p in axis.pairs:
            assert axis.shift.map(p.ch1) == pytest.approx(truth[0] + truth[1] * p.ch1, abs=1.0)
        assert len(axis.shifts_at_lines()) == len(C0)
    # the largest moved line of CH0 is the top one: 9100 - (9100-12)/0.994
    assert shift.y.largest_shift() == pytest.approx(
        abs(9100 - (9100 - 12) / 0.994), abs=1.0)


def test_a_file_like_the_first_gets_the_identity(first):
    singles, gain = first
    again = _file_singles(C0, _ch1_of(C0), seed=99)   # same lines, new noise
    shift = S.measure_file("same.root", again, gain, nchan=NCHAN, cutoff=300)
    assert shift.ok
    # centroid errors here are 0.13-0.36 channels per file, so a pair
    # of files differs by up to ~0.5 at one sigma: 1.5 is ~3 sigma
    for axis in (shift.x, shift.y):
        assert all(abs(d) < 1.5 for _c, d in axis.shifts_at_lines())
        assert axis.shift.coefficients[1] == pytest.approx(1.0, abs=3e-4)


def test_a_file_without_the_lines_fails_and_is_not_used(first):
    _singles, gain = first
    rng = np.random.default_rng(1)
    flat = {0: rng.poisson(20.0, NCHAN), 1: rng.poisson(20.0, NCHAN)}
    shift = S.measure_file("flat.root", flat, gain, nchan=NCHAN, cutoff=300)
    assert not shift.ok
    assert not shift.use and not shift.applied
    assert shift.status().startswith("Failed")


def test_the_reference_key_follows_the_included_pairs(first):
    _singles, gain = first
    key = S.reference_key(gain)
    assert len(key) == len(C0)
    gain.pairs[0].included = False
    try:
        assert S.reference_key(gain) != key
        assert len(S.reference_peaks(gain, "y")) == len(C0) - 1
    finally:
        gain.pairs[0].included = True


def _other_source_singles():
    """(CH1, CH0) of a calibration run whose lines are absent from the
    data files."""
    c0 = [2000.0, 5000.0, 8000.0]
    rng = np.random.default_rng(7)
    f0 = 50.0 * np.sqrt(np.asarray(c0) / 2700.0)
    areas = AREAS[:len(c0)]
    ch0 = _spectrum(c0, f0, areas, rng)
    ch1 = _spectrum(_ch1_of(c0), f0 / 0.95, areas, rng)
    return ch1, ch0


def _other_source_gain():
    """A gain match whose lines are absent from the data files."""
    ch1, ch0 = _other_source_singles()
    return G.gain_match(ch1, ch0, order=1)


def test_first_file_reference_tracks_without_the_gain_lines(first):
    singles, _gain = first
    gain = _other_source_gain()
    later = _drifted()
    bug = S.measure_file("later.root", later, gain, nchan=NCHAN, cutoff=300)
    assert not bug.ok
    ref = S.first_file_reference("first.root", singles, gain, nchan=NCHAN, cutoff=300)
    shift = S.measure_file("later.root", later, gain, nchan=NCHAN, cutoff=300,
                           reference=ref)
    assert shift.ok and shift.key == ref.key
    for axis, truth in ((shift.y, D0_TRUTH), (shift.x, D1_TRUTH)):
        a, b = axis.shift.coefficients
        assert b == pytest.approx(truth[1], abs=1e-3)
        for p in axis.pairs:
            assert axis.shift.map(p.ch1) == pytest.approx(truth[0] + truth[1] * p.ch1, abs=1.0)


def test_first_file_key_differs_from_pairs_key(first):
    _singles, gain = first
    keys = [S.reference_key(gain),
            S.reference_key(gain, S.FIRST_FILE, "a.root"),
            S.reference_key(gain, S.FIRST_FILE, "b.root")]
    assert len(set(keys)) == 3


def test_first_file_key_follows_sensitivity_and_cutoff(first):
    singles, gain = first
    base = S.first_file_reference("a.root", singles, gain, nchan=NCHAN, cutoff=300)
    other_s = S.first_file_reference("a.root", singles, gain, nchan=NCHAN, cutoff=300,
                                     sensitivity=base.key[2] + 1.0)
    other_c = S.first_file_reference("a.root", singles, gain, nchan=NCHAN, cutoff=400)
    assert len({base.key, other_s.key, other_c.key}) == 3


def test_first_file_reference_with_too_few_peaks_says_how_many(first):
    _singles, gain = first
    rng = np.random.default_rng(1)
    flat = {0: rng.poisson(20.0, NCHAN), 1: rng.poisson(20.0, NCHAN)}
    with pytest.raises(S.GainShiftError, match=r"\d+ peak|peak\(s\)|\d"):
        S.first_file_reference("a.root", flat, gain, nchan=NCHAN, cutoff=300)
    one = {0: _file_singles(C0[:1], _ch1_of(C0[:1]), 3)[0], 1: flat[1]}
    with pytest.raises(S.GainShiftError, match="only 1 peak"):
        S.first_file_reference("a.root", one, gain, nchan=NCHAN, cutoff=300)


def test_first_file_reference_needs_singles(first):
    _singles, gain = first
    with pytest.raises(S.GainShiftError, match="not sorted"):
        S.first_file_reference("a.root", None, gain, nchan=NCHAN)


def test_composed_x_map_is_p_of_d():
    gain = G.GainMatch([1.5, 0.93, 2e-6])
    d = G.GainMatch([-4.0, 1.002])
    composed = S.composed_x_map(gain, d)
    x = np.array([0.0, 1000.0, 9000.0])
    assert composed.order == 2
    assert composed.map(x) == pytest.approx(gain.map(d.map(x)))


def test_sort_matrix_maps_y_too():
    ex = np.array([10, 20, 30])
    ey = np.array([100, 200, 300])
    out = sort_matrix(ex, ey, shape=(400, 50), y_map=lambda e: np.asarray(e) + 5)
    rows = out.matrix.index // 50
    assert sorted(rows.tolist()) == [105, 205, 305]
    off = sort_matrix(ex, ey, shape=(400, 50), y_map=lambda e: np.asarray(e) + 150)
    assert off.dropped == 1                       # 450 is off the matrix


def test_corrected_singles_move_the_lines_and_keep_the_counts(first):
    singles, gain = first
    drifted = _drifted()
    shift = S.measure_file("later.root", drifted, gain, nchan=NCHAN, cutoff=300)
    out = S.corrected_singles(drifted, shift, 1, 0, NCHAN, seed=7)
    for ch in (0, 1):
        assert out[ch].sum() + out.overflow[ch] == drifted[ch].sum()
    # CH0's strongest line (FWHM 50) comes back to where the first file
    # had it: mean over +-1.5 FWHM above a straight line through the
    # window's ends, the same on both spectra
    window = slice(2625, 2776)
    x = np.arange(NCHAN)[window]

    def centre(counts):
        y = counts[window].astype(float)
        base = np.linspace(y[:5].mean(), y[-5:].mean(), y.size)
        return np.average(x, weights=np.clip(y - base, 0, None))
    assert centre(out[0]) == pytest.approx(centre(singles[0]), abs=1.0)
    # control: uncorrected the line sits at (2700 - 12)/0.994 = 2704.2
    assert centre(drifted[0]) - centre(singles[0]) > 3.0


# ---------------------------------------------------------------- session


def test_tracked_shift_rules(first):
    _singles, gain = first
    s = ListModeSession(gain=gain)
    assert s.tracked_shift("x.root") is None            # tracking off
    s.track_gain_shift = True
    with pytest.raises(S.GainShiftError):
        s.tracked_shift("x.root")                       # not measured
    shift = S.measure_file("x.root", _drifted(), gain, nchan=NCHAN, cutoff=300)
    s.gain_shifts["x.root"] = shift
    assert s.tracked_shift("x.root") is shift
    shift.use = False
    assert s.tracked_shift("x.root") is None            # user's choice
    s.gain_skipped = True
    assert s.tracked_shift("never.root") is None        # nothing to track against
    s.gain_skipped = False
    s.invalidate_from(1)
    assert s.gain_shifts == {} and s.shift_singles == {}


# ---------------------------------------------------------------- dialogs


def _fake_file(path):
    return InputFile(SimpleNamespace(path=path, n_entries=0), None)


@pytest.fixture
def tracked_dialog(qapp, first):
    singles, _gain = first
    s = ListModeSession(singles=singles)
    s.more_files = [_fake_file("b.root"), _fake_file("c.root")]
    # cached singles: the shift dialog then needs no list-mode file
    s.shift_singles = {"b.root": _drifted(), "c.root": _file_singles(C0, _ch1_of(C0), 5)}
    dlg = D.GainMatchDialog(s)
    assert wait_flow(dlg.find_and_pair()), dlg.status.text()
    dlg._set_order(1)
    dlg.refit()
    return dlg


def test_step3_shows_the_tracking_box_only_with_later_files(qapp, first, tracked_dialog):
    assert not tracked_dialog.shift_box.isHidden()
    one = D.GainMatchDialog(ListModeSession(singles=first[0]))
    assert one.shift_box.isHidden()


def test_tracking_on_without_measurements_blocks_next(tracked_dialog):
    dlg = tracked_dialog
    dlg.track_check.setChecked(True)
    problem = dlg.apply_to_session()
    assert problem and "not been measured" in problem
    dlg.track_check.setChecked(False)
    assert dlg.apply_to_session() is None
    assert dlg.session.track_gain_shift is False


def test_measure_review_use_and_remove(tracked_dialog):
    dlg = tracked_dialog
    dlg.track_check.setChecked(True)
    review = wait_flow(dlg.open_shift_dialog(exec_=False))
    s = dlg.session
    assert set(s.gain_shifts) == {"b.root", "c.root"}
    assert all(sh.ok for sh in s.gain_shifts.values())
    assert review.table.rowCount() == 2
    assert "Corrected" in review.table.item(0, 6).text()
    assert dlg.apply_to_session() is None and s.track_gain_shift
    # untick file b: it is sorted uncorrected
    review.set_use(0, False)
    assert s.gain_shifts["b.root"].use is False
    assert s.tracked_shift("b.root") is None
    # remove file c from the sort altogether
    assert review.remove_file(1)
    assert [f.path for f in s.more_files] == ["b.root"]
    dlg._after_shift_dialog()
    assert "Later files (1)" in dlg.shift_box.title()
    # a changed gain match makes the measurements stale
    dlg.set_included(0, False)
    assert dlg.unmeasured_files() == ["b.root"]
    assert "not been measured" in dlg.apply_to_session()


def test_the_measure_button_opens_the_review_window(tracked_dialog, monkeypatch):
    """7.0.3: the BUTTON, not the method. clicked(bool) used to pass
    checked=False into open_shift_dialog's exec_, so a real click
    measured nothing visible and never showed the window (user: "nothing
    happens after pressing Measure and review")."""
    import gain_shift_dialog
    shown = []
    monkeypatch.setattr(gain_shift_dialog.GainShiftDialog, "exec",
                        lambda self: shown.append(self) or 0)
    dlg = tracked_dialog
    dlg.track_check.setChecked(True)
    assert dlg.measure_shift_button.isEnabled()
    dlg.measure_shift_button.click()
    settle()
    assert len(shown) == 1, "the review window was not opened"
    assert set(dlg.session.gain_shifts) == {"b.root", "c.root"}
    assert dlg.unmeasured_files() == []
    assert "not measured" not in dlg.shift_status.text()


# ------------------------------------------- calibration run (7.4.1)


@pytest.fixture
def calibration_dialog(tracked_dialog):
    """tracked_dialog with its gain match made from a calibration run of
    another source: none of its lines is in the data files."""
    dlg = tracked_dialog
    ch1, ch0 = _other_source_singles()
    dlg._set_calibration(ch1, ch0, "cal run")
    assert wait_flow(dlg.find_and_pair()), dlg.status.text()
    dlg._set_order(1)
    dlg.refit()
    settle()            # the re-anchoring to file 1 (7.4.1) runs on a worker
    assert dlg.gain is not None
    assert dlg.shift_reference_mode() == S.FIRST_FILE
    return dlg


def _checkable(review, row):
    return bool(review.table.item(row, 0).flags() & D.Qt.ItemFlag.ItemIsUserCheckable)


def test_calibration_run_tracking_measures_against_file_1(calibration_dialog):
    """The user's report (7.4.1): Eu-152 calibration run, Co-60 data --
    every later file failed ("no straight line pairs ...") and its Use
    box could not be ticked."""
    dlg = calibration_dialog
    dlg.track_check.setChecked(True)
    review = wait_flow(dlg.open_shift_dialog(exec_=False))
    s = dlg.session
    assert set(s.gain_shifts) == {"b.root", "c.root"}
    for row, path in enumerate(("b.root", "c.root")):
        shift = s.gain_shifts[path]
        assert shift.ok, shift.status()
        assert shift.key == s.shift_key(dlg.gain)
        assert _checkable(review, row)
    a, b = s.gain_shifts["b.root"].y.shift.coefficients
    assert b == pytest.approx(D0_TRUTH[1], abs=1e-3)
    assert dlg.unmeasured_files() == []
    assert dlg.apply_to_session() is None
    assert s.shift_reference == S.FIRST_FILE
    assert s.tracked_shift("b.root") is s.gain_shifts["b.root"]
    # control: against the calibration run's pairs the same file fails
    bug = S.measure_file("b.root", s.shift_singles["b.root"], dlg.gain, nchan=NCHAN,
                         cutoff=float(dlg.cutoff.value()))
    assert not bug.ok


def test_switching_peak_source_marks_shifts_stale(calibration_dialog):
    dlg = calibration_dialog
    dlg.this_run_radio.setChecked(True)
    settle()
    assert dlg.shift_reference_mode() == S.GAIN_PAIRS
    dlg.track_check.setChecked(True)
    wait_flow(dlg.open_shift_dialog(exec_=False))
    assert dlg.unmeasured_files() == []
    dlg.calibration_radio.setChecked(True)
    settle()            # re-anchored again
    assert dlg.unmeasured_files() == ["b.root", "c.root"]
    assert "not measured" in dlg.shift_status.text()
    problem = dlg.apply_to_session()
    assert problem and "not been measured" in problem
    # the session's own check agrees: a sort would refuse these files
    with pytest.raises(S.GainShiftError):
        dlg.session.tracked_shift("b.root")


def test_first_file_key_changes_with_sensitivity_in_calibration_mode(calibration_dialog):
    dlg = calibration_dialog
    dlg.track_check.setChecked(True)
    wait_flow(dlg.open_shift_dialog(exec_=False))
    assert dlg.unmeasured_files() == []
    dlg.sensitivity.setValue(dlg.sensitivity.value() + 1.0)
    assert dlg.unmeasured_files() == ["b.root", "c.root"]


def test_first_file_key_follows_the_gain_straight_line_part(first, calibration_dialog):
    """X peaks are kept above the cutoff carried through the gain's
    straight-line part: another gain (new calibration run, refit,
    re-anchor) must make the measurements stale."""
    _singles, gain = first
    other = G.GainMatch([gain.coefficients[0] + 40.0, gain.coefficients[1] * 1.02])
    args = (S.FIRST_FILE, "a.root", 4.0, 300.0)
    assert S.reference_key(gain, *args) != S.reference_key(other, *args)
    dlg = calibration_dialog
    dlg.track_check.setChecked(True)
    wait_flow(dlg.open_shift_dialog(exec_=False))
    assert dlg.unmeasured_files() == []
    coeffs = list(dlg.gain.coefficients)
    dlg.gain = G.GainMatch([coeffs[0] + 40.0, coeffs[1] * 1.02])
    assert dlg.unmeasured_files() == ["b.root", "c.root"]


def test_review_placeholder_follows_the_mode(calibration_dialog):
    import gain_shift_dialog
    dlg = calibration_dialog
    review = gain_shift_dialog.GainShiftDialog(dlg)
    assert "file 1" in review.table.item(0, 6).text()
    dlg.this_run_radio.setChecked(True)
    review = gain_shift_dialog.GainShiftDialog(dlg)
    assert review.table.item(0, 6).text() == "Not measured against this gain match"


def test_texts_name_file_1_as_reference_in_calibration_mode(calibration_dialog):
    import gain_shift_dialog
    dlg = calibration_dialog
    tip = dlg.track_check.toolTip()
    assert "file 1" in tip and "calibration run" in tip
    review = gain_shift_dialog.GainShiftDialog(dlg)
    intro = review.intro.text()
    assert "file 1" in intro and "calibration run" in intro
    dlg.this_run_radio.setChecked(True)
    assert "calibration run" not in dlg.track_check.toolTip()
    assert "calibration run" not in gain_shift_dialog.GainShiftDialog(dlg).intro.text()


def test_calibration_mode_without_file_1_singles_says_so(calibration_dialog):
    dlg = calibration_dialog
    dlg.session.singles = None
    dlg.track_check.setChecked(True)
    review = wait_flow(dlg.open_shift_dialog(exec_=False))
    assert "not sorted" in review.status.text()
    assert dlg.unmeasured_files() == ["b.root", "c.root"]


def test_session_shift_key_in_pairs_mode_is_the_legacy_key(first):
    _singles, gain = first
    s = ListModeSession(gain=gain, path="a.root")
    assert s.shift_reference == S.GAIN_PAIRS
    assert s.shift_key() == S.reference_key(gain)
    s.shift_reference = S.FIRST_FILE
    s.shift_sensitivity, s.shift_cutoff = 4.0, 300.0
    assert s.shift_key() == S.reference_key(gain, S.FIRST_FILE, "a.root", 4.0, 300.0)
    assert s.shift_key()[4] == pytest.approx(G.x_cutoff(gain, 300.0), abs=1e-6)


# ------------------------------------- Back to step 3 (7.4.1 final review)


def _back_visit(dlg):
    """Next from step 3, then Back to it: listmode_operation shows a fresh
    dialog on the session and loads it again (_show_step)."""
    problem = dlg.apply_to_session()
    assert problem is None, problem
    again = D.GainMatchDialog(dlg.session)
    again.load_from_session()
    settle()
    return again


def test_back_keeps_the_calibration_run_and_its_shifts(calibration_dialog):
    """The calibration run, the anchor box, the sensitivity and the
    cutoff survive Back: the re-anchored map is not redone, the shifts
    measured against file 1 stay current and Next is accepted. Before the
    fix the fresh dialog fell back to This run, the reference to the
    calibration run's pairs, and every shift went stale."""
    dlg = calibration_dialog
    dlg.sensitivity.setValue(dlg.sensitivity.value() + 1.0)   # not the defaults
    dlg.cutoff.setValue(dlg.cutoff.value() + 50)
    settle()
    assert dlg.gain is not None and dlg.gain.anchor is not None, dlg.status.text()
    dlg.track_check.setChecked(True)
    wait_flow(dlg.open_shift_dialog(exec_=False))
    assert dlg.unmeasured_files() == []
    gain = dlg.gain
    again = _back_visit(dlg)
    assert again.calibration_radio.isChecked() and again.calibration_radio.isEnabled()
    assert not again.this_run_radio.isChecked()
    assert again.anchor_check.isChecked() and not again.anchor_check.isHidden()
    assert again.gain is gain and not again._anchor_pending   # not re-anchored
    assert again.sensitivity.value() == dlg.sensitivity.value()
    assert again.cutoff.value() == dlg.cutoff.value()
    assert "cal run" in again.peak_source_label.text()
    assert again.calibration_gain is not None and again.calibration_gain.anchor is None
    assert again.shift_reference_mode() == S.FIRST_FILE
    assert again.unmeasured_files() == []
    assert again.apply_to_session() is None
    assert again.session.gain is gain


def test_a_change_after_back_re_anchors(calibration_dialog):
    """A cutoff change on the Back visit refits the calibration run's
    pairs and re-anchors the fit -- it does not drop the anchor."""
    dlg = calibration_dialog
    assert dlg.gain.anchor is not None
    again = _back_visit(dlg)
    old = again.gain
    again.cutoff.setValue(again.cutoff.value() + 50)
    settle()
    assert again.gain is not None and again.gain is not old
    assert again.gain.anchor is not None, again.status.text()
    assert again.shift_reference_mode() == S.FIRST_FILE


def test_back_keeps_an_unticked_anchor_box(calibration_dialog):
    dlg = calibration_dialog
    dlg.anchor_check.setChecked(False)
    settle()
    assert dlg.gain.anchor is None
    again = _back_visit(dlg)
    assert again.calibration_radio.isChecked()
    assert not again.anchor_check.isChecked()
    assert again.gain.anchor is None and not again._anchor_pending
    assert again.shift_reference_mode() == S.FIRST_FILE
    assert "chosen before was not re-anchored" not in again.summary.text()


def test_back_after_this_run_forgets_the_calibration_run(calibration_dialog):
    dlg = calibration_dialog
    assert dlg.apply_to_session() is None
    assert dlg.session.calibration_spectra is not None
    dlg.this_run_radio.setChecked(True)
    settle()
    assert dlg.session.calibration_spectra is not None   # kept until Next
    again = _back_visit(dlg)
    assert dlg.session.calibration_spectra is None
    assert again.this_run_radio.isChecked() and again._calibration is None
    assert again.gain.anchor is None
    assert again.shift_reference_mode() == S.GAIN_PAIRS


def test_an_anchored_map_is_measured_against_file_1(calibration_dialog):
    """Backstop: a re-anchored map's pairs are the calibration run's
    lines, so it is measured against file 1 even with This run shown."""
    dlg = calibration_dialog
    assert dlg.gain.anchor is not None
    s = dlg.session
    assert dlg.apply_to_session() is None
    s.calibration_spectra = None
    again = D.GainMatchDialog(s)
    again.load_from_session()
    assert again.this_run_radio.isChecked()
    assert again.gain is s.gain and again.gain.anchor is not None
    assert again.shift_reference_mode() == S.FIRST_FILE


def test_skip_disables_the_anchor_box(calibration_dialog):
    dlg = calibration_dialog
    assert dlg.anchor_check.isEnabled()
    dlg.skip_check.setChecked(True)
    assert not dlg.anchor_check.isEnabled()
    dlg.skip_check.setChecked(False)
    assert dlg.anchor_check.isEnabled()


# ---------------------------------------------------------- large windows


def _click(window, axes, x, y, button=1):
    """A real button-press event at data point (x, y) of `axes`."""
    from matplotlib.backend_bases import MouseEvent
    window.canvas.draw()
    px, py = axes.transData.transform((x, y))
    event = MouseEvent("button_press_event", window.canvas, px, py, button=button)
    window.canvas.callbacks.process("button_press_event", event)


def test_spectra_window_marks_every_pair_and_a_click_toggles_it(tracked_dialog):
    dlg = tracked_dialog
    win = dlg.show_spectra_window()
    xs, ys, rows = win._markers[win.y_axes]
    assert rows == list(range(len(dlg.pairs)))
    assert xs == pytest.approx([p.ch0 for p in dlg.pairs])
    before = list(dlg.gain.coefficients)
    _click(win, win.y_axes, xs[2], ys[2])
    assert dlg.pairs[2].included is False and not dlg.is_included(2)
    assert dlg.gain.coefficients != before            # refitted
    # the click on the CH1 spectrum of the same pair puts it back
    x1, y1, _r = win._markers[win.x_axes]
    _click(win, win.x_axes, x1[2], y1[2])
    assert dlg.pairs[2].included is True
    assert dlg.gain.coefficients == pytest.approx(before)
    # a click far from every peak changes nothing
    _click(win, win.y_axes, 15000, 1.0)
    assert all(p.included for p in dlg.pairs)


def test_fit_window_click_excludes_and_table_tick_redraws_it(tracked_dialog):
    dlg = tracked_dialog
    win = dlg.show_fit_window()
    xs, ys, rows = win._markers[win.residual_axes]
    assert len(rows) == len(dlg.pairs)
    _click(win, win.residual_axes, xs[0], ys[0])
    assert dlg.pairs[0].included is False
    assert dlg.summary.text() in win.summary.text()
    # a tick in the table reaches the open window
    dlg.set_included(0, True)
    _xs, new_ys, _rows = win._markers[win.residual_axes]
    assert new_ys == pytest.approx(dlg.gain.residuals)


def test_a_click_in_zoom_mode_does_not_toggle(tracked_dialog):
    dlg = tracked_dialog
    win = dlg.show_fit_window()
    win.toolbar.zoom()                                # zoom mode on
    xs, ys, _rows = win._markers[win.map_axes]
    _click(win, win.map_axes, xs[1], ys[1])
    assert dlg.pairs[1].included is True
    win.toolbar.zoom()                                # off again
    _click(win, win.map_axes, xs[1], ys[1])
    assert dlg.pairs[1].included is False


# ---------------------------------------------------------------- the sort


def _run(tmp_path, name, seed, **kw):
    folder = tmp_path / name / "UNFILTERED"
    folder.mkdir(parents=True, exist_ok=True)
    ch, ts, e, fl = coincidence_events(seed=seed, **kw)
    return write_sdata(str(folder / f"SData_{name}.root"), ch, ts, e, fl, chunks=2)


@pytest.mark.parametrize("track", [True, False])
def test_tracked_files_land_on_one_cell(tmp_path, track):
    """File A's coincidence is at (CH1 3000, CH0 2000), file B's at
    (3300, 2100): B drifted. With B's measured correction both land on
    one cell; untracked (the control) they do not."""
    G_, MAX = 10_000, 2_000_000
    prompt, randoms = (-G_, G_), [(-MAX, -500_000), (500_000, MAX)]
    a = _run(tmp_path, "Run_A", 5)
    b = _run(tmp_path, "Run_B", 6, start_tick=4_000_000, e0=2100, e1=3300)
    lms = [listmode_io.open_listmode(p) for p in (a, b)]
    s = ListModeSession(path=str(a), listmode=lms[0], max_dt_ps=MAX, nchan=NCHAN)
    s.exclude_flags = listmode_io.default_excluded_flags(lms[0].flag_counts)
    s.more_files = [InputFile(lms[1], None)]
    s.singles, s.pairs = listmode_operation.sort_singles_and_pairs(s)
    s.gain = G.GainMatch([1.5, 0.93], nchan=NCHAN,
                         pairs=[G.GainPair(3000.0, 0.1, 2000.0, 0.1)])
    s.prompt_window, s.random_windows = prompt, list(randoms)
    s.weight, s.n_prompt_bins, s.n_random_bins = window_weight(prompt, randoms, G_, MAX)
    s.track_gain_shift = track
    if track:
        s.gain_shifts[str(b)] = S.FileShift(
            path=str(b),
            x=S.AxisShift(shift=G.GainMatch([0.0, 3000.0 / 3300.0])),
            y=S.AxisShift(shift=G.GainMatch([0.0, 2000.0 / 2100.0])),
            key=S.reference_key(s.gain))
    out = sort_and_write(s, OutputChoice(tmp_path / "out", "t", write_mtx=False,
                                         write_sparse=False))
    P = out.prompt.matrix
    cols, rows = P.index % NCHAN, P.index // NCHAN
    x_a = 1.5 + 0.93 * 3000.0                    # 2791.5: cells 2791 / 2792
    near_a = (np.abs(cols - x_a) <= 1.0) & (rows == 2000)
    in_a = int(P.values[near_a].sum())
    if track:
        assert in_a >= 2 * 1500 * 0.95           # both files' coincidences
        assert out.per_file[1]["gain_shift"]["applied"] is True
        assert out.meta["gain_shift_tracking"] is True
    else:
        assert in_a <= 1500 * 1.05               # only file A's
        assert "gain_shift" not in out.per_file[1]


def test_sort_refuses_a_tracked_file_that_was_not_measured(tmp_path):
    a = _run(tmp_path, "Run_A", 5)
    b = _run(tmp_path, "Run_B", 6, start_tick=4_000_000)
    lms = [listmode_io.open_listmode(p) for p in (a, b)]
    s = ListModeSession(path=str(a), listmode=lms[0], max_dt_ps=2_000_000, nchan=NCHAN)
    s.more_files = [InputFile(lms[1], None)]
    s.pairs = SimpleNamespace()
    s.prompt_window, s.random_windows, s.weight = (-1, 1), [(5, 6)], 1.0
    s.gain = G.GainMatch([0.0, 1.0])
    s.track_gain_shift = True
    with pytest.raises(S.GainShiftError):
        sort_and_write(s, OutputChoice(tmp_path, "t", write_mtx=False, write_sparse=False))
