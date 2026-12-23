"""The list-mode and gain findings of the 7.5.0 audit."""

import os

import numpy as np
import pytest

import gain_match
import gain_shift
import listmode_io
import listmode_operation
import listmode_sort
from gain_match import GainPair
from listmode_session import InputFile, ListModeSession
from tests.synthetic_sdata import write_sdata

G = 10_000


# --------------------------------------------- the dt grid (listmode-2)

def _events(seed=1, n=20000, third=None, shift_ps=0):
    rng = np.random.default_rng(seed)
    t = rng.integers(1000, 2_000_000, n) * G
    ch = rng.integers(0, 2, n)
    t = t + np.where(ch == 1, shift_ps, 0)
    if third:
        t = np.concatenate([t, rng.integers(1000, 2_000_000 * G // third, n // 4) * third])
        ch = np.concatenate([ch, np.full(n // 4, 2)])
    order = np.argsort(t, kind="stable")
    return dict(channel=ch[order], timestamp=t[order], energy=np.full(t.size, 50))


def _sorted(path):
    s = ListModeSession(path=str(path), listmode=listmode_io.open_listmode(path),
                        nchan=1024, max_dt_ps=200 * G)
    s.singles, s.pairs = listmode_operation.sort_singles_and_pairs(s)
    return s


@pytest.mark.parametrize("case", [dict(third=1), dict(third=2000), dict(shift_ps=3000),
                                  dict(shift_ps=-4000), dict(third=2000, shift_ps=3000)])
def test_dt_bins_follow_the_sorted_detectors_only(tmp_path, case):
    plain = _sorted(write_sdata(tmp_path / "SData_a.root", **_events()))
    other = _sorted(write_sdata(tmp_path / "SData_b.root", **_events(**case)))
    assert other.listmode.granularity_ps < G          # what 7.4.7 binned at
    assert plain.granularity_ps == other.granularity_ps == G
    assert (other.pairs.dt % G == 0).all()
    np.testing.assert_array_equal(np.sort(plain.pairs.dt), np.sort(other.pairs.dt))
    windows = (-G, G), [(-150 * G, -50 * G), (50 * G, 150 * G)]
    w = [listmode_sort.window_weight(*windows, s.granularity_ps, s.max_dt_ps)[0]
         for s in (plain, other)]
    assert w[0] == w[1]


def test_a_detector_with_few_events_does_not_set_the_grid():
    lm = listmode_io.ListModeFile
    clocks = listmode_io._Clocks(1000)
    t = np.arange(1, 101, dtype=np.int64) * G
    ch = np.zeros(100, np.uint16)
    ch[:5] = 1
    clocks.add(listmode_io.EventChunk(ch, t, ch, ch), [0, 1])
    assert set(clocks.result()) == {0}


# ------------------------------------------------- info.txt (listmode-3, -4)

INFO = "Run ID = {}\nCH0@DT5780_1\nLive time = {}\n"


def _info(folder, name, live):
    (folder / f"{name}_info.txt").write_text(INFO.format(name, live))


def test_info_txt_of_another_run_is_never_taken(tmp_path):
    for name in ("AAA", "BBB"):
        (tmp_path / f"{name}_info.txt").write_text("x")
    found = lambda n: listmode_io._find_info(tmp_path / n)
    for n in ("SData_BBB.root", "SData_BBB_1.root", "SData_CCC.root"):
        (tmp_path / n).write_bytes(b"")
    assert found("SData_BBB.root").name == "BBB_info.txt"
    assert found("SData_BBB_1.root").name == "BBB_info.txt"
    (tmp_path / "SData_BBB_261220.root").write_bytes(b"")
    assert found("SData_BBB_261220.root") is None       # a date, not a subrun
    assert found("SData_CCC.root") is None
    # A renamed file in a run's own stream folder still finds the one info.
    stream = tmp_path / "run" / "UNFILTERED"
    stream.mkdir(parents=True)
    (tmp_path / "run" / "Na22_x_info.txt").write_text("x")
    assert listmode_io._find_info(stream / "SData_other.root").name == "Na22_x_info.txt"


def test_subruns_share_one_live_time():
    from pathlib import Path
    from types import SimpleNamespace
    from listmode_input_dialog import _live_totals
    ch = SimpleNamespace(live_time_s=3600.0)
    run = lambda p: SimpleNamespace(channels={0: ch}, path=Path(p))
    one = _live_totals([InputFile(None, run("a")) for _ in range(3)])
    two = _live_totals([InputFile(None, run("a")), InputFile(None, run("b"))])
    assert "3,600" in one.replace("1:00:00", "3,600") and one != two


def test_two_boards_in_info_txt_are_both_kept(tmp_path):
    text = "CH0@BOARD_A\nCH1@BOARD_A\nCH0@BOARD_B\n"
    info = listmode_io._parse_info(text, tmp_path / "r_info.txt")
    assert {c: i.board for c, i in info.channels.items()} == {
        0: "BOARD_A", 1: "BOARD_A", 256: "BOARD_B"}


# ---------------------------------------------------- stale sorts (listmode-5)

def test_a_file_replaced_on_disk_is_sorted_again(tmp_path):
    p = write_sdata(tmp_path / "SData_a.root", **_events(n=2000))
    a = _sorted(p)
    key = listmode_operation.input_key(a)
    assert listmode_operation.input_key(_sorted(p)) == key
    write_sdata(p, **_events(n=3000))
    assert listmode_operation.input_key(_sorted(p)) != key


# ------------------------------------------------------- gain-1, -2, -5

def _spectrum(lines, nchan=8192, fwhm=8.0, area=20000, seed=0):
    x = np.arange(nchan)
    y = np.full(nchan, 3.0)
    for c, k in lines:
        s = fwhm / 2.3548
        y += area * k * np.exp(-0.5 * ((x - c) / s) ** 2) / (s * np.sqrt(2 * np.pi))
    return np.random.default_rng(seed).poisson(y)


def test_an_impossible_drift_is_refused():
    reference = gain_match.find_peaks(_spectrum([(2129, 1), (5310, 0.4)]))
    good = gain_shift.measure_axis(_spectrum([(2129 * 1.01, 1), (5310 * 1.01, .4)], seed=1),
                                   reference)
    assert good.ok
    bad = gain_shift.measure_axis(_spectrum([(726, 1), (2129, 0.8)], seed=2), reference)
    assert not bad.ok and "too large for a drift" in bad.reason


@pytest.mark.parametrize("slope,ok", [(0.79, False), (0.81, True), (1.24, True), (1.26, False)])
def test_drift_band_edges(slope, ok):
    line = gain_match.GainMatch([0.0, slope])
    assert (gain_match.not_a_drift(line) is None) == ok


def test_reanchoring_refuses_an_impossible_gain_change():
    gain = gain_match.GainMatch([0.0, 1.0], covariance=np.eye(2) * 1e-6, nchan=8192)
    ch1 = _spectrum([(2129, 1), (5310, 0.4)])
    anchored, why = gain_match.anchor_to_data(
        gain, ch1, _spectrum([(726, 1), (2129, 0.8)], seed=4), 5.0, 300, 8192)
    assert anchored is None and "too large for a drift" in why
    anchored, why = gain_match.anchor_to_data(
        gain, ch1, _spectrum([(2129 * 1.01, 1), (5310 * 1.01, 0.4)], seed=5), 5.0, 300, 8192)
    assert why is None


def _pair(x, y, err=0.2):
    return GainPair(ch1=x, ch0=y, ch1_err=err, ch0_err=err)


@pytest.mark.parametrize("bad", [float("nan"), 0.0])
def test_an_unknown_error_never_dominates(bad):
    base = [_pair(x, x) for x in (500.0, 2000.0, 6000.0, 9000.0)]
    normal = gain_match.fit_gain(base + [_pair(4000.0, 4002.0)], order=1)
    unknown = gain_match.fit_gain(base + [_pair(4000.0, 4002.0, bad)], order=1)
    np.testing.assert_allclose(unknown.coefficients, normal.coefficients, rtol=1e-9)
    none = gain_match.fit_gain([_pair(p.ch1, p.ch0, bad) for p in base], order=1)
    np.testing.assert_allclose(none.map(4000.0), 4000.0, atol=1e-6)


# ------------------------------------------------------------ gain-3, -4

def _dialog(tmp_path, name="B1.root"):
    from gain_match_dialog import GainMatchDialog
    s = ListModeSession(path=str(tmp_path / name), nchan=8192)
    s.singles = {0: _spectrum([(2129, 1), (5310, 0.4), (7000, .5)]),
                 1: _spectrum([(2200, 1), (5480, 0.4), (7224, .5)], seed=3)}
    return GainMatchDialog(s, None), s


def _done(flow):
    import time
    from PySide6.QtWidgets import QApplication
    end = time.monotonic() + 25
    while not flow.done:
        QApplication.processEvents()
        time.sleep(0.005)
        assert time.monotonic() < end


def test_tracking_reference_and_source_follow_the_pairs(qapp, tmp_path):
    dialog, s = _dialog(tmp_path)
    _done(dialog.find_and_pair())
    assert dialog.shift_reference_mode() == gain_shift.GAIN_PAIRS
    assert dialog.gain.source == "this run (B1.root)"
    saved = tmp_path / "g.json"
    dialog.gain.save(saved)

    other, s2 = _dialog(tmp_path, "B2.root")
    assert other.load_coefficients(str(saved))
    assert other.shift_reference_mode() == gain_shift.FIRST_FILE
    other.refit()                       # e.g. a tick changed
    assert other.gain.source == "this run (B1.root)"
    assert other.apply_to_session() is None and not s2.gain_pairs_found_here
    # Back to the step: still file 1's lines.
    from gain_match_dialog import GainMatchDialog
    again = GainMatchDialog(s2, None)
    again.load_from_session()
    assert again.shift_reference_mode() == gain_shift.FIRST_FILE
    _done(again.find_and_pair())
    assert again.shift_reference_mode() == gain_shift.GAIN_PAIRS
    assert again.gain.source == "this run (B2.root)"


def test_source_after_switching_back_from_a_calibration_run(qapp, tmp_path):
    dialog, s = _dialog(tmp_path)
    dialog._set_calibration(s.singles[1], s.singles[0], "calibration run A.root")
    dialog.this_run_radio.setChecked(True)
    _done(dialog.find_and_pair())
    assert dialog.gain.source == "this run (B1.root)"


