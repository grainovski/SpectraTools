"""The counting-rate panel of Sort List-Mode step 1 (7.3.0).

The per-second histogram open_listmode builds in its one pass is checked
against a direct count of the events (iter_events), the panel's rate
arithmetic and ratios against hand-computed numbers, and the real step-1
dialog -- opened the way the user does it, with File > Open in the main
window -- against the same direct count.
"""

from pathlib import Path

import numpy as np
import pytest

uproot = pytest.importorskip("uproot")

import listmode_io
from listmode_input_dialog import ListModeInputDialog
from listmode_io import (
    PS_PER_S, RateHistogram, kept_counts, open_listmode, rate_curves,
)
from listmode_rate_panel import (
    CANVAS_HEIGHT, channel_ratio, format_ratio, ratio_text, subrun_suffix,
)
from listmode_session import active_step
from main_window import MainWindow
from synthetic_sdata import write_sdata
from flows import settle, wait_until

ROOT = Path(__file__).resolve().parent.parent
FIXTURE = ROOT / "tests" / "fixtures" / "compass" / "SData_listmode_na22_30s.root"
NA22_RUN = ROOT / "Na22_261126_ANI_STEF_180" / "UNFILTERED" / "SData_Na22_261126_ANI_STEF.root"
CO60_SUBRUN = ROOT / "Co60_021226" / "UNFILTERED" / "SData_Co60_021226_1.root"


# ----------------------------------------------------------------------
# A direct count, independent of the histogram code
# ----------------------------------------------------------------------

def _events(path):
    chunks = list(listmode_io.iter_events(path))
    return (np.concatenate([c.channel for c in chunks]).astype(np.int64),
            np.concatenate([c.timestamp for c in chunks]),
            np.concatenate([c.flags for c in chunks]).astype(np.int64))


def _direct(events, exclude=(), bin_s=10):
    """(edges, {channel: rates}, {channel: kept events}) counted straight
    from the events: bins of bin_s s from floor(first timestamp), each
    divided by the part of it inside [first, last timestamp]."""
    ch, ts, fl = events
    keep = ~np.isin(fl, list(exclude))
    origin = int(ts.min()) // PS_PER_S
    idx = (ts - origin * PS_PER_S) // (bin_s * PS_PER_S)
    n = int(idx.max()) + 1
    edges = origin + bin_s * np.arange(n + 1, dtype=float)
    t0, t1 = ts.min() / PS_PER_S, ts.max() / PS_PER_S
    exposure = np.clip(np.minimum(edges[1:], t1) - np.maximum(edges[:-1], t0),
                       0, None)
    rates, kept = {}, {}
    for c in np.unique(ch).tolist():
        sel = keep & (ch == c)
        counts = np.bincount(idx[sel], minlength=n)
        rates[c] = counts / exposure
        kept[c] = int(sel.sum())
    return edges, rates, kept


def _ratio_line(a, b, label):
    r = a / b
    s = r * np.sqrt(1 / a + 1 / b)
    return f"CH1/CH0 = {r:.4f} ± {s:.4f} ({label})"


# ----------------------------------------------------------------------
# The histogram built by open_listmode
# ----------------------------------------------------------------------

def _check_histogram(rate, events):
    ch, ts, fl = events
    origin = int(ts.min()) // PS_PER_S
    assert rate.origin_s == origin
    assert rate.t_first_s == ts.min() / PS_PER_S
    assert rate.t_last_s == ts.max() / PS_PER_S
    assert rate.flag_values == tuple(np.unique(fl).tolist())
    assert rate.channels == tuple(np.unique(ch).tolist())
    sec = ts // PS_PER_S - origin
    n = int(sec.max()) + 1
    assert rate.counts.shape == (len(rate.flag_values), len(rate.channels), n)
    checked = 0
    for i, f in enumerate(rate.flag_values):
        for j, c in enumerate(rate.channels):
            sel = (fl == f) & (ch == c)
            np.testing.assert_array_equal(rate.counts[i, j],
                                          np.bincount(sec[sel], minlength=n))
            assert rate.totals[i, j] == sel.sum()
            checked += 1
    assert checked == len(rate.flag_values) * len(rate.channels) >= 4
    assert rate.counts.sum() == len(ts)


def test_histogram_equals_a_direct_count_on_the_fixture():
    lm = open_listmode(FIXTURE)
    events = _events(FIXTURE)
    _check_histogram(lm.rate, events)
    # Totals per channel are the description's own counts.
    assert kept_counts(lm.rate) == lm.events_per_channel
    assert lm.rate.counts.shape[2] == 30            # 0 .. 29.998 s
    assert set(lm.rate.flag_values) == {0, 0x800}


def test_histogram_is_the_same_in_small_chunks():
    """Chunks of 997 events: the per-chunk histograms are merged across
    chunk boundaries (the time axis grows at every chunk). They are also
    too sparse for the slice-per-second path (under 1000 events a
    second), which the single 32,594-event chunk takes: both paths agree."""
    whole = open_listmode(FIXTURE).rate
    small = open_listmode(FIXTURE, step_size=997).rate
    np.testing.assert_array_equal(small.counts, whole.counts)
    np.testing.assert_array_equal(small.totals, whole.totals)
    assert small[:5] == whole[:5]


def test_histogram_of_an_unsorted_file_with_a_late_flag_and_channel(tmp_path):
    """Time going backwards between chunks moves the origin back; a Flags
    value and a channel first seen in a later chunk are added."""
    rng = np.random.default_rng(7)
    n = 3000
    ts = rng.integers(5 * PS_PER_S, 9 * PS_PER_S, n) // 10_000 * 10_000
    ts[2000:] -= 4 * PS_PER_S                      # back to 1-5 s
    ch = rng.integers(0, 2, n)
    ch[2500:] = 3                                  # CH3 only at the end
    fl = np.zeros(n, dtype=np.int64)
    fl[1500:] = rng.choice([0, 0x800, 0x8000], n - 1500)
    path = write_sdata(str(tmp_path / "SData_shuffled.root"), ch, ts,
                       rng.integers(0, 16384, n), fl)
    lm = open_listmode(path, step_size=700)
    assert not lm.is_sorted
    _check_histogram(lm.rate, _events(path))
    assert lm.rate.channels == (0, 1, 3)
    assert lm.rate.origin_s == 1


def test_an_empty_file_has_no_rate(tmp_path):
    path = write_sdata(str(tmp_path / "SData_empty.root"), np.zeros(0, int),
                       np.zeros(0, np.int64), np.zeros(0, int))
    assert open_listmode(path).rate is None


def test_a_span_beyond_the_limit_keeps_totals_only(tmp_path, monkeypatch):
    monkeypatch.setattr(listmode_io, "MAX_RATE_SPAN_S", 20)
    lm = open_listmode(FIXTURE, step_size=5000)     # 30 s > 20 s
    assert lm.rate.counts is None
    assert kept_counts(lm.rate) == lm.events_per_channel
    with pytest.raises(ValueError):
        rate_curves(lm.rate)


# ----------------------------------------------------------------------
# What the panel draws
# ----------------------------------------------------------------------

def _synthetic():
    """1 s counts: CH0 10/s, CH1 4/s, flag 0x800 adds 1/s on CH0, over
    seconds 100..125; events from 100.5 s to 125.25 s."""
    nb = 26
    counts = np.zeros((2, 2, nb), dtype=np.int64)
    counts[0, 0] = 10
    counts[0, 1] = 4
    counts[1, 0] = 1
    return RateHistogram(origin_s=100, t_first_s=100.5, t_last_s=125.25,
                         flag_values=(0, 0x800), channels=(0, 1),
                         counts=counts, totals=counts.sum(axis=2))


def test_partial_bins_are_divided_by_the_part_inside_the_span():
    curves = rate_curves(_synthetic(), exclude=(), bin_s=10)
    np.testing.assert_array_equal(curves.edges_s, [100, 110, 120, 130])
    np.testing.assert_allclose(curves.exposure_s, [9.5, 10.0, 5.25])
    np.testing.assert_array_equal(curves.counts, [[110, 110, 66],
                                                  [40, 40, 24]])
    np.testing.assert_allclose(curves.rates[0], [110 / 9.5, 11.0, 66 / 5.25])
    np.testing.assert_allclose(curves.rates[1], [40 / 9.5, 4.0, 24 / 5.25])


def test_excluding_a_flag_lowers_the_count_by_exactly_its_events():
    rate = _synthetic()
    full = rate_curves(rate, (), 10).counts.sum()
    less = rate_curves(rate, {0x800}, 10).counts.sum()
    assert full - less == 26                       # the 0x800 events
    assert kept_counts(rate, {0x800}) == {0: 260, 1: 104}
    # On the real fixture: 0x800 is present, and excluding it lowers the
    # total by its flag count (must fail if the exclusion did nothing).
    lm = open_listmode(FIXTURE)
    n800 = lm.flag_counts[0x800]
    assert n800 > 0
    assert (sum(kept_counts(lm.rate).values())
            - sum(kept_counts(lm.rate, {0x800}).values())) == n800
    assert (rate_curves(lm.rate, (), 1).counts.sum()
            - rate_curves(lm.rate, {0x800}, 1).counts.sum()) == n800


def test_bin_width_must_be_a_whole_positive_second():
    with pytest.raises(ValueError):
        rate_curves(_synthetic(), (), 0)
    one = rate_curves(_synthetic(), (), 3600)       # one bin over everything
    assert one.counts.shape == (2, 1)
    np.testing.assert_allclose(one.exposure_s, [24.75])


def test_ratio_and_its_uncertainty():
    r, s = channel_ratio(1031, 1000)
    assert r == pytest.approx(1.031)
    assert s == pytest.approx(1.031 * np.sqrt(1 / 1031 + 1 / 1000))
    assert channel_ratio(0, 50) == (0.0, 0.0)
    assert channel_ratio(5, 0) is None
    assert format_ratio(None) == "—"
    assert format_ratio(channel_ratio(1031, 1000)) == "1.0310 ± 0.0458"
    rate = _synthetic()
    assert ratio_text(rate, [rate], (), 1, 0) == (
        f"CH1/CH0 = {format_ratio(channel_ratio(104, 286))} (this file)")
    two = ratio_text(rate, [rate, rate], {0x800}, 1, 0)
    assert two.splitlines() == [
        f"CH1/CH0 = {format_ratio(channel_ratio(104, 260))} (this file)",
        f"CH1/CH0 = {format_ratio(channel_ratio(208, 520))} (all 2 files)"]
    # A zero denominator: CH0 has no events once every value is excluded.
    assert ratio_text(rate, [rate], {0, 0x800}, 1, 0) == "CH1/CH0 = — (this file)"
    assert ratio_text(rate, [rate], (), 0, 0) == ""
    assert ratio_text(None, [], (), 1, 0) == ""


@pytest.mark.parametrize("name, run_id, suffix", [
    ("SData_Co60_021226.root", None, "_0"),        # a date, not a subrun
    ("SData_Co60_021226_1.root", None, "_1"),
    ("SData_Co60_021226_17.root", None, "_17"),
    ("SData_listmode_na22_30s.root", None, "_0"),
    ("SData_Na22_261126_ANI_STEF.root", None, "_0"),
    ("SData_Co60_021226.root", "Co60_021226", "_0"),
    ("SData_Co60_021226_3.root", "Co60_021226", "_3"),
    ("SData_Run_5.root", "Run_5", "_0"),           # the run's own name
    ("SData_Run_5_2.root", "Run_5", "_2"),
    ("SDataF_Run_5_2.root", "Run_5", "_2"),
])
def test_subrun_suffix(name, run_id, suffix):
    assert subrun_suffix(f"/data/UNFILTERED/{name}", run_id) == suffix


# ----------------------------------------------------------------------
# The real step 1, opened from the main window
# ----------------------------------------------------------------------

@pytest.fixture
def no_popups(monkeypatch):
    """Every message box recorded, never shown; Yes to the offer."""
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


def _open_step1(window, monkeypatch, paths):
    """File > Open of `paths` in the main window, Yes to the list-mode
    offer: the real step 1, shown, with its files read."""
    monkeypatch.setattr("main_window.QFileDialog.getOpenFileNames",
                        lambda *a, **k: ([str(p) for p in paths], ""))
    window._open_file_dialog()
    wait_until(lambda: isinstance(active_step(), ListModeInputDialog),
               what="step 1 to show")
    dialog = active_step()
    settle()                                       # its reading job
    assert dialog.isVisible()
    assert dialog.file_paths() == [str(p) for p in paths]
    return dialog


def _close(window, dialog):
    dialog.cancel_button.click()
    wait_until(lambda: not window._listmode_running, what="the sort to end")
    settle()


@pytest.fixture
def step1(qapp, monkeypatch, no_popups):
    """open(paths) -> the real step 1 of a new main window; Cancelled and
    the window closed at teardown, also when the test failed."""
    opened = []

    def open_(paths):
        window = MainWindow()
        opened.append((window, None))
        d = _open_step1(window, monkeypatch, paths)
        opened[-1] = (window, d)
        return d

    yield open_
    for window, d in opened:
        if d is not None and d.isVisible():
            _close(window, d)
        window.close()


def _span(panel):
    rect = panel.span
    return rect.get_x(), rect.get_x() + rect.get_width()


def _check_drawn(panel, events, exclude, bin_s=10, scale=1.0):
    """The panel's lines, shading and marker against a direct count."""
    edges, rates, kept = _direct(events, exclude, bin_s)
    assert sorted(panel.lines) == sorted(rates)
    for c, expected in rates.items():
        line = panel.lines[c]
        np.testing.assert_allclose(line.get_xdata(), edges / scale)
        np.testing.assert_allclose(line.get_ydata()[:-1], expected, rtol=1e-12)
    ts = events[1]
    lo, hi = _span(panel)
    assert lo == pytest.approx(ts.min() / PS_PER_S / scale, abs=1e-9)
    assert hi == pytest.approx(ts.max() / PS_PER_S / scale, abs=1e-9)
    assert panel.marker.get_xdata()[0] == pytest.approx(lo)
    xlim = panel.axes.get_xlim()
    assert xlim[0] < lo and xlim[1] > hi           # the shading's edges show
    return kept


@pytest.fixture
def subrun(tmp_path):
    """A 'subrun' of the fixture: its first 15 s, CH1 events with an even
    index dropped, continuing the clock at +30 s, in a run folder of its
    own (no info.txt), named ..._1.root."""
    ch, ts, fl = _events(FIXTURE)
    energy = np.concatenate([c.energy for c in listmode_io.iter_events(FIXTURE)])
    keep = ts < 15 * PS_PER_S
    keep &= ~((ch == 1) & (np.arange(len(ch)) % 2 == 0))
    folder = tmp_path / "copy" / "UNFILTERED"
    folder.mkdir(parents=True)
    path = write_sdata(str(folder / "SData_listmode_na22_30s_1.root"),
                       ch[keep], ts[keep] + 30 * PS_PER_S, energy[keep],
                       fl[keep])
    return Path(path)


def test_the_real_step_1_shows_the_rate_of_the_selected_file(
        step1, subrun, no_popups):
    d = step1([FIXTURE, subrun])
    panel = d.rate_panel
    assert panel.canvas.height() >= CANVAS_HEIGHT    # not squashed
    assert d.excluded_flag_values() == set()          # 0x800 kept by default
    assert d.x_combo.currentData() == 1 and d.y_combo.currentData() == 0

    # Nothing selected: the first file, the reference.
    assert d.rate_file_index() == 0
    first, second = _events(FIXTURE), _events(subrun)
    kept1 = _check_drawn(panel, first, ())
    kept2 = _direct(second, ())[2]
    assert panel.marker_label.get_text().strip() == "_0"
    assert panel.ratio_label.text().splitlines() == [
        _ratio_line(kept1[1], kept1[0], "this file"),
        _ratio_line(kept1[1] + kept2[1], kept1[0] + kept2[0], "all 2 files")]
    assert panel.axes.get_ylabel() == "rate (1/s), per 10 s"
    assert panel.axes.get_xlabel() == "time (s)"
    before = {c: line.get_ydata().copy() for c, line in panel.lines.items()}
    text_before = panel.ratio_label.text()

    # Tick Exclude for 0x800: redrawn without its events.
    d.set_flag_excluded(0x800, True)
    kept1x = _check_drawn(panel, first, {0x800})
    kept2x = _direct(second, {0x800})[2]
    assert sum(kept1.values()) - sum(kept1x.values()) == \
        open_listmode(FIXTURE).flag_counts[0x800]
    assert any(not np.array_equal(before[c], panel.lines[c].get_ydata(),
                                  equal_nan=True) for c in before)
    assert panel.ratio_label.text() != text_before
    assert panel.ratio_label.text().splitlines() == [
        _ratio_line(kept1x[1], kept1x[0], "this file"),
        _ratio_line(kept1x[1] + kept2x[1], kept1x[0] + kept2x[0], "all 2 files")]

    # Select the second file: the plot follows, on the continued clock.
    d.files_table.selectRow(1)
    assert d.rate_file_index() == 1
    _check_drawn(panel, second, {0x800})
    assert 30.0 < _span(panel)[0] < 30.01           # its own first event
    assert panel.marker_label.get_text().strip() == "_1"
    assert panel.ratio_label.text().splitlines()[0] == \
        _ratio_line(kept2x[1], kept2x[0], "this file")

    # Bin width and unit.
    panel.bin_spin.setValue(3)
    panel.unit_combo.setCurrentIndex(panel.unit_combo.findText("min"))
    _check_drawn(panel, second, {0x800}, bin_s=3, scale=60.0)
    assert panel.axes.get_ylabel() == "rate (1/s), per 3 s"
    assert panel.axes.get_xlabel() == "time (min)"

    # Make first keeps the selected file selected (now row 0).
    d.first_button.click()
    assert d.file_paths()[0] == str(subrun)
    assert d._selected_row() == 0
    assert panel.marker_label.get_text().strip() == "_1"

    # Swapping the detectors inverts the ratio.
    d.x_combo.setCurrentIndex(d.x_combo.findData(0))
    d.y_combo.setCurrentIndex(d.y_combo.findData(1))
    assert panel.ratio_label.text().startswith("CH0/CH1 = ")

    assert not [m for m in no_popups if m[0] in ("warning", "critical")], no_popups


def test_removing_the_selected_file_shows_the_first(step1, subrun):
    d = step1([FIXTURE, subrun])
    d.files_table.selectRow(1)
    assert d.rate_panel.marker_label.get_text().strip() == "_1"
    d.remove_button.click()
    assert d.file_paths() == [str(FIXTURE)]
    assert d._selected_row() == -1 and d.rate_file_index() == 0
    assert d.rate_panel.marker_label.get_text().strip() == "_0"
    assert "\n" not in d.rate_panel.ratio_label.text()   # one file: one ratio


@pytest.mark.skipif(not NA22_RUN.is_file(), reason="the full Na-22 run is not here")
def test_the_real_step_1_on_the_full_na22_run(step1):
    d = step1([NA22_RUN])
    events = _events(NA22_RUN)
    kept = _check_drawn(d.rate_panel, events, d.excluded_flag_values())
    assert d.rate_panel.marker_label.get_text().strip() == "_0"
    assert d.rate_panel.ratio_label.text() == _ratio_line(kept[1], kept[0],
                                                          "this file")


@pytest.mark.skipif(not CO60_SUBRUN.is_file(), reason="the Co-60 run is not here")
def test_the_real_step_1_on_a_co60_subrun(step1):
    d = step1([CO60_SUBRUN])
    events = _events(CO60_SUBRUN)
    _check_drawn(d.rate_panel, events, d.excluded_flag_values())
    assert d.rate_panel.marker_label.get_text().strip() == "_1"
    lo, hi = _span(d.rate_panel)
    assert lo == pytest.approx(593.496, abs=1e-3)
    assert hi == pytest.approx(1198.957, abs=1e-3)
