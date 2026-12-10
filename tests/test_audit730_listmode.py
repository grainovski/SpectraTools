"""Fixes from the v7.3.0 audit in the list-mode code (S8, P2, P3, P5, P6,
C8, C9, C10). The speed fixes are checked for identical output against a
straightforward reference, each with a control that the check can fail.
"""

from pathlib import Path

import numpy as np
import pytest

import listmode_io
from listmode_io import PS_PER_S, RateHistogram, rate_curves
from listmode_rate_panel import RatePanel, autoscale_top

ROOT = Path(__file__).resolve().parent.parent
FIXTURE = ROOT / "tests" / "fixtures" / "compass" / "SData_listmode_na22_30s.root"


# ----------------------------------------------------------------------
# S8: a partly covered edge bin does not set the y range
# ----------------------------------------------------------------------

def _rate(per_s, t_first, t_last, origin=100):
    per_s = np.asarray(per_s, dtype=np.int64)
    counts = per_s[None, None, :]
    return RateHistogram(origin_s=origin, t_first_s=t_first, t_last_s=t_last,
                         flag_values=(0,), channels=(0,), counts=counts,
                         totals=counts.sum(axis=2))


def test_partial_edge_bins_are_left_out_of_the_y_range(qapp):
    # 30 s at 10 events/s in 10 s bins; the last event 0.1 s into the
    # last bin, which therefore reads (10 + 1)/0.1 s = 110/s.
    per_s = [10] * 30 + [1]
    rate = _rate(per_s, t_first=100.0, t_last=130.1)
    curves = rate_curves(rate, (), 10)
    assert curves.rates[0, -1] == pytest.approx(10.0)    # 1 event / 0.1 s
    per_s = [10] * 30 + [11]
    rate = _rate(per_s, t_first=100.0, t_last=130.1)
    curves = rate_curves(rate, (), 10)
    assert curves.rates[0, -1] == pytest.approx(110.0)
    assert autoscale_top(curves, 10) == pytest.approx(10.0)
    # Control: over every finite bin the top would be the edge bin's.
    assert np.nanmax(curves.rates) == pytest.approx(110.0)

    panel = RatePanel("light")
    try:
        panel.set_data(rate, path="SData_x_1.root", all_rates=[rate])
        assert panel.axes.get_ylim()[1] == pytest.approx(12.0)
        # The edge bin is still drawn.
        assert panel.lines[0].get_ydata()[-2] == pytest.approx(110.0)
    finally:
        panel.deleteLater()


def test_a_file_shorter_than_two_bins_still_autoscales():
    rate = _rate([5, 5, 5], t_first=100.5, t_last=102.5)
    curves = rate_curves(rate, (), 10)
    assert not (curves.exposure_s >= 10).any()
    assert autoscale_top(curves, 10) == pytest.approx(np.nanmax(curves.rates))


# ----------------------------------------------------------------------
# P3: the rate histogram is stitched once, identical to a direct count
# ----------------------------------------------------------------------

def _feed(chunks):
    acc = listmode_io._RateAccumulator()
    for c in chunks:
        values, _n = np.unique(c.flags, return_counts=True)
        acc.add(c, values, listmode_io._flag_index(values, c.flags),
                int(c.channel.max()) + 1,
                bool(np.all(c.timestamp[1:] >= c.timestamp[:-1])))
    return acc


def _direct_counts(chunks):
    """counts [flag, channel, second] straight from all the events."""
    ch = np.concatenate([c.channel for c in chunks]).astype(np.int64)
    ts = np.concatenate([c.timestamp for c in chunks])
    fl = np.concatenate([c.flags for c in chunks]).astype(np.int64)
    flags, f_i = np.unique(fl, return_inverse=True)
    chans, c_i = np.unique(ch, return_inverse=True)
    sec = ts // PS_PER_S
    sec -= sec.min()
    out = np.zeros((flags.size, chans.size, int(sec.max()) + 1), dtype=np.int64)
    np.add.at(out, (f_i, c_i, sec), 1)
    return tuple(int(v) for v in flags), tuple(int(c) for c in chans), out


def _chunks(n_chunks, per_chunk, span_s, sort, seed=3, late=False):
    rng = np.random.default_rng(seed)
    t = rng.integers(0, span_s * PS_PER_S, n_chunks * per_chunk).astype(np.int64)
    if sort:
        t = np.sort(t)
    ch = rng.integers(0, 2, t.size).astype(np.uint16)
    fl = rng.choice(np.array([0, 0x800, 0x80], np.uint32), t.size)
    if late:                     # a channel and a Flags value seen late
        h = t.size * 3 // 4
        ch[h::97] = 4
        fl[h::89] = 0x8000
    e = np.zeros(t.size, np.uint16)
    return [listmode_io.EventChunk(ch[i:i + per_chunk], t[i:i + per_chunk],
                                   e[i:i + per_chunk], fl[i:i + per_chunk])
            for i in range(0, t.size, per_chunk)]


@pytest.mark.parametrize("sort, late", [(True, False), (False, False),
                                        (True, True), (False, True)])
def test_rate_histogram_equals_a_direct_count(sort, late):
    chunks = _chunks(40, 2000, 20_000, sort, late=late)
    rate = _feed(chunks).result()
    flags, chans, counts = _direct_counts(chunks)
    assert rate.flag_values == flags and rate.channels == chans
    assert rate.counts.dtype == np.int64
    np.testing.assert_array_equal(rate.counts, counts)
    np.testing.assert_array_equal(rate.totals, counts.sum(axis=2))
    # Control: one event fewer is seen.
    assert not np.array_equal(rate.counts, counts - (counts == counts.max()))


def test_unsorted_chunks_do_not_pile_up_full_length_blocks():
    acc = _feed(_chunks(40, 2000, 20_000, sort=False))
    span = len(acc.flags) * acc.totals.shape[1] * 20_000
    assert acc.cells <= 3 * span                     # 40 blocks would be ~40x
    sorted_acc = _feed(_chunks(40, 2000, 20_000, sort=True))
    assert len(sorted_acc.pieces) == 40              # sorted: kept as they are


def test_a_span_beyond_seven_days_keeps_totals_only():
    chunks = _chunks(10, 1000, 8 * 86400, sort=True)
    rate = _feed(chunks).result()
    assert rate.counts is None
    _f, _c, counts = _direct_counts(chunks)
    np.testing.assert_array_equal(rate.totals, counts.sum(axis=2))


# ----------------------------------------------------------------------
# P2: neighbour-scan pairing, pair order included
# ----------------------------------------------------------------------

import listmode_sort  # noqa: E402


def _bisection_pairs_in_buffer(t, ch, e, n_old, max_dt_ps, x_channel, y_channel):
    """The 7.3.0 _pairs_in_buffer (searchsorted per Y event), the
    reference the neighbour scan must reproduce exactly."""
    is_x = ch == x_channel
    is_y = ch == y_channel
    idx = np.arange(len(t))
    xi, yi = idx[is_x], idx[is_y]
    tx, ex = t[xi], e[xi]
    ty, ey = t[yi], e[yi]
    first_new_x = int(np.searchsorted(xi, n_old))
    y_new = yi >= n_old
    lo = np.searchsorted(tx, ty - max_dt_ps, side="left")
    hi = np.searchsorted(tx, ty + max_dt_ps, side="right")
    lo = np.where(y_new, lo, np.maximum(lo, first_new_x))
    counts = np.maximum(hi - lo, 0)
    total = int(counts.sum())
    if total == 0:
        empty = np.zeros(0, dtype=np.int64)
        return empty, empty.copy(), empty.copy()
    y_of_pair = np.repeat(np.arange(len(ty)), counts)
    starts = np.cumsum(counts) - counts
    offset = np.arange(total) - np.repeat(starts, counts)
    x_of_pair = np.repeat(lo, counts) + offset
    return tx[x_of_pair] - ty[y_of_pair], ex[x_of_pair], ey[y_of_pair]


def _same(a, b):
    return all(x.dtype == y.dtype and np.array_equal(x, y) for x, y in zip(a, b))


def _stream(rng):
    m = int(rng.integers(1, 4000))
    t = (np.sort(rng.integers(0, int(rng.choice([10**4, 10**6, 10**8])), m))
         * int(rng.choice([1, 10000])))
    ch = rng.integers(0, 3, m).astype(np.uint16)
    e = rng.integers(0, 16384, m).astype(np.uint16)
    fl = rng.choice([0, 0x80, 0x800], m).astype(np.uint32)
    step = int(rng.integers(1, 700))
    return [listmode_io.EventChunk(ch[i:i + step], t[i:i + step], e[i:i + step],
                                   fl[i:i + step]) for i in range(0, m, step)]


def test_pairing_is_identical_to_the_bisection_version(monkeypatch):
    rng = np.random.default_rng(11)
    cases = differ = 0
    for trial in range(30):
        chunks = _stream(rng)
        xy = [(1, 0), (0, 1), (2, 0)][trial % 3]
        for mdt in (0, 1, 10_000, 2_000_000):
            for ex in (0, {0x80}):
                new = listmode_sort.pair_events(chunks, mdt, xy[0], xy[1], ex)
                monkeypatch.setattr(listmode_sort, "_pairs_in_buffer",
                                    _bisection_pairs_in_buffer)
                ref = listmode_sort.pair_events(chunks, mdt, xy[0], xy[1], ex)
                monkeypatch.undo()
                assert _same(new, ref), (trial, mdt, ex)
                cases += 1
                # Control: the same pairs in another order must be told
                # apart (the dither's random numbers follow pair order).
                if len(ref.dt) > 1 and len(np.unique(ref.ey)) > 1:
                    o = np.roll(np.arange(len(ref.dt)), 1)
                    shuffled = listmode_sort.Pairs(ref.dt[o], ref.ex[o], ref.ey[o])
                    differ += not _same(shuffled, ref)
    assert cases == 240 and differ > 50


def test_pairing_without_the_reordering_differs():
    """The lexsort is what keeps the pair order: without it the
    neighbour scan lists the pairs k = 1 first, then k = 2, ..."""
    rng = np.random.default_rng(2)
    n = 4000
    t = np.sort(rng.integers(0, 10**7, n)).astype(np.int64)
    ch = rng.integers(0, 2, n).astype(np.int64)
    e = rng.integers(0, 100, n).astype(np.int64)
    ref = _bisection_pairs_in_buffer(t, ch, e, 100, 20_000, 1, 0)
    new = listmode_sort._pairs_in_buffer(t, ch, e, 100, 20_000, 1, 0)
    assert _same(ref, new) and len(ref[0]) > 10_000
    real_lexsort = np.lexsort
    try:
        np.lexsort = lambda keys: np.arange(len(keys[0]))
        unordered = listmode_sort._pairs_in_buffer(t, ch, e, 100, 20_000, 1, 0)
    finally:
        np.lexsort = real_lexsort
    assert not _same(ref, unordered)
    # ... yet the same pairs as a set.
    key = lambda p: np.lexsort((p[2], p[1], p[0]))
    assert _same([a[key(ref)] for a in ref], [a[key(unordered)] for a in unordered])


# ----------------------------------------------------------------------
# C10: grouping by stable merge, identical to np.unique
# ----------------------------------------------------------------------

def _sparse(rng, n, kind):
    idx = np.unique(rng.integers(0, 4096 * 4096, size=n, dtype=np.int64))
    if kind == "i":
        v = rng.integers(-3, 5, idx.size).astype(np.int64)
    else:
        v = rng.normal(0, 3, idx.size)
    return listmode_sort.SparseMatrix((4096, 4096), idx, v)


def _unique_group(index):
    return None if len(index) == 0 else np.unique(index, return_inverse=True)


def _same_sparse(a, b):
    return (a.shape == b.shape and a.index.dtype == b.index.dtype
            and a.values.dtype == b.values.dtype
            and np.array_equal(a.index, b.index)
            and np.array_equal(a.values, b.values))


@pytest.mark.parametrize("kind", ["i", "f"])
def test_merge_grouping_is_identical_to_unique(kind, monkeypatch):
    rng = np.random.default_rng(4)
    for n_a, n_b in ((0, 0), (0, 5), (1, 1), (1000, 300), (50_000, 50_000)):
        a, b = _sparse(rng, n_a, kind), _sparse(rng, n_b, kind)
        w = float(rng.uniform(0.1, 2.0))
        new = (listmode_sort.add_matrices(a, b),
               *listmode_sort.subtract_with_variance(a, b, w))
        monkeypatch.setattr(listmode_sort, "_group", _unique_group)
        ref = (listmode_sort.add_matrices(a, b),
               *listmode_sort.subtract_with_variance(a, b, w))
        monkeypatch.undo()
        for x, y in zip(new, ref):
            assert _same_sparse(x, y)
    # Unsorted indices with repeats, through _accumulate.
    idx = rng.integers(0, 300, 5000).astype(np.int64)
    vals = rng.integers(-5, 6, 5000).astype(np.int64)
    got = listmode_sort._accumulate((4096, 4096), idx, vals)
    u, inv = np.unique(idx, return_inverse=True)
    want = np.bincount(inv, weights=vals, minlength=u.size).astype(np.int64)
    np.testing.assert_array_equal(got.index, u[want != 0])
    np.testing.assert_array_equal(got.values, want[want != 0])
    # Control: an inverse that no longer points at each value's cell.
    u2, inv2 = listmode_sort._group(idx)
    assert not np.array_equal(inv2, np.sort(inv2))


# ----------------------------------------------------------------------
# P6: one redraw per refresh of step 1, none per digit typed
# ----------------------------------------------------------------------

def _step1_with_files(monkeypatch):
    from contextlib import nullcontext

    from listmode_input_dialog import ListModeInputDialog
    from listmode_session import InputFile, ListModeSession
    from PySide6.QtWidgets import QMessageBox
    for name in ("warning", "information", "critical"):
        monkeypatch.setattr(QMessageBox, name, staticmethod(lambda *a, **k: None))
    lm = listmode_io.open_listmode(FIXTURE)
    d = ListModeInputDialog(ListModeSession())
    d.path, d.listmode, d.run_info = str(FIXTURE), lm, None
    d.more = [InputFile(lm, None)]
    calls = []
    real = RatePanel.redraw
    monkeypatch.setattr(RatePanel, "redraw",
                        lambda self: (calls.append(1), real(self))[1])
    return d, calls, nullcontext


def test_a_step_1_refresh_redraws_the_rate_panel_once(qapp, monkeypatch):
    d, calls, nullcontext = _step1_with_files(monkeypatch)
    try:
        d._refresh()
        calls.clear()
        d._refresh()
        assert len(calls) == 1
        # The panel shows the dialog's current state, not an earlier one.
        assert d.rate_panel._rate is d.listmode.rate
        assert d.rate_panel._x == d.x_combo.currentData()
        # Control: without holding the updates a refresh redraws more
        # than once.
        monkeypatch.setattr(type(d), "_rate_updates_held",
                            lambda self: nullcontext())
        calls.clear()
        d._refresh()
        assert len(calls) > 1
    finally:
        d.deleteLater()


def test_typing_a_bin_width_redraws_once_it_is_finished(qapp, monkeypatch):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    panel = RatePanel("light")
    try:
        rate = _rate([10] * 40, t_first=100.0, t_last=139.5)
        panel.set_data(rate, path="SData_x.root", all_rates=[rate])
        panel.show()
        calls = []
        real = RatePanel.redraw
        monkeypatch.setattr(RatePanel, "redraw",
                            lambda self: (calls.append(1), real(self))[1])
        panel.bin_spin.setFocus()
        panel.bin_spin.selectAll()
        QTest.keyClicks(panel.bin_spin, "3600")
        assert calls == []
        QTest.keyClick(panel.bin_spin, Qt.Key.Key_Return)
        assert len(calls) == 1 and panel.bin_s() == 3600
        # The arrows still redraw at once.
        panel.bin_spin.stepDown()
        assert len(calls) == 2 and panel.bin_s() == 3599
    finally:
        panel.deleteLater()


# ----------------------------------------------------------------------
# C8 / C9: Send summed singles reuses the sort's own gain-matched
# singles and records what they dropped; the dead session members are gone
# ----------------------------------------------------------------------

def _two_file_outcome(tmp_path):
    import gain_match as G
    import listmode_operation
    from listmode_output_dialog import OutputChoice, sort_and_write
    from listmode_session import InputFile, ListModeSession
    from listmode_sort import window_weight
    from test_gain_shift import _run
    g, mx = 10_000, 2_000_000
    prompt, randoms = (-g, g), [(-mx, -500_000), (500_000, mx)]
    a = _run(tmp_path, "Run_A", 5)
    b = _run(tmp_path, "Run_B", 6, start_tick=4_000_000)
    lms = [listmode_io.open_listmode(p) for p in (a, b)]
    s = ListModeSession(path=str(a), listmode=lms[0], max_dt_ps=mx, nchan=16384)
    s.exclude_flags = listmode_io.default_excluded_flags(lms[0].flag_counts)
    s.more_files = [InputFile(lms[1], None)]
    s.singles, s.pairs = listmode_operation.sort_singles_and_pairs(s)
    # A gain that sends part of CH1 off the top, so 'dropped' is not 0.
    s.gain = G.GainMatch([1.5, 7.0], nchan=16384,
                         pairs=[G.GainPair(3000.0, 0.1, 2000.0, 0.1)])
    s.prompt_window, s.random_windows = prompt, list(randoms)
    s.weight, s.n_prompt_bins, s.n_random_bins = window_weight(prompt, randoms, g, mx)
    out = sort_and_write(s, OutputChoice(tmp_path / "out", "t", write_mtx=False,
                                         write_sparse=False))
    return s, out


def test_send_summed_singles_reuses_the_sorts_spectra(qapp, tmp_path, monkeypatch):
    import listmode_output_dialog as lod
    s, outcome = _two_file_outcome(tmp_path)
    fresh = lod.gain_matched_singles(s, outcome.summed_singles, seed=outcome.seed,
                                     n_summed=2)
    assert fresh.above > 0
    sent = []
    s.send_spectra = lambda spectra, **k: sent.append(spectra)
    (tmp_path / "out").mkdir(exist_ok=True)
    d = lod.ListModeOutputDialog(s)
    try:
        d._record(outcome)
        s.summed_gain_matched_dropped = None
        calls = []
        real = lod.gain_matched_singles
        monkeypatch.setattr(lod, "gain_matched_singles",
                            lambda *a, **k: (calls.append(1), real(*a, **k))[1])
        sent.clear()
        assert d.send_summed_singles()
        assert calls == []                                  # not mapped again
        assert sent[0] is outcome.summed_gain_matched.spectra
        for (n1, c1), (n2, c2) in zip(sent[0], fresh.spectra):
            assert n1 == n2
            np.testing.assert_array_equal(c1, c2)
        assert s.summed_gain_matched_dropped == (fresh.below, fresh.above)
        # Control: without the sort's outcome (step 5 shown again) the
        # spectra are mapped again -- to the very same counts.
        d.outcome = None
        sent.clear()
        assert d.send_summed_singles()
        assert calls == [1]
        for (_n1, c1), (_n2, c2) in zip(sent[0], fresh.spectra):
            np.testing.assert_array_equal(c1, c2)
    finally:
        d.deleteLater()


def test_dead_session_members_are_gone():
    from listmode_session import ListModeSession
    s = ListModeSession()
    for name in ("input_files", "random_matrix", "file_counts"):
        assert not hasattr(s, name), name
    s.invalidate_from(1)                     # still runs without them
