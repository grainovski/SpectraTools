"""Sorting three or more detectors (7.5.0): listmode_multi, the
N-detector pairing and the steps' several-detector paths, on synthetic
SData with known gains, time offsets and coincidences."""

import numpy as np
import pytest

import listmode_io
import listmode_multi
import listmode_operation
import listmode_output_dialog as out
import listmode_sort
from listmode_session import (
    NEXT, REVIEW, InputFile, ListModeSession,
)
from tests.synthetic_sdata import MULTI, MULTI_LINES, several_detectors, write_sdata

TICK = 10_000
NCHAN = 8192
RANGE = 1_000_000
PROMPT = (-40_000, 40_000)
RANDOM = [(-800_000, -300_000), (300_000, 800_000)]


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    folder = tmp_path_factory.mktemp("multi")
    events, truth = several_detectors()
    later, truth2 = several_detectors(seed=12, scale=1.004)
    a = write_sdata(folder / "SDataR_run_a.root", **events)
    b = write_sdata(folder / "SDataR_run_b.root", **later)
    return a, truth, b, truth2


def _session(path, detectors=None, **kw):
    lm = listmode_io.open_listmode(path)
    s = ListModeSession(path=str(path), listmode=lm, nchan=NCHAN, max_dt_ps=RANGE, **kw)
    s.detectors = listmode_multi.detector_order(
        detectors or lm.events_per_channel, 0)
    s.y_channel, s.x_channel = s.detectors[0], s.detectors[1]
    return s


def _sorted(path, **kw):
    s = _session(path, **kw)
    s.singles, s.pairs = listmode_operation.sort_singles_and_pairs(s, lambda d, n: None)
    s.prompt_window, s.random_windows = PROMPT, list(RANDOM)
    s.weight, s.n_prompt_bins, s.n_random_bins = listmode_sort.window_weight(
        PROMPT, RANDOM, TICK, RANGE)
    return s


def _matched(path, **kw):
    s = _sorted(path, **kw)
    s.gains, s.gain_notes = listmode_multi.match_all(
        s.singles, s.detectors, 5.0, 300, NCHAN)
    return s


def _brute_pairs(t, ids, e, detectors, reach, offsets=None):
    rank = {d: k for k, d in enumerate(detectors)}
    off = dict(zip(detectors, offsets or [0] * len(detectors)))
    found = []
    for i in range(len(t)):
        for j in range(i + 1, len(t)):
            a, b = int(ids[i]), int(ids[j])
            if a == b or a not in rank or b not in rank:
                continue
            x, y = (i, j) if rank[a] > rank[b] else (j, i)
            dt = (t[x] - off[int(ids[x])]) - (t[y] - off[int(ids[y])])
            if abs(dt) <= reach:
                found.append((int(dt), int(e[x]), int(e[y]),
                              rank[int(ids[x])], rank[int(ids[y])]))
    return sorted(found)


# ------------------------------------------------------------------- reading

def test_two_boards_are_told_apart(runs):
    lm = listmode_io.open_listmode(runs[0])
    assert set(lm.events_per_channel) == set(MULTI)
    assert sum(lm.events_per_channel.values()) == lm.n_entries
    assert lm.rate.channels == tuple(sorted(MULTI))
    for d, n in lm.events_per_channel.items():
        assert listmode_io.kept_counts(lm.rate)[d] == n
    assert listmode_io.channel_label(256) == "B1CH0"
    assert listmode_io.channel_label(3) == "CH3"


def test_impossible_channel_and_board_are_refused(tmp_path):
    for k, kw in enumerate(({"channel": [0, 300]}, {"channel": [0, 1], "board": [0, 999]})):
        p = write_sdata(tmp_path / f"SDataR_{k}.root", timestamp=[10, 20], energy=[5, 6], **kw)
        with pytest.raises(listmode_io.ParseError, match="beyond any digitizer"):
            listmode_io.open_listmode(p)


# ------------------------------------------------------------------- pairing

@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("offsets", [None, (0, 70, -110, 30)])
def test_pairing_equals_brute_force_for_any_chunking(seed, offsets):
    rng = np.random.default_rng(seed)
    n = 260
    detectors = (2, 0, 5, 256)              # not in order of their id
    ids = rng.choice([0, 2, 5, 256, 7], n).astype(np.uint16)    # 7 is not sorted
    t = np.sort(rng.integers(0, 4000, n)) * 10
    e = rng.integers(0, 1000, n)
    want = _brute_pairs(t, ids, e, detectors, 200, offsets)
    assert len(want) > 100
    for size in (1, 17, n):
        chunks = [listmode_io.EventChunk(ids[i:i + size], t[i:i + size], e[i:i + size],
                                         np.zeros(len(t[i:i + size]), np.uint32))
                  for i in range(0, n, size)]
        p = listmode_sort.pair_detectors(chunks, 200, detectors, offsets=offsets)
        got = sorted(zip(p.dt.tolist(), p.ex.tolist(), p.ey.tolist(),
                         p.ix.tolist(), p.iy.tolist()))
        assert got == want


def test_two_detectors_give_pair_events_exactly(runs):
    chunks = lambda: listmode_io.iter_events(runs[0])
    old = listmode_sort.pair_events(chunks(), RANGE, x_channel=1, y_channel=0)
    new = listmode_sort.pair_detectors(chunks(), RANGE, (0, 1))
    assert len(old.dt) > 1000
    for name in ("dt", "ex", "ey"):
        np.testing.assert_array_equal(getattr(old, name), getattr(new, name))
    assert (new.ix == 1).all() and (new.iy == 0).all()


def test_packed_pairs_give_everything_back(runs):
    p = _sorted(runs[0]).pairs
    q = listmode_sort.pack_pairs(p, "key").unpack()
    assert type(q) is type(p) and q.detectors == p.detectors and q.offsets == p.offsets
    for a, b in zip(p[:5], q[:5]):
        np.testing.assert_array_equal(a, b)
        assert a.dtype == b.dtype


# ------------------------------------------------------------ time alignment

def test_time_offsets_are_found_and_taken_off(runs):
    s = _sorted(runs[0])
    assert s.detectors == (0, 1, 2, 256)
    assert s.time_offsets == tuple(MULTI[d][2] * TICK for d in s.detectors)
    assert all(s.pairs.alignment.measured)
    prompt = np.abs(s.pairs.dt) <= 20_000
    for (x, y), n in runs[1].items():
        ix, iy = s.detectors.index(x), s.detectors.index(y)
        got = np.count_nonzero(prompt & (s.pairs.ix == ix) & (s.pairs.iy == iy))
        assert n <= got <= n * 1.1          # the coincidences, and few randoms
    assert int(np.abs(s.pairs.dt).max()) <= RANGE


def test_alignment_can_be_turned_off(runs):
    s = _sorted(runs[0], align_times=False)
    assert s.time_offsets == (0, 0, 0, 0) and s.pairs.alignment is None


def test_no_prompt_peak_in_pure_randoms():
    """False prompts: none in 200 flat spectra; the control has one."""
    rng = np.random.default_rng(3)
    found = [listmode_multi.prompt_position(
        rng.integers(-100, 101, rng.integers(20, 3000)) * TICK, TICK, RANGE)
        for _ in range(200)]
    assert found == [None] * 200
    dt = np.concatenate([rng.integers(-100, 101, 500), np.full(60, 33)]) * TICK
    position, net = listmode_multi.prompt_position(dt, TICK, RANGE)
    assert abs(position - 33 * TICK) < TICK and 45 < net < 75


def test_a_detector_without_coincidences_keeps_its_time(tmp_path):
    events, _ = several_detectors(detectors=[0, 1, 2])
    n = 8000
    rng = np.random.default_rng(1)
    t = np.concatenate([events["timestamp"], rng.integers(1000, 30_000_000, n) * TICK])
    order = np.argsort(t, kind="stable")
    join = lambda k, v: np.concatenate([events[k], v])[order]
    p = write_sdata(tmp_path / "SDataR_x.root", channel=join("channel", np.full(n, 9)),
                    timestamp=t[order], energy=join("energy", np.full(n, 700)))
    s = _sorted(p)
    assert s.detectors == (0, 1, 2, 9)
    assert s.pairs.alignment.measured == (True, True, True, False)
    assert s.time_offsets == (0, 30_000, -50_000, 0)
    assert "CH9 not measured" in s.pairs.alignment.text()


# ------------------------------------------------------------- gain matching

def test_every_detector_is_matched_onto_the_reference(runs):
    s = _matched(runs[0])
    assert set(s.gains) == {1, 2, 256}
    kev = np.array(MULTI_LINES)
    for d, g in s.gains.items():
        a, b, _ = MULTI[d]
        np.testing.assert_allclose(g.map(b + a * kev), 4.0 * kev, atol=0.5)


def test_a_detector_that_cannot_be_matched_is_named(runs):
    s = _sorted(runs[0])
    spectra = dict(s.singles.items())
    spectra[2] = np.zeros(NCHAN)
    gains, notes = listmode_multi.match_all(spectra, s.detectors, 5.0, 300, NCHAN)
    assert set(gains) == {1, 256} and notes[2]
    s.gains = gains
    with pytest.raises(listmode_sort.SortError, match="CH2"):
        listmode_multi.check_gains(s)


# ------------------------------------------------------------------- sorting

def _peak(matrix, x, y, half=40):
    """Counts of the SparseMatrix within +-half of column x, row y."""
    rows, cols = np.divmod(matrix.index, matrix.shape[1])
    m = (np.abs(cols - x) <= half) & (np.abs(rows - y) <= half)
    return float(matrix.values[m].sum())


def _choice(folder, base, pairs=(), rebin=(1, 1)):
    return out.OutputChoice(str(folder), base, False, True, None, rebin, tuple(pairs))


def test_summed_matrix_holds_the_true_coincidences(runs, tmp_path):
    s = _matched(runs[0])
    o = out.sort_and_write(s, _choice(tmp_path, "gg", listmode_multi.detector_pairs(s.detectors),
                                 rebin=(4, 4)))
    assert o.error is None
    x, y = 4.0 * 964.1, 4.0 * 1408.0
    got = _peak(o.result, x, y) + _peak(o.result, y, x)
    true = sum(runs[1].values())
    sigma = np.sqrt(_peak(o.variance, x, y) + _peak(o.variance, y, x))
    # The coincidences themselves are a fixed number, so only the randoms
    # fluctuate; sigma is an upper bound.
    assert abs(got - true) < 4 * sigma and sigma < 0.05 * true

    # Every pair's own matrix, and their sum equal to the total exactly.
    names = [p.name for p, _ in o.written]
    assert len(names) == 1 + 6
    dense = [_dense(p).astype(np.float64) for p, _ in o.written]
    np.testing.assert_allclose(sum(dense[1:]), dense[0], atol=1e-9)
    for (px, py), n in runs[1].items():
        name = listmode_multi.pair_label(px, py)
        f = dense[[k for k, m in enumerate(names) if name in m][0]]
        block = lambda a, b: f[int(b) // 4 - 10:int(b) // 4 + 11,
                               int(a) // 4 - 10:int(a) // 4 + 11].sum()
        assert abs(block(x, y) + block(y, x) - n) < 5 * np.sqrt(n)


def _dense(path):
    from json_matrix_io import load_json_matrix
    matrix = load_json_matrix(str(path))
    return np.asarray(matrix.toarray() if hasattr(matrix, "toarray") else matrix)


def test_the_two_detector_sort_is_unchanged_by_the_several_detector_path(runs, tmp_path):
    """detectors left empty: Pairs, one GainMatch, the 7.4 metadata."""
    lm = listmode_io.open_listmode(runs[0])
    s = ListModeSession(path=str(runs[0]), listmode=lm, nchan=NCHAN, max_dt_ps=RANGE)
    s.singles, s.pairs = listmode_operation.sort_singles_and_pairs(s, lambda d, n: None)
    assert isinstance(s.pairs, listmode_sort.Pairs) and not s.multi
    assert s.time_offsets is None and s.sorted_channels == (0, 1)


def test_later_file_gain_shift_is_tracked_per_detector(runs, tmp_path):
    s = _matched(runs[0])
    lm = listmode_io.open_listmode(runs[2])
    s.more_files = [InputFile(lm)]
    s.multi_gain_state = {"sensitivity": 5.0, "cutoff": 300}
    singles, pairs = listmode_operation.sort_singles_and_pairs(
        s, lambda d, n: None, listmode=lm)
    assert pairs.offsets == s.time_offsets
    s.detector_shifts = listmode_multi.measure_shifts(s, {str(runs[2]): singles}, 5.0, 300)
    s.track_gain_shift = True
    o = out.sort_and_write(s, _choice(tmp_path, "two"))
    assert o.error is None and len(o.per_file) == 2
    x, y = 4.0 * 964.1, 4.0 * 1408.0
    tight = 18
    got = _peak(o.result, x, y, tight) + _peak(o.result, y, x, tight)
    s.track_gain_shift = False
    o2 = out.sort_and_write(s, _choice(tmp_path, "two_untracked"))
    untracked = _peak(o2.result, x, y, tight) + _peak(o2.result, y, x, tight)
    true = sum(runs[1].values()) + sum(runs[3].values())
    assert got > 0.93 * true
    assert untracked < 0.8 * true           # the control: the drift matters
    # A changed search setting makes the measurement stale, never silent.
    s.track_gain_shift = True
    s.multi_gain_state = {"sensitivity": 9.0, "cutoff": 300}
    with pytest.raises(Exception, match="not been measured"):
        out.sort_and_write(s, _choice(tmp_path, "stale"))


def test_log_metadata_and_singles_name_every_detector(runs, tmp_path):
    s = _matched(runs[0])
    s.gain_skips = {2}
    s.gain_skipped = True
    choice = _choice(tmp_path, "meta")
    o = out.sort_and_write(s, choice)
    d = {e["name"]: e for e in o.meta["detectors"]}
    assert set(d) == {"CH0", "CH1", "CH2", "B1CH0"}
    assert d["CH2"]["gain"] == "skipped" and d["B1CH0"]["time_offset_ps"] == 120_000
    text = out.sort_log_text(s, o, choice)
    assert "4 detectors found in the data" in text and "CH2: skipped" in text
    assert "B1CH0-CH2" in text
    names = [n for n, _c in out.gain_matched_singles(s, s.singles).spectra]
    assert len(names) == 4                  # no sum: CH2 is on its own scale
    s.gain_skips, s.gain_skipped = set(), False
    spectra = out.gain_matched_singles(s, s.singles).spectra
    assert len(spectra) == 5
    np.testing.assert_array_equal(spectra[-1][1], sum(c for _n, c in spectra[:-1]))


# ------------------------------------------------------------------- the UI

def test_step_one_finds_the_detectors_and_never_asks(qtbot_or_app, runs):
    from listmode_input_dialog import ALL_DETECTORS, ListModeInputDialog
    s = ListModeSession(nchan=NCHAN)
    dialog = ListModeInputDialog(s, None)
    dialog.open_path(str(runs[0]))
    _wait(lambda: dialog.listmode is not None)
    assert dialog.x_combo.currentData() == ALL_DETECTORS
    assert dialog.ticked_detectors() == (0, 1, 2, 256)
    assert dialog.apply_to_session() is None
    assert s.detectors == (0, 1, 2, 256) and s.multi and s.y_channel == 0
    # Down to two: the ordinary X / Y sort.
    dialog.detector_checks[2].setChecked(False)
    dialog.detector_checks[256].setChecked(False)
    assert (dialog.x_combo.currentData(), dialog.y_combo.currentData()) == (1, 0)
    assert dialog.apply_to_session() is None
    assert not s.multi and (s.x_channel, s.y_channel) == (1, 0)
    dialog.close()


def test_gain_step_matches_reviews_and_skips(qtbot_or_app, runs):
    from listmode_multi_gain_dialog import MultiGainDialog, review_session, store_review
    s = _sorted(runs[0])
    dialog = MultiGainDialog(s, None)
    assert "No gain match yet" in dialog.apply_to_session()
    flow = dialog.match_all()
    _wait(lambda: flow.done)
    assert set(s.gains) == {1, 2, 256} and dialog.apply_to_session() is None
    sub = review_session(s, 2)
    assert (sub.x_channel, sub.y_channel) == (2, 0) and sub.gain is s.gains[2]
    dialog.review(2)
    assert dialog.step_result == (REVIEW, 2)
    sub.gain, sub.gain_skipped = None, True
    store_review(s, sub, 2)
    assert s.gain_skips == {2} and 2 not in s.gains and s.gain_skipped
    again = MultiGainDialog(s, None)
    assert "skipped" in again.table.item(2, 8).text()
    assert again.apply_to_session() is None
    again.set_skipped(2, False)
    assert "CH2" in again.apply_to_session()
    again.close()


def test_whole_operation_from_file_to_matrix(qtbot_or_app, runs, tmp_path):
    """The real controller through its five steps, with a Review on the way."""
    import listmode_session
    from PySide6.QtWidgets import QApplication
    sent, opened = [], []
    s = ListModeSession(nchan=NCHAN)
    s.send_spectra = lambda spectra, replace=None, note=None: sent.append(spectra)
    s.open_matrix = lambda name, matrix, axes, variance=None: opened.append(matrix)
    flow = listmode_operation.run_listmode_operation(
        None, open_path=str(runs[0]), session=s)
    step = _step("ListModeInputDialog")
    _wait(lambda: step.listmode is not None)
    step.next_button.click()
    step = _step("ListModeSinglesDialog")
    assert "Pairs of every two of the 4 detectors" in step.summary_label.text()
    assert "Time offsets against CH0" in step.summary_label.text()
    step.next_button.click()
    step = _step("MultiGainDialog")
    match = step.match_all()
    _wait(lambda: match.done)
    step.review(256)
    review = _step("GainMatchDialog")
    assert "B1CH0" in review.windowTitle()
    review.next_button.click()
    step = _step("MultiGainDialog")
    step.next_button.click()
    step = _step("TimeWindowDialog")
    step.next_button.click()
    step = _step("ListModeOutputDialog")
    assert sent and len(sent[-1]) == 5
    step.folder_edit.setText(str(tmp_path))
    step.pairs_check.setChecked(True)
    job = step.sort_and_save()
    _wait(lambda: job.done)
    assert job.error is None and len(s.written) == 7 * 2, s.written
    assert len(list(tmp_path.glob("*CH1-CH0*"))) >= 1
    step.next_button.click()
    _wait(lambda: flow.done)


@pytest.fixture
def qtbot_or_app():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def _wait(condition, seconds=25):
    import time
    from PySide6.QtWidgets import QApplication
    end = time.monotonic() + seconds
    while not condition():
        QApplication.processEvents()
        time.sleep(0.005)
        assert time.monotonic() < end, "timed out"


def _step(name):
    from listmode_session import active_step
    _wait(lambda: type(active_step()).__name__ == name and active_step().isVisible())
    return active_step()
