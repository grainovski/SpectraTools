"""The committed real-data list-mode fixture: 30 s of the Na-22 run.

tests/fixtures/compass/SData_listmode_na22_30s.root holds the first 32594
events (every event with Timestamp < 30 s) of the UNFILTERED stream of
Na22_261126_ANI_STEF (the untracked 600 s reference run), copied unchanged
and in file order into a tree with CoMPASS's own name ('Data'), title,
branch names and branch types. Beside it, listmode_na22_30s_info.txt is
that run's info file with the real/live times scaled to the 30 s kept
(and the RAW-stream count lines left out); see the note at its top.

Unlike the real-data tests in test_listmode_sort.py, these never skip:
the fixture is in the repository. Every pinned number below was counted
independently of the code under test -- numpy on the arrays uproot reads,
and the pairs by a lag loop over the time-ordered events (no
searchsorted, no chunking) -- and each test also re-derives its number
that way, so a pinned constant cannot silently drift from the file.
"""

from pathlib import Path

import numpy as np
import pytest

uproot = pytest.importorskip("uproot")


import listmode_io
from listmode_operation import sort_singles_and_pairs
from listmode_output_dialog import OutputChoice, sort_and_write
from listmode_session import InputFile, ListModeSession
from listmode_sort import dt_histogram, window_weight
from time_window_dialog import default_windows, snapped_max_dt

FIXTURE = (Path(__file__).resolve().parent / "fixtures" / "compass"
           / "SData_listmode_na22_30s.root")
INFO = FIXTURE.with_name("listmode_na22_30s_info.txt")

G = 10_000                    # ps, CoMPASS's coarse 10 ns tick
MAX_DT = 2_000_000            # ps, +-2 us, the session's default range

# ---- pinned numbers (independent count, see module docstring) ----------
N_EVENTS = 32594
PER_CHANNEL = {0: 16386, 1: 16208}
FLAG_COUNTS = {0x0: 32563, 0x800: 31}
FIRST_TS, LAST_TS = 263_730_000, 29_998_326_990_000       # ps
ENERGY_SUM = {0: 32_241_569, 1: 31_666_765}                 # sum of ADC values
N_PAIRS = 2185                # all-combination CH1-CH0 pairs, |dt| <= 2 us
N_PAIRS_DT0 = 1990            # of which dt == 0
PROMPT = (-10_000, 10_000)    # default: peak bin 0 +- 1 bin
RANDOMS = [(-2_000_000, -500_000), (500_000, 2_000_000)]
N_PROMPT_BINS, N_RANDOM_BINS = 3, 302
P_TOTAL, R_TOTAL = 2154, 26   # pairs in the prompt / random windows
P_CELLS = 2127                # distinct (CH0, CH1) cells of P


# ----------------------------------------------------------------------
# Independent counts
# ----------------------------------------------------------------------

def _raw():
    with uproot.open(FIXTURE) as f:
        a = f["Data"].arrays(library="np")
    return {k: v.astype(np.int64) if k != "CalibEnergy" else v
            for k, v in a.items()}


def _independent_pairs(a, max_dt=MAX_DT):
    """(dt, ex, ey) of every CH1-CH0 pair with |t1 - t0| <= max_dt, by
    comparing event i with event i + d for d = 1, 2, ... until no two
    events d apart are within range (time order makes that final)."""
    ch, t, e = a["Channel"], a["Timestamp"], a["Energy"]
    dts, exs, eys = [], [], []
    d = 1
    while True:
        i = np.arange(len(t) - d)
        i = i[t[i + d] - t[i] <= max_dt]
        if not len(i):
            break
        j = i + d
        yx = (ch[i] == 0) & (ch[j] == 1)        # earlier is Y (CH0)
        xy = (ch[i] == 1) & (ch[j] == 0)        # earlier is X (CH1)
        dts += [t[j[yx]] - t[i[yx]], t[i[xy]] - t[j[xy]]]
        exs += [e[j[yx]], e[i[xy]]]
        eys += [e[i[yx]], e[j[xy]]]
        d += 1
    return np.concatenate(dts), np.concatenate(exs), np.concatenate(eys)


def _sorted_triples(dt, ex, ey):
    order = np.lexsort((ey, ex, dt))
    return np.stack([dt[order], ex[order], ey[order]])


def _in_bins(dt, lo_bin, hi_bin):
    b = dt // G                                  # every dt is a multiple of G
    return (b >= lo_bin) & (b <= hi_bin)


@pytest.fixture(scope="module")
def raw():
    return _raw()


@pytest.fixture(scope="module")
def indep_pairs(raw):
    return _independent_pairs(raw)


def _session():
    s = ListModeSession()
    s.path = str(FIXTURE)
    s.listmode = listmode_io.open_listmode(FIXTURE)
    s.run_info = listmode_io.read_run_info(FIXTURE)
    s.exclude_flags = listmode_io.default_excluded_flags(s.listmode.flag_counts)
    s.gain_skipped = True
    return s


@pytest.fixture(scope="module")
def sorted_session():
    """A session taken through steps 1, 2 and 4 as the dialogs do: sort
    singles and pairs, skip gain matching, default windows and w."""
    s = _session()
    s.singles, s.pairs = sort_singles_and_pairs(s)
    g = s.granularity_ps
    mx = snapped_max_dt(s.max_dt_ps, g)
    centres, counts = dt_histogram(s.pairs.dt, g, mx)
    prompt, randoms = default_windows(centres, counts, g, mx)
    s.prompt_window, s.random_windows = prompt, list(randoms)
    s.weight, s.n_prompt_bins, s.n_random_bins = window_weight(prompt, randoms, g, mx)
    return s


# ----------------------------------------------------------------------
# The pinned numbers themselves describe this file
# ----------------------------------------------------------------------

def test_pinned_numbers_match_an_independent_count(raw, indep_pairs):
    ch, t, e, fl = raw["Channel"], raw["Timestamp"], raw["Energy"], raw["Flags"]
    assert len(ch) == N_EVENTS
    assert dict(enumerate(np.bincount(ch).tolist())) == PER_CHANNEL
    values, n = np.unique(fl, return_counts=True)
    assert dict(zip(values.tolist(), n.tolist())) == FLAG_COUNTS
    assert (int(t[0]), int(t[-1])) == (FIRST_TS, LAST_TS)
    assert t[-1] < 30 * 10**12                   # the 30 s cut
    assert {c: int(e[ch == c].sum()) for c in (0, 1)} == ENERGY_SUM
    dt, ex, ey = indep_pairs
    assert len(dt) == N_PAIRS
    assert int(np.count_nonzero(dt == 0)) == N_PAIRS_DT0
    assert np.all(dt % G == 0)
    h = np.bincount(dt // G + 200, minlength=401)
    assert int(np.argmax(h)) - 200 == 0          # peak bin at dt = 0
    p = _in_bins(dt, -1, 1)
    r = _in_bins(dt, -200, -50) | _in_bins(dt, 50, 200)
    assert int(p.sum()) == P_TOTAL and int(r.sum()) == R_TOTAL
    assert len(np.unique(ey[p] * 16384 + ex[p])) == P_CELLS


# ----------------------------------------------------------------------
# Reading
# ----------------------------------------------------------------------

def test_layout_is_compass_unfiltered():
    with uproot.open(FIXTURE) as f:
        assert {k.split(";")[0]: v for k, v in f.classnames().items()} == {"Data": "TTree"}
        tree = f["Data"]
        assert tree.title == "CoMPASS UNFILTERED events TTree"
        assert [(b.name, b.typename) for b in tree.branches] == [
            ("Channel", "uint16_t"), ("Timestamp", "uint64_t"),
            ("Board", "uint16_t"), ("Energy", "uint16_t"),
            ("CalibEnergy", "double"), ("Flags", "uint32_t")]


def test_open_listmode_describes_the_fixture():
    lm = listmode_io.open_listmode(FIXTURE)
    assert lm.tree_name == "Data" and lm.stream == "UNFILTERED"
    assert lm.n_entries == N_EVENTS
    assert lm.events_per_channel == PER_CHANNEL
    assert lm.flag_counts == FLAG_COUNTS
    assert lm.granularity_ps == G
    assert lm.is_sorted is True
    assert listmode_io.is_listmode_file(FIXTURE)
    assert listmode_io.num_entries(FIXTURE) == N_EVENTS
    # UNFILTERED holds no pile-up or saturation: nothing excluded by default
    # (0x800 is a trigger-counter marker on a good event).
    assert listmode_io.default_excluded_flags(lm.flag_counts) == set()


def test_iter_events_returns_the_file_in_order(raw):
    chunks = list(listmode_io.iter_events(FIXTURE, step_size=5000))
    assert [len(c.channel) for c in chunks] == [5000] * 6 + [N_EVENTS - 30000]
    for name, key in (("channel", "Channel"), ("timestamp", "Timestamp"),
                      ("energy", "Energy"), ("flags", "Flags")):
        got = np.concatenate([getattr(c, name) for c in chunks]).astype(np.int64)
        np.testing.assert_array_equal(got, raw[key])


def test_run_info_is_found_and_marks_the_trim():
    ri = listmode_io.read_run_info(FIXTURE)
    assert ri is not None and ri.path == INFO
    assert ri.run_id == "listmode_na22_30s"
    assert sorted(ri.channels) == [0, 1]
    for c, live, dead, c0, c1 in ((0, 29.949, 0.17, -19.567, 0.509),
                                  (1, 29.946, 0.18, -35.906, 0.515)):
        ch = ri.channels[c]
        assert ch.real_time_s == pytest.approx(30.0)
        assert ch.live_time_s == pytest.approx(live)
        assert ch.dead_time_percent == pytest.approx(dead)
        assert (ch.c0, ch.c1, ch.c2, ch.unit) == (c0, c1, 0.0, "keV")
        assert ch.input_counts is None and ch.output_counts is None
    # The scaling: 30 s times the full run's live/real (599.092/600.120 s,
    # 599.028/600.115 s), to the millisecond CoMPASS writes.
    assert round(30 * 599.092 / 600.120, 3) == 29.949
    assert round(30 * 599.028 / 600.115, 3) == 29.946


# ----------------------------------------------------------------------
# Singles and pairs (what the controller computes after step 1)
# ----------------------------------------------------------------------

def test_singles(sorted_session, raw):
    singles = sorted_session.singles
    ch, e = raw["Channel"], raw["Energy"]
    for c in (0, 1):
        assert int(singles[c].sum()) == PER_CHANNEL[c]
        assert int((singles[c] * np.arange(16384)).sum()) == ENERGY_SUM[c]
        np.testing.assert_array_equal(singles[c],
                                      np.bincount(e[ch == c], minlength=16384))
    assert singles.overflow == {0: 0, 1: 0}
    assert singles.excluded == 0


def test_pairs_within_2us(sorted_session, indep_pairs):
    pairs = sorted_session.pairs
    assert len(pairs.dt) == N_PAIRS
    assert int(np.count_nonzero(pairs.dt == 0)) == N_PAIRS_DT0
    assert int(np.abs(pairs.dt).max()) <= MAX_DT
    np.testing.assert_array_equal(
        _sorted_triples(pairs.dt, pairs.ex, pairs.ey),
        _sorted_triples(*indep_pairs))


# ----------------------------------------------------------------------
# Windows and the sort
# ----------------------------------------------------------------------

def test_default_windows_and_weight(sorted_session):
    s = sorted_session
    assert snapped_max_dt(s.max_dt_ps, s.granularity_ps) == MAX_DT
    assert tuple(s.prompt_window) == PROMPT
    assert [tuple(r) for r in s.random_windows] == RANDOMS
    # Inclusive bins: prompt -1..1 = 3; randoms -200..-50 and 50..200 = 151 each.
    assert (s.n_prompt_bins, s.n_random_bins) == (N_PROMPT_BINS, N_RANDOM_BINS)
    assert s.weight == 3 / 302


def _check_outcome(outcome, factor, indep_pairs, tmp_path):
    dt, ex, ey = indep_pairs
    p_mask = _in_bins(dt, -1, 1)
    r_mask = _in_bins(dt, -200, -50) | _in_bins(dt, 50, 200)
    assert outcome.w == 3 / 302
    assert outcome.prompt.dropped == 0 and outcome.random.dropped == 0
    assert int(outcome.prompt.matrix.total()) == factor * P_TOTAL
    assert int(outcome.random.matrix.total()) == factor * R_TOTAL
    assert outcome.n_prompt_pairs == factor * P_TOTAL
    assert outcome.n_random_pairs == factor * R_TOTAL
    for got, mask in ((outcome.prompt.matrix, p_mask), (outcome.random.matrix, r_mask)):
        cells, n = np.unique(ey[mask] * 16384 + ex[mask], return_counts=True)
        np.testing.assert_array_equal(got.index, cells)
        np.testing.assert_array_equal(got.values, factor * n)
    assert len(outcome.prompt.matrix.index) == P_CELLS
    # S = P - w R, cell by cell (independently: on the union of the cells).
    S = outcome.result
    dense = {}
    for k, v in zip(outcome.prompt.matrix.index.tolist(), outcome.prompt.matrix.values.tolist()):
        dense[k] = dense.get(k, 0.0) + v
    for k, v in zip(outcome.random.matrix.index.tolist(), outcome.random.matrix.values.tolist()):
        dense[k] = dense.get(k, 0.0) - (3 / 302) * v
    keys = sorted(k for k, v in dense.items() if v != 0)
    np.testing.assert_array_equal(S.index, keys)
    np.testing.assert_allclose(S.values, [dense[k] for k in keys], rtol=0, atol=1e-12)
    assert float(S.total()) == pytest.approx(factor * (P_TOTAL - R_TOTAL * 3 / 302),
                                             rel=1e-12)
    assert outcome.meta["totals"]["prompt"] == factor * P_TOTAL
    assert outcome.meta["totals"]["random"] == factor * R_TOTAL
    assert outcome.error is None
    assert [p.name for p, _ in outcome.written] == [f"fx{factor}.json"]


def test_sort_gives_p_r_and_s(sorted_session, indep_pairs, tmp_path):
    choice = OutputChoice(folder=tmp_path, base="fx1", write_mtx=False,
                          write_sparse=True, dense_factor=None)
    outcome = sort_and_write(sorted_session, choice)
    _check_outcome(outcome, 1, indep_pairs, tmp_path)
    assert outcome.meta["source_run"]["run_id"] == "listmode_na22_30s"


def test_two_file_sort_of_the_fixture_with_itself(sorted_session, indep_pairs, tmp_path):
    s = sorted_session
    s.more_files = [InputFile(listmode_io.open_listmode(FIXTURE),
                              listmode_io.read_run_info(FIXTURE))]
    try:
        choice = OutputChoice(folder=tmp_path, base="fx2", write_mtx=False,
                              write_sparse=True, dense_factor=None)
        outcome = sort_and_write(s, choice)
    finally:
        s.more_files = []
    _check_outcome(outcome, 2, indep_pairs, tmp_path)
    assert [f["totals"] for f in outcome.per_file] == [
        {"prompt": P_TOTAL, "random": R_TOTAL}] * 2
    assert outcome.meta["n_files"] == 2
    for c in (0, 1):
        np.testing.assert_array_equal(outcome.summed_singles[c], 2 * s.singles[c])


# ----------------------------------------------------------------------
# Must-fail controls: the checks above can fail
# ----------------------------------------------------------------------

def test_control_a_wrong_pinned_number_is_caught(sorted_session, indep_pairs, tmp_path):
    choice = OutputChoice(folder=tmp_path, base="fx1", write_mtx=False,
                          write_sparse=True, dense_factor=None)
    outcome = sort_and_write(sorted_session, choice)
    # The same outcome checked as if it were a two-file sort must fail.
    with pytest.raises(AssertionError):
        _check_outcome(outcome, 2, indep_pairs, tmp_path)


def test_control_shifted_prompt_window_changes_p(indep_pairs, tmp_path):
    s = _session()
    s.singles, s.pairs = sort_singles_and_pairs(s)
    s.prompt_window = (0, 20_000)                 # bins 0..2 instead of -1..1
    s.random_windows = list(RANDOMS)
    s.weight, s.n_prompt_bins, s.n_random_bins = window_weight(
        s.prompt_window, s.random_windows, G, MAX_DT)
    outcome = sort_and_write(s, OutputChoice(folder=tmp_path, base="fx1",
                                             write_mtx=False, write_sparse=False))
    dt = indep_pairs[0]
    assert int(outcome.prompt.matrix.total()) == int(_in_bins(dt, 0, 2).sum())
    assert int(outcome.prompt.matrix.total()) != P_TOTAL
    with pytest.raises(AssertionError):
        _check_outcome(outcome, 1, indep_pairs, tmp_path)
