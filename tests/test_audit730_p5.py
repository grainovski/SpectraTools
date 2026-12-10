"""7.3.0 audit, P5: with gain-shift tracking on, step 3 pairs each later
file in the same pass as its singles and keeps the pairs (packed, within
a memory budget), so step 5 does not read the file a second time.

Checked here: the packing is lossless; step 5's result with the cache is
identical to the result without it (control: one cached pair changed);
step 5 reads no file whose pairs are cached; the budget is kept; and the
cache goes by every route shift_singles goes by -- invalidate_from(1),
forget_later_file_sorts (an exclusion of a later file only, N1), Remove
file in the review window, a later file dropped in step 1 -- plus any
step-1 pairing choice changed without one of those (pairing_key)."""

from types import SimpleNamespace

import numpy as np
import pytest

import gain_match as G
import gain_shift as S
import gain_shift_dialog
import listmode_io
import listmode_operation
import listmode_session
from flows import wait_flow
from listmode_output_dialog import OutputChoice, sort_and_write
from listmode_session import (BACK, NEXT, InputFile, ListModeSession,
                              StepDialog, pairs_cache_budget)
from listmode_sort import Pairs, pack_pairs, window_weight
from test_gain_shift import _run, first, tracked_dialog  # noqa: F401 -- fixtures

NCHAN = 16384
G_PS, MAX = 10_000, 2_000_000


# ------------------------------------------------------------- packing


def _equal(a, b):
    return all(x.dtype == y.dtype and np.array_equal(x, y) for x, y in zip(a, b))


def test_packing_is_lossless_and_three_times_smaller():
    rng = np.random.default_rng(1)
    n = 10_000
    p = Pairs(rng.integers(-MAX, MAX + 1, n), rng.integers(0, 65536, n),
              rng.integers(0, 16384, n))
    packed = pack_pairs(p, key="k")
    assert packed.nbytes == 8 * n                   # 24 bytes a pair unpacked
    assert packed.key == "k"
    assert _equal(packed.unpack(), p)


def test_values_that_do_not_fit_stay_wide():
    big = Pairs(np.array([-(2**40), 2**40]), np.array([-1, 70_000]),
                np.array([2**33, 0]))
    packed = pack_pairs(big)
    assert packed.dt.dtype == np.int64 and packed.ey.dtype == np.int64
    assert packed.ex.dtype == np.int32
    assert _equal(packed.unpack(), big)
    empty = Pairs(*(np.zeros(0, dtype=np.int64) for _ in range(3)))
    assert _equal(pack_pairs(empty).unpack(), empty)


def test_budget_is_the_cap_or_an_eighth_of_what_is_free(monkeypatch):
    import system_memory
    monkeypatch.setattr(system_memory, "available_bytes", lambda: None)
    assert pairs_cache_budget() == listmode_session.PAIRS_CACHE_CAP
    # Less free memory than 8x the cap: an eighth of what is free.
    free = 4 * listmode_session.PAIRS_CACHE_CAP
    monkeypatch.setattr(system_memory, "available_bytes", lambda: free)
    assert pairs_cache_budget() == free // 8
    monkeypatch.setattr(system_memory, "available_bytes", lambda: 64 * 2**30)
    assert pairs_cache_budget() == listmode_session.PAIRS_CACHE_CAP


# ------------------------------------------------- a tracked 3-file sort


def _session(tmp_path):
    """Three synthetic runs; the later two drifted, their shifts known."""
    prompt, randoms = (-G_PS, G_PS), [(-MAX, -500_000), (500_000, MAX)]
    files = [_run(tmp_path, "Run_A", 5),
             _run(tmp_path, "Run_B", 6, start_tick=4_000_000, e0=2100, e1=3300),
             _run(tmp_path, "Run_C", 7, start_tick=9_000_000, e0=2050, e1=3150)]
    lms = [listmode_io.open_listmode(p) for p in files]
    s = ListModeSession(path=str(files[0]), listmode=lms[0], max_dt_ps=MAX, nchan=NCHAN)
    s.exclude_flags = listmode_io.default_excluded_flags(lms[0].flag_counts)
    s.more_files = [InputFile(m, None) for m in lms[1:]]
    s.singles, s.pairs = listmode_operation.sort_singles_and_pairs(s)
    s.gain = G.GainMatch([1.5, 0.93], nchan=NCHAN,
                         pairs=[G.GainPair(3000.0, 0.1, 2000.0, 0.1)])
    s.prompt_window, s.random_windows = prompt, list(randoms)
    s.weight, s.n_prompt_bins, s.n_random_bins = window_weight(prompt, randoms, G_PS, MAX)
    s.track_gain_shift = True
    for k, f in enumerate(s.more_files):
        s.gain_shifts[f.path] = S.FileShift(
            path=f.path,
            x=S.AxisShift(shift=G.GainMatch([0.3 * (k + 1), 3000.0 / 3300.0])),
            y=S.AxisShift(shift=G.GainMatch([-0.2 * (k + 1), 2000.0 / 2100.0])),
            key=S.reference_key(s.gain))
    return s


def _step3(s, budget):
    singles, pairs = gain_shift_dialog.sort_later_files(
        s, [f.path for f in s.more_files], lambda d, t: None, budget)
    s.shift_singles.update(singles)
    s.shift_pairs.update(pairs)


def _digest(out):
    parts = []
    for m in (out.prompt.matrix, out.random.matrix, out.result, out.variance):
        parts += [m.index.tobytes(), m.values.tobytes(), str(m.values.dtype)]
    for c in sorted(out.summed_singles):
        parts.append(np.asarray(out.summed_singles[c]).tobytes())
    return parts


def _sort(s, tmp_path, name):
    (tmp_path / name).mkdir()
    choice = OutputChoice(tmp_path / name, "t", write_mtx=True, write_sparse=True)
    out = sort_and_write(s, choice)
    assert out.error is None
    files = [open(p, "rb").read() for p, _size in out.written]
    assert len(files) == 2
    return _digest(out) + files


@pytest.fixture
def no_reads(monkeypatch):
    """Counts the list-mode files step 5 opens for reading."""
    reads = []
    real = listmode_io.iter_events

    def counting(source, *a, **k):
        reads.append(getattr(source, "path", source))
        return real(source, *a, **k)
    monkeypatch.setattr(listmode_io, "iter_events", counting)
    return reads


def test_step5_with_cached_pairs_is_identical_and_reads_nothing(tmp_path, no_reads):
    plain = _session(tmp_path)
    _step3(plain, 0)
    assert plain.shift_pairs == {}
    no_reads.clear()
    reference = _sort(plain, tmp_path, "plain")
    assert len(no_reads) == 2                   # both later files read again

    cached = _session(tmp_path)
    _step3(cached, pairs_cache_budget())
    assert set(cached.shift_pairs) == {f.path for f in cached.more_files}
    for f in cached.more_files:                 # the very same singles
        for c in plain.shift_singles[f.path]:
            assert np.array_equal(plain.shift_singles[f.path][c],
                                  cached.shift_singles[f.path][c])
    no_reads.clear()
    assert _sort(cached, tmp_path, "cached") == reference
    assert no_reads == []                       # no file read in step 5

    # Control: one cached pair one channel off changes the result.
    path = cached.more_files[0].path
    packed = cached.shift_pairs[path]
    inside = np.flatnonzero(np.abs(packed.unpack().dt) <= G_PS)[0]
    ex = packed.ex.copy()
    ex[inside] += 1
    cached.shift_pairs[path] = packed._replace(ex=ex)
    assert _sort(cached, tmp_path, "control") != reference


def test_the_budget_is_kept_and_the_rest_read_again(tmp_path, no_reads, monkeypatch):
    s = _session(tmp_path)
    one = pack_pairs(listmode_operation.sort_singles_and_pairs(
        s, listmode=s.more_files[0].listmode)[1]).nbytes
    calls = []
    real = listmode_operation.sort_singles_and_pairs

    def recording(session, progress=None, listmode=None, with_singles=True):
        calls.append(with_singles)
        return real(session, progress or (lambda d, t: None), listmode=listmode,
                    with_singles=with_singles)
    monkeypatch.setattr(listmode_operation, "sort_singles_and_pairs", recording)
    _step3(s, one)                              # room for the first file only
    monkeypatch.setattr(listmode_operation, "sort_singles_and_pairs", real)
    first_path, second_path = (f.path for f in s.more_files)
    assert set(s.shift_pairs) == {first_path}
    assert s.cached_pairs_bytes() <= one
    # The second file was sorted singles-only (no pairing once full).
    assert calls == [True]
    no_reads.clear()
    reference = _session(tmp_path)
    _step3(reference, 0)
    assert _sort(s, tmp_path, "half") == _sort(reference, tmp_path, "none")


def test_a_file_too_big_for_the_budget_is_not_kept(tmp_path):
    s = _session(tmp_path)
    _step3(s, 1)
    assert s.shift_pairs == {}
    assert set(s.shift_singles) == {f.path for f in s.more_files}


# ------------------------------------------------------------ invalidation


def _filled():
    s = ListModeSession(path="a.root", max_dt_ps=MAX)
    s.exclude_flags = {0x4000}
    packed = pack_pairs(Pairs(np.array([5]), np.array([7]), np.array([9])),
                        s.pairing_key())
    s.shift_singles = {"b.root": "singles"}
    s.shift_pairs = {"b.root": packed}
    return s


def test_invalidate_from_input_forgets_the_pairs():
    s = _filled()
    s.invalidate_from(1)
    assert s.shift_pairs == {} and s.cached_pairs("b.root") is None


@pytest.mark.parametrize("step", [2, 3, 4, 5])
def test_later_steps_keep_the_pairs(step):
    """Pairs depend on step 1 only: a new gain match, new windows or a
    new output keep them (the gain shift is applied after pairing)."""
    s = _filled()
    s.invalidate_from(step)
    assert s.cached_pairs("b.root") is not None


def test_forget_later_file_sorts_forgets_the_pairs():
    s = _filled()
    s.forget_later_file_sorts()
    assert s.shift_pairs == {}


@pytest.mark.parametrize("change", [
    lambda s: setattr(s, "max_dt_ps", MAX // 2),
    lambda s: setattr(s, "x_channel", 2),
    lambda s: setattr(s, "y_channel", 3),
    lambda s: setattr(s, "exclude_flags", {0x4000, 0x8000}),
])
def test_a_stale_pairing_key_is_never_used(change):
    """Belt and braces: a step-1 choice changed by a route that did not
    clear the cache still makes step 5 read the file again."""
    s = _filled()
    assert s.cached_pairs("b.root") is not None
    change(s)
    assert s.cached_pairs("b.root") is None


def test_stale_pairs_make_step5_read_the_file(tmp_path, no_reads):
    s = _session(tmp_path)
    _step3(s, pairs_cache_budget())
    path = s.more_files[0].path
    s.shift_pairs[path] = s.shift_pairs[path]._replace(key=("old",))
    reference = _session(tmp_path)
    _step3(reference, 0)
    expected = _sort(reference, tmp_path, "ref")
    no_reads.clear()
    assert _sort(s, tmp_path, "stale") == expected
    assert [str(p) for p in no_reads] == [path]   # the stale file only


def test_remove_file_in_the_review_window_drops_its_pairs():
    s = _filled()
    s.more_files = [InputFile(SimpleNamespace(path="b.root"), None)]
    fake = SimpleNamespace(session=s, status=SimpleNamespace(setText=lambda t: None),
                           refresh=lambda: None)
    assert gain_shift_dialog.GainShiftDialog.remove_file(fake, 0)
    assert s.shift_pairs == {} and s.shift_singles == {}


# ------------------------------------- the controller (step 1 revisited)


@pytest.fixture
def fake_job(monkeypatch):
    def fake(parent, title, label, fn):
        return ("singles", "pairs"), None
        yield  # noqa: unreachable -- makes this a generator
    monkeypatch.setattr(listmode_operation, "progress_job", fake)


def _drive(on_input):
    """Steps 1-5 as stubs: 1, 2, 3 (fills the cache for b.root and c.root
    on its first visit), back to 1 (on_input changes something), then
    on to the end. Returns the session."""
    visits = []
    answers = [NEXT, NEXT, BACK, BACK, NEXT, NEXT, NEXT, NEXT, NEXT]

    def make(index):
        class Stub(StepDialog):
            def __init__(self, session, parent=None):
                super().__init__(session, f"Step {index}", parent, first=index == 0)

            def start_wait(self, resume):
                visits.append(index)
                s = self.session
                if index == 0:
                    if len(visits) == 1:
                        s.path = "a.root"
                        s.listmode = SimpleNamespace(flag_counts={0: 100})
                        s.more_files = [InputFile(SimpleNamespace(path=p), None)
                                        for p in ("b.root", "c.root")]
                    else:
                        on_input(s)
                if index == 2 and visits.count(2) == 1:
                    s.gain = "gain"
                    key = s.pairing_key()
                    s.shift_singles = {"b.root": 1, "c.root": 2}
                    s.shift_pairs = {p: pack_pairs(Pairs(np.array([1]), np.array([2]),
                                                         np.array([3])), key)
                                     for p in ("b.root", "c.root")}
                self.step_result = answers.pop(0)
                resume(0)
        return Stub

    s = wait_flow(listmode_operation.run_listmode_operation(
        None, steps=[make(i) for i in range(5)]))
    assert visits == [0, 1, 2, 1, 0, 1, 2, 3, 4]
    return s


def test_controller_a_later_file_only_exclusion_forgets_the_pairs(qapp, fake_job):
    s = _drive(lambda s: setattr(s, "exclude_flags", {0x8000}))
    assert s.gain == "gain"                     # the first file kept
    assert s.shift_pairs == {}


def test_controller_a_new_pairing_range_forgets_the_pairs(qapp, fake_job):
    s = _drive(lambda s: setattr(s, "max_dt_ps", MAX * 2))
    assert s.gain is None                       # invalidate_from(1)
    assert s.shift_pairs == {}


def test_controller_new_detectors_forget_the_pairs(qapp, fake_job):
    s = _drive(lambda s: (setattr(s, "x_channel", 0), setattr(s, "y_channel", 1)))
    assert s.shift_pairs == {}


def test_controller_a_dropped_later_file_loses_its_pairs_only(qapp, fake_job):
    s = _drive(lambda s: setattr(s, "more_files", s.more_files[:1]))
    assert set(s.shift_pairs) == {"b.root"}
    assert s.cached_pairs("b.root") is not None


# ----------------------------------------- the review window stores them


def test_measuring_stores_the_pairs_within_what_is_left(tracked_dialog, monkeypatch):  # noqa: F811
    s = tracked_dialog.session
    del s.shift_singles["c.root"]               # c must be sorted
    old = pack_pairs(Pairs(np.arange(4), np.arange(4), np.arange(4)), s.pairing_key())
    s.shift_pairs = {"b.root": old, "gone.root": old}
    seen = {}

    def fake_sort(session, paths, progress, pairs_budget=0):
        seen["paths"], seen["budget"] = list(paths), pairs_budget
        return ({"c.root": s.shift_singles["b.root"]},
                {"c.root": pack_pairs(Pairs(np.arange(3), np.arange(3),
                                            np.arange(3)), s.pairing_key())})
    monkeypatch.setattr(gain_shift_dialog, "sort_later_files", fake_sort)
    monkeypatch.setattr(gain_shift_dialog, "pairs_cache_budget", lambda: 1000)
    review = gain_shift_dialog.GainShiftDialog(tracked_dialog)
    wait_flow(review.measure(all_files=True))
    assert seen["paths"] == ["c.root"]
    assert seen["budget"] == 1000 - old.nbytes  # gone.root dropped first
    assert set(s.shift_pairs) == {"b.root", "c.root"}
