"""Several list-mode files in one sort (v7 plan, Task 9).

The first file is the reference: every setting and steps 2-4 are chosen
on it. Step 5 sorts every file with exactly those settings, one file at
a time, pairs each file on its own, and adds the prompt and random
counts into one P and one R; S = P - w R with the one w. Each check here
recomputes what is expected independently, from listmode_io and
listmode_sort, and has a control that fails when the rule is broken.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import listmode_io
import listmode_operation
import listmode_output_dialog as lod
from gain_match import GainMatch
from listmode_input_dialog import ListModeInputDialog
from listmode_output_dialog import (
    ListModeOutputDialog, OutputChoice, default_base_name, file_seeds,
    sort_and_write,
)
from listmode_session import BACK, NEXT, InputFile, ListModeSession, StepDialog
from listmode_sort import (
    pair_events, sort_matrix, sort_singles, subtract, window_mask,
    window_weight,
)
from matrix_symmetrize import DEFAULT_SEED
from synthetic_sdata import coincidence_events, simple_events, write_sdata
from flows import settle, wait_flow

G = 10_000
MAX = 2_000_000
PROMPT = (-G, G)
RANDOMS = [(-MAX, -500_000), (500_000, MAX)]
NCHAN = 16384


# ----------------------------------------------------------------------
# Synthetic runs
# ----------------------------------------------------------------------

def _run(tmp_path, name, seed, start_tick=100, **kw):
    """<tmp>/<name>/UNFILTERED/SData_<name>.root, as CoMPASS lays it out."""
    folder = tmp_path / name / "UNFILTERED"
    folder.mkdir(parents=True, exist_ok=True)
    ch, ts, e, fl = coincidence_events(seed=seed, start_tick=start_tick, **kw)
    path = write_sdata(str(folder / f"SData_{name}.root"), ch, ts, e, fl,
                       chunks=3)
    return path, (ch, ts, e, fl)


@pytest.fixture
def runs(tmp_path):
    """Three small runs with different events and coincidence energies."""
    return [_run(tmp_path, "Run_A", 5),
            _run(tmp_path, "Run_B", 6, start_tick=4_000_000, e0=2100, e1=3300),
            _run(tmp_path, "Run_C", 7, n_coinc=900, n_single=2500)]


def _session(paths, gain=True):
    """A session as steps 1-4 leave it, for `paths` (first = reference)."""
    lms = [listmode_io.open_listmode(p) for p in paths]
    s = ListModeSession(path=str(paths[0]), listmode=lms[0], max_dt_ps=MAX,
                        nchan=NCHAN)
    s.exclude_flags = listmode_io.default_excluded_flags(lms[0].flag_counts)
    s.more_files = [InputFile(lm, None) for lm in lms[1:]]
    s.singles, s.pairs = listmode_operation.sort_singles_and_pairs(s)
    if gain:
        s.gain = GainMatch([1.5, 0.93], nchan=NCHAN)
    else:
        s.gain_skipped = True
    s.prompt_window = PROMPT
    s.random_windows = list(RANDOMS)
    s.weight, s.n_prompt_bins, s.n_random_bins = window_weight(PROMPT, RANDOMS, G, MAX)
    return s


def _x_map(s, seed):
    if s.gain_skipped:
        return None

    def f(e):
        ch, ok = s.gain.apply(np.asarray(e).astype(np.int64), seed=seed, nchan=NCHAN)
        return np.where(ok, ch, -1)
    return f


def _expected_file(s, path, index):
    """P and R of one file, sorted on its own straight from the reader."""
    pairs = pair_events(listmode_io.iter_events(path), MAX, s.x_channel,
                        s.y_channel, exclude_flags=s.exclude_values)
    pm = window_mask(pairs.dt, PROMPT, G)
    rm = window_mask(pairs.dt, RANDOMS, G)
    seed_p, seed_r = file_seeds(DEFAULT_SEED, index)
    P = sort_matrix(pairs.ex, pairs.ey, pm, (NCHAN, NCHAN), _x_map(s, seed_p))
    R = sort_matrix(pairs.ex, pairs.ey, rm, (NCHAN, NCHAN), _x_map(s, seed_r))
    return P, R, int(pm.sum()), int(rm.sum())


def _sparse_sum(matrices):
    """(index, values) of the cell-by-cell sum, computed with a dict."""
    total = {}
    for m in matrices:
        for i, v in zip(m.index.tolist(), m.values.tolist()):
            total[i] = total.get(i, 0) + v
    keys = sorted(k for k, v in total.items() if v != 0)
    return np.array(keys, dtype=np.int64), np.array([total[k] for k in keys])


def _no_files(tmp_path):
    return OutputChoice(tmp_path, "m", write_mtx=False, write_sparse=False)


# ----------------------------------------------------------------------
# The summed sort
# ----------------------------------------------------------------------

def test_summed_p_and_r_are_the_sum_of_the_per_file_sorts(qapp, tmp_path, runs):
    paths = [p for p, _ in runs]
    s = _session(paths)
    o = sort_and_write(s, _no_files(tmp_path))
    expected = [_expected_file(s, p, i) for i, p in enumerate(paths)]

    for got, which in ((o.prompt, 0), (o.random, 1)):
        idx, vals = _sparse_sum([e[which].matrix for e in expected])
        np.testing.assert_array_equal(got.matrix.index, idx)
        np.testing.assert_array_equal(got.matrix.values, vals)
        assert got.matrix.values.dtype.kind == "i"
        assert got.dropped == sum(e[which].dropped for e in expected)
    assert o.n_prompt_pairs == sum(e[2] for e in expected)
    assert o.n_random_pairs == sum(e[3] for e in expected)
    # One w for all files, and S from the summed P and R.
    assert o.w == s.weight
    S = subtract(o.prompt.matrix, o.random.matrix, s.weight)
    np.testing.assert_array_equal(o.result.index, S.index)
    np.testing.assert_array_equal(o.result.values, S.values)

    # Per-file counts, in file order, with each file's own seeds.
    assert [f["path"] for f in o.per_file] == [str(Path(p)) for p in paths]
    for i, (f, e) in enumerate(zip(o.per_file, expected)):
        assert f["pairs_in_windows"] == {"prompt": e[2], "random": e[3]}
        assert f["totals"] == {"prompt": int(e[0].matrix.total()),
                               "random": int(e[1].matrix.total())}
        assert f["dropped"] == {"prompt": e[0].dropped, "random": e[1].dropped}
        assert f["seeds"] == dict(zip(("gain_dither_prompt", "gain_dither_random"),
                                      file_seeds(DEFAULT_SEED, i)))
    assert [f["run_id"] for f in o.per_file] == ["Run_A", "Run_B", "Run_C"]
    # The metadata lists every file with its counts.
    assert o.meta["n_files"] == 3
    assert o.meta["input_files"] == o.per_file
    assert o.meta["source_run"]["run_id"] == "Run_A"
    assert o.meta["totals"]["prompt"] == sum(f["totals"]["prompt"] for f in o.per_file)


def test_the_dither_seeds_differ_per_file_and_file_0_keeps_the_one_file_ones():
    assert file_seeds(DEFAULT_SEED, 0) == (DEFAULT_SEED, DEFAULT_SEED + 1)
    used = [s for i in range(5) for s in file_seeds(DEFAULT_SEED, i)]
    used.append(DEFAULT_SEED + 2)                # the .mtx rounding
    assert len(set(used)) == len(used)


def test_per_file_seeds_matter_control(qapp, tmp_path, runs):
    """Control: with the gain map on, sorting file 2 with file 1's seeds
    gives a different P, so the per-file comparison above can tell."""
    paths = [runs[0][0], runs[1][0]]
    s = _session(paths)
    o = sort_and_write(s, _no_files(tmp_path))
    wrong = [_expected_file(s, paths[0], 0)[0].matrix,
             _expected_file(s, paths[1], 0)[0].matrix]
    idx, vals = _sparse_sum(wrong)
    assert not (np.array_equal(o.prompt.matrix.index, idx)
                and np.array_equal(o.prompt.matrix.values, vals))


def test_a_single_file_sorts_exactly_as_before(qapp, tmp_path, runs):
    """One file is just a list of length one: same P, R, S and metadata
    keys as the one-file sort, and no per-file block."""
    path = runs[0][0]
    s = _session([path])
    o = sort_and_write(s, _no_files(tmp_path))
    P, R, n_p, n_r = _expected_file(s, path, 0)
    np.testing.assert_array_equal(o.prompt.matrix.values, P.matrix.values)
    np.testing.assert_array_equal(o.random.matrix.index, R.matrix.index)
    assert (o.n_prompt_pairs, o.n_random_pairs) == (n_p, n_r)
    assert "input_files" not in o.meta and "n_files" not in o.meta
    assert o.summed_singles is None
    assert default_base_name(s) == "Run_A_gg_sub"
    text = ListModeOutputDialog.summary_text(o)
    assert text.startswith("Prompt: ") and "reference" not in text


# ----------------------------------------------------------------------
# No pair across two files
# ----------------------------------------------------------------------

def test_no_pair_is_formed_across_two_files(qapp, tmp_path):
    """File 1 ends with a CH0 event; file 2 starts 10 ns later with a CH1
    event -- inside the prompt window. They must not pair."""
    def events(t_ticks, channels, energies):
        n = len(t_ticks)
        return (np.asarray(channels, dtype=np.uint16),
                (np.asarray(t_ticks, dtype=np.uint64) * np.uint64(G)),
                np.asarray(energies, dtype=np.uint16), np.zeros(n, np.uint32))

    # A few ordinary pairs inside each file, so each has two channels.
    a = events([100, 100, 5000, 5000, 9000], [0, 1, 0, 1, 0], [500, 600, 510, 610, 4444])
    b = events([9001, 12000, 12000, 15000], [1, 0, 1, 0], [5555, 520, 620, 530])
    (tmp_path / "A" / "UNFILTERED").mkdir(parents=True)
    (tmp_path / "B" / "UNFILTERED").mkdir(parents=True)
    pa = write_sdata(str(tmp_path / "A" / "UNFILTERED" / "SData_A.root"), *a)
    pb = write_sdata(str(tmp_path / "B" / "UNFILTERED" / "SData_B.root"), *b)
    s = _session([pa, pb], gain=False)
    o = sort_and_write(s, _no_files(tmp_path))
    cross = 4444 * NCHAN + 5555            # row = Y (CH0) 4444, column = X 5555
    assert cross not in set(o.prompt.matrix.index.tolist())
    assert cross not in set(o.random.matrix.index.tolist())
    assert o.n_prompt_pairs == 3           # (600,500), (610,510), (620,520)
    # Control: the same events as ONE stream do form that pair.
    joined = [np.concatenate([x, y]) for x, y in zip(a, b)]
    pairs = pair_events([SimpleNamespace(channel=joined[0], timestamp=joined[1].astype(np.int64),
                                         energy=joined[2], flags=joined[3])], MAX)
    one = sort_matrix(pairs.ex, pairs.ey, window_mask(pairs.dt, PROMPT, G), (NCHAN, NCHAN))
    assert cross in set(one.matrix.index.tolist())


# ----------------------------------------------------------------------
# Summed singles
# ----------------------------------------------------------------------

def test_summed_singles_cover_every_file_with_the_same_exclusions(qapp, tmp_path, runs):
    paths = [p for p, _ in runs]
    s = _session(paths)
    o = sort_and_write(s, _no_files(tmp_path))
    singles = o.summed_singles
    for c in (0, 1):
        want = sum(np.bincount(e[(ch == c) & (fl != 0x8000)].astype(int), minlength=NCHAN)
                   for _p, (ch, _ts, e, fl) in runs)
        np.testing.assert_array_equal(singles[c], want)
    assert singles.excluded == sum(int(np.count_nonzero(fl == 0x8000))
                                   for _p, (_c, _t, _e, fl) in runs)
    # Control: the first file's own singles are not the sum.
    assert not np.array_equal(s.singles[0], singles[0])


def test_step5_sends_the_summed_singles_gain_matched(qapp, tmp_path, runs, monkeypatch):
    """7.0.3 (user: "the summed spectra in the end should be matched"):
    Send summed singles re-sends the GAIN-MATCHED summed pair the sort
    sent by itself -- same names, same counts, same replace tag -- not
    both detectors raw, which left CH1 on its own gain beside CH0."""
    monkeypatch.setattr(lod.QMessageBox, "warning", lambda *a, **k: None)
    s = _session([runs[0][0], runs[1][0]])
    calls = []
    s.send_spectra = lambda spectra, **kw: calls.append((list(spectra), kw))
    d = ListModeOutputDialog(s)
    assert not d.send_singles_button.isHidden()
    assert not d.send_singles_button.isEnabled()      # nothing sorted yet
    d.folder_edit.setText(str(tmp_path))
    d.mtx_check.setChecked(False)
    assert d.base_edit.text() == "Run_A_2files_gg_sub"
    assert wait_flow(d.sort_and_save())
    assert len(calls) == 1                            # the sort's own send
    auto, auto_kw = calls[0]
    assert d.send_singles_button.isEnabled()
    d.send_singles_button.click()
    assert len(calls) == 2
    sent, kw = calls[1]
    assert [n for n, _ in sent] == [n for n, _ in auto] == [
        "Run_A CH0 singles (gain reference) (2 files summed)",
        "Run_A CH1 singles gain-matched to CH0 (2 files summed)"], sent
    for (_n, a), (_m, b) in zip(sent, auto):
        np.testing.assert_array_equal(a, b)
    assert kw["replace"] == auto_kw["replace"]       # replaces, no duplicate
    # Y is the summed reference as it is; X is the summed X put through
    # the gain map with the singles' dither -- not the raw summed X.
    np.testing.assert_array_equal(sent[0][1], s.summed_singles[0])
    want, _below, _above = s.gain.map_histogram(
        np.asarray(s.summed_singles[1]), seed=DEFAULT_SEED + lod.SINGLES_SEED_OFFSET,
        nchan=NCHAN)
    np.testing.assert_array_equal(sent[1][1], want)
    assert not np.array_equal(sent[1][1], s.summed_singles[1])   # control
    assert "Sent:" in d.sent_label.text()
    text = d.summary_label.text()
    assert "2 files, each sorted on its own" in text
    assert "SData_Run_A.root (reference)" in text and "SData_Run_B.root" in text
    assert "Summed over all files:" in text


def test_one_file_has_no_send_summed_singles(qapp, tmp_path, runs):
    d = ListModeOutputDialog(_session([runs[0][0]]))
    assert d.send_singles_button.isHidden()


# ----------------------------------------------------------------------
# Step 1: the file list
# ----------------------------------------------------------------------

@pytest.fixture
def warnings(monkeypatch):
    shown = []
    monkeypatch.setattr("listmode_session.QMessageBox.warning",
                        lambda *a, **k: shown.append(a[2]))
    return shown


def _write(tmp_path, name, tree="Data", tick=10_000, shuffle=False,
           channels=None, seed=3, n=800):
    ch, ts, e, fl = simple_events(n, seed=seed, tick_ps=tick)
    if channels is not None:
        ch = np.asarray(channels, dtype=np.uint16)[np.arange(n) % len(channels)]
    if shuffle:
        ts = ts.copy()
        ts[[10, 11]] = ts[[11, 10]]
    return write_sdata(str(tmp_path / name), ch, ts, e, fl, tree=tree)


def test_open_several_files_shows_the_first_plus_totals(qapp, tmp_path):
    a = _write(tmp_path, "SData_a.root", n=800)
    b = _write(tmp_path, "SData_b.root", n=500, seed=4)
    d = ListModeInputDialog(ListModeSession())
    assert wait_flow(d.open_paths([a, b]))
    assert d.path_edit.text() == a
    assert d.files_table.rowCount() == 2
    assert d.files_table.item(0, 0).text() == "1. SData_a.root  (reference)"
    assert d.files_table.item(1, 0).text() == "2. SData_b.root"
    assert d.files_table.item(1, 1).text() == "500"
    assert d.files_table.item(0, 2).text() == "no <run>_info.txt"
    assert d.info_labels["entries"].text() == "800 (all 2 files: 1,300)"
    assert "(all files: CH0: " in d.info_labels["channels"].text()
    assert "all runs in the 2 files: unknown (2 files without <run>_info.txt)" \
        in d.info_labels["live"].text()
    # Flags: the first file's counts, and a visible all-files column.
    from listmode_input_dialog import COL_ALL, COL_COUNT
    assert not d.flags_table.isColumnHidden(COL_ALL)
    la, lb = (listmode_io.open_listmode(p) for p in (a, b))
    row = [int(d.flags_table.item(r, 0).data(256))
           for r in range(d.flags_table.rowCount())].index(0x8000)
    assert d.flags_table.item(row, COL_COUNT).text() == f"{la.flag_counts[0x8000]:,}"
    assert d.flags_table.item(row, COL_ALL).text() == \
        f"{la.flag_counts[0x8000] + lb.flag_counts[0x8000]:,}"
    assert d.warning_label.isHidden() and d.error_label.isHidden()
    # One file: the all-files column is hidden and the labels are as before.
    d.remove_file(1)
    assert d.flags_table.isColumnHidden(COL_ALL)
    assert d.info_labels["entries"].text() == "800"


def test_run_info_live_times_are_summed(qapp, tmp_path):
    paths = []
    for name, live in (("r1", "0:10:00"), ("r2", "0:05:00")):
        run = tmp_path / name
        (run / "UNFILTERED").mkdir(parents=True)
        (run / f"{name}_info.txt").write_text(
            f"Run ID = {name}\nCH0@DT5780SCP_1\n\tLive time = {live}\n"
            f"CH1@DT5780SCP_1\n\tLive time = {live}\n", encoding="latin-1")
        paths.append(_write(run / "UNFILTERED", f"SData_{name}.root"))
    d = ListModeInputDialog(ListModeSession())
    assert wait_flow(d.open_paths(paths))
    assert d.files_table.item(1, 2).text() == "CH0 300.000 s, CH1 300.000 s"
    assert d.info_labels["live"].text().endswith(
        "; all runs in the 2 files: CH0: 900.000 s live, CH1: 900.000 s live")


@pytest.mark.parametrize("kind,reason", [
    ("filtered", "it is a FILTERED stream and the first file is UNFILTERED"),
    ("tick", "its timestamp granularity is 5 ns, the first file's is 10 ns"),
    ("unsorted", "its events are not in time order"),
    ("channel", "it has no events on CH1"),
])
def test_an_incompatible_file_is_refused_by_name(qapp, tmp_path, kind, reason):
    first = _write(tmp_path, "SData_first.root")
    bad = {"filtered": lambda: _write(tmp_path, "SDataF_bad.root", tree="Data_F"),
           "tick": lambda: _write(tmp_path, "SData_bad.root", tick=5_000),
           "unsorted": lambda: _write(tmp_path, "SData_bad.root", shuffle=True),
           "channel": lambda: _write(tmp_path, "SData_bad.root", channels=[0, 2]),
           }[kind]()
    name = Path(bad).name
    message = f"{name} cannot be sorted together with the first file: {reason}."
    d = ListModeInputDialog(ListModeSession())
    assert wait_flow(d.open_path(first))
    assert wait_flow(d.add_paths([bad])) is False
    assert d.error_label.text() == message and not d.error_label.isHidden()
    assert d.files_table.rowCount() == 1 and d.more == []
    # The same through Browse… with both picked at once.
    d2 = ListModeInputDialog(ListModeSession())
    if kind == "channel":                     # the channels are not chosen yet
        assert wait_flow(d2.open_paths([first, bad]))
        assert len(d2.more) == 1
    else:
        assert wait_flow(d2.open_paths([first, bad])) is False
        assert message in d2.error_label.text() and d2.more == []
    # Control: a good second file is taken.
    good = _write(tmp_path, "SData_good.root", seed=8)
    assert wait_flow(d.add_paths([good])) and len(d.more) == 1


def test_a_detector_a_later_file_lacks_refuses_next_by_name(qapp, tmp_path, warnings):
    first = _write(tmp_path, "SData_first.root", channels=[0, 1, 2], seed=3)
    second = _write(tmp_path, "SData_second.root", seed=4)       # CH0, CH1 only
    d = ListModeInputDialog(ListModeSession())
    assert wait_flow(d.open_paths([first, second]))
    d.x_combo.setCurrentIndex(d.x_combo.findData(2))
    message = ("SData_second.root cannot be sorted together with the first "
               "file: it has no events on CH2.")
    assert message in d.warning_label.text()
    d.next_button.click()
    settle()
    assert d.step_result != NEXT and warnings == [message]
    assert d.session.path is None
    d.x_combo.setCurrentIndex(d.x_combo.findData(1))                # control
    assert d.warning_label.isHidden()
    d.next_button.click()
    settle()
    assert d.step_result == NEXT


def test_a_file_listed_twice_is_refused_with_a_note(qapp, tmp_path, warnings):
    """7.0.1: the same file (same resolved path) is listed once. It used to
    be taken twice with a warning, and its events were sorted twice,
    silently doubling every count of the matrix (v7.0.1 audit)."""
    import shutil

    from listmode_input_dialog import duplicate_message

    a = _write(tmp_path, "SData_a.root")
    note = duplicate_message("SData_a.root")
    d = ListModeInputDialog(ListModeSession())
    assert wait_flow(d.open_paths([a, a])) is False
    assert [Path(p) for p in d.file_paths()] == [Path(a)]
    assert note in d.error_label.text() and not d.error_label.isHidden()
    # Add... of a file already listed, under another spelling of its path.
    other_spelling = str(Path(a).parent / "." / Path(a).name.upper())
    assert wait_flow(d.add_paths([other_spelling])) is False
    assert d.more == [] and note.replace("SData_a.root", Path(other_spelling).name) \
        in d.error_label.text()
    # Control: a copy under another name is another file, and is added.
    copy = shutil.copy(a, tmp_path / "SData_a_copy.root")
    assert wait_flow(d.add_paths([str(copy)])) is True
    d.next_button.click()
    settle()
    assert d.step_result == NEXT and len(d.session.more_files) == 1


def test_make_first_and_remove(qapp, tmp_path):
    a = _write(tmp_path, "SData_a.root", n=800)
    b = _write(tmp_path, "SData_b.root", n=500, seed=4)
    c = _write(tmp_path, "SData_c.root", n=300, seed=5)
    d = ListModeInputDialog(ListModeSession())
    assert wait_flow(d.open_paths([a, b, c]))
    d.set_flag_excluded(0x800, True)                 # a choice to keep
    d.files_table.selectRow(2)
    d.first_button.click()
    assert d.path_edit.text() == str(Path(c))
    assert [Path(p).name for p in d.file_paths()] == ["SData_c.root", "SData_a.root",
                                                    "SData_b.root"]
    assert d.info_labels["entries"].text() == "300 (all 3 files: 1,600)"
    assert 0x800 in d.excluded_flag_values()        # kept across the reorder
    assert d.apply_to_session() is None
    s = d.session
    assert Path(s.path).name == "SData_c.root"
    assert [Path(p).name for p in s.paths] == ["SData_c.root", "SData_a.root",
                                             "SData_b.root"]
    # Removing the first makes the next one the reference.
    d.files_table.selectRow(0)
    d.remove_button.click()
    assert Path(d.path_edit.text()).name == "SData_a.root"
    assert d.files_table.rowCount() == 2


def test_back_keeps_the_list(qapp, tmp_path):
    a = _write(tmp_path, "SData_a.root")
    b = _write(tmp_path, "SData_b.root", seed=4)
    s = ListModeSession()
    d = ListModeInputDialog(s)
    assert wait_flow(d.open_paths([a, b]))
    d.next_button.click()
    settle()
    assert d.step_result == NEXT and len(s.more_files) == 1
    again = ListModeInputDialog(s)                    # Back from step 2
    again.load_from_session()
    settle()
    assert [Path(p).name for p in again.file_paths()] == ["SData_a.root", "SData_b.root"]
    assert again.files_table.rowCount() == 2
    assert again.apply_to_session() is None and len(s.more_files) == 1


def test_browse_replaces_and_add_files_appends(qapp, tmp_path, monkeypatch):
    import listmode_input_dialog as lid
    a = _write(tmp_path, "SData_a.root")
    b = _write(tmp_path, "SData_b.root", seed=4)
    c = _write(tmp_path, "SData_c.root", seed=5)
    picks = [[a, b], [c], [b]]
    captions = []

    def fake(parent, caption, folder, filt):
        captions.append(caption)
        return picks.pop(0), filt
    monkeypatch.setattr(lid.QFileDialog, "getOpenFileNames", fake)
    d = ListModeInputDialog(ListModeSession())
    d.browse_button.click()
    settle()
    assert [Path(p).name for p in d.file_paths()] == ["SData_a.root", "SData_b.root"]
    d.add_button.click()
    settle()
    assert [Path(p).name for p in d.file_paths()] == ["SData_a.root", "SData_b.root",
                                                    "SData_c.root"]
    d.browse_button.click()                            # replaces the list
    settle()
    assert [Path(p).name for p in d.file_paths()] == ["SData_b.root"]
    assert captions == ["Open List-Mode Data", "Add List-Mode Data", "Open List-Mode Data"]


# ----------------------------------------------------------------------
# The controller: what a change of the list invalidates
# ----------------------------------------------------------------------

class _Script:
    def __init__(self, answers, on_input):
        self.answers, self.on_input, self.visits = list(answers), on_input, []
        self.at_step5 = []               # result_matrix on arrival at step 5

    def factories(self):
        script = self

        def make(index):
            class Stub(StepDialog):
                def __init__(self, session, parent=None):
                    super().__init__(session, f"Step {index}", parent, first=index == 0)

                def start_wait(self, resume):
                    # Answers at once (7.1.1: the flow's wait for a step).
                    script.visits.append(index)
                    if index == 0:
                        script.on_input(self.session, len(script.visits))
                    if index == 4:
                        script.at_step5.append(self.session.result_matrix)
                        self.session.result_matrix = "S"       # "sorted"
                    self.step_result = script.answers.pop(0)
                    resume(0)
            return Stub
        return [make(i) for i in range(5)]


@pytest.fixture
def fake_job(monkeypatch):
    state = {"calls": 0}

    def fake(parent, title, label, fn):
        # A flow step (yield from) that ends without waiting.
        state["calls"] += 1
        return ("singles", "pairs"), None
        yield  # noqa: unreachable -- makes this a generator
    monkeypatch.setattr(listmode_operation, "progress_job", fake)
    return state


def _later_file(path):
    return InputFile(SimpleNamespace(path=Path(path)), None)


def test_adding_a_later_file_invalidates_only_step_5(qapp, fake_job):
    seen = {}

    def on_input(session, visit):
        if visit == 1:
            session.path = "a.root"
        elif visit == 9:                 # back from step 5: add a file
            seen["result_before"] = session.result_matrix
            session.more_files = [_later_file("b.root")]

    answers = [NEXT, NEXT, NEXT, NEXT, BACK, BACK, BACK, BACK, NEXT, NEXT, NEXT,
               NEXT, NEXT]
    script = _Script(answers, on_input)
    original = listmode_operation._show_step

    def show(factory, session, parent):
        result = yield from original(factory, session, parent)
        if script.visits[-1] == 2 and not seen.get("set"):
            seen["set"] = True           # steps 3-4 "chosen" once only
            session.gain = "gain"
            session.weight = 0.5
        return result
    monkeypatch_show = pytest.MonkeyPatch()
    monkeypatch_show.setattr(listmode_operation, "_show_step", show)
    try:
        s = wait_flow(listmode_operation.run_listmode_operation(
            None, steps=script.factories()))
    finally:
        monkeypatch_show.undo()
    assert script.visits == [0, 1, 2, 3, 4, 3, 2, 1, 0, 1, 2, 3, 4]
    assert fake_job["calls"] == 1                 # first file not re-sorted
    assert s.gain == "gain" and s.weight == 0.5   # steps 2-4 kept
    assert seen["result_before"] == "S"           # the old step-5 result ...
    assert script.at_step5 == [None, None]        # ... was dropped on Next
    assert s.paths == ["a.root", str(Path("b.root"))]


def test_changing_the_first_file_invalidates_from_step_1(qapp, fake_job):
    def on_input(session, visit):
        if visit == 1:
            session.path = "a.root"
            session.more_files = [_later_file("b.root")]
        elif visit == 5:                 # back from step 2: b becomes first
            session.path = "b.root"
            session.more_files = [_later_file("a.root")]

    script = _Script([NEXT, NEXT, BACK, BACK, NEXT, NEXT, NEXT, NEXT, NEXT], on_input)
    s = wait_flow(listmode_operation.run_listmode_operation(None, steps=script.factories()))
    assert fake_job["calls"] == 2
    assert s.paths[0] == "b.root"


def test_default_steps_open_several_files_on_the_first_visit(qapp, tmp_path):
    a = _write(tmp_path, "SData_a.root")
    b = _write(tmp_path, "SData_b.root", seed=4)
    steps = listmode_operation.default_steps(open_paths=[a, b])
    s = ListModeSession()
    first = steps[0](s, None)
    first.load_from_session()
    settle()                                         # its reading job (7.1.1)
    assert [Path(p).name for p in first.file_paths()] == ["SData_a.root", "SData_b.root"]
    first.next_button.click()
    settle()
    second = steps[0](s, None)
    second.load_from_session()                       # shows the session, no re-open
    assert second.files_table.rowCount() == 2


# ----------------------------------------------------------------------
# Real data: the Na-22 run given twice
# ----------------------------------------------------------------------

REAL = (Path(__file__).resolve().parent.parent / "Na22_261126_ANI_STEF_180"
        / "UNFILTERED" / "SData_Na22_261126_ANI_STEF.root")


def test_real_na22_given_twice_is_exactly_twice(qapp, tmp_path):
    if not REAL.is_file():
        pytest.skip("untracked run Na22_261126_ANI_STEF_180/ is absent")
    one = _session([str(REAL)], gain=False)
    o1 = sort_and_write(one, _no_files(tmp_path))
    two = _session([str(REAL), str(REAL)], gain=False)
    o2 = sort_and_write(two, _no_files(tmp_path))
    print(f"\nNa-22 x2: P={int(o2.prompt.matrix.total())} R={int(o2.random.matrix.total())} "
          f"w={o2.w:.6g} net={float(o2.result.total()):.2f} dropped={o2.dropped}")
    assert o2.w == o1.w == 3 / 302
    assert o1.n_prompt_pairs >= 43_387
    assert int(o2.prompt.matrix.total()) == 2 * int(o1.prompt.matrix.total())
    assert int(o2.random.matrix.total()) == 2 * int(o1.random.matrix.total())
    assert o2.n_prompt_pairs == 2 * o1.n_prompt_pairs
    assert o2.dropped == 2 * o1.dropped
    # Gain skipped: no dither, so every cell is exactly doubled.
    np.testing.assert_array_equal(o2.prompt.matrix.index, o1.prompt.matrix.index)
    np.testing.assert_array_equal(o2.prompt.matrix.values, 2 * o1.prompt.matrix.values)
    assert float(o2.result.total()) == pytest.approx(2 * float(o1.result.total()))
    for c in (0, 1):
        np.testing.assert_array_equal(o2.summed_singles[c], 2 * one.singles[c])


# ----------------------------------------------------------------------
# A later file's flag values never re-sort the first file
# ----------------------------------------------------------------------

def test_a_later_files_new_flag_value_invalidates_only_step_5(qapp, tmp_path):
    """File B carries pile-up (0x8000) events, file A none. Adding B ticks
    0x8000 by default; that selects nothing of A, so A's sort, the gain
    match and the windows survive, only step 5's result is dropped, and
    step 5 does exclude B's 0x8000 events. Removing B again: the same."""
    ch, ts, e, fl = simple_events(1500, seed=3)
    fl = np.where(fl == 0x8000, 0, fl).astype(np.uint32)       # A: no pile-up
    a = write_sdata(str(tmp_path / "SData_a.root"), ch, ts, e, fl)
    b = _write(tmp_path, "SData_b.root", n=1500, seed=4)       # has 0x8000
    lb = listmode_io.open_listmode(b)
    assert 0x8000 not in listmode_io.open_listmode(a).flag_counts
    n_pileup_b = lb.flag_counts[0x8000]
    assert n_pileup_b > 0

    state = {"dir": "forward", "pass": 0, "gain_sets": 0, "pairs": [],
             "at_step5": [], "exclude": [], "excluded_in_step5": []}
    actions = [lambda d: wait_flow(d.open_paths([a])),
               lambda d: wait_flow(d.add_paths([b])),
               lambda d: d.remove_file(1)]

    def input_step(session, parent):
        d = ListModeInputDialog(session, parent)

        def start_wait(resume):
            actions[state["pass"]](d)
            state["dir"] = "forward"
            d.next_button.click()
            settle()
            resume(0)
        d.start_wait = start_wait
        return d

    def stub(index):
        class Stub(StepDialog):
            def __init__(self, session, parent=None):
                super().__init__(session, f"Step {index}", parent)

            def start_wait(self, resume):
                s = self.session
                if index == 1 and state["dir"] == "forward":
                    state["pairs"].append(s.pairs)
                    state["exclude"].append(set(s.exclude_flags))
                if index == 2 and not s.gain_skipped:
                    state["gain_sets"] += 1
                    s.gain_skipped = True
                if index == 3 and s.weight is None:
                    s.prompt_window, s.random_windows = PROMPT, list(RANDOMS)
                    s.weight, s.n_prompt_bins, s.n_random_bins = window_weight(
                        PROMPT, RANDOMS, G, s.max_dt_ps)
                if index == 4:
                    state["at_step5"].append(s.result_matrix)
                    o = sort_and_write(s, _no_files(tmp_path))
                    s.result_matrix = o.result
                    state["excluded_in_step5"].append(
                        None if o.summed_singles is None else o.summed_singles.excluded)
                    state["pass"] += 1
                    if state["pass"] < len(actions):
                        state["dir"] = "back"
                if state["dir"] == "back":
                    self.step_result = BACK
                else:
                    self.step_result = NEXT
                resume(0)
        return Stub

    steps = [input_step] + [stub(i) for i in range(1, 5)]
    s = wait_flow(listmode_operation.run_listmode_operation(None, steps=steps))
    assert s is not None and state["pass"] == 3
    # 0x8000 was ticked by default once B was listed, and dropped with it.
    assert [0x8000 in e for e in state["exclude"]] == [False, True, False]
    assert 0x8000 not in s.exclude_flags and s.more_files == []
    # A was sorted once: the same pairs object on every visit of step 2.
    assert all(p is state["pairs"][0] for p in state["pairs"])
    assert state["gain_sets"] == 1                   # the gain match survived
    assert state["at_step5"] == [None, None, None]   # step 5 always re-sorted
    # Step 5 with B applied the exclusion to B; without B, nothing excluded.
    assert state["excluded_in_step5"] == [None, n_pileup_b, None]


def test_input_key_counts_only_the_first_files_flag_values():
    s = ListModeSession(path="a", listmode=SimpleNamespace(flag_counts={0: 5, 0x800: 2}))
    s.exclude_flags = {0x800}
    key = listmode_operation.input_key(s)
    more = listmode_operation.more_files_key(s)
    s.exclude_flags = {0x800, 0x8000}                 # a value only B has
    assert listmode_operation.input_key(s) == key
    assert listmode_operation.more_files_key(s) != more
    s.exclude_flags = set()                           # control: one A has
    assert listmode_operation.input_key(s) != key


# ----------------------------------------------------------------------
# Unreadable files are named
# ----------------------------------------------------------------------

def test_an_unreadable_file_is_named(qapp, tmp_path, monkeypatch):
    import listmode_input_dialog as lid
    good = _write(tmp_path, "SData_good.root")
    bad = tmp_path / "SData_bad.root"
    bad.write_bytes(b"not ROOT")
    real_open = listmode_io.open_listmode

    def opener(p, *a, **k):                           # an error without a name
        if Path(p).name == "SData_bad.root":
            raise OSError("permission denied")
        return real_open(p, *a, **k)
    monkeypatch.setattr(lid.listmode_io, "open_listmode", opener)
    d = ListModeInputDialog(ListModeSession())
    assert wait_flow(d.open_path(good))
    assert wait_flow(d.add_paths([str(bad)])) is False
    assert d.error_label.text() == "SData_bad.root could not be read: permission denied"
    assert d.more == []
    # The reader's own text is kept when it names the file already.
    monkeypatch.setattr(lid.listmode_io, "open_listmode", real_open)
    d2 = ListModeInputDialog(ListModeSession())
    assert wait_flow(d2.open_path(str(bad))) is False
    text = d2.error_label.text()
    assert "Not a readable ROOT file" in text and "SData_bad.root" in text
    assert "could not be read:" not in text


def test_an_unreadable_first_pick_says_who_is_first_now(qapp, tmp_path):
    good = _write(tmp_path, "SData_good.root")
    other = _write(tmp_path, "SData_other.root", seed=4)
    bad = tmp_path / "SData_bad.root"
    bad.write_bytes(b"not ROOT")
    d = ListModeInputDialog(ListModeSession())
    assert wait_flow(d.open_paths([str(bad), good, other])) is False
    assert Path(d.path).name == "SData_good.root"
    text = d.error_label.text()
    assert "SData_bad.root" in text
    assert ("SData_bad.root could not be read, so SData_good.root is now the "
            "first file (the reference).") in text
    assert not d.error_label.isHidden()
    # Control: when the first pick is fine, no such sentence.
    d2 = ListModeInputDialog(ListModeSession())
    assert wait_flow(d2.open_paths([good, str(bad)])) is False
    assert "is now the first file" not in d2.error_label.text()


# ----------------------------------------------------------------------
# Summed singles follow an equal X/Y rebin (7.4.1)
# ----------------------------------------------------------------------

def _rebin_choice(tmp_path, rebin):
    return OutputChoice(tmp_path, "m", write_mtx=False, write_sparse=False,
                        rebin=rebin)


def _summed_pair(runs, rebin, tmp_path):
    s = _session([runs[0][0], runs[1][0]])
    base = sort_and_write(s, _no_files(tmp_path))
    o = sort_and_write(s, _rebin_choice(tmp_path, rebin))
    return s, base.summed_gain_matched, o


def test_summed_singles_rebinned_with_equal_factors(qapp, tmp_path, runs):
    from channel_axis import rebinned
    s, full, o = _summed_pair(runs, (2, 2), tmp_path)
    got = o.summed_gain_matched
    assert len(got.spectra) == 2
    for (n, c, ax), (m, c0) in zip(got.spectra, full.spectra):
        assert n == m
        assert len(c) == NCHAN // 2 and int(c.sum()) == int(c0.sum()) > 0
        np.testing.assert_array_equal(c, np.asarray(c0).reshape(-1, 2).sum(axis=1))
        assert ax == rebinned(None, 2)
    assert (got.below, got.above) == (full.below, full.above)
    assert "rebinned x2" in lod.ListModeOutputDialog.summary_text(o)


def test_summed_singles_full_resolution_with_unequal_factors(qapp, tmp_path, runs):
    s, full, o = _summed_pair(runs, (2, 4), tmp_path)
    for sp, ref in zip(o.summed_gain_matched.spectra, full.spectra):
        assert len(sp) == 2 and len(sp[1]) == NCHAN
        np.testing.assert_array_equal(sp[1], ref[1])
    assert o.summed_gain_matched.axis is None
    assert "X and Y are rebinned differently" in \
        lod.ListModeOutputDialog.summary_text(o)


def test_summed_singles_unchanged_without_rebin(qapp, tmp_path, runs):
    s, full, o = _summed_pair(runs, (1, 1), tmp_path)
    for sp, ref in zip(o.summed_gain_matched.spectra, full.spectra):
        assert len(sp) == 2
        np.testing.assert_array_equal(sp[1], ref[1])
    assert "rebinned" not in lod.ListModeOutputDialog.summary_text(o)


def test_send_summed_singles_button_uses_the_same_rule(qapp, tmp_path, runs, monkeypatch):
    from channel_axis import rebinned
    monkeypatch.setattr(lod.QMessageBox, "warning", lambda *a, **k: None)
    s = _session([runs[0][0], runs[1][0]])
    calls = []
    s.send_spectra = lambda spectra, **kw: calls.append(list(spectra))
    d = ListModeOutputDialog(s)
    d.folder_edit.setText(str(tmp_path))
    d.mtx_check.setChecked(False)
    d.x_rebin_combo.setCurrentIndex(d.x_rebin_combo.findData(2))
    d.y_rebin_combo.setCurrentIndex(d.y_rebin_combo.findData(2))
    assert wait_flow(d.sort_and_save())
    assert d.send_singles_button.isEnabled()
    # Force the fresh (non-reused) route too: both give the same send.
    d.send_singles_button.click()
    d.outcome.summed_gain_matched = None
    d.send_singles_button.click()
    assert len(calls) == 3
    for sent in calls[1:]:
        assert [len(sp) for sp in sent] == [3, 3]
        assert all(len(sp[1]) == NCHAN // 2 and sp[2] == rebinned(None, 2)
                   for sp in sent)
        for a, b in zip(sent, calls[0]):
            np.testing.assert_array_equal(a[1], b[1])


def test_summed_single_axis_is_the_matrix_axis_for_every_factor():
    import matrix_rebin
    from json_matrix_io import axis_for_compression
    from listmode_output_dialog import GainMatchedSingles, follow_rebin
    for f in matrix_rebin.dividing_factors(NCHAN):
        if f == 1:
            continue
        m = GainMatchedSingles([("a", np.arange(NCHAN))], nchan=NCHAN)
        ax = follow_rebin(m, f, f).spectra[0][2]
        assert ax == axis_for_compression(f) == matrix_rebin.rebinned_axis(None, f)


def test_sort_log_says_how_the_summed_singles_were_rebinned(qapp, tmp_path, runs):
    s, _full, o = _summed_pair(runs, (2, 2), tmp_path)
    text = lod.sort_log_text(s, o, _rebin_choice(tmp_path, (2, 2)))
    assert "The summed singles are rebinned x2, like the matrix." in text
