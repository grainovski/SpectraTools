"""List-mode findings of the 7.0.4 audit, fixed in 7.1.0.

Each fix is checked against a control that must fail without it, so a
check that has quietly stopped reaching the code cannot pass as a
result:

1. Gain matching on HPGe-width lines: insignificant fits (one-channel
   noise spikes) are dropped before the width trend, so the real lines
   are no longer voted out as runaways. Control: the same spectra with
   the filter turned off fail.
2. The sort log and metadata hold the singles-correction seeds; a gain
   with no covariance logs "(no error)", not "+/- 0".
3. Gain-shift measuring runs on the worker thread, not the GUI thread.
4. The review window's slots show an exception instead of swallowing it.
5. A sort-log append that fails part-way leaves no partial block.
6. Step 5 reuses the singles step 3 cached; the result is identical.
7. One read of the file gives the singles and the pairs, identical to
   two separate reads.
8. _x_map is gain_shift.map_with_dither; one helper names the channels.
"""

import threading
from pathlib import Path

import numpy as np
import pytest
from PySide6.QtWidgets import QMessageBox
from scipy.special import erfc, ndtr

import gain_match as G
import gain_shift as S
import gain_shift_dialog
import listmode_io
import listmode_operation
import listmode_output_dialog as lod
import listmode_sort
from listmode_output_dialog import OutputChoice, sort_and_write
from listmode_session import InputFile, ListModeSession
from listmode_sort import window_weight
from test_gain_shift import _run, first, tracked_dialog  # noqa: F401 -- fixtures
from flows import settle, wait_flow

NCHAN = 16384
FIXTURE = (Path(__file__).resolve().parent / "fixtures" / "compass"
           / "SData_listmode_na22_30s.root")


# ------------------------------------------- 1. significant fits only


def _na22(kev_per_ch, offset, rng):
    """A Na-22-like HPGe-width (FWHM ~6 ch at 511 keV) singles spectrum
    with Compton edges, a backscatter bump and a steep low-energy tail
    (the 7.0.4 audit's generator, l_na22_realistic.py)."""
    ch = np.arange(NCHAN)
    e = offset + kev_per_ch * ch
    edges = np.arange(NCHAN + 1) - 0.5

    def peak(ec, area):
        s = (0.8 + 0.02 * np.sqrt(ec)) / 2.3548 / kev_per_ch
        c = (ec - offset) / kev_per_ch
        return area * np.diff(ndtr((edges - c) / s))

    def compton(eg, h):
        ec = eg * (1 - 1 / (1 + 2 * eg / 511.0))
        return h * 0.5 * erfc((e - ec) / 3.0) * (e > 0)
    mu = (peak(511, 4e5) + peak(1274.5, 8e4) + compton(511, 120) + compton(1274.5, 30)
          + 400 * np.exp(-0.5 * ((e - 200) / 40) ** 2) + 3000 * np.exp(-e / 40) + 2)
    return rng.poisson(mu).astype(np.int64)


def _first_file(seed):
    rng = np.random.default_rng(seed)
    return _na22(0.2, 0.0, rng), _na22(0.19, -3.0, rng)   # CH0, CH1


@pytest.mark.parametrize("seed", [1, 5])
def test_hpge_width_lines_are_gain_matched(seed, monkeypatch):
    """Truth: CH0 = (0.19 CH1 - 3) / 0.2 = 0.95 CH1 - 15. Seeds 1 and 5
    are two of the 14 of 60 that step 3 refused before 7.1.0."""
    ch0, ch1 = _first_file(seed)
    gain = G.gain_match(ch1, ch0, order=1)
    assert gain.coefficients[1] == pytest.approx(0.95, abs=0.002)
    assert gain.coefficients[0] == pytest.approx(-15.0, abs=3.0)
    # Control: without the filter the noise spikes win and step 3 refuses.
    monkeypatch.setattr(G, "_significant", lambda fitted: fitted)
    with pytest.raises(G.GainMatchError):
        G.gain_match(ch1, ch0, order=1)


class _Peak:
    def __init__(self, area, area_err):
        self.area, self.area_err = area, area_err


class _Result:
    def __init__(self, area, area_err):
        self.peaks = [_Peak(area, area_err)]


def test_significant_drops_weak_and_small_fits_only():
    fitted = [("strong", _Result(1e5, 400.0)),
              ("spike", _Result(15.0, 5.0)),          # 3 sigma: dropped
              ("small", _Result(500.0, 30.0)),        # 0.5% of the strongest
              ("ok", _Result(5000.0, 90.0)),
              ("no-err", _Result(3000.0, 0.0)),       # judged on the fraction
              ("negative", _Result(-20.0, 4.0))]      # left for _settle
    kept = [name for name, _r in G._significant(fitted)]
    assert kept == ["strong", "ok", "no-err", "negative"]


# ----------------------------------------------- tracked two-file sort


def _tracked_session(tmp_path, cache=False):
    """Two synthetic runs, B drifted, B's shift known; the test-gain-shift
    setup. `cache` puts B's singles in session.shift_singles as step 3's
    measuring does."""
    g, mx = 10_000, 2_000_000
    prompt, randoms = (-g, g), [(-mx, -500_000), (500_000, mx)]
    a = _run(tmp_path, "Run_A", 5)
    b = _run(tmp_path, "Run_B", 6, start_tick=4_000_000, e0=2100, e1=3300)
    lms = [listmode_io.open_listmode(p) for p in (a, b)]
    s = ListModeSession(path=str(a), listmode=lms[0], max_dt_ps=mx, nchan=NCHAN)
    s.exclude_flags = listmode_io.default_excluded_flags(lms[0].flag_counts)
    s.more_files = [InputFile(lms[1], None)]
    s.singles, s.pairs = listmode_operation.sort_singles_and_pairs(s)
    s.gain = G.GainMatch([1.5, 0.93], nchan=NCHAN,
                         pairs=[G.GainPair(3000.0, 0.1, 2000.0, 0.1)])
    s.prompt_window, s.random_windows = prompt, list(randoms)
    s.weight, s.n_prompt_bins, s.n_random_bins = window_weight(prompt, randoms, g, mx)
    s.track_gain_shift = True
    path = s.more_files[0].path
    s.gain_shifts[path] = S.FileShift(
        path=path,
        x=S.AxisShift(shift=G.GainMatch([0.0, 3000.0 / 3300.0])),
        y=S.AxisShift(shift=G.GainMatch([0.0, 2000.0 / 2100.0])),
        key=S.reference_key(s.gain))
    if cache:
        s.shift_singles.update(gain_shift_dialog.sort_later_files(
            s, [path], lambda d, t: None)[0])
    return s, path


def _choice(tmp_path):
    return OutputChoice(tmp_path / "out", "t", write_mtx=False, write_sparse=False)


# ------------------------------------------------- 2. seeds and errors


def test_log_and_metadata_hold_the_singles_correction_seeds(tmp_path):
    s, _path = _tracked_session(tmp_path)
    out = sort_and_write(s, _choice(tmp_path))
    seeds = out.per_file[1]["seeds"]
    y_seed = seeds["gain_dither_prompt"] + S.SINGLES_SHIFT_SEED_OFFSET
    assert seeds["shift_singles_y"] == y_seed
    assert seeds["shift_singles_x"] == y_seed + 1
    assert out.meta["input_files"][1]["seeds"]["shift_singles_x"] == y_seed + 1
    text = lod.sort_log_text(s, out, _choice(tmp_path))
    assert f"shift_singles_y {y_seed}, shift_singles_x {y_seed + 1}" in text
    # The first file is not corrected and has no such seed.
    assert "shift_singles_y" not in out.per_file[0]["seeds"]
    # Those seeds are the ones the correction used: redoing it with them
    # gives the summed singles exactly.
    raw = gain_shift_dialog.sort_later_files(s, [s.more_files[0].path],
                                              lambda d, t: None)[0]
    corrected = S.corrected_singles(raw[s.more_files[0].path],
                                    s.gain_shifts[s.more_files[0].path],
                                    s.x_channel, s.y_channel, NCHAN, y_seed)
    summed = listmode_sort.add_singles(s.singles, corrected)
    for c in summed:
        assert np.array_equal(summed[c], out.summed_singles[c])


def test_a_gain_without_covariance_logs_no_error(tmp_path):
    s, _path = _tracked_session(tmp_path)
    out = sort_and_write(s, _choice(tmp_path))
    text = lod.sort_log_text(s, out, _choice(tmp_path))
    assert "c0 = 1.5  (no error)" in text and "+/- 0)" not in text
    # Control: a real covariance prints its errors.
    s.gain.covariance = np.array([[0.04, 0.0], [0.0, 1e-6]])
    text = lod.sort_log_text(s, out, _choice(tmp_path))
    assert "c0 = 1.5  (+/- 0.2)" in text and "(no error)" not in text


# ---------------------------------------------- 3. measuring off the GUI


def test_measuring_runs_off_the_gui_thread(tracked_dialog, monkeypatch):  # noqa: F811
    main = threading.get_ident()
    seen = []
    real = S.measure_file

    def recording(*a, **k):
        seen.append(threading.get_ident())
        return real(*a, **k)
    monkeypatch.setattr(S, "measure_file", recording)
    # Control: the recorder itself reports the calling thread.
    recording("x", tracked_dialog.session.shift_singles["b.root"],
              tracked_dialog.gain, nchan=NCHAN, cutoff=300)
    assert seen == [main]
    seen.clear()
    tracked_dialog.track_check.setChecked(True)
    review = wait_flow(tracked_dialog.open_shift_dialog(exec_=False))
    s = tracked_dialog.session
    assert len(seen) == 2 and all(t != main for t in seen), seen
    # ...and the results were stored (on the GUI thread) all the same.
    assert set(s.gain_shifts) == {"b.root", "c.root"}
    assert all(sh.ok for sh in s.gain_shifts.values())
    assert review.status.text() == "2 file(s) measured."


def test_a_measuring_error_is_shown_in_the_status(tracked_dialog, monkeypatch):  # noqa: F811
    def boom(*a, **k):
        raise RuntimeError("no peaks today")
    monkeypatch.setattr(S, "measure_file", boom)
    review = gain_shift_dialog.GainShiftDialog(tracked_dialog)
    assert wait_flow(review.measure(all_files=True)) is False
    assert "no peaks today" in review.status.text()
    assert tracked_dialog.session.gain_shifts == {}


# ------------------------------------------------------- 4. slot guards


@pytest.fixture
def warnings_shown(monkeypatch):
    shown = []
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(
        lambda *a, **k: shown.append(a) or QMessageBox.StandardButton.Ok))
    return shown


def _boom(*a, **k):
    raise RuntimeError("forced failure")


def test_measure_button_shows_a_slot_exception(tracked_dialog, monkeypatch,  # noqa: F811
                                               warnings_shown):
    monkeypatch.setattr(type(tracked_dialog), "open_shift_dialog", _boom)
    with pytest.raises(RuntimeError):            # control: it does raise
        wait_flow(tracked_dialog.open_shift_dialog())
    tracked_dialog._on_measure_clicked()
    assert len(warnings_shown) == 1 and "forced failure" in warnings_shown[0][2]


def test_remeasure_and_remove_show_a_slot_exception(tracked_dialog, monkeypatch,  # noqa: F811
                                                    warnings_shown):
    review = gain_shift_dialog.GainShiftDialog(tracked_dialog)
    monkeypatch.setattr(gain_shift_dialog.GainShiftDialog, "measure", _boom)
    monkeypatch.setattr(gain_shift_dialog.GainShiftDialog, "remove_file", _boom)
    with pytest.raises(RuntimeError):            # control
        wait_flow(review.measure(all_files=True))
    review.remeasure_button.setEnabled(True)
    review.remeasure_button.click()
    settle()
    assert len(warnings_shown) == 1 and "forced failure" in warnings_shown[0][2]
    review.table.selectRow(0)
    review.remove_button.setEnabled(True)
    review.remove_button.click()
    assert len(warnings_shown) == 2 and "forced failure" in warnings_shown[1][2]


# --------------------------------------------------- 5. atomic log append


class _FailingFile:
    """A raw file whose write puts half the bytes down, then fails."""

    def __init__(self, real, truncate=True):
        self.real, self.allow_truncate = real, truncate

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.real.close()

    def tell(self):
        return self.real.tell()

    def write(self, data):
        self.real.write(bytes(data[:len(data) // 2]))
        raise OSError(28, "No space left on device")

    def truncate(self, size):
        if self.allow_truncate:
            return self.real.truncate(size)


def test_a_log_append_that_fails_part_way_leaves_no_partial_block(tmp_path, monkeypatch):
    s, _path = _tracked_session(tmp_path)
    choice = _choice(tmp_path)
    out = sort_and_write(s, choice)
    Path(choice.folder).mkdir(parents=True, exist_ok=True)   # nothing else written
    assert lod.append_sort_log(s, out, choice)
    log = Path(out.log_path)
    before = log.read_bytes()
    assert before                                    # one good block

    def run(truncate):
        real_open = open
        monkeypatch.setattr(lod, "open", lambda p, mode, **k: _FailingFile(
            real_open(p, mode, **k), truncate), raising=False)
        try:
            return lod.append_sort_log(s, out, choice)
        finally:
            monkeypatch.delattr(lod, "open", raising=False)
    assert run(truncate=True) is False
    assert "No space left" in out.log_error
    assert log.read_bytes() == before
    # Control: without the cut-back the half block would stay.
    run(truncate=False)
    assert len(log.read_bytes()) > len(before)


# ------------------------------------------ 6. step 3's cached singles


def test_cached_singles_give_the_same_sort(tmp_path, monkeypatch):
    fresh, _ = _tracked_session(tmp_path / "a")
    cached, path = _tracked_session(tmp_path / "b", cache=True)
    built = []
    real = listmode_sort.SinglesAccumulator

    def counting(*a, **k):
        built.append(1)
        return real(*a, **k)
    monkeypatch.setattr(listmode_sort, "SinglesAccumulator", counting)
    o1 = sort_and_write(fresh, _choice(tmp_path / "a"))
    n_fresh = len(built)
    built.clear()
    o2 = sort_and_write(cached, _choice(tmp_path / "b"))
    assert n_fresh == 1 and len(built) == 0          # B's singles not re-sorted
    for c in o1.summed_singles:
        assert np.array_equal(o1.summed_singles[c], o2.summed_singles[c])
    assert o1.summed_singles.overflow == o2.summed_singles.overflow
    assert o1.summed_singles.excluded == o2.summed_singles.excluded
    for a, b in ((o1.prompt.matrix, o2.prompt.matrix), (o1.random.matrix, o2.random.matrix)):
        assert np.array_equal(a.index, b.index) and np.array_equal(a.values, b.values)
    # Control: the cache really is what is used -- change it, and the sum changes.
    cached.shift_singles[path][0][2100] += 7
    o3 = sort_and_write(cached, _choice(tmp_path / "b"))
    assert not np.array_equal(o3.summed_singles[0], o2.summed_singles[0])


# ------------------------------------------------- 7. one pass, not two


def test_one_pass_equals_two_passes_on_the_fixture():
    if not FIXTURE.is_file():
        pytest.skip("list-mode fixture not present")
    lm = listmode_io.open_listmode(str(FIXTURE))
    s = ListModeSession(path=str(FIXTURE), listmode=lm, max_dt_ps=2_000_000, nchan=NCHAN)
    s.exclude_flags = {0x800}          # exclusion exercised on both routes
    exclude = s.exclude_values
    calls = []
    singles, pairs = listmode_operation.sort_singles_and_pairs(
        s, lambda d, t: calls.append((d, t)))
    ref_s = listmode_sort.sort_singles(listmode_io.iter_events(str(FIXTURE)),
                                       channels=(0, 1), nchan=NCHAN, exclude_flags=exclude)
    ref_p = listmode_sort.pair_events(listmode_io.iter_events(str(FIXTURE)), 2_000_000,
                                      x_channel=1, y_channel=0, exclude_flags=exclude)

    def same(a_s, a_p):
        return (set(a_s) == set(ref_s)
                and all(np.array_equal(a_s[c], ref_s[c]) for c in ref_s)
                and a_s.overflow == ref_s.overflow and a_s.excluded == ref_s.excluded
                and all(np.array_equal(x, y) for x, y in zip(a_p, ref_p)))
    assert singles.excluded == 31 and len(pairs.dt) > 0
    assert same(singles, pairs)
    assert calls[-1] == (lm.n_entries, lm.n_entries)
    # Control: one count moved is caught.
    singles[0][100] += 1
    assert not same(singles, pairs)
    # Pairs only, as step 5 does with cached singles.
    none, again = listmode_operation.sort_singles_and_pairs(s, with_singles=False)
    assert none is None and all(np.array_equal(x, y) for x, y in zip(again, ref_p))


# ----------------------------------------------- 8. one route per rule


def test_x_map_is_map_with_dither():
    gain = G.GainMatch([1.5, 0.93, 2e-6], nchan=NCHAN)
    s = ListModeSession(gain=gain, nchan=NCHAN)
    e = np.random.default_rng(2).integers(-50, NCHAN + 500, 20000)

    def old_x_map(seed):                    # the pre-7.1.0 body
        def apply(v):
            channels, ok = gain.apply(np.asarray(v).astype(np.int64), seed=seed, nchan=NCHAN)
            return np.where(ok, channels, -1)
        return apply
    for seed in (0, 12345):
        assert np.array_equal(lod._x_map(s, seed)(e), old_x_map(seed)(e))
    # Control: another seed dithers differently.
    assert not np.array_equal(lod._x_map(s, 1)(e), old_x_map(0)(e))
    s.gain_skipped = True
    assert lod._x_map(s, 0) is None


def test_detector_channels():
    assert listmode_sort.detector_channels(1, 0) == (0, 1)
    assert listmode_sort.detector_channels("3", 2) == (2, 3)
    assert listmode_sort.detector_channels(4, 4) == (4,)
