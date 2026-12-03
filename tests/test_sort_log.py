"""The list-mode sort's settings log, <base>_sort_log.txt (the user's
"Keep a log (txt) for the sorting settings").

Every Sort and Save appends one block to the log next to the written
files; the numbers in it are checked against the JSON metadata the same
sort wrote, so the log cannot disagree with the files. Each check fails
without the log: the file would not exist, or the text would not hold
the value.
"""

import gain_match as G
import gain_shift as S
import listmode_output_dialog as lod
from json_matrix_io import load_json_matrix_with_meta
from listmode_output_dialog import (
    SORT_LOG_SEPARATOR, ListModeOutputDialog, OutputChoice, sort_and_write,
)
from test_listmode_multifile import _run as mf_run, _session as mf_session
from test_listmode_output_dialog import NCHAN, make_session, no_dialogs  # noqa: F401
from flows import wait_flow

LOG = "Run_A_gg_sub_sort_log.txt"


def _session_with_pairs(tmp_path):
    s = make_session(tmp_path)
    s.exclude_flags = {0x4000, 0xC80}
    s.gain = G.GainMatch(
        [1.5, 0.93], nchan=NCHAN,
        pairs=[G.GainPair(10.25, 0.05, 11.03, 0.04, energy=1173.228),
               G.GainPair(30.5, 0.07, 29.87, 0.06, energy=1332.492, included=False)])
    return s


def _choice(tmp_path, **kw):
    args = dict(write_mtx=True, write_sparse=True, dense_factor=(4, 8),
                rebin=(2, 4))
    args.update(kw)
    return OutputChoice(tmp_path, "Run_A_gg_sub", **args)


def _blocks(text):
    return [line for line in text.splitlines() if line == SORT_LOG_SEPARATOR]


def test_log_is_written_next_to_the_outputs_and_matches_the_json(tmp_path):
    s = _session_with_pairs(tmp_path)
    o = sort_and_write(s, _choice(tmp_path))
    assert o.error is None and o.log_error is None
    log = tmp_path / LOG
    assert o.log_path == log and log.is_file()
    text = log.read_text(encoding="utf-8")
    assert len(_blocks(text)) == 1
    assert "SpectraTools " in text and "local time" in text

    _m, meta, _axes = load_json_matrix_with_meta(str(tmp_path / "Run_A_gg_sub_x2y4.json"))
    # Gain: the coefficients exactly as the JSON holds them, order, pairs.
    for k, c in enumerate(meta["gain_coefficients"]):
        assert f"c{k} = {c!r}" in text
    assert "polynomial order 1" in text
    assert "included: CH1 10.2500 +/- 0.0500 -> CH0 11.0300 +/- 0.0400, E = 1173.23 keV" in text
    assert "excluded: CH1 30.5000" in text
    # Windows, granularity, bins and w, from the same metadata.
    win = meta["windows"]
    assert f"granularity: {win['granularity_ps']} ps" in text
    assert f"prompt: {win['prompt'][0]} .. {win['prompt'][1]} ps ({win['n_prompt_bins']} bins)" in text
    for k, r in enumerate(win["randoms"], 1):
        assert f"random {k}: {r[0]} .. {r[1]} ps" in text
    assert f"random bins in total: {win['n_random_bins']}" in text
    assert f"weight w = {meta['w']!r}" in text
    # Totals and seeds.
    tot = meta["totals"]
    assert f"P = {tot['prompt']}, R = {tot['random']}, net = {tot['net']!r}" in text
    assert f"base seed: {meta['seed']}" in text
    assert f"channels per axis (nchan): {meta['nchan']}" in text
    # Detectors, flags, pairing range.
    assert "excluded flag values: 0xC80, 0x4000" in text
    assert f"coincidence max |dt| = {s.max_dt_ps} ps" in text
    # Rebin and dense compression.
    assert "rebin of the .mtx and the sparse JSON: X x2, Y x4" in text
    assert "dense JSON compression: X x4, Y x8" in text
    # The input file and every written file with its size.
    assert f"1. {s.path}" in text
    for path, size in o.written:
        assert f"{path}  ({size} bytes" in text
    assert [p.name for p, _n in o.written] == [
        "Run_A_gg_sub_x2y4.mtx", "Run_A_gg_sub_x2y4.json", "Run_A_gg_sub_x4y8.json"]


def test_a_second_sort_appends_a_second_block(tmp_path):
    s = _session_with_pairs(tmp_path)
    sort_and_write(s, _choice(tmp_path))
    first = (tmp_path / LOG).read_text(encoding="utf-8")
    s.weight = 0.123456789                        # a changed setting
    sort_and_write(s, _choice(tmp_path, rebin=(1, 1), dense_factor=None))
    both = (tmp_path / LOG).read_text(encoding="utf-8")
    assert len(_blocks(both)) == 2
    assert both.startswith(first)                 # the first block untouched
    second = both[len(first):]
    assert "weight w = 0.123456789" in second and "0.123456789" not in first
    assert "dense JSON: not written" in second


def test_a_failed_writer_is_logged_with_what_was_written(tmp_path, monkeypatch):
    s = _session_with_pairs(tmp_path)

    def broken(path, *a, **k):
        raise OSError("disk full")
    monkeypatch.setattr(lod, "save_json_matrix", broken)
    o = sort_and_write(s, _choice(tmp_path, rebin=(1, 1)))
    assert o.error and "disk full" in o.error
    text = (tmp_path / LOG).read_text(encoding="utf-8")
    assert f"{tmp_path / 'Run_A_gg_sub.mtx'}  (" in text
    not_written = text.split("NOT written:")[1]
    assert "Run_A_gg_sub.json" in not_written and "Run_A_gg_sub_x4y8.json" in not_written
    assert "disk full" in text


def test_dialog_summary_names_the_log(qapp, tmp_path, no_dialogs):  # noqa: F811
    s = make_session(tmp_path)
    d = ListModeOutputDialog(s)
    d.folder_edit.setText(str(tmp_path))
    assert wait_flow(d.sort_and_save()), no_dialogs["warning"]
    assert f"Settings log (appended): {tmp_path / LOG}" in d.summary_label.text()


def test_an_unwritable_log_does_not_fail_the_sort(qapp, tmp_path, no_dialogs):  # noqa: F811
    (tmp_path / LOG).mkdir()                      # a folder where the log goes
    s = make_session(tmp_path)
    d = ListModeOutputDialog(s)
    d.folder_edit.setText(str(tmp_path))
    assert wait_flow(d.sort_and_save()), no_dialogs["warning"]
    assert not no_dialogs["warning"]
    assert (tmp_path / "Run_A_gg_sub.mtx").is_file()
    assert (tmp_path / "Run_A_gg_sub.json").is_file()
    assert d.outcome.log_path is None
    summary = d.summary_label.text()
    assert "settings log" in summary and "could not be written" in summary
    assert str(tmp_path / LOG) in summary
    assert d.next_button.text() == "Finish"


def test_several_files_log_each_file_its_shift_and_the_summed_singles(qapp, tmp_path):
    paths = [mf_run(tmp_path, "Run_A", 5)[0],
             mf_run(tmp_path, "Run_B", 6, start_tick=4_000_000, e0=2100, e1=3300)[0],
             mf_run(tmp_path, "Run_C", 7, n_coinc=900, n_single=2500)[0]]
    s = mf_session(paths)
    s.track_gain_shift = True
    key = S.reference_key(s.gain)
    s.gain_shifts[str(paths[1])] = S.FileShift(
        path=str(paths[1]),
        x=S.AxisShift(shift=G.GainMatch([0.0, 3000.0 / 3300.0])),
        y=S.AxisShift(shift=G.GainMatch([0.0, 2000.0 / 2100.0])), key=key)
    s.gain_shifts[str(paths[2])] = S.FileShift(
        path=str(paths[2]), x=S.AxisShift(shift=G.GainMatch([1.0, 1.0])),
        y=S.AxisShift(shift=G.GainMatch([2.0, 1.0])), key=key, use=False)
    out = tmp_path / "out"
    out.mkdir()
    o = sort_and_write(s, OutputChoice(out, "m", write_mtx=False, write_sparse=True))
    text = (out / "m_sort_log.txt").read_text(encoding="utf-8")
    _m, meta, _axes = load_json_matrix_with_meta(str(out / "m.json"))
    for i, f in enumerate(meta["input_files"], 1):
        assert f"{i}. {f['path']}" in text
        assert f"run id: {f['run_id']}; entries: {f['entries']}" in text
        assert (f"prompt {f['pairs_in_windows']['prompt']} in the window, "
                f"{f['totals']['prompt']} sorted") in text
    assert "Gain-shift tracking (later files onto the first file's scales):\n  on" in text
    b = s.gain_shifts[str(paths[1])]
    assert "2. SData_Run_B.root: Corrected; used: yes" in text
    assert f"measured: {S.describe(b)}" in text
    for v in meta["input_files"][1]["gain_shift"]["x_coefficients"]:
        assert repr(v) in text
    assert "3. SData_Run_C.root: Not corrected (your choice); used: no" in text
    for name, _c in o.summed_gain_matched.spectra:
        assert f"{name}  (by this sort)" in text
    assert "(3 files summed)" in text
    # Each file's own dither seeds.
    for i, f in enumerate(meta["input_files"], 1):
        assert f"file {i}: gain_dither_prompt {f['seeds']['gain_dither_prompt']}" in text
