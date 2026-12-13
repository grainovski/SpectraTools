"""Step 3 re-anchors a calibration-run gain match to file 1's own lines
(7.4.1, spec Part 3). The user's report: Co-60 data gain-matched with an
Eu-152 calibration run, CH0 and the gain-matched CH1 tens of channels
apart, because the detectors' gains differ between the two runs. On by
default with peaks from a Calibration run; This run is untouched.
"""

import json
from types import SimpleNamespace

import numpy as np
import pytest

import gain_match as G
import gain_match_dialog as D
import gain_shift as S
from json_matrix_io import load_json_matrix_with_meta
from listmode_output_dialog import OutputChoice, _meta, sort_and_write
from listmode_session import InputFile, ListModeSession
from test_gain_match_dialog import _spectrum
from test_listmode_output_dialog import NCHAN as OUT_NCHAN, make_session, no_dialogs  # noqa: F401
from flows import settle, wait_flow

NCHAN = 16384
FWHM = 40.0
#: The calibration run: CH0 = P(CH1) with this map, five lines.
TRUTH = [-20.0, 0.95]
CAL0 = np.array([1500.0, 2600.0, 4100.0, 6300.0, 8800.0])
CAL_AREAS = [30000.0, 60000.0, 25000.0, 30000.0, 20000.0]
#: The data (file 1): other lines, CH1's gain moved by 1.5 % and +20 ch.
DATA0 = np.array([3300.0, 7400.0])
GAIN_FACTOR, SHIFT = 1.015, 20.0


def _cal_singles():
    rng = np.random.default_rng(1)
    f0 = np.full(CAL0.size, FWHM)
    ch0 = _spectrum(CAL0, f0, CAL_AREAS, rng)
    ch1 = _spectrum((CAL0 - TRUTH[0]) / TRUTH[1], f0 / 0.95, CAL_AREAS, rng)
    return ch1, ch0


def _data_ch1(lines0):
    return (np.asarray(lines0) - TRUTH[0]) / TRUTH[1] * GAIN_FACTOR + SHIFT


def _data_singles(lines0=DATA0, areas=(40000.0, 55000.0)):
    lines0 = np.asarray(lines0, dtype=float)
    rng = np.random.default_rng(7)
    f0 = np.full(lines0.size, FWHM)
    areas = list(areas)[:lines0.size]
    return {0: _spectrum(lines0, f0, areas, rng),
            1: _spectrum(_data_ch1(lines0), f0 / 0.95, areas, rng)}


def _dialog(qapp, singles, more_files=()):
    s = ListModeSession(singles=singles, path="a.root")
    s.more_files = list(more_files)
    return D.GainMatchDialog(s)


@pytest.fixture
def anchored(qapp):
    """Peaks from the calibration run, file 1 = the drifted data."""
    dlg = _dialog(qapp, _data_singles())
    dlg._set_calibration(*_cal_singles(), "cal run")
    assert wait_flow(dlg.find_and_pair()), dlg.status.text()
    settle()
    return dlg


def test_anchor_box_default_on_and_only_for_calibration_run(qapp):
    dlg = _dialog(qapp, _data_singles())
    assert dlg.anchor_check.isChecked()
    assert dlg.anchor_check.text() == "Re-anchor the map to this run's own lines"
    assert dlg.anchor_check.isHidden()            # This run
    dlg._set_calibration(*_cal_singles(), "cal run")
    settle()
    assert not dlg.anchor_check.isHidden()
    dlg.this_run_radio.setChecked(True)
    settle()
    assert dlg.anchor_check.isHidden()


def test_fitting_with_calibration_run_anchors_and_says_so(anchored):
    dlg = anchored
    g = dlg.gain
    assert g is not None and g.anchor is not None, dlg.status.text()
    assert dlg.calibration_gain is not None and dlg.calibration_gain.anchor is None
    n = len(g.anchor.pairs)
    assert n == 2
    text = dlg.summary.text()
    assert "re-anchored to file 1 at 2 lines" in text.lower()
    assert f"{g.anchor.coefficients[1]:.6g}" in text
    # the data's lines now land on CH0; the calibration map misses them
    c1 = _data_ch1(DATA0)
    assert np.abs(dlg.calibration_gain.map(c1) - DATA0).min() > 10
    assert np.abs(g.map(c1) - DATA0).max() < 0.2 * FWHM
    # the table and the residual plot keep the calibration fit's residuals
    shown = [float(dlg.table.item(r, 6).text()) for r in range(dlg.table.rowCount())]
    assert shown == pytest.approx(dlg.calibration_gain.residuals, abs=0.006)
    # the Map plot marks the anchor lines
    _handles, labels = dlg.map_axes.get_legend_handles_labels()
    assert "file 1 anchor lines" in labels
    # the session gets the anchored map
    assert dlg.apply_to_session() is None
    assert dlg.session.gain is g


def test_unticking_restores_the_calibration_map(anchored):
    dlg = anchored
    dlg.anchor_check.setChecked(False)
    assert dlg.gain is dlg.calibration_gain
    assert dlg.gain.coefficients == dlg.calibration_gain.coefficients
    assert dlg.gain.anchor is None
    assert "re-anchored" not in dlg.summary.text().lower()
    dlg.anchor_check.setChecked(True)
    settle()
    assert dlg.gain.anchor is not None


def test_this_run_is_not_anchored(anchored):
    dlg = anchored
    dlg.this_run_radio.setChecked(True)
    settle()
    assert dlg.gain is dlg.calibration_gain and dlg.gain.anchor is None


def test_refits_re_anchor(anchored):
    """Order, a tick and the cutoff refit the calibration map and anchor
    the new fit again -- never silently drop the anchor."""
    dlg = anchored
    before = list(dlg.gain.coefficients)
    dlg.set_included(0, False)
    settle()
    assert dlg.gain.anchor is not None
    assert dlg.gain.coefficients != before
    assert sum(p.included for p in dlg.calibration_gain.pairs) == \
        sum(p.included for p in dlg.pairs)
    dlg.order_combo.setCurrentIndex(1)
    settle()
    assert dlg.calibration_gain.order == 2 and dlg.gain.order == 2
    assert dlg.gain.anchor is not None
    dlg.cutoff.setValue(dlg.cutoff.value() + 10)
    settle()
    assert dlg.gain.anchor is not None


def test_anchor_failure_falls_back_with_reason(qapp):
    dlg = _dialog(qapp, _data_singles(DATA0[:1], areas=(40000.0,)))
    dlg._set_calibration(*_cal_singles(), "cal run")
    assert wait_flow(dlg.find_and_pair()), dlg.status.text()
    settle()
    assert dlg.gain is not None and dlg.gain.anchor is None
    assert dlg.gain is dlg.calibration_gain
    assert "at least 2 lines" in dlg.status.text()
    assert "not re-anchored" in dlg.status.text()
    assert "Not re-anchored" in dlg.summary.text()


def test_no_file1_singles_uses_the_calibration_map(qapp):
    dlg = _dialog(qapp, None)
    dlg._set_calibration(*_cal_singles(), "cal run")
    assert wait_flow(dlg.find_and_pair()), dlg.status.text()
    assert dlg.gain is dlg.calibration_gain and dlg.gain.anchor is None
    assert "file 1's singles are not sorted yet" in dlg.status.text()


def test_loaded_coefficients_are_anchored_with_calibration_run(anchored, tmp_path):
    dlg = anchored
    path = tmp_path / "gm.json"
    assert dlg.save_coefficients(str(path))       # an anchored file
    p_coeffs = list(dlg.calibration_gain.coefficients)
    a_coeffs = list(dlg.gain.coefficients)
    dlg.gain = dlg.calibration_gain = None
    assert dlg.load_coefficients(str(path))
    settle()
    # anchored once, from the calibration map -- not anchored twice
    assert dlg.gain.anchor is not None
    assert dlg.calibration_gain.coefficients == pytest.approx(p_coeffs, rel=1e-9)
    assert dlg.gain.coefficients == pytest.approx(a_coeffs, rel=1e-9)
    # with This run the loaded map is used as it is
    dlg.this_run_radio.setChecked(True)
    settle()
    assert dlg.load_coefficients(str(path))
    settle()
    saved = G.GainMatch.load(str(path))
    assert dlg.gain.coefficients == saved.coefficients
    assert dlg.gain.anchor is not None


def test_unanchored_recovers_the_calibration_fit(anchored):
    dlg = anchored
    back = D.unanchored(dlg.gain, NCHAN)
    assert back.anchor is None
    assert back.coefficients == pytest.approx(dlg.calibration_gain.coefficients, rel=1e-9)
    assert back.source == dlg.calibration_gain.source
    # with too few pairs to refit, A is inverted
    g = G.GainMatch(dlg.gain.coefficients, anchor=dlg.gain.anchor,
                    source="x re-anchored to file 1")
    inv = D.unanchored(g, NCHAN)
    assert inv.coefficients == pytest.approx(dlg.calibration_gain.coefficients, rel=1e-9)
    assert inv.source == "x"


def test_tracking_texts_say_how_file_1_is_tied(qapp):
    import gain_shift_dialog
    more = [InputFile(SimpleNamespace(path="b.root", n_entries=0), None)]
    dlg = _dialog(qapp, _data_singles(), more_files=more)
    dlg._set_calibration(*_cal_singles(), "cal run")
    assert wait_flow(dlg.find_and_pair()), dlg.status.text()
    settle()
    assert dlg.shift_reference_mode() == S.FIRST_FILE
    assert dlg.gain.anchor is not None
    tip = dlg.track_check.toolTip()
    assert "tied to the data by re-anchoring" in tip and "assumed" not in tip
    intro = gain_shift_dialog.GainShiftDialog(dlg).intro.text()
    assert "tied to the data by re-anchoring" in intro and "assumed" not in intro
    dlg.anchor_check.setChecked(False)
    tip = dlg.track_check.toolTip()
    assert "assumed to share the calibration run" in tip
    intro = gain_shift_dialog.GainShiftDialog(dlg).intro.text()
    assert "assumed to share the calibration run" in intro
    assert "re-anchoring" not in intro


def _anchored_session(tmp_path):
    s = make_session(tmp_path)
    pairs = [G.GainPair(10.25, 0.05, 11.03, 0.04), G.GainPair(30.5, 0.07, 29.87, 0.06)]
    a = G.Anchor([1.25, 1.0125], pairs=[G.GainPair(12.0, 0.1, 13.4, 0.1),
                                       G.GainPair(28.0, 0.1, 29.6, 0.1)], rms=0.125)
    s.gain = G.GainMatch([1.5, 0.93], nchan=OUT_NCHAN, pairs=pairs,
                         source="cal re-anchored to file 1", anchor=a)
    return s


def test_matrix_meta_records_the_anchor(tmp_path):
    s = _anchored_session(tmp_path)
    o = sort_and_write(s, OutputChoice(tmp_path, "Run_A_gg_sub", write_mtx=False,
                                       write_sparse=True, dense_factor=None,
                                       rebin=(1, 1)))
    assert o.error is None
    meta = _meta(s, o, 1)
    a = meta["gain_anchor"]
    assert "re-anchored to file 1" in a["description"]
    assert a["coefficients"] == [1.25, 1.0125]
    assert "1.25" in a["description"] and "1.0125" in a["description"]
    assert a["n_lines"] == 2 and a["rms"] == 0.125
    json.dumps(meta)                               # serialisable
    _m, written, _axes = load_json_matrix_with_meta(str(tmp_path / "Run_A_gg_sub.json"))
    assert written["gain_anchor"]["coefficients"] == [1.25, 1.0125]
    log = (tmp_path / "Run_A_gg_sub_sort_log.txt").read_text(encoding="utf-8")
    assert "re-anchored to file 1: CH0 = 1.25 + 1.0125 * P(CH1) at 2 lines" in log
    assert "file 1 line: CH1 12.0000 -> CH0 13.4000" in log
    # control: an un-anchored gain records nothing
    s.gain.anchor = None
    assert "gain_anchor" not in _meta(s, o, 1)


# ------------------------------------------------------ review round 1


def test_a_raising_refresh_never_strands_the_waiting_flow(qapp, monkeypatch):
    """An exception in the anchor flow, and then in its fallback's
    _refresh, must still resume Find and pair (waiting on _AnchorWait)."""
    import dialog_utils
    monkeypatch.setattr(dialog_utils.QMessageBox, "critical", lambda *a, **k: None)
    dlg = _dialog(qapp, _data_singles())
    dlg._set_calibration(*_cal_singles(), "cal run")

    def broken_apply(*_a):
        raise RuntimeError("apply broke")

    monkeypatch.setattr(dlg, "_apply_anchor", broken_apply)
    real_refresh = dlg._refresh
    raised = []

    def refresh():
        if (not raised and dlg.anchor_reason
                and dlg.anchor_reason.startswith("RuntimeError")):
            raised.append(True)
            raise RuntimeError("refresh broke")
        real_refresh()

    monkeypatch.setattr(dlg, "_refresh", refresh)
    flow = dlg.find_and_pair()
    wait_flow(flow)
    settle()
    assert raised, "the fallback's _refresh was not reached"
    assert flow.done and flow.value is True
    assert not dialog_utils.unsettled_flows()
    assert dlg._anchor_waiters == []
    assert dlg.gain is dlg.calibration_gain and not dlg._anchor_pending


def test_shift_status_says_re_anchoring_is_running(qapp):
    more = [InputFile(SimpleNamespace(path="b.root", n_entries=0), None)]
    dlg = _dialog(qapp, _data_singles(), more_files=more)
    dlg._set_calibration(*_cal_singles(), "cal run")
    assert wait_flow(dlg.find_and_pair())
    dlg.track_check.setChecked(True)
    dlg.anchor_check.setChecked(False)
    dlg.anchor_check.setChecked(True)          # a job starts
    assert dlg._anchor_pending
    assert "Re-anchoring the map to file 1's lines is running" in dlg.shift_status.text()
    settle()
    assert "is running" not in dlg.shift_status.text()


def test_failure_is_appended_to_the_pairing_status(qapp):
    dlg = _dialog(qapp, _data_singles(DATA0[:1], areas=(40000.0,)))
    dlg._set_calibration(*_cal_singles(), "cal run")
    assert wait_flow(dlg.find_and_pair())
    settle()
    text = dlg.status.text()
    assert "pairs found" in text and "not re-anchored" in text
    dlg.refit()                               # again: replaced, not repeated
    settle()
    assert dlg.status.text().count("not re-anchored") == 1


def test_re_anchoring_another_runs_fit_says_to_refit(qapp):
    dlg = _dialog(qapp, _data_singles())
    dlg._set_calibration(*_cal_singles(), "cal run")
    dlg.this_run_radio.setChecked(True)
    assert wait_flow(dlg.find_and_pair())    # fitted on this run
    dlg.calibration_radio.setChecked(True)   # re-anchors that fit
    settle()
    assert "press Find and pair peaks to fit this calibration run" in dlg.status.text()
    assert wait_flow(dlg.find_and_pair())    # now fitted on the calibration run
    settle()
    assert "fit this calibration run" not in dlg.status.text()


def test_back_visit_with_an_unanchored_fallback_says_so(qapp):
    dlg = _dialog(qapp, _data_singles(DATA0[:1], areas=(40000.0,)))
    dlg._set_calibration(*_cal_singles(), "cal run")
    assert wait_flow(dlg.find_and_pair())
    settle()
    assert dlg.apply_to_session() is None
    dlg.gain = None                           # the step shows the session's again
    dlg.load_from_session()
    assert dlg.gain is dlg.session.gain and dlg.gain.anchor is None
    assert "Not re-anchored" in dlg.summary.text()
    assert "chosen before was not re-anchored" in dlg.summary.text()
