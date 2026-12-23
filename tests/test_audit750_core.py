"""The matrix, calibration and fit-interface findings of the 7.5.0 audit."""

import numpy as np
import pytest

import auto_calibrate
import fit_persist
import matrix_cache
import matrix_cut
import matrix_heatmap
import spectrum_operations as ops
from calibration import Calibration, from_points
from channel_axis import ChannelAxis
from energy_assignments import EnergyAssignments, restore
from main_window import MainWindow
from peak_fit import fit_peaks


def _peak_data(n, centre, area=50000, sigma=4.0, bg=20.0, seed=1):
    x = np.arange(n)
    y = bg + area / (sigma * np.sqrt(2 * np.pi)) * np.exp(-0.5 * ((x - centre) / sigma) ** 2)
    return np.random.default_rng(seed).poisson(y).astype(np.int64)


def _fit(window, centre, half=30):
    c = window.fit_controller
    c.state.bg_regions = [(centre - half - 20, centre - half), (centre + half, centre + half + 20)]
    c.state.fit_region = (centre - half, centre + half)
    c.state.peak_positions = [float(centre)]
    c.run_fit()
    return window.active_fits()[-1] if hasattr(window, "active_fits") else None


@pytest.fixture
def window(qapp):
    w = MainWindow()
    yield w
    w.close()


def _active(w):
    return next(s for s in w.spectra if s.active)


# --------------------------------------------------------------- matrix-1, -2

@pytest.mark.parametrize("region", [(1000, 1015), (1004, 1011), (1006, 1024), (1000, 1400)])
def test_normalize_region_reads_the_same_channels_of_any_binning(window, region):
    fine = np.random.default_rng(2).poisson(10000.0, 16384).astype(np.int64)
    window._add_combined_spectrum("a.txt", fine.reshape(-1, 16).sum(axis=1),
                                  axis=ChannelAxis(7.5, 16))
    window._add_combined_spectrum("b.txt", fine.copy())
    window.fit_controller.state.fit_region = region
    window._normalize_spectra()
    a, b = (s.data.sum() / fine.sum() for s in window.spectra)
    assert a == pytest.approx(1.0, abs=0.02) and b == pytest.approx(1.0, abs=0.02)


def test_normalize_never_flips_a_spectrum(window):
    assert ops.normalize_factors([100, -5, 50]) == [1.0, None, 2.0]
    window._add_combined_spectrum("neg.txt", np.full(100, -5.0))
    window._add_combined_spectrum("pos.txt", np.full(100, 100.0))
    window.fit_controller.state.pending_fit_click = 50
    window._normalize_spectra()
    assert window.spectra[0].data.mean() == -5.0


# ------------------------------------------------------------------- matrix-3

def _panel(window, matrix, **kw):
    return window._open_matrix_panel("m.root", matrix=matrix, **kw)


def test_symmetrize_with_different_axis_origins_follows_the_channels(window):
    m = np.zeros((400, 400), dtype=np.int64)          # [y][x]; Y bin 0 = channel 100
    m[300 - 100, 150] = 5000                          # x 150, y 300
    m[150 - 100, 300] = 5000                          # x 300, y 150
    panel = _panel(window, m, axes=(None, ChannelAxis(100, 1)))
    from symmetrize_dialog import SymmetrizeDialog
    dialog = SymmetrizeDialog(panel, panel.projections["x"], panel.projections["y"],
                              axes=(panel.channel_axes["x"], panel.channel_axes["y"]),
                              identity=panel._shared_scale_map())
    dialog.same_radio.setChecked(True)
    assert dialog.mapping == (100.0, 1.0) and "100 bins" in dialog.summary.text()
    out = panel._symmetrize_with(*dialog.mapping)
    p = out.projections["x"]
    assert {int(k): int(p[k]) for k in np.flatnonzero(p)} == {150: 10000, 300: 10000}
    from matrix_symmetrize import SymmetrizeError
    signed = _panel(window, m - 0.5, axes=(None, ChannelAxis(100, 1)))
    with pytest.raises(SymmetrizeError, match="start at different channels"):
        signed._shared_scale_map()


# ------------------------------------------------------------- matrix-4, -8

def test_symmetrized_projection_carries_the_diagonal_variance(window):
    m = np.random.default_rng(4).poisson(3.0, (64, 64)).astype(np.int64)
    np.fill_diagonal(m, 200)
    panel = _panel(window, m)._symmetrize_with(0.0, 1.0)
    s = m + m.T
    want = s.sum(axis=0) + 2.0 * np.diag(m)
    np.testing.assert_allclose(panel.projection_variances["x"], want)
    # Monte Carlo of the same quantity.
    rng = np.random.default_rng(5)
    mean = np.full((16, 16), 2.0)
    np.fill_diagonal(mean, 50.0)
    draws = rng.poisson(mean, (20000, 16, 16))
    true = (draws + draws.transpose(0, 2, 1)).sum(axis=1).var(axis=0)
    est = matrix_cut.symmetrized_projection_variance(
        (mean + mean.T).sum(axis=0), np.diag(mean))
    np.testing.assert_allclose(est, true, rtol=0.06)
    assert _panel(window, m).projection_variances == {}


@pytest.mark.parametrize("bg", [(20, 29), (19, 28), (15, 24), (10, 19), (12, 14)])
@pytest.mark.parametrize("cells", [False, True])
def test_cut_variance_with_background_on_the_gate(bg, cells):
    rng = np.random.default_rng(6)
    m = rng.poisson(5.0, (40, 30)).astype(float)
    v = rng.uniform(1, 9, m.shape) if cells else m
    weight = np.zeros(40)
    n_bg = bg[1] - bg[0] + 1
    weight[10:20] += 1.0
    weight[bg[0]:bg[1] + 1] -= 10 / n_bg
    net, var = matrix_cut._cut_with_variance(
        m, "y", (10, 19), [bg], cell_variance=v if cells else None)
    np.testing.assert_allclose(net, weight @ m, atol=1e-9)
    np.testing.assert_allclose(var, (weight ** 2) @ v, atol=1e-9)


def test_cut_variance_of_signed_counts_is_never_negative():
    m = np.random.default_rng(8).normal(0, 5, (40, 200))
    _net, var = matrix_cut._cut_with_variance(m, "y", (10, 19), [(15, 24)])
    assert (var >= 0).all() and var.mean() > 1


# ------------------------------------------------------- matrix-5, -6, -7, -9

@pytest.mark.parametrize("shape", [(8, 16384), (16384, 8), (512, 16384), (2048, 2048), (30, 40)])
def test_heatmap_of_a_thin_matrix(shape):
    m = np.ones(shape)
    small = matrix_heatmap._downsample_for_display(m)
    assert small.sum() == m.sum() and max(small.shape) <= 1024
    assert min(small.shape) == min(min(shape), 1024)


def test_cache_refuses_what_it_cannot_keep_and_what_changed(tmp_path, monkeypatch):
    monkeypatch.setattr(matrix_cache, "cache_dir", lambda: str(tmp_path / "c"))
    a = tmp_path / "a.mtx"
    a.write_bytes(b"1")
    small = np.ones((10, 10))
    assert matrix_cache.store(str(a), small)
    monkeypatch.setattr(matrix_cache, "MAX_CACHE_BYTES", 5000)
    b = tmp_path / "b.mtx"
    b.write_bytes(b"2")
    assert not matrix_cache.store(str(b), np.ones((100, 100)))
    assert matrix_cache.load(str(a)) is not None            # not evicted
    target = matrix_cache.cached_path(str(b))
    b.write_bytes(b"333")                                   # rewritten meanwhile
    assert not matrix_cache.store(str(b), small, target=target)
    assert matrix_cache.load(str(b)) is None


def test_a_spectrum_combined_with_itself_is_not_independent(window):
    window._add_combined_spectrum("a.txt", np.full(10, 100.0))
    a = window.spectra[0]
    for op, f, want in (("add", 1.0, 400.0), ("subtract", 1.0, 0.0), ("add", 0.5, 225.0)):
        window._combine(op, a, a, f)
        np.testing.assert_allclose(window.spectra[-1].variance, want)
    window._add_combined_spectrum("b.txt", np.full(10, 100.0))
    window._combine("add", a, window.spectra[-1], 1.0)
    np.testing.assert_allclose(window.spectra[-1].variance, 200.0)


# ---------------------------------------------------------------------- cal-1

@pytest.mark.parametrize("quadratic", [False, True])
def test_ok_without_a_change_keeps_the_covariance(qapp, quadratic):
    from calibration_dialog import CalibrationDialog
    ch = np.array([300., 900, 1700, 2600, 3600, 4500])
    cal = from_points(ch, 0.5 * ch + 1 + 1e-6 * ch ** 2 * quadratic, quadratic,
                      channel_errors=np.full(6, 0.05), energy_errors=np.zeros(6))
    d = CalibrationDialog(None, initial=cal, initially_active=True)
    d._active_checkbox.setChecked(False)
    d._on_accept()
    assert d.result_calibration is cal and not d.result_active
    d = CalibrationDialog(None, initial=cal, initially_active=True)
    d._b_field.setText("0.51")
    d._on_accept()
    assert not d.result_calibration.coefficient_errors


# ---------------------------------------------------------------------- cal-3

def test_a_merged_peak_between_two_assigned_ones_stays_blank():
    stored = EnergyAssignments("s", ((1000.0, 500.0), (1003.0, 501.5)))
    for c in (1001.45, 1001.55):
        assert restore(stored, [(c, 4.0)]) == {}
    assert restore(stored, [(1000.3, 4.0)]) == {0: 500.0}
    assert restore(stored, [(1000.1, 4.0), (1003.1, 4.0)]) == {0: 500.0, 1: 501.5}


# ---------------------------------------------------------------------- cal-5

def test_pruned_matching_equals_the_full_search(monkeypatch):
    rng = np.random.default_rng(7)
    seen = 0
    cases = []
    for _ in range(40):
        e = np.sort(rng.uniform(80, 1500, rng.integers(5, 14)))
        keep = rng.random(e.size) < 0.8
        ch = np.concatenate([(e[keep] - rng.uniform(-5, 5)) / 0.35 + rng.normal(0, .3, keep.sum()),
                             rng.uniform(100, 4500, rng.integers(0, 10))])
        cases.append((ch, np.full(ch.size, 6.0), rng.uniform(100, 1e5, ch.size), e,
                      rng.uniform(1, 100, e.size)))
    fast = [auto_calibrate.match(*c) for c in cases]
    monkeypatch.setattr(auto_calibrate, "_most_pairs",
                        lambda lo, hi, ch, tol, en, lines: np.full((len(lines),) * 2, 10 ** 6))
    for f, c in zip(fast, cases):
        full = auto_calibrate.match(*c)
        assert repr(f) == repr(full)
        seen += bool(full.pairs)
    assert seen >= 10


# --------------------------------------------------------------- fitui-1 .. -8

def test_an_undetermined_tail_error_survives_a_fit_file(window, tmp_path):
    y = _peak_data(400, 200)
    r = fit_peaks(np.arange(400), y, (140, 160), (240, 260), (165, 235), [200.0],
                  enable_left_tail=True)
    r.tail_fraction_err = r.tail_beta_err = float("nan")
    p = tmp_path / "f.json"
    fit_persist.save(str(p), [r], "s.txt")
    back = fit_persist.load(str(p))[0][0]
    assert np.isnan(back.tail_fraction_err) and np.isnan(back.tail_beta_err)
    assert back.step_fraction_err is None
    window._add_combined_spectrum("s.txt", y)
    _active(window).fits.append(back)
    window.fit_controller.update_results_list()
    assert window.fit_controller.results_table.rowCount() == 1


def _table(window):
    t = window.fit_controller.parameters_table
    return {t.item(r, 0).text(): (t.item(r, 1), t.cellWidget(r, 2)) for r in range(t.rowCount())}


def test_a_new_calibration_never_rereads_an_old_text(window):
    window._add_combined_spectrum("s.txt", _peak_data(2000, 1000))
    window._apply_calibration_change(Calibration("linear", 0.0, 0.5), True)
    _fit(window, 1000)
    first = _active(window).fits[-1]
    for name, (_item, box) in _table(window).items():
        box.setChecked("FWHM" in name)
    window._apply_calibration_change(Calibration("linear", 0.0, 0.6), True)
    window.fit_controller.run_fit()
    again = _active(window).fits[-1]
    assert again.peaks[0].fwhm == pytest.approx(first.peaks[0].fwhm, rel=1e-4)


def test_fix_locks_the_value_not_its_six_digits(window, monkeypatch):
    import fit_mode
    window._add_combined_spectrum("s.txt", _peak_data(16384, 12345.678, area=2_000_000))
    _fit(window, 12346)
    first = _active(window).fits[-1]
    got = {}
    real = fit_mode.fit_peaks
    monkeypatch.setattr(fit_mode, "fit_peaks",
                        lambda *a, **k: (got.update(k["fixed_params"]), real(*a, **k))[1])
    item, box = next(v for k, v in _table(window).items() if "position" in k)
    box.setChecked(True)
    window.fit_controller.run_fit()
    assert list(got.values()) == [pytest.approx(first.peaks[0].position, abs=1e-9)]
    item, box = next(v for k, v in _table(window).items() if "position" in k)
    item.setText("12345.5")
    window.fit_controller.run_fit()
    assert list(got.values()) == [12345.5]


def test_matrix_panel_table_follows_the_main_windows_calibration(window):
    m = np.outer(np.ones(10, dtype=np.int64), _peak_data(400, 200))
    panel = _panel(window, m)
    _fit(panel, 200)
    window._apply_calibration_change(Calibration("linear", 0.0, 0.5), True)
    item, _box = next(v for k, v in _table(panel).items() if "position" in k)
    assert float(item.text()) == pytest.approx(100.0, abs=0.2)


def test_marks_keep_their_channels_when_the_active_spectrum_changes(window):
    window._add_combined_spectrum("fine.txt", _peak_data(16384, 8000))
    state = window.fit_controller.state
    state.fit_region, state.peak_positions = (7900.0, 8100.0), [8000.0]
    axis = ChannelAxis(7.5, 16)
    window._add_combined_spectrum("cut.txt", np.ones(1024), axis=axis)
    assert axis.to_channel(state.peak_positions[0]) == pytest.approx(8000.0)
    window._remove_spectrum(_active(window).path)
    assert state.peak_positions == [pytest.approx(8000.0)]
    # Outside the new spectrum they are dropped.
    window._add_combined_spectrum("short.txt", np.ones(100), axis=ChannelAxis(0.5, 2))
    assert not state.peak_positions and state.fit_region is None


def test_a_double_clicked_fit_keeps_ties_and_context(window):
    x = np.arange(600)
    y = _peak_data(600, 280) + _peak_data(600, 320, area=20000, seed=3)
    r = fit_peaks(x, y, (200, 220), (380, 400), (230, 370), [280.0, 320.0],
                  link_widths=False, width_ties={0: (1, 1.0)})
    r.peaks[0].context = True
    r.timestamp = "2026-12-23T00:00:00"
    window._add_combined_spectrum("s.txt", y)
    _active(window).fits.append(r)
    c = window.fit_controller
    c.update_results_list()
    c._on_result_double_clicked(c.results_table.item(0, 0))
    c.run_fit()
    again = _active(window).fits[-1]
    assert again.width_ties == {0: (1, 1.0)}
    assert [p.context for p in again.peaks] == [True, False]
    c.state.peak_positions = [281.0, 320.0]
    c.run_fit()
    assert not _active(window).fits[-1].width_ties


def test_tooltip_region_is_in_channels(window):
    axis = ChannelAxis(7.5, 16)
    window._add_combined_spectrum("cut.txt", _peak_data(1024, 500), axis=axis)
    _fit(window, 500)
    tip = window.fit_controller.results_table.item(0, 0).toolTip()
    assert f"[{axis.to_channel(470):.1f}, {axis.to_channel(530):.1f}]" in tip


@pytest.mark.parametrize("value,err,text", [
    (1332.492, 0.012, "$1332.492 \\pm 0.012$"),
    (12345.68, 0.03, "$12345.680 \\pm 0.030$"),
    (1234567.0, 1234.0, "$1234567 \\pm 1200$"),
    (1332.492, float("nan"), "$1332.49$"), (float("nan"), 1.0, "--")])
def test_latex_cells_match_their_error(value, err, text):
    from fit_export import _latex_cell
    assert _latex_cell(value, err) == text
