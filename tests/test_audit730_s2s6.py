"""Audit 7.3.0, the two user-approved departures from TV (2026-12-10):

S2 "Restart once": a fit whose solver run ends at the 50-iteration cap is
restarted once from where it stopped (50 more at most). If the restart
also ends at the cap the result says so (stopped_at_iteration_limit), and
Fit Results and the exports show it. Fits that converge inside 50
iterations never reach the restart and are bit-identical to TV's
procedure.

S6 "Linear background": Integration fits a straight line through both
background regions instead of pooling them into one flat density, and the
background area's variance is that line's covariance summed over the whole
region (sum_ij v_i^T C v_j), the fully correlated sum the 7.1.0 n**2
decision established.
"""
import json
import math
import os
import tempfile

import numpy as np
import pytest
from scipy.special import erf

import fit_export
import peak_fit
from peak_fit import fit_peaks, hypermet_area, hypermet_left_tail, integrate_region


# ---------------------------------------------------------------------------
# S2
# ---------------------------------------------------------------------------

X400 = np.arange(400, dtype=float)


def _hard_tailed_case():
    """A long-tailed high-count singlet (seed 9 of the 7.3.0 fix's search:
    sigma 3.24, r 0.20, beta 17.3 = 5.3 sigma, area 5.2e5) on which TV's
    single 50-iteration run stopped 45 area errors short of the minimum."""
    rng = np.random.default_rng(9)
    sigma = rng.uniform(1.5, 3.5)
    bg = 10 ** rng.uniform(0, 2)
    r = rng.uniform(0.05, 0.3)
    beta = rng.uniform(3, 6) * sigma
    mu = 250.0
    area = 10 ** rng.uniform(5, 6)
    amp = area / hypermet_area(1.0, sigma, r, beta)
    y = rng.poisson(bg + amp * hypermet_left_tail(X400, mu, sigma, r, beta)).astype(float)
    lo, hi = mu - 5 * sigma - 8 * beta, mu + 5 * sigma
    return (X400, y, (lo - 15, lo - 1), (hi + 1, hi + 15), (lo, hi), [mu])


def test_capped_tailed_fit_restarts_and_reaches_the_minimum(monkeypatch):
    args = _hard_tailed_case()
    result = fit_peaks(*args, enable_left_tail=True)

    monkeypatch.setattr(peak_fit, "_CUR_MAX_ITERATIONS", 5000)
    reference = fit_peaks(*args, enable_left_tail=True)

    peak, ref = result.peaks[0], reference.peaks[0]
    # Before S2 this was 44.8 area errors short.
    assert abs(peak.area - ref.area) < 0.01 * ref.area_err, (peak.area, ref.area, ref.area_err)
    assert result.reduced_chi2 == pytest.approx(reference.reduced_chi2, rel=1e-9)
    assert result.iteration_restarted is True
    assert result.stopped_at_iteration_limit is False


def test_restart_that_also_hits_the_cap_is_flagged_everywhere(monkeypatch, qapp):
    # Three iterations per run cannot finish this fit even after the
    # restart, so the flag must be set -- and reach Fit Results and both
    # exports, not just the dataclass.
    monkeypatch.setattr(peak_fit, "_CUR_MAX_ITERATIONS", 3)
    result = fit_peaks(*_hard_tailed_case(), enable_left_tail=True)
    assert result.iteration_restarted is True
    assert result.stopped_at_iteration_limit is True

    record = fit_export.fit_result_to_json_record(result, "x.txt")
    assert json.loads(json.dumps(fit_export._json_safe(record)))["stopped_at_iteration_limit"] is True
    assert "iteration limit" in fit_export.fit_result_to_text_report(result, "x.txt")

    from main_window import MainWindow
    from spectrum import LoadedSpectrum

    main_window = MainWindow()
    spectrum = LoadedSpectrum(
        os.path.join(tempfile.mkdtemp(), "s2.txt"),
        _hard_tailed_case()[1].astype(np.int64), "#1f77b4",
    )
    spectrum.active = True
    spectrum.fits.append(result)
    main_window.spectra.append(spectrum)
    main_window.fit_controller.update_results_list()
    tooltip = main_window.fit_controller.results_table.item(0, 0).toolTip()
    assert "stopped at the iteration limit" in tooltip


def test_converged_fit_does_not_restart_and_is_not_flagged(monkeypatch):
    # A fit that converges inside 50 iterations: no restart, no flag, and
    # raising the cap changes nothing at all (the restart path is never
    # entered, so the values are TV's single run, bit for bit).
    rng = np.random.default_rng(3)
    lam = 30.0 + 4000.0 / (2.5 * math.sqrt(2 * math.pi)) * np.exp(-((X400 - 200.0) ** 2) / (2 * 2.5 ** 2))
    y = rng.poisson(lam).astype(float)
    args = (X400, y, (170.0, 180.0), (220.0, 230.0), (185.0, 215.0), [200.0])
    result = fit_peaks(*args)
    assert result.iteration_restarted is False
    assert result.stopped_at_iteration_limit is False
    monkeypatch.setattr(peak_fit, "_CUR_MAX_ITERATIONS", 10 ** 6)
    uncapped = fit_peaks(*args)
    assert uncapped.peaks[0].area == result.peaks[0].area
    assert uncapped.peaks[0].area_err == result.peaks[0].area_err
    assert uncapped.reduced_chi2 == result.reduced_chi2


# ---------------------------------------------------------------------------
# S6
# ---------------------------------------------------------------------------

X2K = np.arange(2048, dtype=float)


def _gauss_binned(area, mu, sigma):
    s2 = sigma * math.sqrt(2.0)
    return area * 0.5 * (erf((X2K + 0.5 - mu) / s2) - erf((X2K - 0.5 - mu) / s2))


@pytest.mark.parametrize("lb, rb", [
    ((986, 990), (1010, 1029)),   # pooled density: +25.0%
    ((971, 990), (1010, 1014)),   # pooled density: -25.2%
])
def test_sloped_background_with_unequal_windows_is_not_biased(lb, rb):
    # The auditor's noise-free example (s4b): 1%/channel slope, regions of
    # 5 and 20 channels. The pooled flat density sits at the regions'
    # pooled centroid, not under the peak, which put the net area 12
    # sigma off. The fitted line is exact on a linear background.
    peak = _gauss_binned(1e4, 1000.0, 3.0)
    lam = peak + (1000 - 10 * (X2K - 1000.0))
    fr = (991, 1009)
    result = integrate_region(X2K, lam, lb, rb, fr)
    truth = peak[(X2K >= fr[0]) & (X2K <= fr[1])].sum()
    peak_in_windows = sum(peak[(X2K >= a) & (X2K <= b)].sum() for a, b in (lb, rb))
    # What is left is the peak's own tail inside the windows (it reads as
    # background), a few tens of counts -- not 2500.
    assert abs(result.net_area - truth) < 0.15 * result.net_area_err
    assert peak_in_windows > 0  # the residual's known source
    # And the drawn/exported line is the true background at both ends.
    assert result.background_left_level == pytest.approx(1000 - 10 * (lb[0] - 1000.0), rel=2e-3)
    assert result.background_right_level == pytest.approx(1000 - 10 * (rb[1] - 1000.0), rel=2e-2)


def _pooled_flat(y, lb, rb, fr):
    """TV's pooled flat density, for the comparison below."""
    bm = ((X2K >= lb[0]) & (X2K <= lb[1])) | ((X2K >= rb[0]) & (X2K <= rb[1]))
    n = int(((X2K >= fr[0]) & (X2K <= fr[1])).sum())
    density = y[bm].sum() / bm.sum()
    return density * n, math.sqrt(y[bm].sum()) / bm.sum() * n


def test_flat_background_with_equal_windows_agrees_with_the_pooled_mean():
    peak = _gauss_binned(3000.0, 1000.0, 3.0)
    lb, rb, fr = (965, 984), (1016, 1035), (985, 1015)
    for seed in range(20):
        y = np.random.default_rng(seed).poisson(peak + 150.0).astype(float)
        result = integrate_region(X2K, y, lb, rb, fr)
        pooled_area, pooled_err = _pooled_flat(y, lb, rb, fr)
        # Symmetric windows, region centred: the line's level at the
        # region centre is the pooled mean up to the weights' small slope.
        assert abs(result.background_area - pooled_area) < 0.05 * pooled_err
        assert result.background_area_err == pytest.approx(pooled_err, rel=0.02)


def _line_operator(y, regions, idx):
    """Independent route to the background area's variance: the summed
    level as a LINEAR MAP of the background counts (unit vectors pushed
    through np.polyfit at fixed weights), var = sum_k (dB/dy_k)**2 var_k.
    Correlations between channels are then automatic."""
    bm = np.zeros(X2K.shape, dtype=bool)
    for lo, hi in regions:
        bm |= (X2K >= lo) & (X2K <= hi)
    bx, by = X2K[bm], y[bm]
    w = np.sqrt(1.0 / np.maximum(np.polyval(np.polyfit(bx, by, 1), bx), 1.0))
    H = np.array([np.polyval(np.polyfit(bx, e, 1, w=w), idx) for e in np.eye(bx.size)]).T
    return float((H @ by).sum()), float((H.sum(axis=0) ** 2) @ by)


def test_background_area_variance_is_the_lines_correlated_sum():
    y = np.random.default_rng(11).poisson(
        _gauss_binned(5000.0, 1000.0, 3.0) + np.maximum(400 - 3.0 * (X2K - 1000.0), 0)
    ).astype(float)
    lb, rb, fr = (960, 966), (1015, 1040), (988, 1012)
    result = integrate_region(X2K, y, lb, rb, fr)
    idx = X2K[(X2K >= fr[0]) & (X2K <= fr[1])]
    area, var = _line_operator(y, (lb, rb), idx)
    assert result.background_area == pytest.approx(area, rel=1e-9)
    assert result.background_area_err ** 2 == pytest.approx(var, rel=1e-9)
    assert result.net_area_err ** 2 == pytest.approx(
        y[(X2K >= fr[0]) & (X2K <= fr[1])].sum() + var, rel=1e-9
    )


def _sloped_pulls(nseeds, independent=False):
    """Net-area pulls on a sloped background with 5- and 20-channel
    windows clear of the peak. `independent=True` is the must-fail
    control: the line's per-channel variances summed as though the
    channels' background levels were independent (sum_i v_i^T C v_i)."""
    peak = _gauss_binned(3000.0, 1000.0, 3.0)
    lam = peak + np.maximum(300 + 4.0 * (X2K - 1000.0), 0)
    lb, rb, fr = (976, 980), (1020, 1039), (985, 1015)
    m = (X2K >= fr[0]) & (X2K <= fr[1])
    truth = peak[m].sum()
    idx = X2K[m]
    bm = ((X2K >= lb[0]) & (X2K <= lb[1])) | ((X2K >= rb[0]) & (X2K <= rb[1]))
    pulls = []
    for seed in range(nseeds):
        y = np.random.default_rng(seed).poisson(lam).astype(float)
        r = integrate_region(X2K, y, lb, rb, fr)
        err = r.net_area_err
        if independent:
            c, C, ref = peak_fit._integration_background_line(X2K[bm], y[bm], y[bm], float(idx.mean()))
            V = np.column_stack([np.ones(idx.size), idx - ref])
            err = math.sqrt(r.gross_area_err ** 2 + np.einsum("ij,jk,ik->i", V, C, V).sum())
        pulls.append((r.net_area - truth) / err)
    return np.array(pulls)


def test_sloped_unequal_window_pulls_have_unit_width():
    pulls = _sloped_pulls(500)
    assert abs(pulls.mean()) < 0.15, pulls.mean()
    assert 0.9 < pulls.std() < 1.1, pulls.std()
    control = _sloped_pulls(500, independent=True)
    assert control.std() > 1.4, control.std()


def test_integration_draws_and_exports_the_sloped_line(qapp):
    from main_window import MainWindow
    from spectrum import LoadedSpectrum

    x = np.arange(200, dtype=float)
    y = (40.0 + 0.5 * (x - 100.0)).astype(np.int64)
    y[95:106] += 300
    result = integrate_region(x, y.astype(float), (60.0, 70.0), (130.0, 160.0), (85.0, 115.0))
    assert result.background_left_level == pytest.approx(40.0 + 0.5 * (60 - 100), abs=0.6)
    assert result.background_right_level == pytest.approx(40.0 + 0.5 * (160 - 100), abs=0.6)

    main_window = MainWindow()
    spectrum = LoadedSpectrum(os.path.join(tempfile.mkdtemp(), "s6.txt"), y, "#1f77b4")
    spectrum.active = True
    main_window.spectra.append(spectrum)
    spectrum.fits.append(result)
    main_window.axes.clear()
    main_window.fit_controller.draw_committed_fits(spectrum)
    bg_lines = [
        line for line in main_window.axes.lines
        if line.get_linewidth() == 1 and line.get_linestyle() == "--"
    ]
    assert len(bg_lines) == 1
    assert list(bg_lines[0].get_xdata()) == pytest.approx([60.0, 160.0])
    assert list(bg_lines[0].get_ydata()) == pytest.approx(
        [result.background_left_level, result.background_right_level]
    )

    record = fit_export.integration_result_to_json_record(result, "s6.txt")
    assert record["background_left_level"] == result.background_left_level
    assert record["background_right_level"] == result.background_right_level
    assert "Background line:" in fit_export.integration_result_to_text_report(result, "s6.txt")


# ---------------------------------------------------------------------------
# Follow-ups: the S2 flags survive Save/Load Fits; the Ctrl+B preview shows
# Integration's line when the marks are ready for Integration only.
# ---------------------------------------------------------------------------


def test_s2_flags_survive_save_and_load(tmp_path, monkeypatch):
    import fit_persist

    monkeypatch.setattr(peak_fit, "_CUR_MAX_ITERATIONS", 3)
    flagged = fit_peaks(*_hard_tailed_case(), enable_left_tail=True)
    assert flagged.stopped_at_iteration_limit and flagged.iteration_restarted
    path = tmp_path / "fits.json"
    fit_persist.save(path, [flagged], "s2.txt")
    (restored,), _spectrum = fit_persist.load(path)
    assert restored.iteration_restarted is True
    assert restored.stopped_at_iteration_limit is True


def test_fit_file_without_the_s2_fields_still_loads_with_them_false(tmp_path, monkeypatch):
    import fit_persist

    monkeypatch.setattr(peak_fit, "_CUR_MAX_ITERATIONS", 3)
    result = fit_peaks(*_hard_tailed_case(), enable_left_tail=True)
    path = tmp_path / "old.json"
    fit_persist.save(path, [result], "s2.txt")
    document = json.loads(path.read_text(encoding="utf-8"))
    for record in document["fits"]:  # as written before audit 7.3.0
        del record["iteration_restarted"]
        del record["stopped_at_iteration_limit"]
    path.write_text(json.dumps(document), encoding="utf-8")
    (restored,), _spectrum = fit_persist.load(path)
    assert restored.iteration_restarted is False
    assert restored.stopped_at_iteration_limit is False
    assert restored.peaks[0].area == pytest.approx(result.peaks[0].area)


def _preview_window(peaks):
    from main_window import MainWindow
    from spectrum import LoadedSpectrum

    x = np.arange(200, dtype=float)
    # Sloped, with UNEQUAL windows' worth of curvature-free noise-free data
    # plus a bump in the left window, so the two-point line through the
    # window means and the least-squares line differ visibly.
    y = (40.0 + 0.5 * (x - 100.0)).astype(np.int64)
    y[64:67] += 30
    main_window = MainWindow()
    spectrum = LoadedSpectrum(os.path.join(tempfile.mkdtemp(), "p.txt"), y, "#1f77b4")
    spectrum.active = True
    main_window.spectra.append(spectrum)
    main_window._plot_data()
    state = main_window.fit_controller.state
    state.bg_regions = [(60.0, 70.0), (130.0, 160.0)]
    state.fit_region = (85.0, 115.0)
    state.peak_positions = list(peaks)
    main_window.fit_controller.toggle_background_preview()
    return main_window, x, y.astype(float)


def test_background_preview_shows_integrations_line_when_only_integration_is_ready(qapp):
    from peak_fit import compute_background

    main_window, x, y = _preview_window(peaks=[])
    line = main_window.axes.lines[-1]
    integrated = integrate_region(x, y, (60.0, 70.0), (130.0, 160.0), (85.0, 115.0))
    assert list(line.get_ydata()) == pytest.approx(
        [integrated.background_left_level, integrated.background_right_level], rel=1e-9
    )
    slope, intercept = compute_background(x, y, (60.0, 70.0), (130.0, 160.0))
    assert line.get_ydata()[0] != pytest.approx(slope * 60.0 + intercept, rel=1e-3)


def test_background_preview_keeps_the_two_point_line_for_a_fit(qapp):
    from peak_fit import compute_background

    main_window, x, y = _preview_window(peaks=[100.0])
    line = main_window.axes.lines[-1]
    slope, intercept = compute_background(x, y, (60.0, 70.0), (130.0, 160.0))
    assert list(line.get_ydata()) == pytest.approx(
        [slope * 60.0 + intercept, slope * 160.0 + intercept], rel=1e-12
    )
