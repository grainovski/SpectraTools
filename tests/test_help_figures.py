import numpy as np

import help_figures
from help_figures import (
    anatomy_of_a_fit_figure,
    calibration_curve_figure,
    integration_background_figure,
    matrix_projection_cut_figure,
    multiplet_figure,
    sigma_fwhm_figure,
    tail_effect_figure,
)

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def test_anatomy_of_a_fit_figure_returns_valid_png():
    data = anatomy_of_a_fit_figure()
    assert data.startswith(_PNG_SIGNATURE)
    assert len(data) > 20000  # a blank same-size figure renders to ~10KB; real content is 49-58KB


def test_tail_effect_figure_returns_valid_png():
    data = tail_effect_figure()
    assert data.startswith(_PNG_SIGNATURE)
    assert len(data) > 20000  # a blank same-size figure renders to ~10KB; real content is 49-58KB


def test_multiplet_figure_returns_valid_png():
    data = multiplet_figure()
    assert data.startswith(_PNG_SIGNATURE)
    assert len(data) > 20000  # a blank same-size figure renders to ~10KB; real content is 49-58KB


def test_calibration_curve_figure_returns_valid_png():
    data = calibration_curve_figure()
    assert data.startswith(_PNG_SIGNATURE)
    assert len(data) > 20000  # a blank same-size figure renders to ~10KB; real content is 49-58KB


def test_sigma_fwhm_figure_returns_valid_png():
    data = sigma_fwhm_figure()
    assert data.startswith(_PNG_SIGNATURE)
    assert len(data) > 20000  # measured ~42KB


def test_integration_background_figure_returns_valid_png():
    data = integration_background_figure()
    assert data.startswith(_PNG_SIGNATURE)
    assert len(data) > 20000  # measured ~42KB


def test_matrix_projection_cut_figure_returns_valid_png():
    data = matrix_projection_cut_figure()
    assert data.startswith(_PNG_SIGNATURE)
    assert len(data) > 20000  # measured ~46.5KB


# --- 7.4.3: the list-mode, gain-match and Align figures, and the data the
# redrawn ones are made from (audit 7.4.2, H2 and F1-F4) ---------------


def test_time_windows_figure_returns_valid_png():
    data = help_figures.time_windows_figure()
    assert data.startswith(_PNG_SIGNATURE)
    assert len(data) > 20000


def test_labr_self_activity_figure_returns_valid_png():
    data = help_figures.labr_self_activity_figure()
    assert data.startswith(_PNG_SIGNATURE)
    assert len(data) > 20000


def test_labr_self_activity_example_puts_each_structure_where_the_kb_says():
    """The peaks and edges sit at the energies of the KB table: the
    relaxation peak near 35 keV, the beta-alone continuum ending near
    260 keV, the beta-plus-gamma continuum between 789 and 1050 keV, the
    sum structure between 1441 and 1473 keV, the alphas within 1.5-2.5 MeV."""
    ex = help_figures._labr_self_activity_example()
    x, total = ex["centres"], ex["total"]

    def peak(lo, hi, counts=total):
        sel = (x >= lo) & (x <= hi)
        return x[sel][np.argmax(counts[sel])]

    assert 30 <= peak(20, 80) <= 40
    assert 1436 <= peak(1300, 1600, ex["ec"]) <= 1476
    assert 800 <= peak(700, 1100, ex["beta"]) <= 1050
    beta = ex["beta"]
    # Beta alone: falls off past about 260 keV, rises again at 788.7 keV.
    assert beta[(x > 120) & (x < 200)].mean() > 2.5 * beta[(x > 350) & (x < 650)].mean()
    assert beta[(x > 1100)].sum() < 1e-3 * beta.sum()
    alpha = ex["alpha"]
    assert alpha[(x < 1500) | (x > 2500)].sum() < 0.01 * alpha.sum()
    assert np.allclose(total, ex["ec"] + ex["beta"] + ex["alpha"] + ex["potassium"])


def test_gain_match_figure_returns_valid_png():
    data = help_figures.gain_match_figure()
    assert data.startswith(_PNG_SIGNATURE)
    assert len(data) > 20000


def test_align_figure_returns_valid_png():
    data = help_figures.align_figure()
    assert data.startswith(_PNG_SIGNATURE)
    assert len(data) > 20000


def _window(axis_sum, centre, half=4):
    return float(axis_sum[centre - half:centre + half + 1].sum())


def test_matrix_example_is_a_cascade_not_a_diagonal():
    """Two spots, at (E1, E2) and (E2, E1), each well above the ridge
    crossings around it, and nothing on either diagonal (H2)."""
    ex = help_figures._matrix_example()
    m, e1, e2, e3 = ex["matrix"], ex["e1"], ex["e2"], ex["e3"]

    def spot(y, x):
        return m[y - 2:y + 3, x - 2:x + 3].mean()

    floor = spot(e2 + 25, e1 + 80)
    for y, x in ((e1, e2), (e2, e1)):
        ridge = max(spot(y, x - 25), spot(y - 25, x))
        assert ridge > 1.5 * floor          # the ridges are there
        assert spot(y, x) > 5 * ridge       # and the spot stands on them
    for line in (e1, e2, e3):     # on x = y only two ridges crossing, no spot
        crossing = spot(line, line - 8) + spot(line - 8, line)
        assert spot(line, line) < 1.2 * crossing
    # none along x + y = const either (off the middle, where E3 crosses itself)
    assert spot(e1 + 18, e2 - 18) < spot(e1, e2) / 5


def test_matrix_example_gate_pulls_out_the_coincident_line():
    """The projection shows three lines; the background-subtracted gate on
    the first leaves only its partner, by the app's own matrix_cut."""
    import numpy as np
    from matrix_cut import compute_cut, compute_projection

    ex = help_figures._matrix_example()
    m, e1, e2, e3 = ex["matrix"], ex["e1"], ex["e2"], ex["e3"]
    np.testing.assert_allclose(ex["projection"], compute_projection(m, "x"))
    np.testing.assert_allclose(
        ex["net"], compute_cut(m, "x", ex["gate"], [ex["background"]]))
    assert ex["gate"][0] < e1 < ex["gate"][1]

    def excess(spectrum, at):
        sides = (_window(spectrum, at - 10) + _window(spectrum, at + 10)) / 2
        return _window(spectrum, at) - sides

    for line in (e1, e2, e3):
        assert excess(ex["projection"], line) > 1000
    partner = excess(ex["net"], e2)
    assert excess(ex["gated"], e3) > 0.2 * partner   # there before subtraction
    assert abs(excess(ex["net"], e3)) < 0.05 * partner
    assert abs(excess(ex["net"], e1)) < 0.05 * partner


def test_calibration_example_residuals_are_tenths_of_a_kev():
    """F2: the residuals were +-50 keV; the text speaks of tenths."""
    import numpy as np
    ex = help_figures._calibration_example()
    linear = ex["energies"] - ex["linear"].apply(ex["channels"])
    quadratic = ex["energies"] - ex["quadratic"].apply(ex["channels"])
    assert 0.1 < np.max(np.abs(linear)) < 0.7
    assert np.max(np.abs(quadratic)) < np.max(np.abs(linear)) / 3
    assert np.all(ex["errors_kev"] > 0)
    assert np.max(ex["errors_kev"]) < np.max(np.abs(linear)) / 2
    signs = np.sign(linear)                 # one sweep across zero and back
    assert signs[0] == signs[-1] != signs[len(signs) // 2]


def test_time_window_example_uses_the_dialogs_default_windows():
    from listmode_sort import window_weight
    from time_window_dialog import default_windows

    ex = help_figures._time_window_example()
    g, m = ex["granularity_ps"], ex["max_dt_ps"]
    assert (g, m) == (10_000, 2_000_000)
    prompt, randoms = default_windows(ex["centres"], ex["counts"], g, m)
    assert (ex["prompt"], ex["randoms"]) == (prompt, randoms)
    assert (ex["w"], ex["n_prompt"], ex["n_random"]) == window_weight(
        prompt, randoms, g, m) == (3 / 302, 3, 302)


def test_gain_match_example_is_fitted_and_extrapolates():
    from gain_match import DEFAULT_NCHAN, fit_gain
    from gain_match_dialog import extrapolation_check, pair_range

    ex = help_figures._gain_match_example()
    gain, linear, pairs = ex["gain"], ex["linear"], ex["pairs"]
    assert gain.order == 2 and linear.order == 1
    assert gain.coefficients == fit_gain(pairs, order=2).coefficients
    assert ex["covered"] == pair_range(pairs)
    assert ex["covered"][1] < 0.8 * DEFAULT_NCHAN   # a band to see
    assert extrapolation_check(gain, linear, pairs, DEFAULT_NCHAN).warn
    assert 0.3 < gain.reduced_chi2 < 2.5
    # What Figure 9's caption and the text beside it say of order 1: it
    # misses the pairs by up to about 80 channels, far beyond their errors.
    worst = max(abs(r) for r in linear.residuals)
    assert 75 < worst < 85
    assert worst > 20 * max(p.ch0_err for p in pairs)
    assert linear.reduced_chi2 > 100
    apart = extrapolation_check(gain, linear, pairs, DEFAULT_NCHAN).deviation
    assert 595 < apart < 615


def test_align_example_is_aligned_by_the_apps_own_functions():
    import main_window
    from spectrum_align import find_line, gain_factor

    ex = help_figures._align_example()
    lo, hi = main_window.ALIGN_FACTOR_BAND
    assert lo < ex["g"] < hi and abs(ex["g"] - 1) > 0.01
    assert ex["g"] == gain_factor(ex["p_ref"], ex["p"])
    for line in ex["lines"]:
        ref = find_line(ex["reference"], None, line).centroid
        before = find_line(ex["drifted"], None, line / ex["g"]).centroid
        after = find_line(ex["aligned"], ex["aligned_variance"], line).centroid
        assert abs(before - ref) > 10
        assert abs(after - ref) < 0.5


def test_align_regions_example_is_aligned_by_the_apps_own_functions():
    """Figure 8's bottom row: a gain and offset drift that one region
    cannot correct (line 2 ends up far off) and two regions do."""
    import main_window
    from spectrum_align import find_line

    ex = help_figures._align_regions_example()
    m = ex["map"]
    lo, hi = main_window.ALIGN_FACTOR_BAND
    assert lo < ex["g"] < hi and lo < m.b < hi
    assert abs(m.a) > 20                          # a real offset
    # Both lines sit too high before, as the caption says.
    for p, p_ref in zip(ex["p"], ex["p_ref"]):
        assert p - p_ref > 5
    # The regions are far enough apart for Align to accept them.
    width = find_line(ex["reference"], None, ex["p_ref"][0]).fwhm
    assert (ex["p_ref"][1] - ex["p_ref"][0]
            > main_window.ALIGN_MIN_REGION_SEPARATION_FWHM * width)
    stretched = [find_line(ex["stretched"], ex["stretched_variance"], at).centroid
                 for at in (ex["p_ref"][0], ex["p_ref"][1] - 37.0)]
    assert abs(stretched[0] - ex["p_ref"][0]) < 0.5
    assert ex["p_ref"][1] - stretched[1] > 30     # "far too low"
    for at in ex["p_ref"]:
        after = find_line(ex["mapped"], ex["mapped_variance"], at).centroid
        assert abs(after - at) < 0.5


def _drawn(monkeypatch, make):
    """The Figure a figure function draws, before it becomes a PNG."""
    kept = []
    real = help_figures._figure_to_png_bytes
    monkeypatch.setattr(help_figures, "_figure_to_png_bytes",
                        lambda fig: kept.append(fig) or real(fig))
    make()
    return kept[0]


def test_legends_stay_off_the_background_bands(monkeypatch):
    """F4: Figure 1's legend lay over the left background band; Figure 5's
    did the same."""
    for make in (anatomy_of_a_fit_figure, integration_background_figure):
        fig = _drawn(monkeypatch, make)
        renderer = fig.canvas.get_renderer()
        for ax in fig.axes:
            legend = ax.get_legend()
            assert legend is not None
            box = legend.get_window_extent(renderer)
            assert not box.overlaps(ax.get_window_extent(renderer)), make.__name__


def test_time_windows_legend_covers_no_panel(monkeypatch):
    fig = _drawn(monkeypatch, help_figures.time_windows_figure)
    renderer = fig.canvas.get_renderer()
    (legend,) = fig.legends
    assert "3 / 302" in legend.get_title().get_text()
    box = legend.get_window_extent(renderer)
    for ax in fig.axes:
        assert ax.get_legend() is None
        assert not box.overlaps(ax.get_tightbbox(renderer))


def test_labr_self_activity_legend_covers_no_data(monkeypatch):
    fig = _drawn(monkeypatch, help_figures.labr_self_activity_figure)
    renderer = fig.canvas.get_renderer()
    (legend,) = fig.legends
    (ax,) = fig.axes
    assert ax.get_legend() is None
    assert not legend.get_window_extent(renderer).overlaps(ax.get_tightbbox(renderer))


def test_multiplet_components_are_drawn_above_the_total(monkeypatch):
    """F4: the third component was hidden under the total curve."""
    (ax,) = _drawn(monkeypatch, multiplet_figure).axes
    z = {line.get_label(): line.get_zorder() for line in ax.lines}
    total = z.pop("Combined fit (shared FWHM)")
    assert len(z) == 3 and min(z.values()) > total


def test_no_text_is_clipped_by_the_edge_of_any_figure(monkeypatch):
    names = [n for n in dir(help_figures) if n.endswith("_figure")]
    assert len(names) == 13
    for name in names:
        fig = _drawn(monkeypatch, getattr(help_figures, name))
        renderer = fig.canvas.get_renderer()
        whole = fig.bbox
        items = [t for ax in fig.axes for t in
                 [*ax.texts, ax.title, ax.xaxis.label, ax.yaxis.label]]
        for t in items + list(fig.texts):
            if not t.get_text():
                continue
            b = t.get_window_extent(renderer)
            assert (b.x0 >= whole.x0 and b.x1 <= whole.x1
                    and b.y0 >= whole.y0 and b.y1 <= whole.y1), (name, t.get_text())
