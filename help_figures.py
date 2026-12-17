"""Original annotated matplotlib figures for the Knowledge Database help
page -- rendered from this app's own fit math (peak_fit.hypermet_left_tail,
calibration.Calibration), not stock images. Each function returns PNG
bytes; help_content.py embeds them as base64 data URIs so the generated
help page has no external file dependencies."""

from io import BytesIO

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from calibration import from_points
from peak_fit import FWHM_FACTOR, hypermet_left_tail

_DATA_COLOR = "#1f77b4"
_FIT_COLOR = "#d62728"
_BG_COLOR = "#2ca02c"
_REGION_BG_COLOR = "#9467bd"
_REGION_FIT_COLOR = "#ff7f0e"
_COMPONENT_COLORS = ("#1f77b4", "#111111", "#2ca02c")


def _figure_to_png_bytes(fig):
    canvas = FigureCanvasAgg(fig)
    buf = BytesIO()
    canvas.print_png(buf)
    return buf.getvalue()


def _title_over_legend(ax, title, fontsize):
    """The legend as one row between the title and the axes, so it covers
    neither the data nor a marked region's band."""
    ax.set_title(title, pad=24)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.005), fontsize=fontsize,
              ncol=3, frameon=False, columnspacing=1.5)


def anatomy_of_a_fit_figure():
    """A single peak with both background regions, the fit region, the
    peak position, and the fitted curve -- the reference figure the
    HowTo page's "performing a fit" steps point back to."""
    x = np.linspace(60.0, 140.0, 400)
    position, sigma, amplitude, r, beta = 100.0, 4.0, 480.0, 0.15, 6.0
    bg_slope, bg_intercept = 0.05, 15.0
    background = bg_intercept + bg_slope * x
    y = background + amplitude * hypermet_left_tail(x, position, sigma, r, beta)
    rng = np.random.default_rng(0)
    y_noisy = rng.poisson(np.clip(y, 1, None)).astype(float)

    left_bg = (65.0, 75.0)
    right_bg = (125.0, 135.0)
    fit_region = (80.0, 120.0)
    fwhm = sigma * FWHM_FACTOR

    fig = Figure(figsize=(7.5, 5.0), dpi=110)
    ax = fig.add_subplot(111)
    ax.step(x, y_noisy, where="mid", color=_DATA_COLOR, linewidth=1.0, label="Spectrum data")
    ax.plot(x, y, color=_FIT_COLOR, linewidth=1.8, label="Fitted curve")
    ax.plot(x, background, color=_BG_COLOR, linestyle="--", linewidth=1.3, label="Background")

    ax.axvspan(*left_bg, color=_REGION_BG_COLOR, alpha=0.25)
    ax.axvspan(*right_bg, color=_REGION_BG_COLOR, alpha=0.25)
    ax.axvspan(*fit_region, color=_REGION_FIT_COLOR, alpha=0.10)

    ax.axvline(position, color="black", linestyle=":", linewidth=1.0)
    ax.axvline(position - fwhm / 2, color="gray", linestyle=":", linewidth=0.8)
    ax.axvline(position + fwhm / 2, color="gray", linestyle=":", linewidth=0.8)

    fig.text(
        0.5, 0.015,
        "purple = background regions (mark with B)     "
        "orange = fit region (mark with R)\n"
        "dotted black = peak position (mark with P)     "
        "dotted gray = FWHM span",
        ha="center", va="bottom", fontsize=8,
    )

    ax.set_xlabel("Channel")
    ax.set_ylabel("Counts")
    _title_over_legend(ax, "Anatomy of a fit", fontsize=8)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    return _figure_to_png_bytes(fig)


def tail_effect_figure():
    """The same peak shape with tail_fraction r=0 (pure Gaussian) vs.
    r=0.25, so the low-energy tail that r and beta control is visually
    obvious rather than just a formula."""
    x = np.linspace(70.0, 130.0, 400)
    position, sigma, amplitude = 100.0, 4.0, 1.0

    y_gauss = amplitude * hypermet_left_tail(x, position, sigma, 0.0, 6.0)
    y_tailed = amplitude * hypermet_left_tail(x, position, sigma, 0.25, 6.0)

    fig = Figure(figsize=(7.5, 4.5), dpi=110)
    ax = fig.add_subplot(111)
    ax.plot(x, y_gauss, color=_DATA_COLOR, linewidth=1.8, label="tail_fraction r = 0 (pure Gaussian)")
    ax.plot(x, y_tailed, color=_FIT_COLOR, linewidth=1.8, label="tail_fraction r = 0.25 (visible tail)")
    ax.fill_between(x, y_gauss, y_tailed, where=(y_tailed > y_gauss), color=_FIT_COLOR, alpha=0.15)

    ax.annotate(
        "low-energy tail\n(controlled by r and beta)",
        xy=(position - sigma * 2.2, amplitude * 0.08),
        xytext=(position - sigma * 6.5, amplitude * 0.35),
        arrowprops=dict(arrowstyle="->", color="black"), fontsize=8,
    )

    ax.set_xlabel("Channel")
    ax.set_ylabel("Normalized amplitude")
    ax.set_title("The tail effect")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    return _figure_to_png_bytes(fig)


def sigma_fwhm_figure():
    """A single Gaussian core with sigma and the FWHM (full width at
    half maximum) both marked -- the reference figure for the "Sigma
    and FWHM" section, which every width this program reports (fitted
    or integrated) converts through."""
    x = np.linspace(70.0, 130.0, 400)
    position, sigma = 100.0, 8.0
    y = np.exp(-((x - position) ** 2) / (2 * sigma ** 2))
    fwhm = sigma * FWHM_FACTOR

    fig = Figure(figsize=(7.0, 4.5), dpi=110)
    ax = fig.add_subplot(111)
    ax.plot(x, y, color=_DATA_COLOR, linewidth=1.8)

    ax.axhline(0.5, color="gray", linestyle=":", linewidth=0.8)
    ax.annotate(
        "", xy=(position - fwhm / 2, 0.5), xytext=(position + fwhm / 2, 0.5),
        arrowprops=dict(arrowstyle="<->", color=_FIT_COLOR),
    )
    ax.text(position, 0.54, "FWHM", color=_FIT_COLOR, ha="center", fontsize=9)

    ax.annotate(
        "", xy=(position, 0.03), xytext=(position + sigma, 0.03),
        arrowprops=dict(arrowstyle="<->", color=_BG_COLOR),
    )
    ax.text(position + sigma / 2, 0.07, "sigma", color=_BG_COLOR, ha="center", fontsize=10)

    ax.text(
        0.5, -0.16,
        "FWHM = 2 * sqrt(2 * ln2) * sigma  ~=  2.3548 * sigma",
        transform=ax.transAxes, ha="center", va="top", fontsize=10,
    )
    ax.set_xlabel("Channel")
    ax.set_ylabel("Normalized amplitude")
    ax.set_title("Sigma and FWHM")
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    return _figure_to_png_bytes(fig)


def multiplet_figure():
    """Three peaks fit together with one shared FWHM -- two of them
    close enough to overlap, illustrating why multiplets link width
    across peaks instead of fitting each independently."""
    x = np.linspace(70.0, 160.0, 500)
    sigma = 3.2
    peaks = [(100.0, 300.0), (112.0, 180.0), (140.0, 220.0)]
    r, beta = 0.1, 6.0

    fig = Figure(figsize=(7.5, 4.5), dpi=110)
    ax = fig.add_subplot(111)

    total = np.zeros_like(x)
    for i, (position, amplitude) in enumerate(peaks):
        component = amplitude * hypermet_left_tail(x, position, sigma, r, beta)
        total += component
        # Above the total (zorder), which it coincides with wherever the
        # peak stands alone and would otherwise hide it.
        ax.plot(x, component, color=_COMPONENT_COLORS[i], linestyle="--",
                linewidth=1.5, zorder=3, label=f"Peak {i + 1} component")

    ax.plot(x, total, color=_FIT_COLOR, linewidth=3.5, alpha=0.45, zorder=2,
            label="Combined fit (shared FWHM)")

    ax.set_xlabel("Channel")
    ax.set_ylabel("Counts")
    ax.set_title("Multiplet: peaks sharing one FWHM")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    return _figure_to_png_bytes(fig)


def integration_background_figure():
    """The same simulated peak integrated two ways side by side: with
    two background regions marked (background line drawn, net shaded
    separately from gross) and with none (gross only, no subtraction)
    -- the reference figure for "How integration computes gross,
    background, and net"."""
    x = np.linspace(60.0, 140.0, 400)
    position, sigma, amplitude = 100.0, 4.0, 400.0
    bg_slope, bg_intercept = 0.05, 15.0
    background = bg_intercept + bg_slope * x
    gross = background + amplitude * np.exp(-((x - position) ** 2) / (2 * sigma ** 2))

    rng = np.random.default_rng(1)
    gross_noisy = rng.poisson(np.clip(gross, 1, None)).astype(float)

    fit_region = (80.0, 120.0)
    left_bg = (65.0, 75.0)
    right_bg = (125.0, 135.0)
    mask = (x >= fit_region[0]) & (x <= fit_region[1])

    fig = Figure(figsize=(9.5, 4.5), dpi=110)

    ax1 = fig.add_subplot(121)
    ax1.step(x, gross_noisy, where="mid", color=_DATA_COLOR, linewidth=1.0, label="Gross (data)")
    ax1.plot(x, background, color=_BG_COLOR, linestyle="--", linewidth=1.3, label="Background")
    ax1.fill_between(
        x[mask], background[mask], gross_noisy[mask], step="mid",
        color=_FIT_COLOR, alpha=0.25, label="Net",
    )
    ax1.axvspan(*left_bg, color=_REGION_BG_COLOR, alpha=0.25)
    ax1.axvspan(*right_bg, color=_REGION_BG_COLOR, alpha=0.25)
    ax1.axvspan(*fit_region, color=_REGION_FIT_COLOR, alpha=0.10)
    ax1.set_xlabel("Channel")
    ax1.set_ylabel("Counts")
    _title_over_legend(ax1, "With background regions", fontsize=8)

    ax2 = fig.add_subplot(122, sharey=ax1)
    ax2.step(x, gross_noisy, where="mid", color=_DATA_COLOR, linewidth=1.0, label="Gross (data)")
    ax2.fill_between(
        x[mask], 0, gross_noisy[mask], step="mid",
        color=_FIT_COLOR, alpha=0.25, label="Gross area",
    )
    ax2.axvspan(*fit_region, color=_REGION_FIT_COLOR, alpha=0.10)
    ax2.set_xlabel("Channel")
    _title_over_legend(ax2, "Without background regions", fontsize=8)

    fig.suptitle("Integration: with vs. without background subtraction")
    fig.tight_layout()
    return _figure_to_png_bytes(fig)


def _calibration_example():
    """Seven Eu-152 lines in an HPGe spectrum at 0.35 keV per channel, with
    a quadratic term that bends the scale by a few tenths of a keV over the
    range, and centroids known to 0.05-0.15 channel. Both fits are the
    app's own weighted ones (calibration.from_points)."""
    energies = np.array([121.78, 344.28, 443.96, 778.90, 964.06, 1112.08, 1408.01])
    sigma_ch = np.array([0.05, 0.06, 0.15, 0.08, 0.10, 0.10, 0.08])
    a, b, c = 0.40, 0.3500, 1.6e-7
    true_channels = (-b + np.sqrt(b * b - 4.0 * c * (a - energies))) / (2.0 * c)
    channels = true_channels + np.random.default_rng(3).normal(0.0, sigma_ch)
    linear = from_points(channels, energies, channel_errors=sigma_ch)
    quadratic = from_points(channels, energies, quadratic=True, channel_errors=sigma_ch)
    return {"channels": channels, "energies": energies, "linear": linear,
            "quadratic": quadratic,
            # the residual strip's bar: the centroid's error in keV
            "errors_kev": sigma_ch * (linear.b + 2.0 * linear.c * channels)}


def calibration_curve_figure():
    """Linear vs. quadratic calibration through the same points, with a
    residuals panel. The non-linearity is a realistic one for HPGe, a few
    tenths of a keV: invisible on the curve itself, plain in the residuals
    against their error bars, which is what the panel is for."""
    ex = _calibration_example()
    channels, energies = ex["channels"], ex["energies"]
    x = np.linspace(0, 4200, 300)

    fig = Figure(figsize=(7.5, 5.4), dpi=110)
    grid = fig.add_gridspec(2, 1, height_ratios=(1, 1.15))
    ax_curve = fig.add_subplot(grid[0])
    ax_resid = fig.add_subplot(grid[1], sharex=ax_curve)

    ax_curve.plot(x, ex["linear"].apply(x), color=_DATA_COLOR, linewidth=3.0,
                  alpha=0.5, label="Linear fit")
    ax_curve.plot(x, ex["quadratic"].apply(x), color=_FIT_COLOR, linestyle="--",
                  linewidth=1.3, label="Quadratic fit (on top of it at this scale)")
    ax_curve.scatter(channels, energies, color="black", s=22, zorder=3,
                     label="Calibration points")
    ax_curve.set_ylabel("Energy (keV)")
    ax_curve.set_title("Calibration curve: channel -> energy")
    ax_curve.legend(loc="upper left", fontsize=8)

    ax_resid.axhline(0, color="gray", linewidth=0.8)
    for fit, color, marker, label in (
            ("linear", _DATA_COLOR, "o", "Linear residuals"),
            ("quadratic", _FIT_COLOR, "s", "Quadratic residuals")):
        ax_resid.errorbar(channels, energies - ex[fit].apply(channels),
                          yerr=ex["errors_kev"], fmt=marker, color=color, ms=5,
                          capsize=3, linewidth=1.2, label=label)
    ax_resid.set_xlabel("Channel")
    ax_resid.set_ylabel("Residual (keV)")
    ymin, ymax = ax_resid.get_ylim()
    ax_resid.set_ylim(ymin, ymax + 0.25 * (ymax - ymin))
    ax_resid.legend(loc="upper center", fontsize=8, ncol=2)

    fig.align_ylabels()
    fig.tight_layout()
    return _figure_to_png_bytes(fig)


def _matrix_example():
    """A synthetic γγ matrix [y][x] and the cut of it the figure shows.

    Built from what one detector does with one gamma ray: a full-energy
    peak, or a Compton continuum below its edge. A cascade (E1, E2) is
    then the product of the two detectors' responses, either way round,
    which by itself gives the spots at (E1, E2) and (E2, E1) and the
    ridges through them. E3 is in coincidence with a gamma ray above the
    range, of which only the Compton continuum shows, so that continuum
    lies under E1 and E3 shows up in E1's gate until the background region
    takes it out. On top: chance pairs of a continuum falling with energy.
    """
    from matrix_cut import compute_cut, compute_projection

    size, kev_per_channel, sigma = 200, 8.0, 2.2
    e1, e2, e3 = 85, 145, 115
    ch = np.arange(size, dtype=float)

    def compton(channel):
        ratio = 2.0 * channel * kev_per_channel / 511.0
        edge = channel * ratio / (1.0 + ratio)
        shape = 1.0 / (1.0 + np.exp((ch - edge) / 2.0))
        return shape / shape.sum()

    def response(channel):
        peak = np.exp(-0.5 * ((ch - channel) / sigma) ** 2)
        return 0.35 * peak / peak.sum() + 0.65 * compton(channel)

    r1, r2, r3 = (response(c) for c in (e1, e2, e3))
    above_range = compton(300)
    falling = np.exp(-ch / 60.0)
    falling /= falling.sum()

    expected = 3.0e4 * (np.outer(r1, r2) + np.outer(r2, r1))
    expected += 4.0e4 * (np.outer(r3, above_range) + np.outer(above_range, r3))
    expected += 6.0e4 * np.outer(falling, falling)
    matrix = np.random.default_rng(1).poisson(expected).astype(float)

    gate, background = (e1 - 5, e1 + 5), (e1 + 9, e1 + 19)
    return {"matrix": matrix, "e1": e1, "e2": e2, "e3": e3,
            "gate": gate, "background": background,
            "projection": compute_projection(matrix, "x"),
            "gated": compute_cut(matrix, "x", gate, []),
            "net": compute_cut(matrix, "x", gate, [background])}


def matrix_projection_cut_figure():
    """A coincidence matrix with a cascade's two spots and their ridges, the
    X projection with a gate (orange) and a background band (purple), and
    the gated spectrum, in which the coincident line stands alone -- the
    reference figure for the "2D matrices, projections, and cuts" section.
    Same region colors as anatomy_of_a_fit_figure's R/B marks
    (_REGION_FIT_COLOR / _REGION_BG_COLOR), reused here for the analogous
    cut/background concept."""
    from matplotlib.colors import LogNorm

    ex = _matrix_example()
    e1, e2, e3 = ex["e1"], ex["e2"], ex["e3"]
    matrix = ex["matrix"]
    channels = np.arange(matrix.shape[0])

    fig = Figure(figsize=(8.2, 5.0), dpi=110)
    grid = fig.add_gridspec(2, 2, width_ratios=(1.15, 1))
    ax_matrix = fig.add_subplot(grid[:, 0])
    ax_proj = fig.add_subplot(grid[0, 1])
    ax_gated = fig.add_subplot(grid[1, 1])

    ax_matrix.imshow(np.maximum(matrix, 0.5), origin="lower", cmap="viridis",
                     norm=LogNorm(0.5, matrix.max()), aspect="equal",
                     interpolation="nearest")
    for (lo, hi), color in ((ex["gate"], _REGION_FIT_COLOR),
                            (ex["background"], "#d9b3ff")):
        for edge in (lo - 0.5, hi + 0.5):
            ax_matrix.axvline(edge, color=color, linewidth=1.3)
    for x, y, label, dx in ((e1, e2, "(E1, E2)", 38), (e2, e1, "(E2, E1)", 12)):
        ax_matrix.annotate(label, xy=(x + 3, y + 3), xytext=(x + dx, y + 16),
                           color="white", fontsize=9,
                           arrowprops=dict(arrowstyle="-", color="white", lw=0.8))
    ax_matrix.text(e3 + 6, matrix.shape[0] - 5, "E3: ridges only", color="white",
                   fontsize=9, ha="left", va="top")
    ax_matrix.set_xlabel("X channel")
    ax_matrix.set_ylabel("Y channel")
    ax_matrix.set_title("Matrix (log color scale)", fontsize=10)

    def name_lines(ax, spectrum, lines):
        for at, label in lines:
            top = spectrum[at - 3:at + 4].max()
            ax.annotate(label, xy=(at, top), xytext=(0, 3),
                        textcoords="offset points", ha="center", fontsize=8)

    ax_proj.axvspan(ex["gate"][0] - 0.5, ex["gate"][1] + 0.5,
                    color=_REGION_FIT_COLOR, alpha=0.35, lw=0)
    ax_proj.axvspan(ex["background"][0] - 0.5, ex["background"][1] + 0.5,
                    color=_REGION_BG_COLOR, alpha=0.25, lw=0)
    ax_proj.step(channels, ex["projection"], where="mid", color=_DATA_COLOR, linewidth=1.0)
    name_lines(ax_proj, ex["projection"], ((e1, "E1"), (e2, "E2"), (e3, "E3")))
    ax_proj.set_ylim(0, 1.15 * ex["projection"].max())
    ax_proj.set_xlabel("X channel")
    ax_proj.set_ylabel("Counts")
    ax_proj.set_title("X projection: every line", fontsize=10)

    ax_gated.axhline(0, color="gray", linewidth=0.8)
    ax_gated.step(channels, ex["gated"], where="mid", color="0.65", linewidth=1.0,
                  label="gate on E1 alone")
    ax_gated.step(channels, ex["net"], where="mid", color=_DATA_COLOR, linewidth=1.2,
                  label="minus background")
    name_lines(ax_gated, ex["gated"], ((e2, "E2"), (e3, "E3")))
    ax_gated.set_ylim(top=1.15 * ex["gated"].max())
    ax_gated.set_xlabel("Y channel")
    ax_gated.set_ylabel("Counts")
    ax_gated.set_title("Gated spectrum: E1's partner, E2", fontsize=10)
    ax_gated.legend(loc="upper left", fontsize=8)

    fig.text(0.5, 0.012,
             "orange = cut region (the gate on E1)     purple = background region",
             ha="center", va="bottom", fontsize=8)
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    return _figure_to_png_bytes(fig)


# --- list-mode sorting and Align (7.4.3) -------------------------------
#
# The modules whose arithmetic these show are imported inside the functions:
# gain_match and spectrum_align's search reach scipy, and main_window imports
# this module at start-up (tests/test_startup_imports.py).


def _time_window_example():
    """A Δt spectrum on 10 ns ticks over +-2 us, with the windows step 4
    places by default on it and their weight."""
    from listmode_sort import dt_histogram, window_mask, window_weight
    from time_window_dialog import default_windows

    granularity_ps, max_dt_ps = 10_000, 2_000_000
    rng = np.random.default_rng(5)
    k = max_dt_ps // granularity_ps
    true_dt = rng.normal(0.0, 5_000.0, 6000)
    random_dt = rng.integers(-k, k + 1, 25 * (2 * k + 1)) * granularity_ps
    dt = np.concatenate([np.rint(true_dt / granularity_ps).astype(np.int64)
                         * granularity_ps, random_dt])
    centres, counts = dt_histogram(dt, granularity_ps, max_dt_ps)
    prompt, randoms = default_windows(centres, counts, granularity_ps, max_dt_ps)
    w, n_prompt, n_random = window_weight(prompt, randoms, granularity_ps, max_dt_ps)
    return {"granularity_ps": granularity_ps, "max_dt_ps": max_dt_ps,
            "centres": centres, "counts": counts, "prompt": prompt,
            "randoms": randoms, "w": w, "n_prompt": n_prompt, "n_random": n_random,
            "prompt_pairs": int(window_mask(dt, [prompt], granularity_ps).sum()),
            "random_pairs": int(window_mask(dt, randoms, granularity_ps).sum())}


def time_windows_figure():
    """The Δt spectrum with the default prompt and random windows, over the
    whole pairing range and around the prompt peak, and the weight w."""
    ex = _time_window_example()
    half = ex["granularity_ps"] / 2
    ns = 1e-3
    level = ex["random_pairs"] / ex["n_random"]

    fig = Figure(figsize=(8.2, 4.6), dpi=110)
    grid = fig.add_gridspec(1, 2, width_ratios=(1.7, 1))
    ax_all = fig.add_subplot(grid[0])
    ax_zoom = fig.add_subplot(grid[1], sharey=ax_all)
    for ax in (ax_all, ax_zoom):
        lo, hi = ex["prompt"]
        ax.axvspan((lo - half) * ns, (hi + half) * ns, color=_FIT_COLOR, alpha=0.25,
                   lw=0, label=f"prompt window: {ex['n_prompt']} bins")
        for i, (lo, hi) in enumerate(ex["randoms"]):
            ax.axvspan((lo - half) * ns, (hi + half) * ns, color=_DATA_COLOR,
                       alpha=0.18, lw=0, label=None if i else
                       f"random windows: {ex['n_random']} bins together")
        ax.step(ex["centres"] * ns, ex["counts"], where="mid", color="0.25",
                linewidth=0.9 if ax is ax_all else 1.4)
        ax.axhline(level, color=_REGION_FIT_COLOR, linestyle="--", linewidth=1.6,
                   label="random level, from the random windows")
        ax.set_xlabel("Δt = t(CH1) - t(CH0) (ns)")
    ax_all.set_yscale("log")
    ax_all.set_ylim(5, 3e4)
    ax_all.set_xlim(-2050, 2050)
    ax_all.set_xticks((-2000, -1000, -500, 0, 500, 1000, 2000))
    ax_all.set_ylabel("Pairs per 10 ns bin")
    ax_all.set_title("The whole pairing range", fontsize=10)
    ax_zoom.set_xlim(-65, 65)
    ax_zoom.tick_params(labelleft=False)
    ax_zoom.set_title("Around the prompt peak", fontsize=10)

    # Below the panels, clear of the window bands.
    handles, labels = ax_all.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8,
               title_fontsize=9, frameon=False,
               title=f"w = {ex['n_prompt']} / {ex['n_random']} = {ex['w']:.4f}")
    ax_zoom.text(0.5, 0.965,
                 f"prompt window P: {ex['prompt_pairs']:,} pairs\n"
                 f"random part w·R: {ex['w'] * ex['random_pairs']:.0f} pairs",
                 transform=ax_zoom.transAxes, ha="center", va="top", fontsize=8)
    fig.tight_layout(rect=(0, 0.11, 1, 1))
    return _figure_to_png_bytes(fig)


def _gain_match_example():
    """Two LaBr3 detectors' singles of a calibration source and the map
    gain_match.fit_gain puts through their line pairs. The pairs are drawn
    with the centroid errors the fit is told, instead of fitting sixteen
    peaks each time the page is built."""
    from gain_match import DEFAULT_NCHAN, GainPair, fit_gain
    from gain_match_dialog import pair_range

    rng = np.random.default_rng(12)
    nchan = DEFAULT_NCHAN
    ch1_lines = np.array([1150.0, 2280.0, 3190.0, 4080.0, 7050.0, 8700.0, 10000.0])
    areas = np.array([9.0, 4.0, 10.0, 2.5, 5.0, 4.5, 4.0]) * 2.0e4

    def true_map(c):
        return -90.0 + 1.10 * c + 5.0e-6 * c * c

    ch0_lines = true_map(ch1_lines)
    fwhm0 = 0.031 * np.sqrt(7000.0 * ch0_lines)
    fwhm1 = fwhm0 / 1.10
    err0 = err1 = np.array([1.2, 1.8, 1.5, 3.0, 2.8, 3.2, 3.6])
    pairs = [GainPair(ch1=float(c1), ch1_err=float(s1), ch0=float(c0), ch0_err=float(s0),
                      fwhm1=float(w1), fwhm0=float(w0))
             for c1, s1, c0, s0, w1, w0 in zip(
                 ch1_lines + rng.normal(0.0, err1), err1,
                 ch0_lines + rng.normal(0.0, err0), err0, fwhm1, fwhm0)]
    gain = fit_gain(pairs, order=2, nchan=nchan)

    channel = np.arange(nchan, dtype=float)

    def singles(lines, widths, scale):
        expected = scale * 60.0 * np.exp(-channel / 3500.0)
        for at, width, area in zip(lines, widths, areas):
            s = width / FWHM_FACTOR
            expected += (scale * area / (s * np.sqrt(2 * np.pi))
                         * np.exp(-0.5 * ((channel - at) / s) ** 2))
        return rng.poisson(expected)

    ch0 = singles(ch0_lines, fwhm0, 1.0)
    ch1 = singles(ch1_lines, fwhm1, 0.8)
    return {"pairs": pairs, "gain": gain, "linear": fit_gain(pairs, order=1, nchan=nchan),
            "covered": pair_range(pairs), "nchan": nchan, "ch0": ch0, "ch1": ch1,
            "ch1_mapped": gain.map_histogram(ch1)[0]}


def gain_match_figure():
    """CH0 with CH1 laid over it before and after the gain match, the pairs'
    residuals, and the map over the whole ADC range with the extrapolated
    part shaded -- the panels of step 3."""
    ex = _gain_match_example()
    gain, linear, pairs, nchan = ex["gain"], ex["linear"], ex["pairs"], ex["nchan"]
    lo, hi = ex["covered"]
    x = np.arange(nchan, dtype=float)

    fig = Figure(figsize=(8.2, 6.4), dpi=110)
    # Fixed margins rather than tight_layout, which spaces every row alike:
    # the two singles panels belong together.
    singles = fig.add_gridspec(2, 1, left=0.1, right=0.98, top=0.955, bottom=0.53,
                               hspace=0.08)
    fit = fig.add_gridspec(1, 2, left=0.1, right=0.98, top=0.42, bottom=0.08,
                           wspace=0.26)
    ax_raw = fig.add_subplot(singles[0])
    ax_over = fig.add_subplot(singles[1], sharex=ax_raw, sharey=ax_raw)
    ax_map = fig.add_subplot(fit[0])
    ax_res = fig.add_subplot(fit[1])

    bins = 16
    centres = x.reshape(-1, bins).mean(axis=1)

    def draw(ax, counts, color, label):
        ax.plot(centres, counts.reshape(-1, bins).sum(axis=1), color=color,
                linewidth=1.1, label=label)

    draw(ax_raw, ex["ch0"], _DATA_COLOR, "CH0")
    draw(ax_raw, ex["ch1"], _REGION_FIT_COLOR, "CH1, own channels")
    draw(ax_over, ex["ch0"], _DATA_COLOR, "CH0")
    draw(ax_over, ex["ch1_mapped"], _REGION_FIT_COLOR, "CH1, gain-matched")
    ax_raw.set_yscale("log")
    ax_raw.set_xlim(0, 13000)
    ax_raw.set_ylim(20, None)
    ax_raw.set_title("Singles before and after the gain match", fontsize=10)
    ax_raw.tick_params(labelbottom=False)
    ax_over.set_xlabel("Channel (lower panel: CH0's scale)")
    for ax in (ax_raw, ax_over):
        ax.set_ylabel("Counts")
        ax.legend(loc="upper right", fontsize=8, ncol=2)

    inside = (x >= lo) & (x <= hi)
    ax_map.plot(x[inside], gain.map(x[inside]), color=_DATA_COLOR, linewidth=1.8,
                label="order 2, pair range")
    for part in (x < lo, x > hi):
        ax_map.plot(x[part], gain.map(x[part]), "--", color=_DATA_COLOR, linewidth=1.2)
    ax_map.axvspan(0, lo, color="gray", alpha=0.2, lw=0)
    ax_map.axvspan(hi, nchan - 1, color="gray", alpha=0.2, lw=0, label="extrapolated")
    ax_map.plot(x, linear.map(x), ":", color=_FIT_COLOR, linewidth=1.5,
                label="order 1, same pairs")
    ax_map.plot([p.ch1 for p in pairs], [p.ch0 for p in pairs], "o", ms=5,
                color=_BG_COLOR, label="pairs")
    ax_map.set_xlim(0, nchan - 1)
    ax_map.set_xticks(range(0, nchan, 4000))
    ax_map.set_xlabel("CH1 channel")
    ax_map.set_ylabel("CH0 channel")
    ax_map.set_title("The map ch0 = P(ch1)", fontsize=10)
    ax_map.legend(loc="upper left", fontsize=8)
    apart = abs(float(gain.map(x[-1]) - linear.map(x[-1])))
    ax_map.annotate(f"orders 1 and 2\n{round(apart, -1):.0f} ch apart", xy=(x[-1], gain.map(x[-1])),
                    xytext=(0.965, 0.22), textcoords="axes fraction", ha="right",
                    va="center", fontsize=8,
                    arrowprops=dict(arrowstyle="->", color="0.3", lw=0.8))

    ax_res.axhline(0, color="gray", linewidth=0.8)
    ax_res.errorbar([p.ch1 for p in pairs], gain.residuals,
                    yerr=[p.ch0_err for p in pairs], fmt="o", ms=5, capsize=3,
                    color=_BG_COLOR)
    ax_res.set_xlabel("CH1 channel")
    ax_res.set_ylabel("ch0 - P(ch1) (channels)")
    ax_res.set_title("Residuals (bars: CH0's error only)", fontsize=10)

    fig.align_ylabels([ax_raw, ax_over, ax_map])
    return _figure_to_png_bytes(fig)


def _align_example():
    """Two runs of one detector, the second with its gain 3% low, and the
    second after Align on the marked line: the line fitted in both
    (spectrum_align.find_line), g = p_ref / p, and the stretch."""
    from spectrum_align import find_line, gain_factor, stretch

    rng = np.random.default_rng(7)
    channel = np.arange(1000, dtype=float)
    lines, sigma, drift = (500.0, 640.0), 4.0, 0.97

    def run(gain, scale):
        expected = scale * 60.0 * np.exp(-channel / 700.0)
        for at, height in zip(lines, (900.0, 600.0)):
            expected += scale * height * np.exp(
                -0.5 * ((channel - gain * at) / (gain * sigma)) ** 2)
        return rng.poisson(expected).astype(float)

    reference, drifted = run(1.0, 1.0), run(drift, 0.7)
    p_ref = find_line(reference, None, lines[0]).centroid
    p = find_line(drifted, None, p_ref).centroid
    g = gain_factor(p_ref, p)
    aligned, variance, _lost = stretch(drifted, None, None, g)
    return {"lines": lines, "reference": reference, "drifted": drifted,
            "aligned": aligned, "aligned_variance": variance,
            "p_ref": p_ref, "p": p, "g": g}


def _align_regions_example():
    """Two runs of one detector, the second with its gain 3% low and its
    zero 30 channels up, aligned two ways as the app does it: on region 1
    alone (the stretch, g = p_ref / p) and on both regions (the weighted
    straight line x' = a + b*x of spectrum_align.linear_map, re-binned by
    affine_rebin). Each region is the same channels in both runs and the
    line is fitted over it (find_line with fit_region), as in
    MainWindow._align_to_regions."""
    from spectrum_align import affine_rebin, find_line, gain_factor, linear_map, stretch

    rng = np.random.default_rng(11)
    channel = np.arange(1000, dtype=float)
    lines, sigma, gain, offset = (300.0, 700.0), 6.0, 0.97, 30.0
    regions = tuple((at - 40.0, at + 40.0) for at in lines)

    def run(scale, gain, offset):
        expected = scale * 60.0 * np.exp(-channel / 700.0)
        for at, height in zip(lines, (900.0, 600.0)):
            expected += scale * height * np.exp(
                -0.5 * ((channel - (offset + gain * at)) / (gain * sigma)) ** 2)
        return rng.poisson(expected).astype(float)

    def fitted(counts, region):
        return find_line(counts, None, 0.5 * (region[0] + region[1]), region,
                         fit_region=True)

    reference, drifted = run(1.0, 1.0, 0.0), run(0.7, gain, offset)
    ref = [fitted(reference, region) for region in regions]
    found = [fitted(drifted, region) for region in regions]
    p_ref = [line.centroid for line in ref]
    p = [line.centroid for line in found]
    g = gain_factor(p_ref[0], p[0])
    stretched, stretched_variance, _lost = stretch(drifted, None, None, g)
    m = linear_map(p_ref, [line.centroid_err for line in ref],
                   p, [line.centroid_err for line in found])
    mapped, mapped_variance, _lost = affine_rebin(drifted, None, None, m.a, m.b)
    return {"lines": lines, "regions": regions, "reference": reference,
            "drifted": drifted, "p_ref": p_ref, "p": p, "g": g,
            "stretched": stretched, "stretched_variance": stretched_variance,
            "map": m, "mapped": mapped, "mapped_variance": mapped_variance}


def align_figure():
    """Two drifted spectra before and after Align Spectra to Peak: on top a
    gain drift aligned on one line; below a gain and offset drift, aligned
    on one region and on two."""
    ex = _align_example()
    two = _align_regions_example()
    fig = Figure(figsize=(8.2, 7.4), dpi=110)
    # Two panels above, three below: six columns, two or three each.
    grid = fig.add_gridspec(2, 6)
    ax_before = fig.add_subplot(grid[0, 0:3])
    ax_after = fig.add_subplot(grid[0, 3:6], sharex=ax_before, sharey=ax_before)
    for ax, other, title in (
            (ax_before, ex["drifted"], "Before"),
            (ax_after, ex["aligned"], f"After: run 2 stretched by g = {ex['g']:.3f}")):
        ax.axvline(ex["p_ref"], color="black", linestyle=":", linewidth=1.0,
                   label="marked line, active spectrum")
        ax.step(np.arange(ex["reference"].size), ex["reference"], where="mid",
                color=_DATA_COLOR, linewidth=1.2, label="run 1 (active)")
        ax.step(np.arange(other.size), other, where="mid", color=_REGION_FIT_COLOR,
                linewidth=1.2, label="run 2")
        ax.set_xlabel("Channel")
        ax.set_title(title, fontsize=10)
    ax_before.set_xlim(440, 690)
    ax_before.set_ylim(0, 1.35 * ex["reference"][440:690].max())
    ax_before.set_ylabel("Counts")
    ax_after.tick_params(labelleft=False)
    ax_before.legend(loc="upper right", fontsize=8)

    m = two["map"]
    ax_drift = fig.add_subplot(grid[1, 0:2])
    ax_one = fig.add_subplot(grid[1, 2:4], sharex=ax_drift, sharey=ax_drift)
    ax_two = fig.add_subplot(grid[1, 4:6], sharex=ax_drift, sharey=ax_drift)
    for ax, other, title in (
            (ax_drift, two["drifted"], "Before (gain and offset)"),
            (ax_one, two["stretched"], f"Region 1 only: g = {two['g']:.3f}"),
            (ax_two, two["mapped"],
             f"Regions 1, 2: x' = {m.a:.1f} + {m.b:.4f}·x")):
        for n, (lo, hi) in enumerate(two["regions"], start=1):
            ax.axvspan(lo, hi, color="0.85", zorder=0)
            # Left of the band's middle, off the dotted line at its line.
            ax.text(lo + 0.25 * (hi - lo), 1.0, str(n), ha="center", va="top",
                    fontweight="bold", transform=ax.get_xaxis_transform())
        for at in two["p_ref"]:
            ax.axvline(at, color="black", linestyle=":", linewidth=1.0)
        ax.step(np.arange(two["reference"].size), two["reference"], where="mid",
                color=_DATA_COLOR, linewidth=1.0, label="run 1 (active)")
        ax.step(np.arange(other.size), other, where="mid", color=_REGION_FIT_COLOR,
                linewidth=1.0, label="run 3")
        ax.set_xlabel("Channel")
        ax.set_title(title, fontsize=9)
    ax_drift.set_xlim(240, 760)
    ax_drift.set_ylim(0, 1.3 * two["reference"][240:760].max())
    ax_drift.set_ylabel("Counts")
    for ax in (ax_one, ax_two):
        ax.tick_params(labelleft=False)
    ax_drift.legend(loc="upper center", fontsize=7)
    fig.tight_layout()
    return _figure_to_png_bytes(fig)


# --- efficiency calibration -------------------------------------------
#
# Real numbers, computed once rather than at help-build time. They come
# from fitting tests/fixtures/caleneff/226Ra_En_Area.txt -- 23 Ra-226
# lines, 186.2 to 2447.8 keV -- and running the full 10,000-draw Monte
# Carlo over it. Refitting here instead would be honest too and cost about
# 0.9 s every time the Knowledge Database is opened, against 1.38 s for
# the seven figures that were already there. The curves below are drawn by
# evaluating efficiency.f_krf and f_radware_5p on these parameters, so the
# shapes are the app's own, not a sketch of them.
#
# The fixture is not shipped with the application, which is the other
# reason these are values and not a file read.
_EFF_E = (186.18, 241.92, 295.22, 351.99, 609.31, 665.45, 768.36, 806.17,
          839.2, 934.06, 1120.3, 1155.2, 1238.1, 1281, 1377.7, 1509.2,
          1583.2, 1729.6, 1764.5, 1847.4, 2118.6, 2204.2, 2447.8)
_EFF_Y = (0.98505, 0.90048, 0.78314, 0.69416, 0.4772, 0.51516, 0.41979,
          0.42508, 0.38343, 0.36337, 0.30712, 0.30852, 0.27882, 0.28185,
          0.28231, 0.24189, 0.26205, 0.21633, 0.21925, 0.2129, 0.1913,
          0.19163, 0.17165)
_EFF_DY = (0.015205, 0.016887, 0.010867, 0.0069168, 0.00023863, 0.01077,
           0.0078908, 0.010245, 0.0088543, 0.0072234, 0.0038482, 0.0059169,
           0.0046294, 0.0052519, 0.0052159, 0.0045652, 0.0050075, 0.0039573,
           0.002575, 0.0041746, 0.003811, 0.0035953, 0.0031401)
_EFF_KRF = (0.62743716, 784436.54, -0.00072588672, -146.70689)
#: Radware parameters and the scale they were fitted at. They describe
#: eff*_EFF_RW_SCALE, exactly as EfficiencyFit.rw_params does, so the curve
#: is f_radware_5p(E, *_EFF_RW) / _EFF_RW_SCALE -- see
#: efficiency.RW_SCALE_TARGETS. Dividing is not optional: without it the
#: curve is out by a factor of 600.
_EFF_RW = (-4.9085424, 9.6394293, -0.028632029, -0.71935966, -0.024243189)
_EFF_RW_SCALE = 0.0016358426
_EFF_NORM = 0.00056591026
_EFF_GRID = (120, 129.08, 138.85, 149.36, 160.67, 172.83, 185.91, 199.99,
             215.12, 231.41, 248.92, 267.76, 288.03, 309.83, 333.29, 358.51,
             385.65, 414.84, 446.24, 480.02, 516.35, 555.44, 597.48, 642.7,
             691.35, 743.68, 799.97, 860.52, 925.66, 995.72, 1071.1, 1152.2,
             1239.4, 1333.2, 1434.1, 1542.7, 1659.4, 1785, 1920.1, 2065.5,
             2221.8, 2390, 2570.9, 2765.5, 2974.8, 3200)
_EFF_LO = (0.94961, 0.96354, 0.97129, 0.97246, 0.96812, 0.95844, 0.94412,
           0.9259, 0.90376, 0.87868, 0.85128, 0.82165, 0.79062, 0.75851,
           0.72579, 0.69302, 0.66048, 0.62846, 0.59723, 0.56699, 0.53791,
           0.51015, 0.48362, 0.45798, 0.43336, 0.4101, 0.38828, 0.36788,
           0.34882, 0.33105, 0.31439, 0.29882, 0.28423, 0.27041, 0.25719,
           0.24449, 0.23205, 0.21961, 0.20688, 0.19368, 0.18009, 0.16615,
           0.15207, 0.13785, 0.12368, 0.10966)
_EFF_HI = (1.0767, 1.0789, 1.0747, 1.065, 1.05, 1.0301, 1.0063, 0.97915,
           0.9489, 0.91679, 0.88295, 0.84803, 0.81246, 0.77643, 0.74062,
           0.7052, 0.67044, 0.63649, 0.60366, 0.57189, 0.54146, 0.51237,
           0.48489, 0.45946, 0.43594, 0.41393, 0.39331, 0.37399, 0.35581,
           0.33875, 0.32265, 0.30734, 0.29268, 0.27859, 0.26491, 0.25146,
           0.23832, 0.22544, 0.21296, 0.20083, 0.18913, 0.1774, 0.16563,
           0.15368, 0.14165, 0.12949)


def efficiency_models_figure():
    """KRF and Radware fitted to the same 23 Ra-226 points, with the
    residuals underneath.

    The point of drawing both is that they were derived independently, so
    where they lie on top of each other the data have determined the curve
    and where they separate they have not. On this source they agree
    closely across the measured range and part company outside it, which is
    exactly the region a user is most tempted to read off.
    """
    from efficiency import f_krf, f_radware_5p

    E = np.array(_EFF_E)
    y = np.array(_EFF_Y)
    dy = np.array(_EFF_DY)
    grid = np.geomspace(120.0, 3200.0, 400)
    krf = f_krf(grid, *_EFF_KRF) * _EFF_NORM
    rw = f_radware_5p(grid, *_EFF_RW) / _EFF_RW_SCALE * _EFF_NORM

    fig = Figure(figsize=(7.5, 5.4), dpi=110)
    ax = fig.add_subplot(211)
    ax_res = fig.add_subplot(212, sharex=ax)

    ax.axvspan(E.min(), E.max(), color="0.92", zorder=0)
    ax.errorbar(E, y, yerr=dy, fmt="o", ms=4, color="black",
                ecolor="0.4", capsize=2, zorder=3, label="Measured points")
    ax.plot(grid, krf, color=_DATA_COLOR, label="KRF (4 parameters)")
    ax.plot(grid, rw, color=_FIT_COLOR, linestyle="--",
            label="Radware (5 free)")
    ax.set_xscale("log")
    ax.set_ylabel("Relative efficiency")
    ax.set_title("Two models, one set of points (shaded = measured range)")
    ax.legend(loc="upper right", fontsize=8)

    ax_res.axvspan(E.min(), E.max(), color="0.92", zorder=0)
    ax_res.axhline(0.0, color="gray", linewidth=0.8)
    ax_res.plot(grid, 100.0 * (rw - krf) / krf, color=_REGION_FIT_COLOR)
    ax_res.set_xscale("log")
    ax_res.set_xlabel("Energy (keV)")
    ax_res.set_ylabel("Radware - KRF (%)")
    ax_res.set_title("Disagreement between the models", fontsize=9)

    fig.tight_layout()
    return _figure_to_png_bytes(fig)


def efficiency_band_figure():
    """The 1-sigma band from the 10,000-draw Monte Carlo, on the same fit.

    Drawn to show the one thing a band is for: it is narrow where the
    points constrain the curve and flares where they do not. Here it is
    about a tenth of a percent in the middle of the measured range and
    several percent just outside either end -- the extrapolation looks like
    a perfectly ordinary curve, and the band is what says it is not.
    """
    E = np.array(_EFF_E)
    grid = np.array(_EFF_GRID)
    lo = np.array(_EFF_LO)
    hi = np.array(_EFF_HI)
    centre = 0.5 * (lo + hi)

    fig = Figure(figsize=(7.5, 5.4), dpi=110)
    ax = fig.add_subplot(211)
    ax_w = fig.add_subplot(212, sharex=ax)

    ax.fill_between(grid, lo, hi, color=_DATA_COLOR, alpha=0.25,
                    label="1-sigma band")
    ax.plot(grid, centre, color=_DATA_COLOR, label="Monte Carlo mean")
    ax.errorbar(E, np.array(_EFF_Y), yerr=np.array(_EFF_DY), fmt="o", ms=4,
                color="black", ecolor="0.4", capsize=2, zorder=3,
                label="Measured points")
    for edge in (E.min(), E.max()):
        ax.axvline(edge, color=_FIT_COLOR, linestyle=":", linewidth=1.0)
    ax.set_xscale("log")
    ax.set_ylabel("Relative efficiency")
    ax.set_title("Uncertainty band (dotted = lowest and highest line)")
    ax.legend(loc="upper right", fontsize=8)

    half = 100.0 * (hi - lo) / 2.0 / np.abs(centre)
    ax_w.plot(grid, half, color=_REGION_BG_COLOR)
    for edge in (E.min(), E.max()):
        ax_w.axvline(edge, color=_FIT_COLOR, linestyle=":", linewidth=1.0)
    ax_w.set_xscale("log")
    ax_w.set_yscale("log")
    ax_w.set_xlabel("Energy (keV)")
    ax_w.set_ylabel("Band half-width (%)")
    ax_w.set_title("Same band, as a percentage of the curve", fontsize=9)

    fig.tight_layout()
    return _figure_to_png_bytes(fig)


# The 138La decay (DDEP, as in the Knowledge Database section) and the
# 227Ac-chain alphas; the detector numbers are round, illustrative values.
_LA138_EC_FRACTION = 0.652
_LA138_EC_GAMMA = 1435.8
_LA138_BETA_GAMMA = 788.7
_LA138_BETA_Q = 258.0
_BA_K_BINDING = 37.4
_BA_L_RELAXATION = 5.6


def _labr_fwhm(energy):
    """About 3 % at 662 keV, 2 % at 1.4 MeV, 6 keV at 35 keV."""
    return np.sqrt(16.0 + 0.58 * np.asarray(energy, dtype=float))


def _beta_minus_energies(rng, n, q):
    """Kinetic energies of a unique second-forbidden beta-minus spectrum
    (138La -> 138Ce, Z = 58) by rejection; the Fermi function is the
    non-relativistic one, enough for a picture."""
    me = 511.0
    alpha_z = 58 / 137.036
    out = np.empty(0)
    grid = np.linspace(0.5, q - 0.5, 2000)

    def weight(t):
        w = (t + me) / me
        p = np.sqrt(w * w - 1.0)
        qnu = (q - t) / me
        eta = alpha_z * w / p
        fermi = 2 * np.pi * eta / (1.0 - np.exp(-2 * np.pi * eta))
        shape = p ** 4 + 10.0 / 3.0 * p * p * qnu * qnu + qnu ** 4
        return fermi * p * w * qnu * qnu * shape

    top = 1.05 * weight(grid).max()
    while out.size < n:
        t = rng.uniform(0.0, q, 2 * n)
        keep = rng.uniform(0.0, top, t.size) < weight(t)
        out = np.concatenate([out, t[keep]])
    return out[:n]


def _compton_deposits(rng, n, e_gamma):
    """Energy left by a gamma ray that is scattered and then leaves: one
    Klein-Nishina scatter for most, the rest scattered more than once,
    spread between the Compton edge and the full energy."""
    k = e_gamma / 511.0
    out = np.empty(0)
    while out.size < n:
        c = rng.uniform(-1.0, 1.0, 2 * n)
        ratio = 1.0 / (1.0 + k * (1.0 - c))
        kn = ratio * ratio * (ratio + 1.0 / ratio - (1.0 - c * c)) / 2.0
        keep = rng.uniform(0.0, 1.0, c.size) < kn
        out = np.concatenate([out, e_gamma * (1.0 - ratio[keep])])
    out = out[:n]
    edge = e_gamma * 2 * k / (1 + 2 * k)
    multiple = rng.uniform(0.0, 1.0, n) < 0.3
    out[multiple] = rng.uniform(edge, 0.97 * e_gamma, int(multiple.sum()))
    return out


def _gamma_fate(rng, n, full, partial):
    """0 = escapes, 1 = scattered and escapes, 2 = absorbed."""
    u = rng.uniform(0.0, 1.0, n)
    return np.where(u < full, 2, np.where(u < full + partial, 1, 0))


def _labr_self_activity_example():
    """A simulated background spectrum of a 3"x3" LaBr3:Ce crystal: the
    138La electron capture and beta-minus branches, the 227Ac-chain alphas
    and the 40K line from outside, histogrammed on 4 keV bins with the
    crystal's resolution. Each component is kept apart for the figure."""
    rng = np.random.default_rng(138)
    n_la = 1_200_000
    edges = np.arange(0.0, 2804.0, 4.0)

    def smear(energies, fwhm_scale=1.0):
        e = np.asarray(energies, dtype=float)
        e = e[e > 0.0]
        sigma = fwhm_scale * _labr_fwhm(e) / FWHM_FACTOR
        e = e + rng.normal(0.0, 1.0, e.size) * sigma
        e = e[e > 15.0]                            # the threshold
        return np.histogram(e, edges)[0].astype(float)

    # Electron capture: the relaxation (K: 37.4 keV, of which a K X-ray can
    # escape; L: about 5.6 keV) plus whatever the 1435.8 keV gamma ray leaves.
    n_ec = rng.binomial(n_la, _LA138_EC_FRACTION)
    k_capture = rng.uniform(0.0, 1.0, n_ec) < 0.77
    relax = np.where(k_capture, _BA_K_BINDING, _BA_L_RELAXATION)
    x_escape = k_capture & (rng.uniform(0.0, 1.0, n_ec) < 0.04)
    relax[x_escape] -= 32.1
    relax *= 0.95                                  # less light per keV
    fate = _gamma_fate(rng, n_ec, full=0.30, partial=0.40)
    gamma = np.zeros(n_ec)
    gamma[fate == 2] = _LA138_EC_GAMMA
    gamma[fate == 1] = _compton_deposits(rng, int((fate == 1).sum()), _LA138_EC_GAMMA)
    ec = smear(relax + gamma)

    # Beta minus: the beta is always absorbed, the 788.7 keV gamma ray not.
    n_beta = n_la - n_ec
    beta = _beta_minus_energies(rng, n_beta, _LA138_BETA_Q)
    fate = _gamma_fate(rng, n_beta, full=0.40, partial=0.38)
    gamma = np.zeros(n_beta)
    gamma[fate == 2] = _LA138_BETA_GAMMA
    gamma[fate == 1] = _compton_deposits(rng, int((fate == 1).sum()), _LA138_BETA_GAMMA)
    beta_branch = smear(beta + gamma)

    # 227Ac chain: alpha energies (MeV) of 223Ra, 227Th, 211Bi, 219Rn, 215Po,
    # seen at about a third of their energy on the gamma scale (quenching).
    alphas = np.array([5.72, 6.04, 6.62, 6.82, 7.39]) * 1000.0 * 0.32
    alpha = smear(np.repeat(alphas, int(0.0065 * n_la)), fwhm_scale=1.6)

    # 40K in the photomultiplier glass, from outside the crystal.
    n_k = int(0.05 * n_la)
    fate = _gamma_fate(rng, n_k, full=0.25, partial=0.45)
    k40 = np.concatenate([np.full(int((fate == 2).sum()), 1460.8),
                          _compton_deposits(rng, int((fate == 1).sum()), 1460.8)])
    potassium = smear(k40)

    centres = 0.5 * (edges[:-1] + edges[1:])
    total = ec + beta_branch + alpha + potassium
    return {"centres": centres, "total": total, "ec": ec, "beta": beta_branch,
            "alpha": alpha, "potassium": potassium, "bin_kev": 4.0,
            "alpha_lines": alphas}


def labr_self_activity_figure():
    """The simulated self-activity spectrum of a LaBr3:Ce crystal, total
    and components, with each structure of the Knowledge Database table
    named on it."""
    ex = _labr_self_activity_example()
    x = ex["centres"]

    fig = Figure(figsize=(8.6, 5.3), dpi=110)
    ax = fig.add_subplot(1, 1, 1)
    ax.step(x, ex["total"], where="mid", color="0.15", linewidth=1.1,
            label="Total, as the detector records it", zorder=3)
    for key, color, label in (
            ("ec", _FIT_COLOR, "$^{138}$La EC: 1435.8 keV $\\gamma$ + Ba relaxation"),
            ("beta", _DATA_COLOR, "$^{138}$La $\\beta^-$: 788.7 keV $\\gamma$ + $\\beta$"),
            ("alpha", _REGION_BG_COLOR, "$^{227}$Ac chain, $\\alpha$ (quenched)"),
            ("potassium", _BG_COLOR, "$^{40}$K, outside the crystal")):
        y = np.where(ex[key] > 0, ex[key], np.nan)
        ax.plot(x, y, color=color, linewidth=0.9, alpha=0.9, label=label,
                zorder=4 if key == "alpha" else 2,
                linestyle="--" if key == "alpha" else "-")
    ax.set_yscale("log")
    ax.set_xlim(0, 2800)
    ax.set_ylim(3, 3e5)
    ax.set_xlabel("Energy, gamma scale (keV)")
    ax.set_ylabel(f"Counts per {ex['bin_kev']:.0f} keV")

    def peak_height(energy):
        i = np.searchsorted(x, energy)
        lo, hi = max(i - 3, 0), min(i + 4, x.size)
        return ex["total"][lo:hi].max()

    notes = (
        (35.5, "35 keV:\nBa K relaxation,\n1435.8 keV $\\gamma$ escaped", (230, 1.4e5)),
        (150.0, "0–260 keV: $\\beta$ alone,\n788.7 keV $\\gamma$ escaped", (330, 1.2e4)),
        (900.0, "789–1050 keV:\n$\\beta$ + 788.7 keV $\\gamma$", (900, 6e4)),
        (1455.0, "≈1441 / 1473 keV:\n1435.8 keV $\\gamma$ + relaxation\n(+ $^{40}$K 1460.8 keV)",
         (1700, 4e4)),
        (2120.0, "1.5–2.5 MeV:\n$^{227}$Ac-chain $\\alpha$ peaks", (2250, 1.5e3)),
    )
    for at, text, where in notes:
        ax.annotate(text, xy=(at, 1.15 * peak_height(at)), xytext=where,
                    fontsize=7.5, ha="center", va="bottom",
                    arrowprops={"arrowstyle": "->", "color": "0.3", "lw": 0.8})
    ax.set_title("Self-activity of a 3″×3″ LaBr$_3$:Ce crystal (simulated)", fontsize=10)
    # Below the axes, clear of the spectrum and its notes.
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=7.5,
               frameon=False, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    return _figure_to_png_bytes(fig)
