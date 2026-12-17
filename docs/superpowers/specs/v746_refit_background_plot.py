"""Before/after plot of the automatic refit's background (7.4.6).

Fits the LaBr3 Eu-152 fixture (tests/fixtures/labr_eu152, rebinned x2 as
in tests/test_refit_labr_eu152.py) twice and draws two panels, 900-1050
keV (964 keV) and 1330-1540 keV (1408 keV):

  - the old refit (7.4.5, git 4c7eeb4): peak_search.regions windows and
    fit_peaks with its defaults (fixed straight line through the windows),
    background in red dashed and its windows red;
  - the new refit (refit_source_lines): the group's local windows blue,
    floating background blue, total fit green.

Run from the repository root:
    .venv/Scripts/python.exe docs/superpowers/specs/v746_refit_background_plot.py
"""

import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, REPO)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import auto_calibrate
import calibration as C
import peak_search
from peak_fit import channel_indices, fit_peaks
from sou_io import load_sou

FIXTURES = os.path.join(REPO, "tests", "fixtures", "labr_eu152")
EXCLUDED = (40.98, 411.34, 443.97)
PANELS = ((900.0, 1050.0, 964.05), (1330.0, 1540.0, 1408.01))
OUT = os.path.join(REPO, "docs", "superpowers", "specs", "v746-refit-background.png")


def pipeline():
    raw = np.loadtxt(os.path.join(FIXTURES, "EU_ALL_sum_CH0+CH1.txt"))
    counts = raw.reshape(-1, 2).sum(axis=1)
    lines = load_sou(os.path.join(REPO, "sources", "152Eu_LaBr.sou"))
    x = channel_indices(len(counts))
    auto = auto_calibrate.calibrate(x, counts, lines)
    pairs = [(ch, e) for ch, e in auto.pairs
             if not any(abs(e - v) < 0.3 for v in EXCLUDED)]
    cal = C.from_points([p[0] for p in pairs], [p[1] for p in pairs], True)
    outcome = auto_calibrate.refit_source_lines(x, counts, lines, cal, excluded=EXCLUDED)
    return x, counts, lines, cal, outcome


def old_fit(x, counts, lines, cal, channel):
    """The refit as it was before 7.4.6 for the found peak nearest `channel`:
    peak_search.regions windows, fit_peaks defaults, listed lines with no
    peak of their own inside the fit region pinned beside it."""
    found, _compression = auto_calibrate._search(counts, peak_search.DEFAULT_SENSITIVITY,
                                                 None, None, 1.0)
    photopeaks, _broad = peak_search.reject_broad(found)
    peak = min(photopeaks, key=lambda p: abs(p.channel - channel))
    bg_left, bg_right, fit_region, positions = peak_search.regions(peak, counts, found)
    centres = np.array([p.channel for p in photopeaks])
    widths = auto_calibrate.expected_widths(centres, [p.fwhm for p in photopeaks])
    unclaimed = []
    for line in lines:
        try:
            ch = float(cal.invert(line.energy))
        except Exception:
            continue
        if not 0 <= ch <= counts.size - 1:
            continue
        k = int(np.argmin(np.abs(centres - ch)))
        if abs(centres[k] - ch) > auto_calibrate.REFIT_SEARCH_FWHM * widths[k]:
            unclaimed.append(ch)
    beside = [ch for ch in unclaimed if fit_region[0] <= ch <= fit_region[1]]
    if beside:
        first = len(positions)
        try:
            return fit_peaks(x, counts, bg_left, bg_right, fit_region,
                             list(positions) + beside,
                             fixed_params={f"pos_{first + j}": ch
                                           for j, ch in enumerate(beside)})
        except Exception:
            pass
    return fit_peaks(x, counts, bg_left, bg_right, fit_region, positions)


def background(result, ch):
    return result.background_slope * ch + result.background_intercept


def total(result, ch):
    out = background(result, ch)
    for p in result.peaks:
        out = out + p.amplitude * np.exp(-((ch - p.position) ** 2) / (2 * p.sigma ** 2))
    return out


def main():
    x, counts, lines, cal, outcome = pipeline()
    energy = lambda ch: cal.apply(np.asarray(ch, dtype=float))
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for ax, (lo, hi, kev) in zip(axes, PANELS):
        by = {e: r for r, (_c, e) in zip(outcome.results, outcome.pairs)}
        e_new = min(by, key=lambda e: abs(e - kev))
        new = by[e_new]
        old = old_fit(x, counts, lines, cal, float(cal.invert(e_new)))
        grid = np.arange(0, len(counts))
        e_grid = energy(grid)
        sel = (e_grid >= lo) & (e_grid <= hi)
        ax.step(e_grid[sel], counts[sel], where="mid", color="0.55", lw=0.9, label="data")
        for result, colour, style, tag in ((old, "tab:red", "--", "old"),
                                           (new, "tab:blue", "-", "new")):
            for window in (result.left_bg_region, result.right_bg_region):
                a, b = sorted(energy(window))
                ax.axvspan(a, b, color=colour, alpha=0.15, lw=0,
                           hatch="//" if tag == "old" else None)
            # the line over the span of both windows, which is what the
            # background model is (clipped by the panel)
            ch = np.linspace(result.left_bg_region[0], result.right_bg_region[1], 800)
            ax.plot(energy(ch), background(result, ch), color=colour, ls=style, lw=1.8,
                    label=f"{tag} background")
            old_edges = [round(float(energy(w)), 0) for w in (result.left_bg_region[0],
                                                              result.right_bg_region[1])]
            ax.text(0.02, 0.96 if tag == "old" else 0.89,
                    f"{tag} windows: {old_edges[0]:.0f} to {old_edges[1]:.0f} keV",
                    transform=ax.transAxes, color=colour, fontsize=8.5, va="top")
        ch = np.linspace(new.fit_region[0], new.fit_region[1], 800)
        ax.plot(energy(ch), total(new, ch), color="tab:green", lw=1.6, label="new total fit")
        ax.set_xlim(lo, hi)
        top = counts[sel].max()
        ax.set_ylim(0, 1.08 * top)
        ax.set_xlabel("energy (keV)")
        ax.set_ylabel("counts per channel")
        ax.set_title(f"{kev:.2f} keV: old area {old.peaks[0].area:.0f}, "
                     f"new area {new.peaks[0].area:.0f}", fontsize=10)
        ax.legend(loc="upper right", fontsize=8)
    fig.suptitle("LaBr3 Eu-152 refit background: fixed line through far windows "
                 "(red) vs local floating background (blue)", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT, dpi=130)
    print(OUT)


if __name__ == "__main__":
    main()
