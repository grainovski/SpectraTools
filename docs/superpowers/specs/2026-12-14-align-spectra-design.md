# v7.4.2 -- short design
# Align visible spectra to a peak of the active spectrum

## Intent
In the single-spectrum (main) window, line up every visible spectrum on one
gamma line chosen in the active spectrum, the way gains are matched on a
single peak, so the spectra can be **compared and then added** (user).
Released as **v7.4.2**.

## Decided by the user (2026-12-14)
- **Purpose:** compare, then add. Alignment therefore changes the counts:
  each spectrum is re-binned onto its own bins under the new scale, so
  Add/Subtract accept it afterwards (they refuse spectra whose channel
  axes differ, so a scale-only alignment would not do).
- **Correction:** a **gain factor about channel 0**, g = p_active / p_other,
  in detector channels. One peak fixes one number; no offset term.
- **Peak in each spectrum:** the **fitted centroid** of the peak nearest
  the selected position, found inside a search window.
- **UI:** mark a channel or a region (hold r, click -- the same marks
  Normalize Spectra uses), then **Operations > Align Spectra to Peak**.
- **Search window:** a marked region is the window. With a single marked
  channel the line is first fitted in the active spectrum and the window
  is **+-3 FWHM** of that fit around each spectrum's expected position.
- **Result:** **in place**, fits on the changed spectra cleared, plus
  **Operations > Undo Alignment** restoring the originals of the last
  alignment. Reload Spectrum still restores a file's original too.
- **Re-binning:** **proportional split** -- each old bin's content is
  shared among the new bins it overlaps by overlap fraction.
  Deterministic; works for cut / subtracted spectra with fractional or
  negative counts; counts become non-integer; variance propagated.
- **No clear peak:** **skip and report** -- that spectrum is left
  unchanged, the others are aligned, and a status message names the
  skipped spectra with the reason.

## Approaches considered
1. **Change only each spectrum's channel axis** (`spectrum.axis`): free,
   exact, undoable, fits survive -- but Add/Subtract then refuse the
   aligned spectra. Rejected: the user wants to add them.
2. **Dithered whole counts** (as the gain-matched singles): keeps integer
   Poisson counts but refuses non-integer or negative spectra (cuts,
   differences). Rejected by the user in favour of 3.
3. **Proportional split re-binning, in place, with Undo** -- chosen.

## Design
- **Pure module `spectrum_align.py`** (no Qt), so it is testable alone:
  - `find_line(counts, variance, window_bins, near_bin)` -> fitted
    centroid (bins) and FWHM, or a reason string on failure: peak search
    inside the window, the found peak nearest `near_bin`, a single-peak
    fit (existing `peak_search` + `peak_fit.fit_peaks`, linear
    background) for a sub-bin centroid. Fails when nothing is found, the
    fit fails, or the centroid leaves the window.
  - `gain_factor(p_ref_channel, p_channel)` -> g (> 0 and finite, else
    a failure).
  - `stretch(data, variance, axis, g)` -> (new_data, new_variance): bin i
    covers channels [c_lo, c_hi] on its own axis; under the gain it covers
    [g c_lo, g c_hi], whose content is split over the spectrum's own bins
    by overlap fraction. Same length and same axis as the input, so the
    calibration (a function of the channel) applies unchanged and
    Add/Subtract see the same axis. Content mapped beyond the last bin is
    dropped; the number of counts lost off the end is returned so it can
    be reported. Variance (REVISED after the final review): var_new_j =
    sum_i f_ij var_i, linear in the split fraction (Poisson from the counts
    when the spectrum carries none). The first design used f_ij^2 and
    neglected the neighbouring-bin covariance; that made sums and fitted
    areas about a third too low at any g (the edge fractions are spread
    over [0, 1) across a 16k spectrum even at g = 1.001). The linear split
    keeps a Poisson spectrum Poisson (variance ~= counts), so sums and
    areas are right, at the cost of somewhat large per-bin weights.
- **Positions are compared in detector channels** (`channel_axis`), so a
  1k cut over a 16k spectrum aligns correctly. The marks are in the
  active spectrum's bins, converted as Normalize Spectra does.
- **Reference:** the active spectrum is fitted first and is never changed.
  If its own line cannot be fitted, nothing happens and the status bar
  says why.
- **Hidden spectra are not touched.** Fewer than two visible spectra:
  the action is disabled, as Normalize is.
- **Undo Alignment:** one level. Alignment stores, for each spectrum it
  changed, the original data, variance and fits; Undo puts them back for
  every such spectrum that is still loaded and whose data was not changed
  again since (checked by identity of the data array); others are listed
  as not restored. Enabled only while there is something to undo.
- After alignment: status message "Aligned N spectra to <position>
  (factors ...); skipped: ...", fit marks reset, replot keeping the view.

## Claude's calls (check while reading)
- Gain about channel 0 in DETECTOR channels, not bins (calibration and
  axes both live in channels).
- A g of exactly 1 (within 1e-9) leaves the spectrum untouched.
- Counts mapped past the last bin are dropped and reported, not piled
  on the edge.
- Undo is one level, not a history.
- Spectra are re-binned on their own axis, never onto the active
  spectrum's bins.

## Non-goals
- No offset or two-peak (gain + offset) alignment.
- No alignment in the matrix window.
- No change to calibration or efficiency objects.

## Done means
Feature on the chosen branch with unit tests (pure module) and an
end-to-end test driving the real window (marks -> menu action -> counts,
skip report, Undo), full suite = 2877 + new tests, CHANGELOG and Help
(HowTo) updated for 7.4.2. No build or release until asked.
