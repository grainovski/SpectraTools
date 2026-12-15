# Align Spectra to Several Regions (7.4.4) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Align Spectra to Peak (Ctrl+J) aligns every other visible spectrum to two or more stored regions with a weighted straight-line map x' = a + b·x, with regions collected by a new Add Alignment Region action (Ctrl+K).

**Architecture:** The numerics live in `spectrum_align.py`: an affine re-binning that generalises `stretch`, and a weighted least-squares line with an absolute, inflate-only covariance. The main window keeps a list of stored regions (detector channels), two new Operations actions, draws them as numbered bands, and `_align_spectra` branches to the multi-region path when 2+ regions are in play. The one-region path is untouched.

**Tech Stack:** Python 3.13, numpy, PySide6, matplotlib, pytest (`.venv/Scripts/python.exe -m pytest`).

**Spec:** `docs/superpowers/specs/2026-12-15-align-several-regions-design.md`

## Global Constraints

- The map is always linear (a + b·x); never quadratic.
- One region (stored or R) or a single R click: today's behaviour exactly; every existing test in `tests/test_align_spectra.py`, `tests/test_audit742_align*.py`, `tests/test_spectrum_align.py` passes unchanged.
- Each region is the search AND fit region (`find_line(..., window, fit_region=True)`), carried in detector channels into each spectrum's own bins, with its own stored B background regions (or the automatic strips when none).
- Ctrl+J uses the stored regions plus the R region currently marked, if it is not already stored (same channels within 1e-6) — the last Ctrl+K is optional.
- A spectrum is aligned only if every region's line is found and passes the checks; otherwise it is skipped and named with the region number and reason.
- Shortcuts: Add Alignment Region `Ctrl+K`, Clear Alignment Regions `Ctrl+Shift+K` (both free today; `Ctrl+R` is Rebin and must not change).
- Source files are CRLF: edit from Python with `newline=""` and give new text CRLF; check for bare LF and `\r\r\n` after editing. Never `git add -A` (large untracked data at the repo root); add named files.
- Version 7.4.4: `packaging/windows/installer.iss` `AppVersion`, CHANGELOG `## [7.4.4] - 2026-12-1x`, `SETUP.md` test count.
- Commit messages end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

1. **Both regions in one spectrum's dead end:** a region near channel 0 with a ≠ 0 pushes counts below channel 0 — they must be counted in `lost`, not wrapped or dropped silently (Task 1 test `test_affine_counts_pushed_below_zero_are_lost`).
2. **The R region equals a stored one:** pressing Ctrl+K and then Ctrl+J without re-marking must not count the region twice (it would otherwise give 2 identical points and an undetermined line) (Task 3 test `test_current_r_region_already_stored_is_not_counted_twice`).
3. **Reference lines too close together:** two regions whose active-spectrum lines are within 5 FWHM refuse the whole command and change nothing (Task 4 test `test_regions_too_close_refuse_everything`).
4. **Mixed binning:** a coarsely binned other spectrum (its own `ChannelAxis`) aligns in detector channels, as the one-region path does (Task 4 test `test_two_regions_mixed_axes_use_detector_channels`).
5. **Undo after a two-region align** restores data, variance, fits and floor exactly, and a later one-region align replaces it (Task 4 test `test_undo_after_two_region_align_restores_everything`).

---

### Task 1: Affine re-binning in `spectrum_align.py`

**Files:**
- Modify: `spectrum_align.py` (`stretch`, `stretched_floor`)
- Test: `tests/test_spectrum_align.py`

**Interfaces:**
- Produces: `affine_rebin(data, variance, axis, a, b) -> (new_data, new_variance, lost)` — content at detector channel c moves to a + b·c; `a` in detector channels, `b` finite > 0; `lost` = content pushed off EITHER end (signed sum, as `stretch`). `affine_floor(floor, axis, a, b)` as `stretched_floor`.
- `stretch(data, variance, axis, g)` becomes `affine_rebin(data, variance, axis, 0.0, g)`; `stretched_floor(floor, axis, g)` becomes `affine_floor(floor, axis, 0.0, g)`; behaviour bit-identical.

- [ ] **Step 1: Write the failing tests**

```python
def test_affine_conserves_total_with_lost():          # data.sum() == new.sum() + lost, a=37.5, b=1.013
def test_affine_moves_centroid_exactly():             # Gaussian at 800 -> centroid a + b*800 within 1e-6 (on to_channel axis)
def test_affine_counts_pushed_below_zero_are_lost():  # line at 20, a=-60, b=1.0 -> lost ~= line area, new_data[:5] ~ 0
def test_affine_variance_split_is_linear():           # variance=None (Poisson): new_var.sum() + var_lost == data.sum()
def test_affine_with_zero_offset_equals_stretch():    # affine_rebin(..., 0.0, g) == stretch(..., g) element-wise exact
def test_affine_on_a_coarse_axis_maps_detector_channels():  # ChannelAxis offset/width: centroid in channels -> a + b*c
def test_affine_refuses_nonpositive_or_nan_b():       # AlignError for b in (0, -1, nan, inf); also nan a
```

- [ ] **Step 2: Run** `.venv/Scripts/python.exe -m pytest tests/test_spectrum_align.py -q` — new tests FAIL (`affine_rebin` undefined).
- [ ] **Step 3: Implement `affine_rebin` / `affine_floor`** by generalising `stretch`: `new_edges = to_index(axis, a + b * to_channel(axis, edges))`; keep the proportional overlap loop over `ceil(b) + 2` offsets; the no-op shortcut becomes `abs(b - 1) <= 1e-9 and abs(a) <= 1e-9`. Rewrite `stretch`/`stretched_floor` as thin wrappers. Update the module docstring: a drift is a gain and an offset; the one-point align is the case a = 0.
- [ ] **Step 4: Run** `.venv/Scripts/python.exe -m pytest tests/test_spectrum_align.py tests/test_align_spectra.py tests/test_audit742_align.py tests/test_audit742_align_region.py -q` — all PASS.
- [ ] **Step 5: Commit** `feat(7.4.4): affine re-binning for alignment (stretch is a = 0)`.

### Task 2: Weighted straight-line map in `spectrum_align.py`

**Files:**
- Modify: `spectrum_align.py`
- Test: `tests/test_spectrum_align.py`

**Interfaces:**
- Produces:
  ```python
  @dataclass(frozen=True)
  class LinearMap:
      a: float; b: float; a_err: float; b_err: float; cov_ab: float
      chi2_ndf: float   # nan when n == 2
  def linear_map(p_ref, err_ref, p, err) -> LinearMap
  ```
  Sequences of equal length n ≥ 2, all in detector channels; maps p -> p_ref.
- Algorithm: start b from an unweighted fit; iterate weights w_i = 1/(err_ref_i² + b²·err_i²) and the weighted line until b moves < 1e-10 relative or 20 passes. Covariance = (XᵀWX)⁻¹ (absolute); when n > 2 multiply by max(1, χ²/ndf) (inflate-only, as `calibration._absolute_covariance`). Solve in scaled channels (x / max|x|) for conditioning. A nan or non-positive error anywhere: fit unweighted and use the residual-scaled covariance (nan errors when n == 2). Raises `AlignError` for n < 2, mismatched lengths, b ≤ 0 or non-finite.

- [ ] **Step 1: Write the failing tests**

```python
def test_linear_map_two_points_is_exact():        # p=(100,1000) -> p_ref=(105,1012): b=907/900, a=105-b*100, chi2_ndf nan
def test_linear_map_two_point_errors_by_hand():   # err_ref=0, err=(0.1,0.2): b_err == b*hypot(0.1,0.2)/900 (rel 1e-9); a_err by propagation
def test_linear_map_three_points_matches_numpy_weighted_fit():  # vs np.polyfit with w=1/sigma, final weights
def test_linear_map_inflates_only_up():           # scattered points chi2_ndf=4 -> errors x2; tight points chi2_ndf<1 -> not shrunk
def test_linear_map_pulls_are_unit_width():       # 2000 random 3-point draws: std((b-b_true)/b_err) in 0.9-1.1
def test_linear_map_refuses_degenerate_input():   # n=1, equal p, b<=0 -> AlignError
```

- [ ] **Step 2: Run** the file — new tests FAIL.
- [ ] **Step 3: Implement `LinearMap` and `linear_map`** as above.
- [ ] **Step 4: Run** the file — PASS.
- [ ] **Step 5: Commit** `feat(7.4.4): weighted straight-line map with inflate-only errors`.

### Task 3: Stored alignment regions, Add / Clear actions, bands

**Files:**
- Modify: `main_window.py` (actions near `align_action`, `__init__` state, `_update_operations_availability`, close/reload handling near line 3150), `fit_mode.py` (`_redraw_progress` draws the stored bands)
- Test: `tests/test_align_regions.py` (new; reuse helpers in the style of `tests/test_align_spectra.py`)

**Interfaces:**
- Produces:
  ```python
  @dataclass(frozen=True)
  class AlignmentRegion:              # in main_window.py
      lo: float; hi: float            # detector channels, lo < hi
      background: tuple | None        # ((lo, hi), (lo, hi)) detector channels, or None
  MainWindow._alignment_regions: list[AlignmentRegion]
  MainWindow.add_alignment_region_action  # "Add Alignment Region", Ctrl+K
  MainWindow.clear_alignment_regions_action  # "Clear Alignment Regions", Ctrl+Shift+K
  MainWindow._regions_for_alignment() -> list[AlignmentRegion]   # stored + current R if not already stored
  ```
- Order in Operations: Align Spectra to Peak, Add Alignment Region, Clear Alignment Regions, Undo Alignment.
- Add: needs an active spectrum and `state.fit_region`; converts it (and the two B regions if both are set) from active-spectrum bins to detector channels with `to_channel(axis_of(active), …)`; refuses a region that overlaps a stored one (status message, nothing stored); stores, calls `fit_controller.reset_marks()`, redraws, status `"Alignment region {n} added (channels {lo:.1f}-{hi:.1f}). Mark another, or Ctrl+J to align."`. Without an R region: `"Mark a region (hold R, click twice) first."`.
- Clear: empties the list, redraws, status `"Alignment regions cleared."`; enabled only when the list is non-empty. Add is enabled when a spectrum is active.
- Bands: each stored region drawn with `axvspan` in a colour distinct from FIT/BG regions (builder's choice, defined as `ALIGN_REGION_COLOR` in `fit_mode.py`) with its number as a text label at the top; converted for display through the active spectrum's axis and `channel_to_display`. Closing or reloading spectra does not touch the list.

- [ ] **Step 1: Write the failing tests**

```python
def test_actions_in_operations_menu_with_shortcuts(qapp)          # order above; Ctrl+K, Ctrl+Shift+K; Ctrl+R still Rebin
def test_add_without_r_region_says_so_and_stores_nothing(qapp)
def test_add_stores_region_in_detector_channels_and_clears_marks(qapp)   # coarse active axis: stored lo/hi == to_channel(...)
def test_add_keeps_both_b_regions_with_the_region(qapp)
def test_add_refuses_an_overlapping_region(qapp)
def test_stored_regions_are_drawn_as_numbered_bands(qapp)          # after _plot_data: one axvspan + text "1", "2" per region
def test_clear_empties_and_disables(qapp)
def test_current_r_region_already_stored_is_not_counted_twice(qapp)  # Ctrl+K then _regions_for_alignment() has 1 entry; new R adds a 2nd
```

Drive everything through `action.trigger()`, as `tests/test_align_spectra.py` does.

- [ ] **Step 2: Run** `.venv/Scripts/python.exe -m pytest tests/test_align_regions.py -q` — FAIL.
- [ ] **Step 3: Implement** as specified above.
- [ ] **Step 4: Run** the new file plus `tests/test_operations_menu.py tests/test_align_spectra.py` — PASS (update any menu-order assertion in `test_operations_menu.py` only to insert the two new actions).
- [ ] **Step 5: Commit** `feat(7.4.4): Add / Clear Alignment Region (Ctrl+K, Ctrl+Shift+K)`.

### Task 4: Two-or-more-region path in `_align_spectra`

**Files:**
- Modify: `main_window.py` (`_align_spectra`; extract the per-spectrum line checks the two paths share into one helper so both use the same `ALIGN_FACTOR_BAND` / `ALIGN_WIDTH_MATCH` / far-line / two-lines rules)
- Test: `tests/test_align_regions.py`

**Interfaces:**
- Consumes: `affine_rebin`, `affine_floor` (Task 1); `linear_map`, `LinearMap` (Task 2); `_regions_for_alignment`, `AlignmentRegion` (Task 3).
- `_align_spectra`: `regions = self._regions_for_alignment()`; if `len(regions) <= 1` run today's code (a single stored region is treated exactly as an R region); else the multi path:
  1. In the active spectrum fit each region (`find_line(..., window_in_bins, fit_region=True, background=…)`). Any failure: status `"Align: region {k} could not be fitted in the active spectrum ({reason})."`, nothing changes.
  2. Refuse everything if two reference centroids are closer than `ALIGN_MIN_REGION_SEPARATION_FWHM = 5.0` × the larger reference FWHM: `"Align: regions {i} and {j} are too close to fix a gain and an offset."`.
  3. For each other visible spectrum: fit each region in its own bins (window at least ±`ALIGN_MIN_WINDOW_BINS` around the expected bin, as today); `m = linear_map(p_ref, err_ref, p, err)`; checks: `m.b` within `ALIGN_FACTOR_BAND`, each line's width ratio `fwhm / (ref_fwhm / m.b)` within `ALIGN_WIDTH_MATCH`. Failure → skipped, `"{name} (region {k}: {reason})"`. Then `affine_rebin(s.data, s.variance, axis, m.a, m.b)`.
  4. Undo, lost-counts report, two-lines and far-line notes, fits cleared, marks reset: exactly as the one-region path. On success also clear `_alignment_regions`.
  5. Message: `"Aligned {N spectra} at {K} regions (channels 412.30, 3105.80[ / keV when calibrated]): other.txt x' = 1.2(3) + 1.0042(2)·x"`; with K ≥ 3 append `", χ²/ν 0.84"` per spectrum. Use `value_format.compact(value, error)` when the error is finite and > 0, else 4 decimals. Then Skipped / Lost / notes as today.

- [ ] **Step 1: Write the failing tests**

```python
def test_two_regions_correct_gain_and_offset(qapp)            # other = active with x -> (x-15)/1.01: after Ctrl+K, R, Ctrl+J both lines within 0.05 FWHM of the active ones; a one-region align of the same pair leaves the far line > 1 FWHM off
def test_last_ctrl_k_is_optional(qapp)                         # R, Ctrl+K, R, Ctrl+J == R, Ctrl+K, R, Ctrl+K, Ctrl+J (identical data)
def test_one_stored_region_behaves_as_today(qapp)              # same result as marking that region with R and Ctrl+J
def test_three_regions_report_chi2(qapp)                       # message contains "χ²/ν"
def test_message_gives_a_and_b_with_errors(qapp)               # regex  x' = [-\d.]+\(\d+\) \+ [\d.]+\(\d+\)·x
def test_spectrum_missing_one_line_is_skipped_and_named(qapp)  # "region 2" in the Skipped part; that spectrum unchanged
def test_regions_too_close_refuse_everything(qapp)
def test_active_region_unfittable_changes_nothing(qapp)
def test_two_regions_mixed_axes_use_detector_channels(qapp)
def test_undo_after_two_region_align_restores_everything(qapp)
def test_stored_regions_cleared_after_success_kept_after_refusal(qapp)
def test_real_na22_gain_drift_aligned_at_511_and_1275(qapp)    # CH1 Espectrum: Na22_261126_ANI_STEF_180/UNFILTERED (active) vs Na22_112726/FILTERED; skip with the missing path named; after align both lines within 0.2 FWHM of the reference
```

- [ ] **Step 2: Run** the file — new tests FAIL.
- [ ] **Step 3: Implement** the multi path as specified.
- [ ] **Step 4: Run** `tests/test_align_regions.py tests/test_align_spectra.py tests/test_audit742_*.py tests/test_spectrum_align.py` — PASS.
- [ ] **Step 5: Commit** `feat(7.4.4): align to two or more regions with a straight-line map`.

### Task 5: Help, CHANGELOG, version, full suite, freeze

**Files:**
- Modify: `help_content.py` (Align section: new subsection "Aligning on two or more regions" — the R / Ctrl+K / Ctrl+J sequence, the last Ctrl+K optional, the weighted line and its errors, χ²/ν from three regions, the refusals, Clear; and correct the paragraph that says only one line is placed exactly), `help_figures.py` (a figure: two spectra before/after a two-region align, or extend `align_figure`; update the figure count in `tests/test_help_content.py` if a figure is added), Knowledge Database "Aligning spectra" (affine map), `CHANGELOG.md` `[7.4.4]`, `SETUP.md` test count, `packaging/windows/installer.iss` `AppVersion "7.4.4"`.
- Test: `tests/test_help_content.py`, `tests/test_help_figures.py`

- [ ] **Step 1:** Write the Help text; check every behaviour claim against the code from Tasks 1-4 (thresholds, shortcuts, message format) — no claim from memory. The user asked explicitly that Help be updated for the new shortcuts AND the new procedures:
  - the keyboard-shortcut table (`help_content.py` ~line 136-139): add `Ctrl+K` Add Alignment Region and `Ctrl+Shift+K` Clear Alignment Regions next to Ctrl+J / Ctrl+Shift+J;
  - the Align section (~line 379 onward): the step-by-step procedure for two or more regions (hold R and click twice around the first line, Ctrl+K; repeat; the last region may be left as the R region; Ctrl+J), how the stored regions look, that B regions marked when adding are kept with that region, Clear, what the message shows, and when a spectrum is skipped or the command refused;
  - rewrite every sentence that is no longer true or complete (e.g. "Only the marked line is placed exactly", "stretched about channel 0 by the factor g", the opening sentence on what Align corrects) so it distinguishes one region from several;
  - grep `help_content.py` for every other mention of Align / Ctrl+J / "stretch" (Knowledge Database "Aligning spectra" included) and update each.
- [ ] **Step 2:** Add help tests asserting: the shortcut table lists Ctrl+K and Ctrl+Shift+K with the action names; the Align section names Ctrl+K, Ctrl+Shift+K and "a + b"; the procedure is present. Run `tests/test_help_content.py tests/test_help_figures.py` — PASS.
- [ ] **Step 3:** Run the full suite in the background: `.venv/Scripts/python.exe -m pytest -q` (8-27 min here). Expected: 0 failed; record the collected count (3061 + new). Re-run a timing-guard failure alone before suspecting the code.
- [ ] **Step 4:** CHANGELOG `[7.4.4]` with the test count; SETUP.md count; installer version.
- [ ] **Step 5: Commit** `docs(7.4.4): Help, changelog` then `chore: freeze v7.4.4`. Do NOT tag, push, build or publish — the user approves the release separately.
