# Automatic calibration for wide, non-linear (LaBr3) spectra -- Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Automatic calibration finds the wide high-energy peaks of a 16k-channel LaBr3 spectrum (fix 2), and pairs lines a straight line is too stiff to reach once a pairing is confirmed (fix 4).

**Architecture:** Fix 2 compresses only the *peak search*: the compression factor is chosen by the rule the gain match already uses (`gain_match.find_peaks`), the found peaks are converted back to full-resolution channels, and every fit stays at full resolution -- so fits land on the spectrum in its own channels, and the identification pass and the CalEnEff refit search the same way. Fix 4 adds a quadratic extension at the end of `auto_calibrate.match`, after every existing check has accepted the straight-line pairing; it only adds pairs, never changes one.

**Tech Stack:** Python 3.13, numpy, scipy, PySide6; pytest. Run tests with `.venv/Scripts/python.exe -m pytest -q -p no:cacheprovider <paths>`.

**Spec:** this session's diagnosis, recorded in memory note `project_eu152_labr3_matching_investigation.md`. Short version: `peak_search` reports peaks only 1.2-60 channels wide, so on the LaBr3 run `Ani_Stefan_Eu152_031226` (fixtures `tests/fixtures/labr_eu152/ch{0,1}_espectrum.txt`, 16383 channels, ~0.23 keV/channel, FWHM 35-115 channels) automatic calibration sees nothing above ~450 keV. Compression found in a prototype: searching at factor 2, mapping peaks to full resolution and fitting there gives 10 correct pairs per channel with `sources/152Eu_LaBr.sou` (41, 122, 245, 344, 411, 444, 779, 866, 964, 1408 keV), against 5-6 without. The quadratic extension added nothing on this run (the user asked for it anyway, proven on synthetic data).

## Global Constraints

- Source files are CRLF in the worktree; edit from Python with `newline=""` and keep CRLF. New files may be LF.
- Never `git add -A`; stage named files only. Commit to `master`, never push. Commit messages end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- No behaviour change for germanium spectra: wherever the chosen factor is 1, `calibrate` and `refit_source_lines` must produce exactly what they produced before (same found peaks, same fits, same pairs).
- `gain_match` behaviour must not change: every existing test in `tests/test_gain_match.py` and `tests/test_gain_match_dialog.py` passes unmodified.
- Every existing auto-calibration test passes unmodified (`tests/test_auto_calibrate*.py`, `tests/test_calibration_workflow.py`, `tests/test_energy_assign_source.py`). If one fails, stop and report; do not edit it to pass.
- Failure is reported, never guessed: nothing here may make `match` accept a pairing it refused before.

## Review Focus

1. Germanium spectra (4k-8k channels, 3-6 channel peaks) must still be searched at factor 1 -- pinned in Task 1 on the real HPGe fixture `tests/fixtures/eu152_real.spe`.
2. A spectrum whose length is not a multiple of the factor, or a short one (1000 channels), must search without error -- pinned in Task 1.
3. A spectrum carrying a variance array (matrix cut, Add/Subtract result) must calibrate with the variance applied to full-resolution fits, unchanged in length -- pinned in Task 2.
4. Background lines in the room (the run's ~1173/1332 keV Co-60-like peaks, ~1460 keV K-40) must not be pulled into a pairing by the extension -- pinned in Task 3 on the real fixtures: extension adds nothing there.
5. A quadratic extrapolated past the paired range must not invent pairs -- pinned in Task 3 by a seed sweep with zero wrong assignments.

---

### Task 1: One compression rule, and a search that reports full-resolution peaks

**Files:**
- Modify: `gain_match.py` (`find_peaks`, around lines 229-266)
- Modify: `peak_search.py` (add function after `search`)
- Test: `tests/test_search_compression.py` (create)

**Interfaces:**
- Produces: `gain_match.best_compression(spectrum, sensitivity=peak_search.DEFAULT_SENSITIVITY) -> int` -- the factor `find_peaks(spectrum, sensitivity)` would choose (1 when it finds nothing). `find_peaks` must call the same selection code, not a copy: refactor its body into a private `_choose(counts, sensitivity) -> (factor, peaks)` used by both.
- Produces: `peak_search.search_compressed(counts, factor, sensitivity=DEFAULT_SENSITIVITY) -> list[FoundPeak]` -- `search` run on `counts` summed in blocks of `factor` (tail shorter than `factor` dropped, as `gain_match._compress`), each FoundPeak converted to full-resolution channels: `channel = k*c + (k-1)/2`, `fwhm *= k`, `prominence /= k`, `height /= k`, `significance` and `broad` unchanged. `factor == 1` returns `search(counts, sensitivity)` itself.

- [ ] **Step 1: Write the failing tests** in `tests/test_search_compression.py`:
  - `test_factor_one_is_the_plain_search`: on `spectrum_from_source(source_file("eu152.sou"), 0.0, 0.25)` (from `tests/synthetic_calibration.py`), channels/fwhms of `search_compressed(y, 1)` equal those of `search(y)` exactly.
  - `test_compressed_peaks_are_in_full_resolution_channels`: on the LaBr fixture `ch0_espectrum.txt`, `search_compressed(y, 2)` contains a peak within 10 channels of 6067 (1408 keV) and one within 10 of 3371 (779 keV); `search(y)` has none above channel 3000 except noise narrower than 20 channels.
  - `test_the_labr_run_chooses_compression_two`: `best_compression` is 2 for both LaBr fixtures.
  - `test_germanium_spectra_choose_compression_one`: `best_compression` is 1 on `tests/fixtures/eu152_real.spe` (load with the reader the existing real-data tests use, see `tests/test_auto_calibrate_real.py`) and on the synthetic eu152 spectrum above.
  - `test_odd_and_short_spectra_search_without_error`: `search_compressed` with factor 4 on a 16383-channel and on a 1000-channel slice of the fixture returns a list whose channels all lie inside the spectrum.
- [ ] **Step 2: Run them; expect failures** (`AttributeError: ... best_compression / search_compressed`).
- [ ] **Step 3: Implement** both functions as specified.
- [ ] **Step 4: Run** `tests/test_search_compression.py tests/test_gain_match.py tests/test_gain_match_dialog.py tests/test_peak_search.py`; all pass.
- [ ] **Step 5: Commit** `feat: one compression rule for peak searches on wide-peak spectra`.

### Task 2: Automatic calibration and the CalEnEff refit search at that compression

**Files:**
- Modify: `auto_calibrate.py` (`calibrate` ~line 717, `refit_source_lines` ~line 821, `AutoCalibration` ~line 644, `RefitOutcome` ~line 760)
- Test: `tests/test_auto_calibrate_compression.py` (create)

**Interfaces:**
- Consumes: `gain_match.best_compression`, `peak_search.search_compressed` (Task 1). Import `gain_match` inside the functions (gain_match imports auto_calibrate at module level).
- Produces: `auto_calibrate.find_candidates(counts, sensitivity) -> (found: list[FoundPeak], factor: int)`; the ONE search both `calibrate` and `refit_source_lines` call (replacing their `peak_search.search(counts, sensitivity)`). `AutoCalibration.compression` and `RefitOutcome.compression` (int). `AutoCalibration.summary` appends `"; peaks searched at {factor}x compression (they are too wide for a full-resolution search)"` only when factor > 1. Fits stay on full-resolution `x`/`counts`/`variance`.

- [ ] **Step 1: Write the failing tests** in `tests/test_auto_calibrate_compression.py`:
  - `test_labr_calibration_pairs_the_high_lines` (parametrize ch0/ch1): `calibrate(arange, y, load_sou(152Eu_LaBr.sou))` is ok, `compression == 2`, its energies include 778.70, 964.05 and 1408.01, at least 10 pairs, and every pair lands within 8 channels of the TRUE_CHANNELS table in `tests/test_labr_eu152_source.py` (import it).
  - `test_refit_fits_the_high_lines_too`: build a straight-line calibration from the pairs of the test above (use `calibration.py`'s fitting entry point as `tests/test_auto_calibrate_workflow.py` does), call `refit_source_lines`; `refit.pairs` energies include 1408.01 and `refit.compression == 2`.
  - `test_germanium_calibration_is_unchanged`: on `eu152_real.spe`, `calibrate(...).compression == 1` and its pairs equal those from calling `peak_search.search` + `fit_found_peaks` + `match` directly (the pre-change pipeline, written out in the test).
  - `test_a_variance_array_still_applies` (Review Focus 3): calibrate the LaBr fixture with `variance=y.copy()`; ok and same pair energies as without.
  - `test_the_summary_says_when_it_compressed`: the summary contains "2x compression" for the LaBr fixture and no "compression" for `eu152_real.spe`.
  - `test_the_menu_route_reaches_the_high_lines`: drive the real main window as `tests/test_auto_calibrate_workflow.py` does (load the LaBr fixture as a spectrum, run the automatic calibration with `152Eu_LaBr.sou`, accept the review); the spectrum's energy assignments include 1408.01 keV. Follow that file's fixtures and helpers exactly.
- [ ] **Step 2: Run them; expect failures** (only 5-6 pairs / missing attribute).
- [ ] **Step 3: Implement** `find_candidates` and route both callers through it.
- [ ] **Step 4: Run** the new file plus `tests/test_auto_calibrate.py tests/test_auto_calibrate_real.py tests/test_auto_calibrate_dialog.py tests/test_auto_calibrate_workflow.py tests/test_calibration_workflow.py tests/test_energy_assign_source.py tests/test_labr_eu152_source.py`; all pass unmodified.
- [ ] **Step 5: Commit** `feat(auto-cal): search wide-peak spectra at the gain match's compression`.

### Task 3: Quadratic extension of a confirmed pairing

**Files:**
- Modify: `auto_calibrate.py` (`match` ~line 309, `MatchResult` ~line 173, `AutoCalibration.summary`)
- Modify: `gain_match.py` (`_assign`: pass `extend=False` to `auto_calibrate.match`)
- Modify: `tests/synthetic_calibration.py` (add `quadratic=0.0` keyword to `spectrum_from_source` and `wrong_assignments`; 0.0 must reproduce today's output bit for bit)
- Test: `tests/test_auto_calibrate_quadratic.py` (create)

**Interfaces:**
- Produces: `auto_calibrate.match(..., extend=True)`; `MatchResult.extended` (int, default 0: pairs added by the extension); constant `EXTEND_ROUNDS = 5`.
- Synthetic layout with `quadratic=q`: energy = offset + gain*ch + q*ch**2; a line's centre is the positive root in channels.

The extension runs only when the result is accepted (after the strong-peak, rival and efficiency-gate checks, before suspect flagging). Algorithm, mirroring `gain_match._extend`:

```
repeat up to EXTEND_ROUNDS:
    fit E = polyfit(channels[paired], energies[paired], 2)
    free peaks: usable and unpaired; free lines: unassigned
    for each free peak k: predicted energy P(k); nearest free line j
        tolerance_kev = INLIER_FWHM * expected_width[k] * |dP/dch at k|
        accept (k, j) only if |E_j - P(k)| <= tolerance_kev,
            the runner-up free line is more than 2x as far,
            and among free peaks k is the nearest to E_j under P (mutual)
    stop when a round adds nothing
```

Suspect flagging then runs over all pairs (efficiency residuals of the extended set); the efficiency *gate* keeps using the straight-line pairs, so an added pair can be flagged suspect but cannot turn an accepted match into a refusal. `summary` appends `", {n} of them reached by a quadratic beyond the straight line"` when `extended > 0`.

- [ ] **Step 1: Write the failing tests** in `tests/test_auto_calibrate_quadratic.py`:
  - Choose `co56.sou` laid out with gain 0.45 keV/ch, offset 0, `quadratic` large enough that the top lines sit beyond half a FWHM of the best straight line (tune and record the value in a comment; the deviation at the top must exceed 2 FWHM).
  - `test_the_extension_pairs_lines_the_straight_line_misses`: `match(..., extend=False)` pairs at least 2 fewer lines than `extend=True`; `extend=True` has `extended >= 2` and `wrong_assignments(..., quadratic=q) == []`. (The `extend=False` count is the must-fail control.)
  - `test_the_extension_never_adds_a_wrong_pair` (Review Focus 5): seeds 1-20, same layout: every accepted result has `wrong_assignments == []`; print nothing, but assert the number of seeds where the match was accepted is at least 15 (a sweep that accepts nothing proves nothing).
  - `test_the_labr_run_gains_nothing_and_loses_nothing` (Review Focus 4): on both LaBr fixtures, `calibrate` pairs with `extend` on equal those with it off (call `match` both ways on the same fitted peaks) and `extended == 0`.
  - `test_a_straight_spectrum_is_unchanged`: `quadratic=0` eu152 synthetic: `extended == 0`, pairs identical both ways.
- [ ] **Step 2: Run them; expect failures** (`TypeError: unexpected keyword 'extend'`).
- [ ] **Step 3: Implement** as specified; `gain_match._assign` passes `extend=False`.
- [ ] **Step 4: Run** the new file plus every file listed in Task 2 Step 4 and `tests/test_gain_match.py tests/test_gain_match_dialog.py`; all pass unmodified (except `synthetic_calibration.py`'s new keyword).
- [ ] **Step 5: Commit** `feat(auto-cal): pair lines a straight line misses, under a quadratic, after the match is confirmed`.

### Task 4: Help pages, and the whole suite

**Files:**
- Modify: `help_content.py` (the automatic calibration section of the Knowledge Database; find it by grepping "Automatic calibration" / "sensitivity")
- Test: `tests/test_help_content.py` (add one test)

- [ ] **Step 1: Write the failing test** `test_help_explains_wide_peaks_and_the_quadratic`: the knowledge-database HTML contains `"too wide"` and `"compression"` and `"quadratic"` in the automatic-calibration text (short single-line fragments, as that file's other tests require).
- [ ] **Step 2: Run; expect failure.**
- [ ] **Step 3: Write two short paragraphs** stating exactly what Tasks 2 and 3 do, in the page's voice: when the peaks are too wide for a full-resolution search the search is repeated on a compressed copy (the factor the gain match uses) and the found peaks are fitted at full resolution, and the status line says so; after the straight line's pairing passes every check, further lines are paired under a quadratic only when unambiguous, and those can still open unticked as suspect. Fact-check each sentence against the code.
- [ ] **Step 4: Run the full suite** `.venv/Scripts/python.exe -m pytest -q -p no:cacheprovider`; expect 0 failed and the count 2589 plus the new tests; report the exact count and any skips with reasons (`-rs`).
- [ ] **Step 5: Commit** `docs(help): automatic calibration on wide-peak and non-linear spectra`.
