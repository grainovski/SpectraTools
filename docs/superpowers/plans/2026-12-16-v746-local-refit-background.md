# 7.4.6 Local refit background Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The automatic refit (`auto_calibrate.refit_source_lines`) fits each source line together with its counting neighbours under a floating local background, so CalEnEff areas come from beside the peak.

**Architecture:** `peak_search` gains a group/valley region builder next to the unchanged `regions`; `peak_fit.fit_peaks` gains an off-by-default `width_ties`; `refit_source_lines` uses both with a fallback chain and a sanity gate; neighbour peaks are marked `context` and kept out of `caleneff_export.committed_peaks`.

**Tech Stack:** Python 3.13, numpy, scipy (via peak_fit), pytest. Run tests with `.venv/Scripts/python.exe -m pytest -q`.

**Spec:** `docs/superpowers/specs/2026-12-16-v746-local-refit-background-design.md` (read it: sections 1-5, Acceptance, Decisions from the builder check).

## Global Constraints

- Source files are CRLF in the working copy. Edit with the Edit tool or Python with `newline=''`; never `sed -i`. New text in a CRLF file must be CRLF.
- Never `git add -A` (large untracked data at the repo root); stage files by name.
- Commit trailer: `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- `fit_peaks` defaults unchanged: every existing call, hand fit and the Fit Parameters panel behave exactly as before (TV-compatible).
- `peak_search.regions` and `fit_one` keep today's behaviour (auto-calibration identification, gain matching, Align).
- Constants, verbatim: `WEAK_NEIGHBOUR_FRACTION` 0.05 (existing), `BG_WINDOW_FWHM` 1.5 (existing), `LOCAL_BG_INNER_FWHM = 2.5`, `MAX_GROUP_NEIGHBOURS = 3`, `VALLEY_WINDOW_FWHM = 1.0`, `TIE_WIDTH_TOLERANCE = 0.25`, `WIDTH_TREND_TOLERANCE = 0.10`, `SUSPICIOUS_CHI2 = 20.0`, window-distance limit 5 FWHM.
- Window widths and distances are in FOUND widths (`peak.fwhm` from the search) of the outermost group peak on that side (spec, Decisions 1).
- The target is always `result.peaks[0]`; `outcome.pairs`/`results` keep their meaning.
- Implementers run only the test files their task touches; the controller runs the full suite.
- Never dispatch subagents.
- Documentation must be fact-checked against the code; vague wording is a bug.

## Review Focus

- A group whose neighbour fit diverges (amplitude to zero or width runaway) must fall back down the chain, not export a wrong area: Task 4 test `test_group_fit_failure_falls_back_to_valley_then_old_windows`.
- A target at the spectrum edge (window would leave the spectrum): falls to valley, then to old `regions`, never raises: Task 3 `test_window_off_the_spectrum_edge_gives_no_group`, Task 4 fallback test.
- An efficiency-corrected spectrum with zeroed channels in a would-be window: group refused, valley or old windows used: Task 3 `test_zeroed_channel_in_window_gives_no_group`.
- Two lines claiming peaks inside each other's groups (779/867/964): each exports only its own target, once: Task 5 `test_each_exported_row_is_its_own_target`.
- Saved and reloaded refit: context peaks stay out of Calibrate from Fitted Peaks: Task 2 `test_context_flag_survives_save_and_load`.

---

### Task 1: `fit_peaks` width ties

**Files:**
- Modify: `peak_fit.py` (`fit_peaks`, `_parameter_names`/`_unpack_named` or a wrapper inside `fit_peaks`)
- Test: `tests/test_peak_fit_width_ties.py` (new)

**Interfaces:**
- Produces: `fit_peaks(..., width_ties=None)`. `width_ties` is `{i: (j, ratio)}`: sigma_i = ratio * sigma_j, i != j, j itself untied, ratio > 0. Only with `link_widths=False`; with `link_widths=True` and a non-empty `width_ties` raise `ValueError`. Tied sigmas are not free parameters (not in the optimiser's vector). The tied peak's `fwhm`, `sigma` and their errors are ratio times peak j's. `None` or `{}` = exactly today's behaviour.

- [ ] **Step 1: Write the failing tests**

```python
def test_no_ties_is_bit_identical_to_today():  # same spectrum, width_ties=None vs omitted: every PeakResult field equal
def test_tied_width_holds_the_ratio():  # two Gaussians sigma 3.0 and 3.6 on a flat bg, width_ties={1: (0, 1.2)}, link_widths=False
    # assert abs(r.peaks[1].sigma / r.peaks[0].sigma - 1.2) < 1e-9
    # assert abs(r.peaks[1].fwhm_err / r.peaks[0].fwhm_err - 1.2) < 1e-9
def test_tie_rescues_a_weak_peak():  # weak peak (2 % of the strong one's area) 4 sigma away: free width runs off (fwhm > 1.5x true) or area off > 10 %; tied (ratio = true ratio) area within 5 % of truth
def test_ties_need_unlinked_widths():  # link_widths=True, width_ties={1: (0, 1.0)} -> pytest.raises(ValueError)
def test_ties_work_with_a_floating_background():  # fit_background=True, same assertions as test_tied_width_holds_the_ratio
```

Synthetic spectra: seeded `np.random.default_rng`, Poisson counts; make the tolerance assertions hold for the chosen seed.

- [ ] **Step 2: Run** `.venv/Scripts/python.exe -m pytest -q tests/test_peak_fit_width_ties.py` — expected FAIL (unexpected keyword `width_ties`).
- [ ] **Step 3: Implement** `width_ties` in `fit_peaks`. Approach: build the free-parameter list without the tied `sigma_i`; in the model and in result unpacking, fill sigma_i = ratio * sigma_j. Keep `_parameter_names`' public ordering unchanged for callers that do not tie (fit_mode reads it).
- [ ] **Step 4: Run** the new file plus `tests/test_peak_fit*.py` and `tests/test_fit_mode*.py` — expected all PASS.
- [ ] **Step 5: Commit** `feat(7.4.6): fit_peaks can tie one peak's width to another's`.

---

### Task 2: Context peaks (mark, persist, keep out of export)

**Files:**
- Modify: `peak_fit.py` (`PeakResult`), `fit_persist.py` (`_PEAK_FIELDS` handling), `caleneff_export.py` (`committed_peaks`)
- Test: `tests/test_context_peaks.py` (new)

**Interfaces:**
- Produces: `PeakResult.context: bool = False` (last field, default False). `committed_peaks(fits, energy_of)` skips peaks with `context` True. `fit_persist` writes `context` only when True and reads a missing field as False (no `SCHEMA_VERSION` change; if that is impossible, stop and report).

- [ ] **Step 1: Write the failing tests**

```python
def test_committed_peaks_leaves_context_peaks_out():  # one FitResult, peaks [target, ctx(context=True), beside(context=False)] -> 2 entries, ctx absent
def test_share_blended_areas_unchanged_by_context_peaks():  # points from fits with and without an extra context copy of a named peak are equal
def test_context_flag_survives_save_and_load(tmp_path):  # save a fit with a context peak via fit_persist, load: peaks[1].context is True, peaks[0].context is False
def test_old_records_load_without_context(tmp_path):  # a record without the field loads, every peak context False
```

- [ ] **Step 2: Run** the new file — expected FAIL.
- [ ] **Step 3: Implement** as in Interfaces. Do not route `context` through `_restore_float` as a float; restore it as a bool.
- [ ] **Step 4: Run** the new file plus `tests/test_caleneff_export.py tests/test_refit_neighbours.py tests/test_fit_persist*.py` — expected PASS.
- [ ] **Step 5: Commit** `feat(7.4.6): neighbour peaks fitted for context are not exported`.

---

### Task 3: Group and valley regions in `peak_search`

**Files:**
- Modify: `peak_search.py` (new constants with explanatory comments in the file's style; new dataclass and two functions; `regions`/`fit_one` docstrings say why they keep the old windows: spec section 5)
- Test: `tests/test_local_regions.py` (new)

**Interfaces:**
- Consumes: found peaks (`.channel`, `.fwhm`, `.prominence`, `.broad`), `_keep_away`, `_holds_zeroed`, `_smoothed`, `fit_window` (not used for the group region).
- Produces:

```python
@dataclass
class LocalRegions:
    bg_left: tuple      # (lo, hi) channels
    bg_right: tuple
    fit_region: tuple   # (bg_left[0], bg_right[1])
    group: list         # found peaks, target first, then neighbours by channel
    kind: str           # "group" or "valley"

def group_regions(peak, counts, found, variance=None, variance_floor=1.0) -> LocalRegions | None
def valley_regions(peak, counts, found, variance=None, variance_floor=1.0) -> LocalRegions | None
```

`group_regions` implements spec 1.1-1.2 with Decisions 1: counting neighbours = not broad and prominence >= `WEAK_NEIGHBOUR_FRACTION` * target's; per side the window is [c + s*2.5F, c + s*4.0F] (s = side sign, c and F the outermost group peak's channel and found FWHM on that side); a counting neighbour whose `_keep_away` zone overlaps the window or lies between it and the group joins and the window moves out; returns None when more than `MAX_GROUP_NEIGHBOURS` would join, or a window leaves [0, n-1] or holds a zeroed channel. Broad features never block or join. `valley_regions` implements spec 1.5: per side, the lowest point of `_smoothed(counts)` strictly between the target and its nearest counting neighbour on that side (or, with no neighbour that side, the group-style window of a group of one), window `VALLEY_WINDOW_FWHM` target found FWHM wide centred there; group = [target]; None when a side has neither.

- [ ] **Step 1: Write the failing tests** (synthetic spectra, flat or sloped continuum, Gaussians, Poisson noise, found peaks from `peak_search.search` or constructed with the same attributes):

```python
def test_isolated_peak_gets_windows_2p5_to_4_fwhm_out():  # bg_left == (c-4F, c-2.5F), bg_right == (c+2.5F, c+4F), group == [target], kind "group"
def test_close_neighbour_joins_the_group():  # neighbour 4F away, 30 % prominence -> group == [target, neighbour]; right window starts 2.5 F_n beyond it
def test_weak_neighbour_does_not_join():  # 3 % prominence -> group == [target]
def test_broad_feature_neither_blocks_nor_joins():  # broad=True neighbour in the window -> group == [target], windows as isolated
def test_more_than_three_neighbours_gives_no_group():  # comb of 5 strong peaks at 3F spacing, target in the middle -> None
def test_window_off_the_spectrum_edge_gives_no_group():  # target 3F from channel 0 -> None
def test_zeroed_channel_in_window_gives_no_group():  # variance given, variance_floor array with 0 inside the would-be right window -> None
def test_valley_windows_sit_at_the_minima():  # target between two strong peaks 5F away: each window centred within 1 channel of the smoothed minimum, width 1.0 F
def test_regions_unchanged():  # peak_search.regions on an existing fixture returns exactly what it returned at e9c4886 (record the value in the test)
```

- [ ] **Step 2: Run** `.venv/Scripts/python.exe -m pytest -q tests/test_local_regions.py` — expected FAIL (ImportError).
- [ ] **Step 3: Implement** in `peak_search.py`.
- [ ] **Step 4: Run** the new file plus `tests/test_peak_search*.py` — expected PASS.
- [ ] **Step 5: Commit** `feat(7.4.6): local group and valley background regions`.

---

### Task 4: `refit_source_lines` uses the groups

**Files:**
- Modify: `auto_calibrate.py` (`refit_source_lines`, `RefitOutcome`, new helpers; constants `TIE_WIDTH_TOLERANCE`, `WIDTH_TREND_TOLERANCE`, `SUSPICIOUS_CHI2`)
- Test: `tests/test_refit_local_background.py` (new)

**Interfaces:**
- Consumes: Task 1 `fit_peaks(..., width_ties=...)`, Task 2 `PeakResult.context`, Task 3 `group_regions`, `valley_regions`, `LocalRegions`.
- Produces: `RefitOutcome.suspicious` — list of energies (keV) of exported lines whose fit was flagged; `summary()` adds `"{n} fit(s) with a suspicious background ({e1:.1f}, {e2:.1f} keV)"` (use the module's `_plural`); `outcome.results`/`pairs` unchanged in meaning; the target is `peaks[0]`, group neighbours have `context=True`, pinned beside lines keep `context=False`.

Per claimed line, in this order (spec Decisions 3), first success wins:
1. `group_regions` + pinned beside lines (the existing beside rule, positions fixed, width tied to the target with ratio 1.0);
2. the same group without beside lines;
3. `valley_regions` (target only, plus beside lines inside its region as today);
4. today's `peak_search.regions` single-peak fit with `fit_background=False` (exactly today's call);
5. counted `failed`, or `skipped` when `regions` returned None.
Steps 1-3 call `fit_peaks(..., fit_background=True, link_widths=False, width_ties=...)`. Ties (spec 1.4, Decisions 4): neighbours free; the target free when it is the strongest admissible group peak; else tied to the strongest group peak whose found width is within `TIE_WIDTH_TOLERANCE` of `expected_widths` (the refit's existing `widths` over the found photopeaks) at its channel, with ratio = expected(target) / expected(source). A step-1-3 fit that `_settle` would call runaway for the TARGET counts as a failure of that step (fall to the next step), not as runaway.
Sanity gate after all fits (spec 4, Decisions 5): trend = `expected_widths` through the fitted FWHMs of targets whose width was free; flag a target off it by more than `WIDTH_TREND_TOLERANCE`, or with `reduced_chi2 > SUSPICIOUS_CHI2`, or from step 4 whose windows fail the 5-FWHM distance test (`_windows_near(result, limit=5.0)`: each window's outer edge within 5 fitted FWHM of the outermost peak of `result.peaks` on that side). Flagged fits stay exported.

- [ ] **Step 1: Write the failing tests** (synthetic, energy == channel via `Calibration(kind="linear", a=0, b=1)` as in `tests/test_refit_neighbours.py`):

```python
def test_line_between_two_strong_neighbours_is_fitted_with_them():  # curved continuum (quadratic), target 25 % of neighbours, neighbours 5F each side: area within 3 % of truth; the old regions() area off by > 5 % (CONTROL); result.peaks[1:] context True
def test_weak_target_borrows_its_width():  # target 15 % of its neighbour: fitted target fwhm == neighbour fwhm * expected ratio within 1e-6
def test_off_trend_neighbour_is_not_a_tie_source():  # neighbour is a 1.4x-wide doublet stronger than target: target width free
def test_group_fit_failure_falls_back_to_valley_then_old_windows(monkeypatch):  # force steps 1-3 to raise: result equals today's regions() fit; no extra skipped/failed
def test_suspicious_fit_is_flagged_and_still_exported():  # one line with a 25 % wrong width -> energy in outcome.suspicious, still in outcome.pairs, summary contains "suspicious background"
def test_isolated_line_uses_local_windows():  # windows at 2.5-4 F
```

- [ ] **Step 2: Run** the new file — expected FAIL.
- [ ] **Step 3: Implement.** Keep the docstring of `refit_source_lines` accurate (it describes the background rule).
- [ ] **Step 4: Run** the new file plus `tests/test_refit_neighbours.py tests/test_auto_calibrate*.py tests/test_audit730_autocal.py tests/test_audit742_s1.py tests/test_caleneff_export.py` — expected PASS. An existing assertion on a refit AREA that moved because the old far window is gone may be updated only with old value, new value and reason in the commit message, listed in the report.
- [ ] **Step 5: Commit** `feat(7.4.6): the automatic refit fits neighbours together under a local background`.

---

### Task 5: LaBr3 fixture, acceptance tests, HPGe comparison

**Files:**
- Create: `tests/fixtures/labr_eu152/EU_ALL_sum_CH0+CH1.txt`, `tests/fixtures/labr_eu152/EU_ALL_sum_calibration.txt` (copy byte-for-byte from `C:/Users/RIG/AppData/Local/Temp/claude/s/871669683305/scratchpad/labr/`, which holds copies of the Drive originals; check sha256 equal to the Drive files at `G:/My Drive/DT5770_DT5780 – проект (указания, бележки, памет)/EU152/analysis/results/`)
- Create: `tests/test_refit_labr_eu152.py`
- Report only: HPGe comparison (no code)

**Interfaces:**
- Consumes: Task 4's `refit_source_lines`, `RefitOutcome.suspicious`; `caleneff_export.committed_peaks`, `share_blended_areas`, `build_rows`; `efficiency.fit_efficiency(E, N, dN, I, dI)` (see `calibration_plot_dialog.py` ~line 84-92 for how points become E, N, dN, I, dI); `channel_axis.rebinned(None, 2)`, `compose`; `sou_io.load_sou("sources/152Eu_LaBr.sou")`.

Pipeline (module-scoped fixture, the program's own route): counts = fixture summed in pairs (x2); `auto_calibrate.calibrate` on them with the source lines; calibration = `calibration.from_points` (quadratic) on the matched (channel, energy) pairs without 40.98, 411.34, 443.97 keV (follow `tests/test_auto_calibrate_real.py::test_refit_covers_the_visible_source_lines`); refit with `excluded=(40.98, 411.34, 443.97)`; then committed_peaks -> share_blended_areas -> build_rows -> fit_efficiency (KRF).

- [ ] **Step 1: Write the tests** (they should pass at once if Tasks 1-4 are right; if one fails, report it — do not loosen a number):

```python
REFERENCE = {121.78: 4312800, 244.70: 1010400, 344.28: 2786500, 778.90: 624400,
             867.38: 201100, 964.08: 545600, 1408.01: 605400}
def test_areas_match_the_local_background_references():  # each within +-3 %
def test_widths_rise_and_sit_in_their_bands():  # fwhm_keV(779) < (867) < (964) < (1408); 19.5 <= 964 <= 21.5; 25.0 <= 1408 <= 27.5
def test_efficiency_points_lie_on_the_krf_curve():  # 779, 867, 964, 1408 each within +-5 % of the fitted KRF; KRF chi2 < 117
def test_no_silent_far_background():  # every exported refit: _windows_near(result, 5.0) or its energy in outcome.suspicious
def test_each_exported_row_is_its_own_target():  # build_rows: one row per exported line, energies unique, no context peak area appears
def test_calibration_matches_the_stored_one():  # sanity: the pipeline's calibration within 0.5 keV of the fixture file's at 122, 779, 1408 keV
```

Energies: match by nearest source line within 1 keV (the .sou energies may differ in the last digit from the table; use the .sou's).

- [ ] **Step 2: Run** `.venv/Scripts/python.exe -m pytest -q tests/test_refit_labr_eu152.py tests/test_labr_eu152_source.py` — expected PASS.
- [ ] **Step 3: HPGe comparison** (report only): run `refit_source_lines` as in `tests/test_auto_calibrate_real.py` on `tests/fixtures/eu152_real.spe` and on `tests/fixtures/eu.spe` at the base commit `4c7eeb4` (use `git worktree add` into the scratchpad, remove it afterwards) and at HEAD; list every line whose area moved by more than 1 % (old, new, %, old and new windows, group size, fallback step used) and any line fitted before but skipped/failed now (must be none: if any, stop and report BLOCKED). Write the table into the task report.
- [ ] **Step 4: Commit** fixture + test file: `test(7.4.6): LaBr3 Eu-152 acceptance for the local refit background`.

---

### Task 6: Help, CHANGELOG, version, PR plot

**Files:**
- Modify: `help_content.py` (How-to and Knowledge Database passages on how the automatic refit chooses its background; grep "background" near "refit"/"automatic", e.g. around lines 3408 and 3574), `CHANGELOG.md` (`## [7.4.6] - unreleased` above 7.4.5), `packaging/windows/installer.iss` (`#define AppVersion "7.4.6"`), `packaging/*/INSTALL.md` example names (as the 7.4.5 version step did: `git show e69d6c6 --stat`), tests that pin the version or the CHANGELOG head (`tests/test_help_content.py` has a 7.4.5 CHANGELOG test: add a 7.4.6 one in the same style, `"## [7.4.6] - "` prefix so freezing does not break it).
- Create: `docs/superpowers/specs/v746-refit-background.png` and the script that makes it, `docs/superpowers/specs/v746_refit_background_plot.py`.

- [ ] **Step 1: Write the failing tests**: Help says the refit fits neighbours together and takes its background 2.5-4 FWHM beyond the outermost fitted peak with a floating line (assert the exact numbers appear, taken from the constants, not hard-coded); Help names the valley fallback and the "suspicious background" summary; CHANGELOG has `## [7.4.6] - ` above 7.4.5 mentioning 867, 964 and 1408 keV; installer.iss reads 7.4.6.
- [ ] **Step 2: Run** them — expected FAIL.
- [ ] **Step 3: Write** Help (plain, exact, fact-checked against Tasks 3-4 code: constants, fallback order, what is flagged and that flagged fits are still exported, that `fit_one` callers keep the old windows), CHANGELOG (what changes for the user first, the before/after table for 867/964/1408 keV with the reference values, the other moved lines, the HPGe changes from Task 5's report), version.
- [ ] **Step 4: Plot**: the script fits the fixture at the base commit's behaviour (`peak_search.regions` + `fit_peaks` default, as `refit_source_lines` did) and at HEAD (`refit_source_lines`), and draws two panels, 900-1050 keV and 1330-1540 keV: data, old background (red dashed) and windows, new background (blue) and windows, new total fit (green). Run it; commit script and PNG.
- [ ] **Step 5: Run** `tests/test_help_content.py tests/test_help_figures.py` and the new tests — expected PASS. Check CRLF of every edited file (Python: count `\n` not preceded by `\r` = 0).
- [ ] **Step 6: Commit** `docs(7.4.6): Help, CHANGELOG, version and before/after plot for the local refit background`.

---

### Task 7: Knowledge Database section on the self-radiation of LaBr3 detectors

Added at the user's request (2026-12-16 23:30): "In the knowledge database, add a section devoted to the self radiation of lanthanum bromide detectors and explain all lines and background which appears from them."

**Files:**
- Modify: `help_content.py` (a new `<h2>` in the Knowledge Database, placed right after "Gain matching two detectors"; it joins the KB's clickable Contents automatically through `_with_contents`), `CHANGELOG.md` (one bullet under `[7.4.6]`)
- Test: `tests/test_help_content.py` (new tests at the end)

**Facts to use (checked; quote no other numbers without a source):**
- 138La: natural abundance about 0.09 %; half-life about 1.0e11 y (measurements 1.01-1.05e11 y). In LaBr3:Ce about 1.5 Bq per cm3 of crystal (measured 1.53(7) Bq/cm3; about 520 decays/s in a 3"x3" crystal).
- Two branches (DDEP evaluation, Bé et al. 2015): electron capture to 138Ba, 65.2(6) %, followed by the 1435.8 keV gamma; beta-minus to 138Ce, 34.8(6) %, followed by the 788.7 keV gamma. The beta spectrum ends at about 260 keV (quoted 258 and 263 keV).
- Electron capture happens inside the crystal, so the atomic relaxation (Ba K X-rays Kalpha 32.1 keV, Kbeta 36.4 keV weighted averages; L about 5 keV; Auger electrons) is absorbed with the gamma: K capture gives a sum peak at 1435.8 + 37.4 (Ba K binding energy) = about 1473 keV; L capture, or a K X-ray that escapes, gives about 1441 keV. At scintillator resolution the two overlap as one broad structure (often quoted as "1436/1468 keV"). On the EU_ALL test spectrum (`tests/fixtures/labr_eu152/`) the search finds it as one peak near 1464 keV, wider than the resolution trend.
- When the 1435.8 keV gamma escapes the crystal, only the atomic relaxation is seen: a low-energy peak near 35 keV (32-38 keV Ba K X-rays plus Auger electrons; measured centroid about 35.5 keV). It lies next to the Sm K X-rays of Eu-152 (about 40-46 keV), which is one reason `152Eu_LaBr.sou` users untick 41 keV.
- Beta branch: the beta is always absorbed in the crystal. With the 788.7 keV gamma also absorbed the two add: a continuum from 789 keV up to about 1050 keV (789 + about 260), not a line. With the gamma escaping, a bare beta continuum from 0 to about 260 keV. A clean 788.7 keV peak appears only in ANOTHER detector (for example the second LaBr3 of a pair) that catches the escaping gamma; likewise an escaping 1435.8 keV gamma gives a true 1436 keV line there.
- Compton continua of the 788.7 and 1435.8 keV gammas inside the crystal add a smooth background below each.
- 227Ac contamination (chemically like La, half-life 21.77 y) and its chain: alpha emitters 227Th, 223Ra, 219Rn, 215Po, 211Bi (alphas 5.0-7.4 MeV), beta emitters 211Pb, 211Bi, 207Tl. Alphas give less light per MeV than gammas (quenching), so they appear as peaks between about 1.5 and 2.5 MeV on the gamma scale. Measured about 0.05 Bq/cm3 in total (BrilLanCe 380 crystal); it varies from crystal to crystal.
- 40K 1460.8 keV (from the surroundings, the PMT glass) falls on the 1441/1473 structure.
- Sources (cite in the section in plain words, as other KB sections cite): DDEP evaluation via F.G.A. Quarati et al., Appl. Radiat. Isot. 108 (2016) 30 (doi 10.1016/j.apradiso.2016.01.017); "Determination of LaBr3(Ce) internal background using a HPGe detector and Monte Carlo simulations", Applied Radiation and Isotopes (published online 2015-12-22), https://www.sciencedirect.com/science/article/pii/S0969804315303328; arXiv:2007.07552 (227Ac and the 35 keV peak).

**What the section must say, besides the facts:** a table, one row per structure (energy or range, origin, shape: line / sum line / continuum / alpha peaks, which branch); what each does to a measurement with SpectraTools: (a) the 789-1050 keV continuum curves the background under 867 and 964 keV, which is why the automatic refit (7.4.6) reads its background beside the peak; (b) the 1441/1473 keV structure is fitted as a neighbour of 1408 keV, never added to a .sou (a listed line would be exported as an efficiency point); (c) the 0-260 keV beta continuum lies under 122 and 245 keV; (d) the 35 keV peak near the Sm X-rays; (e) the self-activity is in every spectrum, so a long background run with no source, on the same detector and gain, subtracted with Add/Subtract (scaled by live time), removes it, at the cost of its statistical noise; (f) in a coincidence (gamma-gamma) measurement with two LaBr3 the self-activity of one crystal is seen in the other: the 788.7 keV gamma in one with the beta continuum in the other gives real coincidences. Link to "Aligning spectra" and "Gain matching two detectors" only where it helps.

- [ ] **Step 1: Write the failing tests**: the KB has an `<h2>` containing "LaBr" and "self" (case-insensitive) placed after "Gain matching two detectors"; it appears in the KB Contents; the section text contains 1435.8, 788.7, 1473, 1441, 35, 1050 (or "1 050"), 260, 1.5 Bq, 227Ac (any markup), 1460.8; it mentions 867 and 964 keV and the automatic refit; CHANGELOG [7.4.6] mentions the new section.
- [ ] **Step 2: Run** — expected FAIL.
- [ ] **Step 3: Write** the section (plain, exact; every number from the list above; no number from elsewhere).
- [ ] **Step 4: Run** `tests/test_help_content.py tests/test_help_figures.py` — expected PASS; check CRLF.
- [ ] **Step 5: Commit** `docs(7.4.6): Knowledge Database section on the self-radiation of LaBr3 detectors`.

---

Controller after Task 7: full suite, final whole-branch review, push `v746-dev`, draft PR (title "7.4.6: automatic refit reads its background beside the peak"; body: the before/after table for 867/964/1408 keV, the other moved lines, the HPGe table, link to the PNG on the branch, test count). No merge, tag, build or release without the user.
