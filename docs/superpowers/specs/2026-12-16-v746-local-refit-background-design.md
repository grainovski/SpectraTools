# 7.4.6: the automatic refit reads its background beside the peak

Date: 2026-12-16. Requested by the user (Georgi) in a written task with
acceptance tests; approaches and reference values agreed in conversation.
Branch `v746-dev` from `master` `e9c4886` (v7.4.5).

## Why

On a LaBr3 Eu-152 spectrum (summed CH0+CH1, EU_ALL run, rebinned x2),
Operations > Automatic Calibration > OK (refit) > Auto MC Efficiency
Calibration gets the wrong areas for 867, 964 and 1408 keV: +9 %, -11 %
and -14 %. The KRF efficiency curve is then wrong above about 800 keV
(25 % low at 1408 keV, the last point). The cause is how the refit picks
its background:

- `auto_calibrate.refit_source_lines` fits each line with
  `peak_search.regions` (two fixed windows, straight line, TV-style
  `fit_peaks(..., fit_background=False)`).
- `peak_search._clear_window` searches outward from 3.25 FWHM up to
  25 FWHM for a 1.5-FWHM window clear of every found peak and flat to
  `FLAT_SCORE` (a Poisson reduced chi2). At these statistics no window
  near a peak is Poisson-flat, so the search takes the flattest window in
  reach; and a window must be clear of every neighbour, so a line with
  neighbours on both sides reads its background 150-250 keV away. A
  straight line through two such windows does not follow the curved
  continuum under the peak.
- The same happens, less visibly, to 122, 245, 344 and 779 keV: their
  windows today are 55-260 keV out. 779 keV's right window lies beyond
  the 867 keV peak.

## What gets built

### 1. The refit fits a line together with its neighbours (approach A)

For each claimed line (the target), `refit_source_lines` builds a
**group** and fits it in one `fit_peaks` call:

1. **Neighbours that count:** found photopeaks (not broad features) whose
   prominence is at least `WEAK_NEIGHBOUR_FRACTION` (0.05) of the
   target's. Weaker ones are left to the floating background, as the
   weak-neighbour rule already does today.
2. **Grow the group outward, one side at a time.** The candidate window
   on a side is `BG_WINDOW_FWHM` (1.5) wide, its inner edge
   `LOCAL_BG_INNER_FWHM` (2.5) FWHM of the outermost group peak on that
   side beyond that peak's centre (so it spans 2.5-4.0 FWHM). If the
   keep-away zone of a counting neighbour (`_keep_away`, 1.5 of its own
   FWHM) overlaps that window or lies between it and the group, the
   neighbour joins the group and the window moves out beyond it. At most
   `MAX_GROUP_NEIGHBOURS` (3) neighbours join, both sides together.
   Broad features do not block a window and never join a group: the
   floating background absorbs a smooth bump (122 keV's right window sits
   on the 150 keV broad feature in the accepted reference fit).
3. **The fit:** fit region from the left window's outer edge to the right
   window's outer edge; `fit_background=True` (the F5 floating line,
   seeded from the windows); peaks = target first, then the group's
   neighbours, then any listed line with no found peak of its own inside
   the fit region (the existing "beside a fit" rule, positions pinned
   where the calibration puts them, unchanged).
4. **Widths** (needs a new, off-by-default `fit_peaks` option, see 3):
   - a neighbour's width is free (it is a nuisance parameter: on this
     spectrum the "1464 keV" found peak is the unresolved 138La
     1436 + 1468 keV structure, about 1.3x the trend width, and tying the
     target to it widens 1408 keV to 28 keV);
   - the target's width is free when the target is the strongest peak of
     its group (by found prominence);
   - otherwise the target's width is tied to the strongest group peak's
     width times the ratio of their expected widths
     (`expected_widths` over the found photopeaks, which the refit already
     computes): a weak line borrows its width from a strong neighbour
     along the resolution trend (867 keV, 19.1 % of 779 keV's prominence,
     came out 21.4 keV wide and +3.7 % in area with a free width);
   - pinned "beside" lines keep today's rule (width tied to the target's).
5. **Valley fallback.** If the group would need more than
   `MAX_GROUP_NEIGHBOURS`, or a window would leave the spectrum or hold a
   zeroed channel, the windows go into the valleys instead: on each side,
   a window `VALLEY_WINDOW_FWHM` (1.0) target FWHM wide centred on the
   lowest point of the smoothed spectrum (`peak_search._smoothed`) between
   the target and its nearest counting neighbour on that side; fit region
   spanning the two valley windows; floating background; the neighbours
   beyond the valleys are NOT modelled (a peak whose centre lies outside
   the fit region has no data to fix it; its tail at the valley goes into
   the floating background). This deviates from the task's "fit the
   neighbour's tail with it", for that reason. When even a valley cannot
   be found (no neighbour and no room before the spectrum edge), the line
   is skipped, as today.
6. **Isolated lines** use the same code with a group of one: the same
   2.5-4.0 FWHM windows and the floating background. One method for every
   refitted area.
7. **Kept as it is:** the claims (which found peak a line takes), the
   blended-line counting, the "beside a fit" rule, `_settle`'s runaway
   gate, `outcome.pairs` / `results` (the target is always
   `result.peaks[0]`), and `caleneff_export.share_blended_areas`.

### 2. Neighbour peaks are context, not measurements

A neighbour added to a group is modelled only so its counts are not
counted as the target's. It is never exported and must not change blend
sharing:

- Mark it (for example a `context` flag on its `PeakResult`, or a count
  on `FitResult`; builder's call) and leave it out of
  `caleneff_export.committed_peaks`. Pinned "beside" peaks stay in, as
  today (blend_partners relies on them sitting on their line).
- The marked peaks are still drawn and logged as part of their fit.
- On this fixture 779, 867 and 964 keV each build the same triplet; each
  result exports only its own target.

### 3. `fit_peaks` gains width ties (off by default)

A new keyword, for example `width_ties={i: (j, ratio)}` meaning
sigma_i = ratio * sigma_j, with `link_widths=False`. Default `None`:
every existing call, every hand fit and the Fit Parameters panel behave
exactly as before (TV-compatible). Errors of a tied width follow from the
free one. The refit is the only caller that passes it.

### 4. Sanity gate before export

After all lines are fitted, a refit is **flagged** when its target's
fitted FWHM is more than `WIDTH_TREND_TOLERANCE` (10 %) off
`expected_widths` through the targets' fitted widths, or its reduced chi2
is above `SUSPICIOUS_CHI2` (20). Flagged fits are still exported (the
user unticks a point if they disagree); the summary says
"N fits with a suspicious background (E1, E2 keV)". On this fixture the
user should expect 122 keV (chi2/nu ~ 128, the LaBr3 line shape at 4.3 M
counts) and probably 344 and 1408 keV (chi2/nu 30-50) to be flagged; the
areas are right, the shape model is not perfect at these statistics.
`enable_step` is not used (non-goal for now: the floating straight line
meets every reference).

### 5. Scope: `fit_one` keeps the old windows, on purpose

`peak_search.fit_one` (identification pass of auto-calibration, gain
matching, Align) keeps `regions` as it is. Its callers use centroids and
widths for matching and gain, not areas; the identification fits are
replaced by this refit before anything is exported; and the HPGe
calibration, gain-match and Align suites rest on it. The reason goes
into `fit_one`'s and `regions`' docstrings and the CHANGELOG.

## Acceptance (new tests)

Fixture: copy `EU_ALL_sum_CH0+CH1.txt` (16384 ch, one count per line)
and `EU_ALL_sum_calibration.txt` (a, b, c of E = a + b*ch + c*ch^2, ADC
channels) from the project Drive folder
(`G:\My Drive\DT5770_DT5780 – проект (указания, бележки, памет)\EU152\analysis\results\`)
into `tests/fixtures/labr_eu152/`. Rebin by 2 as the GUI does
(`channel_axis.rebinned(None, 2)`, `compose`).

Pipeline, the program's own: `auto_calibrate.calibrate` -> calibration
from the matched pairs without 40.98/411.34/443.97 keV ->
`refit_source_lines(..., excluded=(40.98, 411.34, 443.97))` with
`sources/152Eu_LaBr.sou` -> `committed_peaks` / `share_blended_areas` /
`build_rows` -> `efficiency.fit_efficiency` (KRF).

1. **Areas** (x2 bins) within +-3 % of the references the user accepted
   (local floating background, fit region spanning both windows):

   | keV | reference | (today) |
   |---|---|---|
   | 122 | 4 312 800 | 4 469 113 |
   | 245 | 1 010 400 | 978 906 |
   | 344 | 2 786 500 | 2 691 547 |
   | 779 | 624 400 | 646 861 |
   | 867 | 201 100 | 220 296 |
   | 964 | 545 600 | 489 196 |
   | 1408 | 605 400 | 518 656 |

   (867/964/1408 agree with the user's own hand fits, 201 600 / 550 100 /
   601 700, within 0.8 %.)
2. **Widths:** fitted FWHM of 779 < 867 < 964 < 1408 keV; 964 keV in
   19.5-21.5 keV; 1408 keV in 25-27.5 keV.
3. **Efficiency:** 779, 867, 964 and 1408 keV each within +-5 % of the
   KRF curve; KRF chi2 below 117 (today's). chi2/ndf ~ 1 not required.
4. **No silent far background:** for every exported refit, each window
   lies within 5 FWHM of the outermost MODELLED peak on its side (the
   target, or the group neighbour beyond which the window sits), or the
   fit is flagged. (The task said "of the target's centroid"; with
   neighbours fitted in the group, the window necessarily lies beyond
   them, which is the point of the design. Agreed reading: no window
   jumps over an unmodelled neighbour.)
5. **Context peaks are not exported:** the rows built for the fixture
   hold one row per exported line; no row from a neighbour peak.

## Do not break

- Full suite `pytest tests/` green, in particular `test_labr_eu152_source.py`,
  `test_auto_calibrate*.py`, `test_auto_calibrate_real.py` (HPGe
  `eu152_real.spe`), `test_caleneff_export.py`, `test_refit_neighbours.py`,
  `test_gain_match*.py`, `test_align*.py`. An existing test that pins a
  refit AREA from the old far-window background may be updated only with
  the old and new values and the reason in the commit, and is listed for
  the user.
- HPGe fixtures (`eu152_real.spe`, `eu.spe`): report every refitted area
  that moves by more than 1 %, with the reason. A line fitted today must
  not become skipped or failed.
- `fit_peaks` defaults unchanged (hand-placed markers: fixed two-window
  line, TV-compatible).

## Deliverables

- Code: `peak_search.py` (group building, valley windows; new constants
  documented like the existing ones), `auto_calibrate.py`
  (`refit_source_lines`, summary), `peak_fit.py` (`width_ties`),
  `caleneff_export.py` (context peaks out of `committed_peaks`).
- Tests and fixture as above.
- Version 7.4.6 (`installer.iss` and the version files the 7.4.5 freeze
  touched), CHANGELOG `[7.4.6]`, Help (`help_content.py`) where it
  describes how the automatic refit chooses its background (How-to and
  Knowledge Database), fact-checked against the code.
- A draft PR from `v746-dev` with the before/after table for
  867/964/1408 keV and a plot of 900-1050 and 1330-1540 keV with the old
  and new backgrounds (the PNG committed under `docs/`, linked from the
  PR body). No tag, build or release without the user's word.

## Decisions from the builder check

1. **Which width places the windows:** the found peak's own width
   (`peak.fwhm` from the search), the same unit `regions` and `_keep_away`
   use today. The window's inner edge is 2.5 found FWHM of the outermost
   group peak on that side beyond its centre, and the window is 1.5 found
   FWHM of that peak wide. On HPGe the search width is about 1.8x the
   fitted one, so this keeps HPGe windows close to today's distance
   (3.25 found FWHM) and the HPGe changes smallest.
2. **The rule is authoritative, not the reference grouping.** On the
   fixture 1298 keV (prominence 650, over 0.05 x 10156) joins the
   1408 keV group by rule; the prototype gave -1.6 % from the reference,
   inside +-3 %. The references check the result, not one grouping. The
   PR plot shows what the code does.
3. **Fallback order when a fit fails:** group fit with the beside lines ->
   the same group without the beside lines -> valley windows -> today's
   single-peak `regions` fit (old windows) -> counted `failed` (or
   `skipped` when even `regions` finds no background). So no line fitted
   today becomes skipped or failed. A result from the last-resort old
   windows is flagged unless it passes acceptance 4's distance test.
4. **Tie source:** the strongest group peak, by found prominence, whose
   found width is within `TIE_WIDTH_TOLERANCE` (25 %) of the found-width
   trend at its channel (`expected_widths` over the found photopeaks); a
   neighbour off the trend (an unresolved doublet such as "1464 keV") is
   never a tie source. If no admissible group peak is stronger than the
   target, the target's width is free.
5. **Sanity-gate trend:** `expected_widths` through the fitted widths of
   the targets whose width was FREE only. Tied targets are then judged
   against that trend like every other.
6. **Pinned "beside" lines:** ratio 1.0 to the target's width, today's
   behaviour (`test_refit_neighbours.py` unchanged).
7. **Persistence:** the `context` mark is stored as an optional field of
   the saved fit record (absent = not context, so old files load as
   before; no schema version change if the loader already tolerates a
   missing optional field, otherwise the builder says so). Width ties are
   not stored: a reloaded or hand-refitted group fit behaves as an
   ordinary fit with the normal defaults. Calibrate from Fitted Peaks
   therefore still leaves context peaks out after a reload.

## Left to the builder

- Data structures for the group and for marking context peaks.
- The exact valley search, within the rule above.
- How the summary lists flagged lines.

## Calls I made (for the user to check)

- Flagged fits are exported and listed, not dropped (a hard chi2 cut of
  20 would drop 122 keV, the lowest efficiency point).
- `fit_one` keeps the old behaviour (section 5).
- Broad features neither block a window nor join a group.
- Valley fallback does not model the neighbours beyond the valleys.
- Window-distance test measured from the outermost modelled peak
  (acceptance 4).
- Version 7.4.6 (a fix to the refit, like the other 7.4.x releases).
