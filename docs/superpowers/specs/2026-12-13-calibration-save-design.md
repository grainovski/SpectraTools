# v7.4.1 -- short design
# Part 1 -- save calibration coefficients to TXT

## Intent
Write the energy calibration coefficients to a plain TXT file so the same
calibration can be loaded later and applied to another spectrum, without
redoing the calibration. Released as a small revision, **v7.4.1** (user).

## Decided by the user
- **Where:** a Save button in the **Calibration dialog**
  (`calibration_dialog.py`; Operations > Calibration..., toolbar "Load
  Calibration..."), next to the existing "Load from file..." button.
- **Format:** option 1 -- plain numbers, one per line, no header or
  comments. The same format "Load from file..." already reads.
- **Reader change:** the reader decides the kind from the number count:
  **2 numbers = linear, 3 numbers = quadratic.** Loading sets the
  Linear/Quadratic choice in the dialog; it no longer depends on which
  radio button was selected beforehand.

## Design
- **Save** writes `a`, `b` for a linear calibration (2 lines) and `a`, `b`,
  `c` for a quadratic one (3 lines). *Claude's reading of "3 lines": a
  linear calibration is saved as 2 lines so that loading it brings back
  "linear"; writing 3 lines always would make every saved linear
  calibration load as quadratic with c = 0.*
- Save writes **what is in the fields**, validated exactly as OK validates
  them (finite numbers, b != 0); an invalid field shows the same warning
  and nothing is written. Numbers at full precision (`repr`, round-trips
  bit-exactly). Default file name from the spectrum name,
  `<spectrum>_calibration.txt`, in the spectrum's folder (Claude's call).
- **Reader** (`calibration.read_coefficients_file`): drop the `quadratic`
  argument; blank lines ignored, UTF-8 BOM stripped, non-numeric and
  non-finite values rejected as today; **any count other than 2 or 3 is an
  error** naming the file and the count. Returns the values; the dialog
  sets the radio from `len(values)`. The only caller is the dialog.
- Loading a saved efficiency file (the other path through "Load from
  file...") is unchanged.

## Non-goals
- No header, comments, or kind keyword in the file.
- No save button in the Energy Calibration plot window.

## Tests
Round-trip (save then load) for linear and quadratic, bit-exact; reader
infers the kind from 2 / 3 numbers regardless of the radio; 1 and 4
numbers rejected; old 2- and 3-line files load; invalid fields block the
save; existing reader tests updated for the dropped argument.

---

# Part 2 -- gain-shift tracking with a Calibration run (also v7.4.1)

## Problem (user report, 2026-12-13, with screenshots)
Sort List-Mode step 3: peaks from a **Calibration run**
(`SData_Ani_Stefan_Eu152_021226.root`, Eu-152), data to sort Co-60
(`SData_Ani_Stefan_Co60_031226_135_0..4.root`). "Measure and review..."
fails for every later file ("CH0: no straight line pairs the two ...") and
the Use boxes cannot be ticked. Cause: `gain_shift.reference_peaks` always
takes the gain match's included pairs as the reference lines -- with a
Calibration run those are the calibration source's lines at the
calibration run's positions, which the data files do not contain. The
locked boxes are correct behaviour for a failed measurement; the
measurement looked for the wrong lines.

## Decided by the user: approach A
The calibration run acts as a "file 0" that only sets the gain match (the
CH1 -> CH0 map). **Tracking is done against file 1 of the data:** with
"Calibration run" selected, the reference lines are the peaks found in
**file 1's own CH0 and CH1 singles**, and files 2..N are each moved onto
file 1's scales (straight line per detector) before the calibration run's
map is applied -- the same correction chain as with This run.

Limitation, stated in the UI: file 1 is *assumed* to share the
calibration run's detector gains; nothing checks it (different sources
usually share no line). A gain difference between the calibration run
and file 1 is carried equally into every file. With "This run" nothing
changes.

## Design
- `gain_shift` gets the reference lines from a source chosen by the peak
  source: This run -> the gain match's included pairs (unchanged);
  Calibration run -> peaks found in file 1's singles (`session.singles`),
  per detector, above step 3's low-channel cutoff (on CH1 carried through
  the gain's straight-line part, as today), same sensitivity as step 3.
- The measurement key (`reference_key`) must change when the reference
  changes: it includes which reference was used and, for file 1's peaks,
  their centroids -- so a switch between This run and Calibration run, or
  a new calibration run, marks earlier measurements stale. Every place
  that compares keys (`gain_match_dialog`, `gain_shift_dialog`,
  `listmode_session`) goes through one function (fix every route).
- Texts: the step-3 tracking checkbox/tooltip, the status line and the
  Gain-Shift Tracking window's intro say which reference is in use; with
  Calibration run they say file 1's own lines are the reference and file 1
  is taken to be on the calibration run's scale.
- Needs file 1's singles; if they are not sorted yet the status says so
  instead of failing (as the existing "not sorted yet" text does).

## Tests (part 2)
Real data where present: Eu-152 calibration run + Co-60 files -> every
later file measured and applicable (skip naming the files when absent).
Synthetic: drifted later files corrected onto file 1 with a calibration
run whose lines are absent from the data; This run unchanged
(existing tests stay green); key changes when switching the peak source;
the UI reaches it (Measure and review in calibration-run mode gives
tickable Use boxes).

---

# Part 3 -- re-anchor a calibration-run gain match to the data (v7.4.1)

## Problem (user report with plot, 2026-12-13)
Co-60 data gain-matched with the Eu-152 calibration run: CH0 and
gain-matched CH1 singles disagree by tens of channels at 1173/1332 keV.
Measured on this machine with `SData_Ani_Stefan_Eu152_021226.root` +
`152Eu_LaBr.sou` (8 pairs) against `SData_Ani_Stefan_Co60_021226_180*.root`:
CH1 mapped lands 17-58 channels below CH0 (linear map) / 17-35 (quadratic).
The detectors' gains differ between the calibration run and the data
(plausibly rate-dependent LaBr3 PMT gain); the map is right for the Eu run.

## Decided by the user
Re-anchor, **on by default** when peaks come from a Calibration run.

## Design
- Step 3, peaks from Calibration run: a checkbox **"Re-anchor the map to
  this run's own lines"**, checked by default (hidden/irrelevant with This
  run).
- Re-anchoring: find peaks in file 1's CH0 and CH1 singles (step 3's
  sensitivity and low-channel cutoff), map the CH1 peaks through the
  calibration map P, pair them with the CH0 peaks (gain_match.pair_peaks
  on the mapped centroids, so its ambiguity refusal applies), and fit a
  straight line A: ch0 = a0 + a1 * P(ch1) to the pairs. The map used for
  the sort is **A after P** (CH1 -> P -> A). Needs **>= 2 pairs**; with
  fewer, the step says why and the unanchored map is used.
- The final map stays a GainMatch the rest of the program already
  handles (map_histogram, composed_x_map, save/load coefficients, meta):
  composing a linear A with P of order 1 or 2 gives a polynomial of the
  same order, so it is stored as ordinary coefficients; the anchoring
  pairs and A's coefficients are kept alongside for the summary, the fit
  plot and the matrix metadata.
- The coefficients line and the fit plot show the anchoring (lines used,
  A, residuals at the anchor lines); the sort log/meta records
  "re-anchored to file 1: ch0 = a0 + a1 * P(ch1) at N lines".
- Tracking (part 2) then carries files 2..N onto file 1's scales; file 1
  itself is now tied to the data by the anchor, not assumed.

## Tests
Synthetic: a calibration map plus data whose CH1 gain is offset -> after
re-anchoring the data's lines land on CH0 within their errors; fewer than
2 common lines -> unanchored map + reason; checkbox default on; This run
unaffected. Real data (skips naming the files when absent): Eu-152 run +
Co-60 180 files -> 1173/1332 keV agree within 1 FWHM/10 after anchoring
(before: > 15 channels).

---

# Part 4 -- summed singles follow the matrix rebin (v7.4.1)

Today the summed singles (several files, step 5) are always sent at full
resolution. **Decided:** if the X and Y rebin factors are **equal** (f > 1),
both summed singles (CH0 and gain-matched CH1, both on CH0's scale) are
rebinned by f (exact block sums) and sent with the rebinned channel axis
(channel_axis.rebinned), so the main window shows detector channels, not
bins. If the factors **differ**, they stay at full resolution and the
step's text/summary says why. "Send summed singles" follows the same rule.
One-file sorts (no summed singles) unchanged. The list-mode send path
(`session.send_spectra` -> `MainWindow._add_listmode_spectra`) learns to
carry an optional channel axis per spectrum.

---

# Part 5 -- send a projection from the matrix window (v7.4.1)

A **"Send Projection"** button beside Activate Cut in the matrix window
sends the projection the X/Y selector currently shows to the main window,
with its variance (`projection_variances`) and its channel axis
(`channel_axes[axis]`, so a rebinned matrix keeps its binning), through
`MainWindow._add_combined_spectrum`. Name path-shaped like the cut's:
`<root>_<axis>_projection<ext>` (no extra dots, so auto-log files do not
collide). Symmetrized matrices: allowed (X and Y identical, the existing
note says so).

---

## Release
v7.4.1: CHANGELOG entry, version bump, the usual build -> install ->
smoke-test -> publish sequence, only on the user's explicit ask.
