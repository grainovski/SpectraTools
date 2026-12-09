# v7.3.0 — Counting-rate panel in Sort List-Mode γγ Data, step 1

Asked 2026-12-09 (reference plot: CH0 red / CH1 blue rate in 1/s per 10 s
bin against time in s, subrun markers `_0`…`_4`, the selected subrun shaded,
CH0 dropping to 0 near the end of `_4`).

## User decisions (2026-12-09, in answer to questions)

1. **Placement:** step 1 (Input), directly under the Files table.
2. **What is plotted:** only the file selected in the Files table (the
   reference file when nothing is selected).
3. **Time axis:** the run's own clock, i.e. the raw timestamps. CoMPASS
   subrun files continue the clock (measured: `SData_Co60_021226.root`
   ends at 593.496 s, `_1` starts at 593.496 s and ends at 1198.957 s), so
   subrun `_3` naturally sits at ~1800 s. Seconds or minutes (a unit choice).
4. **Shaded range:** the whole time span of the selected file, from its
   first to its last timestamp.
5. **Marker:** a vertical line at the file's start labelled with its
   subrun suffix (`_N` from a trailing `_N` before `.root`; a file with no
   suffix is `_0`), as in the picture.
6. **Ratio:** two numbers, CH1/CH0 total counts for the selected file and
   for all files of the sort together.
7. **Events counted:** only events kept by the step-1 flag exclusion; the
   plot and ratios redraw when an Exclude tick changes.
8. Bin width: user-set (spin box, whole seconds, 1–3600 s, default 10 s)
   (my default; not asked).

## Design

### Data (listmode_io.py)
- `open_listmode` already makes one full chunked pass over every event of
  every file read in step 1. In the same pass build a **1 s histogram per
  (flags value, channel)** on the run clock: bin k covers
  [origin + k, origin + k + 1) s with origin = floor(first timestamp in s).
  Use bincount on a combined index; no second read of the file.
- Keep it on `ListModeFile` as a new optional attribute (e.g. `rate`, a
  small object/NamedTuple: `origin_s`, `t_first_s`, `t_last_s`,
  `flag_values`, `channels`, `counts` int64 array shaped
  [n_flags, n_channels, n_bins]). Constructor keeps working without it
  (`rate=None` default) so other callers and tests are unaffected.
- A pure function computing what the panel draws from a `rate` +
  excluded flag set + bin width (s): bin edges, per-channel counts, and
  rates = counts / (part of the bin inside [t_first, t_last]), so the
  partial first/last bins are not biased low. And a function for kept
  total counts per channel (for the ratios). Both testable without Qt.

### Panel (new module, e.g. `listmode_rate_panel.py`)
- A QWidget with a small matplotlib FigureCanvasQTAgg (~180-220 px tall),
  theme-aware like gain_shift_dialog, controls row: Bin width spin (s),
  Unit combo (s / min), and the ratio label:
  `CH1/CH0 = 1.0312 ± 0.0006 (this file); 1.0298 ± 0.0002 (all 18 files)`
  — numerator X detector, denominator Y detector (gain reference), with the
  actual channel numbers; Poisson ± = r·sqrt(1/a + 1/b). Single file: only
  the "this file" number. A zero denominator shows "—", never inf/nan.
- Lines: step-style per channel; CH0 red, CH1 blue (other channels from a
  fixed palette). Legend. y label "rate (1/s), per <w> s" ; x label
  "time (s)" or "time (min)". Shaded axvspan [t_first, t_last]; x-limits
  padded so the shading edges show; marker line at t_first labelled with
  the subrun suffix.
- Empty state (no file) shows nothing / a short "no file" text, no error.

### Step 1 wiring (listmode_input_dialog.py)
- Panel added under the Files group. Updates on: file list changes
  (`_show_file`/`_refresh`), Files table selection change, Exclude tick
  change (flags table itemChanged on COL_EXCLUDE), unit/bin-width change.
- Keep the selected file across `_fill_files` rebuilds where it still
  exists; default to row 0.
- Step 1 must still fit the screen (listmode_session.fit_to_screen);
  check at 1920×1080 and that it is not squashed.
- Slots never swallow exceptions (existing pattern: QMessageBox.warning).

### Docs
- help_content.py list-mode section (HowTo sec 16): a short paragraph on
  the panel; every claim must match the source.
- CHANGELOG: `## [7.3.0] - unreleased` / `### Added` entry. No AppVersion
  bump.

### Tests (new `tests/test_listmode_rate_panel.py`)
- Histogram == direct numpy computation from `iter_events` on the 30 s
  Na-22 fixture (per channel, per flag value; totals == events_per_channel).
- Partial-bin rate math on a synthetic `rate` object.
- Flag exclusion changes the counts (must-fail control: excluding a flag
  value present in the file lowers the total by exactly its count).
- Ratio and ± formula; zero denominator.
- **Real UI reaches the panel:** open the real step-1 dialog through the
  real operation entry (as tests/test_listmode_main_window.py /
  test_listmode_modeless.py do), load the fixture, assert the canvas has
  one line per channel whose data equal the computed rates, the shading
  span equals the file's first/last timestamps, the marker label, the
  ratio text; tick an Exclude box → redrawn numbers change accordingly;
  select another row (fixture given twice or a second file) → plot follows.
- Same on `Na22_261126_ANI_STEF_180/UNFILTERED/SData_Na22_261126_ANI_STEF.root`
  when present (skip otherwise), and a subrun case on
  `Co60_021226/UNFILTERED/SData_Co60_021226_1.root` when present: marker
  `_1`, span starts at ~593.5 s.
- Full suite baseline 2631 + new tests, 0 failed.
