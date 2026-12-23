# Changelog

All notable changes to SpectraTools are documented here, starting from
version 2.0.0. Dates are when the version was frozen and released, not
when individual pieces of work happened.

## [7.5.0] - 2026-12-23

Sort List-Mode γγ Data now works with any number of detectors: it reads
from the data which ones there are and pairs each with every other. The
release also carries the corrections of a full audit of the program, its
speed and its Help pages. **Some numbers move**, mostly uncertainties; they
are listed first under Changed. Tests: 3442 (was 3216).

### Added

- **Three or more detectors in one sort.** Every digitizer input with events
  in the first file is a detector; the program never asks how many there
  are. With three or more, step 1 lists them, all ticked, and sorts every
  detector pair into one matrix (untick one to leave it out, or choose a
  single X detector to sort one pair as before). Each detector is
  gain-matched onto one reference, its later files are tracked for gain
  shifts, and its time offset is measured from the prompt peaks and taken
  off, so that one prompt window serves all pairs. Step 5 can also write the
  matrix of each detector pair. Two-detector data sort as before. HowTo 16
  and "Coincidences of several detectors" in the Knowledge Database explain
  it.
- **Several digitizer boards.** Channel n of every board used to be taken for
  one detector. The board is now read, and an input of a second board is
  named with it.
- **The status bar gives the worst residual** after Calibrate from Fitted
  Peaks, as the Help always said it did.

### Changed -- numbers that move

- **Peak fits with the usual two-region background:** the errors of
  position, FWHM and the other parameters now include the uncertainty of the
  background regions, as the areas' have since 7.4.0. FWHM errors grow by up
  to about 1.4 times with narrow regions, position errors by a few percent,
  and the calibration weights with them.
- **Full area:** its error left out the FWHM's own uncertainty, which is the
  larger part for a weak peak on a high background; there it was several
  times too small.
- **Integration:** FWHM errors are half of what they were. TV leaves a factor
  of 2 out of the conversion, and so did this program. The errors of the
  centroid, FWHM and skewness of the background and net layers treat the
  fitted background line as one line, as the area's already did.
- **Fits with Left tail or Step** could end on a mirrored shape (a negative
  sigma) while the normal one was reported and drawn; the model is now the
  same for both signs. A tail or step fraction that reaches its limit no longer
  stops the other parameters short of their best values. Most such fits are
  unchanged, a few change visibly, and a few very weak multiplets are now
  refused. Plain Gaussian fits give the same values as before.
- **Fit background with a held Level or Slope:** the held coefficient is exact
  and no longer borrows the error of the marked regions.
- **Radware efficiency:** the applied curve is the mean of Monte Carlo refits,
  many of which stopped in a worse minimum than the fit itself. It moves by up
  to 11% (at 2448 keV) on a real Ra-226 calibration, by nothing visible on
  Eu-152. KRF is unchanged.
- **Examine in the efficiency window** quotes the same uncertainty as the band
  beside it (widened by the Birge ratio); it was several times smaller.
- **Projections of a symmetrized matrix** from a .mtx, ROOT or CoMPASS file
  allow for the doubled diagonal in their errors, as cuts already did. A cut
  whose background shares channels with its gate no longer counts the shared
  channels as independent.
- **Add or Subtract with the same spectrum twice** gives the right variance.

### Fixed -- list mode and gain matching

- The time bins follow the ticks of the two detectors sorted; a third
  detector with a finer clock used to leave bins that can never be filled and
  a wrong random weight.
- Gain-shift tracking and re-anchoring refuse a drift outside 0.8 to 1.25: a
  missing line could be replaced by the backscatter peak, reported as
  corrected and applied. With coefficients loaded from another run, files 2
  onwards are no longer pulled away from file 1.
- A peak whose position error is unknown no longer dominates the gain fit, and
  the saved coefficients name the run they come from.
- info.txt of a different run is never taken, subruns count their run's live
  time once, and a file replaced on disk is sorted again.

### Fixed -- matrices, spectra and calibration

- **Normalize Spectra** on a marked region sums the same channels of every
  spectrum when their bin widths differ, and skips a spectrum that reads zero
  or less there instead of turning it upside down.
- Symmetrize offers "one scale" only when the axes' offsets agree as well as
  their bin widths. Show Heatmap works for long, thin matrices. A matrix
  file changed while it is being opened, or too big for the cache, no longer
  spoils the cache.
- Pressing OK in Calibration... keeps the fitted calibration's covariance, on
  which every keV uncertainty depends. Suggest remaining does not give one
  energy to two peaks, and a refused automatic calibration leaves the
  energies you assigned.
- A held Fit parameter keeps its full value, not the six digits shown, and
  follows a change of calibration; so does the matrix panel's table. Fits with
  an undetermined tail can be loaded again. Refitting a double-clicked
  automatic fit keeps its tied widths and context marks. The LaTeX table
  rounds to the uncertainty.
- Lines whose intensity in the .sou file is only a placeholder (10000 ±
  100000 in na24.sou, 511 keV in na22.sou) are not points of the efficiency fit; the CalEnEff
  export keeps them.

### Fixed -- files and the main window

- A ROOT file with several cycles of a histogram opens and reloads the newest
  one, and lists each object once; older cycles are not offered.
- Save Spectrum writes to a temporary file first, so a failed save leaves the
  old file intact. .spk refuses counts beyond its 32-bit cells. The CalEnEff
  export keeps significant digits for small areas. .n42 files with an unknown
  encoding are reported instead of stopping the whole batch, and a calibration
  written with extra zero terms is read.
- Marks stay on the plot after a redraw and move with the active spectrum when
  one is added or closed; before, Fit could use them at another channel.
  Hiding and showing the only spectrum keeps the view. Reload after Align,
  Multiply or Normalize clears the fits made on the changed counts. Opening a
  file that is already open says so.

### Faster

- Opening a .mtx matrix for the first time: about 3 times (4.5 s to 1.5 s for
  8192 x 8192).
- A large JSON matrix no longer freezes the window while it is read: the
  longest pause fell from seconds to below 0.1 s.
- Tailed multiplet fits about 1.5 to 3 times, a pass over list-mode files about
  a quarter, applying an efficiency about 2 times and once for all spectra
  instead of once each, and sending list-mode singles draws the plot once.

### Help pages

- Corrected against the program and the literature: the origin of the step
  under a peak, the Radware join, how closely KRF and Radware agree and how wide
  the band is, when a flat background is exact, when a variance is larger than
  its counts, the LaBr3 electron-capture figure and its citation. The HowTo
  describes what Ctrl+C, Multiply, Normalize, Go To and Save really do.

## [7.4.7] - 2026-12-17

The Knowledge Database section on the self-radiation of LaBr3 detectors
now shows it: an illustrative spectrum with every structure of the
section's table named. No result the program computes changes.
Tests: 3216 (was 3213).

### Added

- **An illustrative spectrum in "Self-radiation of LaBr3 detectors"**
  (Knowledge Database, new Figure 10): a simulated background spectrum of a
  3"x3" LaBr3:Ce crystal with its parts drawn apart -- the 138La electron
  capture branch (35 keV relaxation peak, 1435.8 keV Compton continuum,
  1441/1473 keV sum structure), the beta-minus branch (0-260 keV beta alone,
  789-1050 keV beta plus gamma), 40K from outside and the 227Ac-chain alphas
  at 1.5-2.5 MeV -- each structure of the section's table named on it. The
  time-window figure is now Figure 11.

## [7.4.6] - 2026-12-17

The refit that Automatic Calibration runs on OK, and so the areas that
CalEnEff and the efficiency fit receive, now reads each line's background
beside the line instead of in windows searched 150-250 keV away. On a
LaBr3 Eu-152 spectrum the areas of 867, 964 and 1408 keV were +9.6 %,
-10.3 % and -14.3 % off the areas measured by hand under a local
background; they are now within 2.1 % of it. A fit you make by hand, the
Fit Parameters panel and every other caller of `fit_peaks` are unchanged.
Tests: 3213 (was 3147).

### Changed

- **The refit fits a line together with the neighbours whose tails reach
  its background.** The two background windows are 1.5 found widths
  wide and lie 2.5 to 4 found widths beyond the outermost peak of the
  group on each side; the background is a straight line floating in the
  fit. A neighbour is a found photopeak at least 5 % as prominent as the
  line; at most 3 join. An isolated line gets the same windows. The line's
  width is free when it is the most prominent peak of its group, otherwise
  tied along the width trend to the most prominent neighbour within 25 %
  of the trend that is more prominent than the line; the width stays free
  when there is none. Neighbours' widths are free.
- **Fallback chain**, the first step that gives a fit wins: 1 the group
  with the listed lines that have no peak of their own pinned beside it;
  2 the group without those lines; 3 valley windows (1 found width wide,
  at the lowest point between the line and its nearest neighbour), the
  line alone, first with the pinned lines beside it, then without them; 4 the old searched windows with the fixed line, so no line
  fitted before is skipped or failed now. A step 1 to 3 fit that the final
  width-trend check drops as a runaway is fitted again from the next step;
  a runaway at step 4, or with no further step that fits, is dropped and
  counted as before.
- **A "suspicious background" summary.** A refit is flagged when its width
  is more than 10 % off the trend through the freely fitted widths, its
  reduced chi-squared is above 20, or it came from step 3 or 4 with a
  window whose outer edge is farther than 5 fitted widths from the peaks.
  The status bar ends with, for example, "2 fits with a suspicious
  background (121.8, 344.3 keV)". Flagged fits are still exported. On the
  HPGe Eu-152 spectrum 14 fits are flagged: 7 for a reduced chi-squared
  above 20 on a strong line (121.8, 244.7, 344.3, 778.9, 964.1, 1085.8,
  1408.0 keV), 3 for one above 20 on a weak line (295.9, 564.0, 688.7), 3
  for a step 4 window more than 5 fitted widths out (488.7, 503.5, 810.5;
  reduced chi-squared 1.1 to 3.5) and 1 for its width (1457.6). Nine of
  the ten chi-squared flags were already above 20 with the 7.4.5 fits;
  the line shape has no HPGe tail. 1085.8 keV (596, beside the 1089.7 keV
  line) is not that.
- **Neighbours fitted only as context are marked in exports**: `"context":
  true` in JSON Lines, a trailing `context` column ("yes") in CSV, a dagger
  beside the peak number in LaTeX with a caption note. They are drawn and
  logged with the fit, marked as context in an export and never
  efficiency points, and do not change how blended areas are shared.
- **Load Fits, re-run, re-runs a refit's fits as the same fits.** A saved
  fit now stores its width ties (`width_ties`, written only when a width
  was tied), and the re-run passes them back to the fit and keeps each
  peak's context flag. Before, a re-run (forced when the saved spectrum was
  binned differently) fitted tied widths freely and turned context peaks
  into ordinary ones: on the HPGe Eu-152 refit the areas of 1292.8 and
  416.0 keV moved by +5.3 % and -3.9 % and 11 fits lost their context
  flags. Now every area comes back within 0.001 %. Older files, without the
  key, load as before.
- **Kept on purpose:** the identification pass of Automatic Calibration,
  gain matching and Align use `peak_search.fit_one` and its searched
  windows as before; they need centroids and widths, not areas.

### Numbers

LaBr3 Eu-152 (summed CH0+CH1, rebinned x2), refit areas against the areas
measured by hand under a local background (before = 7.4.5, now = 7.4.6):

| line (keV) | reference area | before | now |
|---|---|---|---|
| 121.78 | 4312800 | +3.6 % | 0.0 % |
| 244.70 | 1010400 | -3.1 % | 0.0 % |
| 344.2 | 2786500 | -3.4 % | +0.1 % |
| 778.7 | 624400 | +3.6 % | -1.4 % |
| 866.39 | 201100 | +9.6 % | +1.3 % |
| 964.05 | 545600 | -10.3 % | +2.1 % |
| 1408.01 | 605400 | -14.3 % | -0.9 % |

Widths now rise with energy (778.7 < 866.4 < 964.1 < 1408.0 keV);
before, 964 keV (18.5 keV) was narrower than 867 keV (22.3 keV).

HPGe Eu-152 (33 lines fitted before): 12 move by more than 1 %, all by the
local group: 367.79 (+3.3 %), 416.02 (+1.4 %), 586.27 (-3.6 %), 656.49
(+3.4 %), 719.35 (-4.2 %), 867.38 (-1.1 %), 919.34 (+1.3 %), 1005.27
(+3.2 %), 1085.84 (+2.7 %), 1212.95 (+1.9 %), 1249.94 (-2.3 %) and 1292.78
keV (-17.7 %). The last is a correction: the old fit modelled 1292.78 keV alone, so
its fit region took in the tail of the 1299.14 keV line; the new fit
includes 1299.14 keV as a neighbour. 674.64 keV is
exported now (one runaway fewer); no line that was fitted is lost.

### Help

- How to, section 12, and the Knowledge Database, "How the automatic
  refit chooses its background": the group, the windows, the widths, the
  fallback chain, the flag, and that the identification pass is
  unchanged.
- Knowledge Database, "Self-radiation of LaBr3 detectors": the
  lines and backgrounds of the 138La decay and the 227Ac chain in the
  crystal, and what each does to a measurement.

## [7.4.5] - 2026-12-16

Align Spectra to Peak on four or more regions now maps each spectrum by a
weighted quadratic x' = a + b*x + c*x^2, so a gain that is not linear is
corrected too. Two or three regions give the 7.4.4 straight line and one
region the stretch, with results unchanged. The How-to page has a
clickable Contents list.
Tests: 3147 (was 3121).

### Changed

- **Four or more regions: the quadratic map.** With four or more
  alignment regions every other visible spectrum is re-binned by
  x' = a + b*x + c*x^2 in detector channels, fitted by weighted least
  squares to its lines and the active spectrum's (weight
  1 / (sigma_ref^2 + (b + 2c*x)^2 sigma^2), iterated until a, b and c
  settle), with the same count-conserving split of counts and variance as
  the straight line; counts pushed off either end are reported as before.
  The message gives a, b and c with their errors and the reduced
  chi-squared with regions - 3 degrees of freedom (n regions, n - 3),
  for example
  x' = -19.96(13) + 1.02991(33)·x − 0.00000396(16)·x², χ²/ν 0.98
  (c is printed with its sign as the operator; n/a when a centroid has no
  usable error and the quadratic is fitted unweighted, and then c is shown
  to 3 significant digits instead of 4 decimals); above 1 it enlarges the errors by its square root, below 1
  it never shrinks them. A line more than 2 FWHM from the fitted quadratic
  is pointed out as "... channels off the quadratic through all regions,
  check it." (the spectrum is still aligned).
- **A quadratic that turns back is refused.** If the slope b + 2c*x is
  zero or negative anywhere in a spectrum's channel range, that spectrum
  is skipped and named with the reason ("... turns back (is not strictly
  increasing) within channels ..."); the others are aligned. The width
  and 0.8-1.25 gain checks use the local slope b + 2c*x at the mean of
  the spectrum's line positions in place of b. Undo Alignment puts back
  the saved spectra as for the other maps.
- The Align Spectra to Peak tooltip names the three maps: the stretch
  (one line), a + b·x (two or three regions), a + b·x + c·x² (four or
  more).

### Help

- How to, section 5: when the quadratic is used, an example of its
  status line, that the curve is fixed only between the outermost regions
  and can bend beyond them, the turns-back skip with an example reason,
  the local-slope checks, Undo; step 4 of the region procedure says what a
  third and a fourth region add. The sentences saying the map is always a
  straight line are rewritten.
- Knowledge Database, "Aligning spectra": the quadratic, its weights,
  errors (strongly correlated; not to be combined in quadrature) and
  chi-squared with regions - 3 degrees of freedom; how fast its error
  grows beyond the outermost regions in a worked example; when a parabola
  turns back and why a real non-linearity does not.
- How to: a clickable Contents list after the shortcut tables, linking
  the shortcut sections and the 17 step-by-step guides, with a "Contents"
  back-link after each guide.

## [7.4.4] - 2026-12-16

Align Spectra to Peak can now align on two or more regions, correcting a
gain and an offset together with a weighted straight line x' = a + b*x.
Tests: 3121 (was 3061).

### Added

- **Align on two or more regions.** Mark a region with R (and its two B
  regions, if wanted) and press Ctrl+K (Operations > Add Alignment
  Region) to store it; repeat for each line; then Ctrl+J. An R region
  still marked when Ctrl+J is pressed is used as well, so the last Ctrl+K
  is optional. Stored regions are drawn as numbered orange bands. They are
  kept in detector channels, so switching the active spectrum, closing or
  reloading a spectrum, clearing the marks or turning the calibration off
  and on leaves them. Ctrl+Shift+K (Operations > Clear Alignment Regions)
  forgets them. A region that overlaps a stored one is not added.
- **The straight-line map.** Every other visible spectrum is re-binned by
  x' = a + b*x, fitted by weighted least squares to its lines and the
  active spectrum's (weight 1 / (sigma_ref^2 + b^2 sigma^2), iterated on
  b), with the same count-conserving split of counts and variance as the
  stretch; counts can now be lost at either end. The message gives a and b
  with their errors, for example x' = -31.08(19) + 1.03118(37)·x. With
  three or more regions it also gives the reduced chi-squared of the line
  (n/a when a centroid has no usable error and the line is fitted
  unweighted); above 1 it enlarges the errors by its square root, below 1
  it never shrinks them. A line more than 2 FWHM from where the fitted
  line puts it is pointed out (the spectrum is still aligned).
- **What is refused.** A spectrum is aligned only if every region's line
  is found in it and passes the one-line checks, with b in place of g
  (width 0.67-1.5x the active FWHM / b, b within 0.8-1.25); otherwise it
  is skipped and named with the reason (and the region, when one region's
  line failed). Align aligns nothing when two regions overlap, when a
  region's line cannot be fitted in the active spectrum, or when two lines
  in the active spectrum are closer than 5 times the larger FWHM. The
  stored regions are cleared after an alignment that aligned a spectrum and
  kept otherwise. Undo Alignment reverses the map as it does a stretch.
- One region (an R region alone, or one stored region and no R mark)
  aligns exactly as in 7.4.3: a stretch about channel 0.

### Help

- How to: the shortcut table lists Ctrl+K and Ctrl+Shift+K; section 5
  has a step-by-step procedure for aligning on two or more regions, and
  the one-line text says where it differs.
- Knowledge Database, "Aligning spectra": the straight line, its weights
  and errors, chi-squared, and the refusals. Figure 8 has a second row: a
  gain and offset drift aligned on one region and on two.
- Knowledge Database: a clickable table of contents under the title,
  built from the page's headings, with every section (h2) and
  subsection (h3) linked and a small "Contents" link at the end of each section.

## [7.4.3] - 2026-12-15

Fixes from the two 2026-12-14 audits of 7.4.2 (the code and the Help
pages). Fits of multiplied or normalized spectra report correct errors,
and Align refuses a runaway line fit instead of using it.
Tests: 3061 (was 2919).

### Fixed -- numbers that move

- **Fit errors on a multiplied or normalized spectrum.** The fit never
  let a channel's variance fall below 1, which is one count only in an
  unscaled spectrum. That floor now scales with the spectrum (factor
  squared), up as well as down. At a factor of 0.01 the area errors were
  about four times too large (pull width 0.27, reduced chi-squared 0.02;
  now 0.91 and 0.97). Spectra scaled up with empty channels change too.
  This applies to every fit, automatic calibration and Align, and to
  Integration's background line. Spectra of plain counts fit exactly as
  before.
- **Efficiency-corrected spectra** use one count divided by the
  efficiency squared, channel by channel. With a background of 0.3
  counts per channel and an efficiency of 0.01, reduced chi-squared was
  1412 and is now 0.68, as on the raw spectrum. Channels the correction
  sets to zero (below 50 keV) are left out of fits, Integration and the
  peak search; a background region wholly inside them is refused with the
  reason. A line just above 50 keV therefore needs its background marked
  above 50 keV.
- **Add and Subtract** take the larger of the two spectra's floors.
- **Align Spectra to Peak refuses a fit that does not describe the
  peak** (moved by more than half the found width, or more than twice as
  wide). On a LaBr Eu-152 spectrum a runaway fit at channel 2858 had
  given a factor wrong by 1.1% without a note. A spectrum is now skipped,
  with the reason, when its factor is outside 0.8-1.25 or its line's
  width does not match the active one (ratio outside 0.67-1.5). A much
  more coarsely binned spectrum can be skipped for that reason.
- **The peak search uses a spectrum's propagated variance**, so automatic
  calibration finds the same peaks after Multiply. A LaBr spectrum gave 8
  peaks as counts but 3 at x0.01 and 305 at x10; it now gives 8 in each
  case. The automatic background windows use the variance as well: on a
  x10 copy they had moved for most lines, shifting areas by 1.8 standard
  deviations in the median.
- **Automatic fits of matrix cuts give different areas from 7.4.2**,
  because they use the same windows: on cuts of two real matrices by
  about one standard deviation in the median and sometimes several. The
  automatic compression can change too. Peaks of known area put into
  those cuts come out closer to the truth than before (median pull -0.90
  -> -0.41 and -1.55 -> -1.18). Added or subtracted spectra can change in
  the same way. Fits with marks you set yourself are not affected.
- **Rebin no longer moves the energy axis of the other open spectra.** It
  rescaled the calibration all spectra share; it now gives the rebinned
  spectrum its own channel axis. Reload puts the file's axis back. Fits
  saved in 7.4.2 on a rebinned spectrum load at the wrong channels in
  7.4.3, because their file does not say that it was rebinned.
- **A .txt file that starts with a byte-order mark** (as some Windows
  editors write) lost its first count, shifting every channel by one.

### Changed

- **A marked region is now the fit region when aligning.** Crowded lines
  that could not be aligned before can be: 4 of 5 such lines in a test
  HPGe Eu-152 spectrum. Background regions (B) are used when marked.
- **Align's message shows each factor with its uncertainty**, for example
  x1.0123(4).
- **Plain .txt spectra.** Skipped text lines are now counted in the status
  bar (lines starting with # are comments). A decimal value or several
  numbers on one line is refused, naming the line: such lines used to be
  skipped, which shifted every later channel.
- **Saving a rebinned spectrum or a cut** says that the file does not hold
  the channel scale, so the present calibration will not fit it when it
  is opened again.
- **Add and Subtract refuse a rebinned spectrum together with one that was
  recorded at that binning**, because the second one's channel scale is
  unknown. The message gives two ways round it.

### Help

- How to and the Knowledge Database were corrected throughout: what the
  tail fraction r means, coincidence matrices and gate background, Rebin,
  Load Fits, the checkboxes, the shortcut tables and the .txt rules.
- New Knowledge Database sections on aligning spectra and on gain
  matching two detectors.
- Three new figures (alignment, gain matching, time windows). The matrix
  and calibration figures were redrawn, and the pages follow a dark
  browser theme.

## [7.4.2] - 2026-12-14

New Operations > Align Spectra to Peak and Undo Alignment for gain drift
between runs, and Reload Spectrum no longer keeps a stale variance.
Tests: 2919 (was 2877).

### Added

- **Align Spectra to Peak (Ctrl+J) and Undo Alignment (Ctrl+Shift+J) in
  the Operations menu.** Mark a line in the active spectrum (hold R, click
  once for a channel or twice for a region); every other visible spectrum
  is stretched by g = p(active) / p(other) about channel 0, where p is the
  fitted line position, so the line sits at the same channel in all of
  them. A region is the search window in every spectrum; with a single
  channel the window is +-3 FWHM around the line fitted in the active
  spectrum, so a drift of more than a few FWHM needs a region mark.
  Either way each spectrum is searched over at least +-2 of its own bins
  around the expected position. In each other spectrum the peak found
  nearest the line fitted in the active spectrum is fitted. The counts
  are shared out among the new channels in proportion to the overlap, so
  totals are kept apart from counts pushed past the last channel
  (non-integer counts; the variance is split the same way, so a Poisson
  spectrum stays Poisson).
  The active spectrum and hidden spectra never change; fits on aligned
  spectra are cleared. A spectrum without a usable line is skipped and
  named with the reason; counts pushed past the last channel are reported
  only above 0.5% of the spectrum's counts (summed as absolute values); a
  note appears when a search window held two lines, or when the line
  taken lies more than 2 FWHM of the active line from where it was
  expected (that spectrum is still aligned). Aligned spectra keep their
  own binning and take the active spectrum's calibration; only those
  binned like the active spectrum can then be added with Add Spectra,
  which refuses different binning. Undo Alignment restores the last
  alignment only, not a spectrum changed since (multiplied or reloaded,
  for example); closing a spectrum drops it from Undo.

### Fixed

- **Reload Spectrum resets the variance.** It now takes the variance the
  file gives (Poisson, if none), so a multiplied, normalized or aligned
  spectrum reloaded from its file is no longer fitted with the variance
  of its old counts.

## [7.4.1] - 2026-12-13

A calibration run's gain match now fits the data it sorts: CH1's Co-60
lines, 33-35 channels below CH0's on the Eu-152 map, land on CH0's after
re-anchoring, and every later file is tracked again instead of failing.
Tests: 2877 (was 2808).

### Added

- **Save to file... in the Calibration dialog.** It writes the energy
  calibration in the fields to a plain text file, one number per line --
  two lines for a linear calibration, three for a quadratic one -- at full
  precision, so Load from file... gives back exactly the same numbers and
  the calibration can be applied to another spectrum later without
  calibrating again. The fields are checked as OK checks them. The file
  name offered is the spectrum's (or the matrix's) with
  `_calibration.txt`, in its folder.
- **Re-anchor a calibration run's gain match to the data.** In Sort
  List-Mode step 3, with Calibration run selected, a new box "Re-anchor
  the map to this run's own lines", ticked by default, pairs the lines
  both detectors show in file 1 after the calibration map P and fits a
  straight line A to them; the sort uses A after P. On an Eu-152
  calibration run and Co-60 data from two LaBr3 detectors, CH1's 1173 and
  1332 keV lines landed 33 and 35 channels below CH0's without it and on
  top of CH0's with it. With fewer than two common lines the calibration
  run's map is used as it is and the step says why. The map plot, the
  sort log and the JSON metadata show the anchoring.
- **Send Projection in the matrix window.** A button beside Activate Cut
  adds the projection shown (X or Y) to the main window as a spectrum,
  with its variance and channel axis, so a rebinned matrix's projection
  keeps its binning.

### Changed

- **Load from file... in the Calibration dialog reads the kind from the
  file:** two numbers are a linear calibration, three a quadratic one,
  and loading sets Linear or Quadratic to match. It used to follow
  whichever was selected before. Any other count is refused, naming the
  file.
- **Summed singles follow the matrix's rebin.** After a sort of several
  files, when X and Y are rebinned by the same factor the two summed
  singles sent to the main window (and Send summed singles) are rebinned
  by it too, with exact bin sums and the rebinned channel axis; with
  different X and Y factors they stay at full resolution and the summary
  says why.

### Fixed

- **Gain-shift tracking with a calibration run.** With peaks from a
  Calibration run, Measure and review... looked for the calibration
  source's lines in the later data files, which need not contain them, so
  every later file failed and could not be used. The reference is now
  file 1's own lines (its CH0 and CH1 peaks, with step 3's sensitivity and
  low-channel cutoff); each later file is put onto file 1's scales and
  then the calibration run's gain match is applied. Changing the
  reference (peak source, sensitivity, cutoff) marks earlier measurements
  stale. With This run nothing changes.
- **Back to step 3 keeps the calibration run.** Going Back to step 3
  after a sort started the step afresh with This run selected, so the
  tracking measurements went stale, Measure and review... looked for the
  calibration source's lines again, and any refit dropped the
  re-anchoring. Step 3 now comes back with the calibration run, the
  re-anchor box, and the sensitivity and cutoff as they were last set.

## [7.4.0] - 2026-12-10

From the 7.3.0 audit (docs/audits/2026-12-10-v730-audit.md).

### Fixed

- **Peak volume uncertainties now include the background's.** With the
  default fixed background (Fit background unticked), each peak's
  uncertainty, and the net total's, now carries how far the volume moves
  when either background region's level moves by its own uncertainty,
  propagated through the fit to first order. They used to treat the
  background as exact and came out about 1.5 times too small when the
  background is comparable to the peak (pull spread 1.36 -> 1.03 over 600
  replicas). `full_area_err` adds each region's effect on the net volume
  and on the background under the peak before squaring, so nothing is
  counted twice. Positions, widths and volumes are unchanged.
- **A peak's volume uncertainty no longer depends on the sign of its
  fitted width.** When a weak peak's sigma ended up negative, the per-peak
  uncertainty used the wrong sign of the amplitude-width correlation and
  could be up to 4 times the net total's for the same single peak.
- **A free width is kept between 0.3 of a bin and the fit region's width**,
  and a fit whose width ends on either limit is refused with the reason
  instead of reported (weak peaks could return widths of 1e7 channels).
  Fixed widths are never limited.
- **Apply efficiency keeps the uncertainties of a spectrum loaded from a
  file.** It now starts from the Poisson variance and divides by the
  efficiency squared; before, the corrected spectrum had no variance and
  later fits treated N/eps as Poisson, understating errors by up to
  2.7 times where the efficiency is below 0.3.
- **Calibration coefficient uncertainties** come from the peak positions'
  own uncertainties, enlarged by sqrt(chi2/nu) when the points scatter
  more than that, never shrunk -- the same rule as the efficiency fit. The
  old residual-scaled estimate was erratic with few points (the slope's
  uncertainty was off by a factor of up to 100 at three points). A weighted
  calibration through exactly the minimum number of points now reports
  them; an unweighted one still needs more points.
- **Peak energies include the calibration's own uncertainty** when the
  calibration was fitted in the program (display, Fit Results, export).
  A calibration typed in or read from a file carries no covariance, so
  there the uncertainty is the position's alone, as before.
- **Gain matching's quadratic extension** now uses the same code as
  auto-calibration's, including its refusal to pair past the curve's
  turning point. Its reach beyond the paired range is 0.75 of that range
  (auto-calibration: 0.25), since scintillator gain matches have lines
  0.4-0.5 of the range beyond the straight-line pairs.
- **List-mode sort: a Flags change that only later files are affected
  by now makes step 3 measure their gain shifts again.** It used to keep
  each later file's singles and gain shift from before the change, so
  step 5 summed singles sorted with the old exclusions and corrected the
  file with a shift measured on them.
- **Counting-rate panel:** the partly covered first and last bins, which
  can read high on a slow channel because the span starts and ends on an
  event, no longer set the plot's vertical range.

- **Auto-calibration no longer swaps Co-56 3253.5 and 3273.1 keV** on a
  germanium detector with a few per cent of curvature. A pair far above
  all the others is now checked against their quadratic too, and dropped
  when another source line is clearly nearer: all 8 such swaps in a
  1195-run sweep are caught, no other result changed.

### Changed

- **Fits that reach the 50-iteration limit are restarted once** from
  where they stopped (TV stops there). On hard tailed fits this reaches
  the true minimum where the single run often did not (21 of 100 strong
  left-tail fits were short of it; none now). A fit that stops again with
  chi-squared still falling is marked with a warning in Fit Results and
  the export. Fits that converge within 50 iterations are unchanged.
- **Integration fits a straight line through both background regions**
  instead of pooling a flat density across them (TV's way), and the net
  area's uncertainty comes from that line's own uncertainty summed over
  the region. On a sloping background with unequally wide regions the
  pooled density was biased (25% with regions of 5 and 20 channels on a
  1%/channel slope); on a flat one the two agree closely. Ctrl+B with a
  fit region but no peaks previews this line.
- **List-mode sort with gain-shift tracking reads each later file once**
  when it can: step 3 keeps the pairs of the later files (packed, up to
  32 MiB, less when memory is short) and step 5 uses them. 16-19% faster
  on the 18-file Co-60 run at the default pairing range; identical
  matrices and singles.
- **Auto-calibration searches the spectrum once.** Run and the refit on
  OK reuse the search the dialog already made for the live peak count:
  2.8-4.5 times faster, same result.
- **List-mode sorting:** pairing is about 1.8 times faster (same pairs, in
  the same order, so matrices are byte-identical); summing several files'
  matrices and subtracting randoms 1.4-1.7 times faster; the rate
  histogram is no longer copied for every chunk (4.8-12 times faster on
  week-long runs). The rate panel redraws once per change, and a typed
  bin width takes effect on Enter or when the box loses focus.
- **Held marking keys** in a matrix window (C, G) and in step 4 of the
  list-mode sort (P, R) are released only by releasing that key, as in
  the main window; releasing some other key no longer drops them.
- **Step 3 of the list-mode sort** opens Load Source in the folder last
  used for a source, like the other calibration dialogs, and its small
  gain-map plot is drawn as in the gain-match fit window (numbered
  pairs, hollow when unused).
- **Calibrating from fitted peaks with a source loaded weights each point
  by its total energy uncertainty**: the centroid's, through the slope,
  and the line's own literature dE, in quadrature (the fit is repeated a
  few times, since the slope enters the weight). A line quoted only to a
  keV no longer pulls the calibration. Without literature uncertainties
  the result is identical to before.
- Internal: duplicated code merged (held keys, source picker, pan, Add
  and Subtract, gain map, peak-fit area errors, quadratic extension) and
  unused code removed; no behaviour change beyond the items above.

## [7.3.0] - 2026-12-10

### Added

- **Counting-rate panel in Sort List-Mode γγ Data, step 1.** Under the
  Files table, each channel's rate (events per second; CH0 red, CH1
  blue) in the file selected there -- the first file when none is --
  is plotted against the run's own clock, the raw timestamps, so a
  CoMPASS subrun file sits where its clock continues the previous
  file's. Only the events the Flags table keeps are counted, and the
  plot redraws when an Exclude tick changes. The bin width is set in
  whole seconds (1 to 3,600 s, 10 s by default) and the time axis in
  seconds or minutes. The file's span, first to last timestamp, is
  shaded, with a dashed line at its start labelled with its subrun
  number (_1 for SData_<run>_1.root, _0 for a file without one). Each
  bin is divided by the part of it inside that span, so the first and
  last bins are not biased low. Beside the plot, CH(X)/CH(Y) -- the X
  detector's kept events over the Y detector's -- with its Poisson
  uncertainty, for the file and, with several files, for all of them
  together. The counts are taken per second, Flags value and channel in
  the pass that already reads each file, so nothing is read again.

### Changed

- Step 1's File box puts its short fields side by side (five rows
  instead of nine), and the Flags table no longer grows taller than its
  rows need, to make room for the counting-rate panel on a 1080-pixel
  screen.

## [7.2.1] - 2026-12-09

### Fixed

- **Automatic calibration no longer keeps a straight-line pair the
  quadratic clearly contradicts.** On a strongly curved spectrum the
  straight line could pair a peak with a neighbouring line a few keV
  away -- the 3273 keV Co-56 peak with the 3253.5 keV line -- and every
  straight-line check agreed, because the pairing was consistent with
  the line. Once the identification is accepted, each straight-line pair
  is now judged against a quadratic through the other pairs; a pair it
  misses by more than half an expected peak width is dropped, and the
  quadratic step can pair the peak again. Of several contradicted pairs
  the one whose removal leaves the rest most consistent goes first, at
  least six pairs always remain, and if more than a quarter are
  contradicted the quadratic is not trusted and nothing is dropped. The
  status line says how many pairs were dropped. Germanium spectra and
  gain matching are unchanged.

### Changed

- Gain matching and the automatic calibration's compressed peak search
  share one implementation of block-summing and the compressed-to-full
  channel conversion. Results are unchanged.

## [7.2.0] - 2026-12-09

### Added

- **`152Eu_LaBr.sou`, an Eu-152 source file for LaBr<sub>3</sub> and other
  wide-peak detectors.** It has the Sm K X-ray line at 41 keV -- the
  strongest peak in a LaBr<sub>3</sub> Eu-152 spectrum, and missing from
  `eu152.sou` -- lines too close to separate merged into one, and lines
  weaker than 5% of 121.78 keV left out. With `eu152.sou`, gain matching
  "by source" found no consistent gain on a LaBr<sub>3</sub> run and
  automatic calibration refused it; with this file both identify the
  lines. Twelve bundled source files now.

### Changed

- **Automatic calibration finds wide peaks.** The peak search only reports
  peaks up to 60 channels wide, so on a 16k-channel LaBr<sub>3</sub>
  spectrum it found nothing above about 450 keV. The search now runs at
  the compression the gain match would choose (1, 2, 4 or 8) and every
  fit is still made at full resolution. The status line says when it
  compressed; the dialog's live peak count searches the same way.
  Germanium spectra are searched at full resolution as before.
- **Lines a straight line misses are paired under a quadratic.** Once the
  straight-line identification has passed every check, further lines are
  paired along a quadratic through the pairs -- only where the choice is
  unambiguous, and never past the curve's turning point or far beyond the
  paired range. Germanium results are unchanged; gain matching does not
  use it.
- On a non-linear detector, tick **Quadratic** in the review: with a
  straight line the refit on OK puts 1408 keV about 50 channels off its
  peak on a LaBr<sub>3</sub> run and leaves it out.

## [7.1.2] - 2026-12-03

### Fixed

- **Singles sent by a sort wait while a dialog is open.** Since 7.1.1 a
  sort's results arrive even while another dialog is open. So the
  gain-matched singles sent on leaving step 3 (or step 5) could replace
  the previous ones while Add/Subtract or Multiply was open. That dialog
  keeps the list it was opened with: if you chose the singles there, the
  result was built from the ones just replaced, while the main window
  already listed the new ones under the same name. Now singles sent
  while any dialog is open (Windows' file picker too) are added once it
  closes, in the order they came.

## [7.1.1] - 2026-12-03

### Fixed

- **A dialog opened while a job runs no longer holds its result back.**
  Since 7.0.3 the main window and the other windows can be used while a
  sort step or a progress bar is open, so you could open an ordinary
  dialog meanwhile -- File > Open's file picker, Rebin's factors, a
  message box, the gain-shift review. When the job finished, its progress
  bar then stayed at 100% and what came next (the next sort step, the
  matrix panel of Open Matrix, Rebin or Symmetrize, step 5's summary and
  Finish, the gain-matched singles) did not appear until you closed that
  unrelated dialog. The same held for a step's Next pressed while a
  dialog of another window was open. Now the result appears as soon as
  the job has finished, with the dialog still open.
- **Back in a sort step works while another window's job runs.** Since
  7.1.0 it said "Another job is still running"; going back starts no job.
  Next still says so: leaving a step may start one.

## [7.1.0] - 2026-12-03

The fixes from a full audit of 7.0.4 for scientific and statistical
correctness, stability and speed. Three change numbers you may have
recorded: Add/Subtract/Multiply results are no longer rounded,
Integration's net-area error is larger where the background regions are
short, and gain matching accepts some runs it used to refuse. The default
Fit is unchanged.

### Added

- **Model weights** (Fit Parameters panel, main window and matrix panel,
  off by default). The default fit weights each channel by the square
  root of its own counts, as TV does; on weak peaks that biases the area
  low (by 3-6% for a few hundred counts on a low background). Ticked, the
  fit is repeated with weights from the fitted curve until it stops
  changing, which removes the bias (area pulls -0.45 and -0.65 sigma
  become +0.03 and -0.01). A spectrum whose propagated variance differs
  from its counts (a background-subtracted cut, a cut of a
  random-subtracted sort, an Add/Subtract or Multiply result) keeps that
  variance. The text report and the fit records say which weighting each
  fit used, and Fit Results notes it when Model weights was on; fits
  saved by earlier versions restore without Model weights, their
  weighting shown as "not recorded".

### Changed

- **Add, Subtract and Multiply keep fractional counts.** Every channel was
  rounded to a whole count, which biased scaled operations where counts
  are low: a background scaled by 0.4 and subtracted at one count per
  channel left 29% of it in the result, and Multiply by 0.4 at one count
  per channel lost 29% of the counts. Normalize no longer truncates a
  fractional reference value either. Saving such a spectrum to .txt or
  .spk rounds to the nearest whole count (the fraction used to be cut
  off, which also affected matrix cuts); .spe keeps the values (as
  float32), and they are rounded when the file is loaded again.

- **Integration's net-area error includes the full uncertainty of the
  background.** The background area is the pooled background density
  times the n channels of the fit region, so its variance is n² times the
  density's; it was n times, as in TV. Net-area errors grow, the more the
  shorter the background regions are compared with the fit region -- by
  37% for a 31-channel peak with 20 background channels, where the error
  pulls went from a spread of 1.37 to 1.00. This deliberately departs
  from TV.

- **One job at a time.** While one of these progress bars is up (the
  sort's own, opening a matrix, a matrix panel's Rebin or Symmetrize),
  starting
  another job, a new sort, or the sort's Next/Back says "Another job is
  still running. Wait for it to finish, then try again." Before, the
  second job could keep the first one's progress window, and the main
  window with it, on screen until the second had finished -- for a whole
  sort. With a sort open but only a non-sort job running (opening a
  matrix, Rebin, Symmetrize), quitting now asks the usual "A list-mode
  sort is open. Cancel it and quit?" instead of refusing.

- **Sort List-Mode γγ Data reads each file once**, singles and pairs in
  one pass (about 27% less time), and step 5 reuses the later files' singles
  that step 3's gain-shift measurement already sorted.

- **Saving a .mtx is 2-2.5 times faster** for dense matrices (an 8192 x
  8192 matrix: 11.7 s to 5.5 s) and about 1.3 times for large sparse
  ones, with byte-identical files. Loading a SpectraTools JSON matrix
  checks its values faster.

### Fixed

- **Gain matching (step 3) and gain-shift measurement refused some runs
  with narrow lines.** One-channel noise spikes in the sparse
  high-energy tail outnumbered the real peaks and got them rejected as
  too narrow or too broad. Fits too weak to mean anything (area under
  five times its error, or under 1% of the strongest) are now set aside
  before the lines are identified: on a simulated germanium-width Na-22
  set, step-3 refusals fell from 15 in 60 runs to 1 and later-file
  refusals from 9 in 45 to 4 in 59, with no wrong match either way.
  Automatic energy calibration is unchanged, and so are the results on
  the real Na-22 runs that were measured before.

- **Measure and review... froze the program** while it measured the
  later files (about 12 s per file at sensitivity 2; the sorting already
  had a progress bar), with nothing on screen. Sorting and measuring now
  run behind one progress bar, file by file. An unexpected error there,
  in Measure all again or in Remove file is now reported (in the review
  window's status line, or in a message box) instead of looking like
  nothing happened.

- **The sort settings log** now records the seeds of each later file's
  corrected singles, prints "(no error)" for gain coefficients that have
  none (it printed "+/- 0"), and a write that fails half-way no longer
  leaves a partial block in the log.

## [7.0.4] - 2026-12-02

Sort List-Mode γγ Data no longer blocks the main window, every plot of
it zooms, and each sort leaves a plain-text log of its settings.
(7.0.3 was a test build only; its changes are listed here.)

### Added

- **Sort settings log.** Every sort that runs to the end (step 5 of Sort
  List-Mode γγ Data), even one where writing a file fails, appends a plain-text record of the sort to `<base>_sort_log.txt`
  in the output folder: date, SpectraTools version, input files,
  detectors, excluded flags, pairing range, gain-match coefficients and
  peak pairs, each later file's gain shift and whether it was used, the
  time windows and w, rebin and compression factors, files written with
  their sizes (or the error), pair counts, totals, seeds and the
  gain-matched singles sent to the main window (by this sort, or by step
  3). Every number the JSON metadata also holds is taken from it, so the
  two cannot disagree; the log adds the settings the JSON does not record.
  Earlier sorts of the same base stay above, so it is a history. A log
  that cannot be written never fails the sort; the summary says why.

- **Zoom on every plot of Sort List-Mode γγ Data**: the singles (step 2),
  the gain-match plot and its Show spectra... and Show fit... windows
  (step 3), the gain-shift review and the time-difference plot (step 4).
  Each has the toolbar (Home, Back, Forward, Pan, Zoom to rectangle), and
  the mouse wheel zooms the horizontal axis about the cursor (up in, down
  out, never past the full range). The horizontal zoom is kept when a plot
  is redrawn after a refit or a ticked pair (the vertical range is drawn in
  full again); Home returns to the full view. A click on
  a peak picks it only while neither Pan nor Zoom is on. Step 3's plot
  area (its three plots together) keeps at least 380 pixels of height
  under the toolbar, and each step opens at its natural size (step 2 at
  its own), no larger than 90% of the screen unless its minimum size needs
  more.

### Changed

- **The main window can be used while Sort List-Mode γγ Data is open.**
  Its steps used to block every other window until the sort was
  finished or cancelled; now the spectra, matrix panels and menus can be
  used alongside it -- also while a progress bar is running (pairing,
  gain matching the singles, sorting and writing) and while the
  gain-shift review is open (both now block at most the sort's own
  window). The
  step windows no longer stay on top of the main window: click a window
  to bring it forward. Starting a second sort while one is open says so
  and brings the open step forward instead; quitting asks before
  cancelling an open sort, and while a sort job is still running it
  refuses to quit and says so (the job cannot be stopped half-way) -- quit
  again when it has finished.

- **Send summed singles** (step 5 of Sort List-Mode γγ Data, several
  files) now sends the summed singles **gain-matched**: the Y detector
  (CH0 by default) as the gain reference and X mapped onto its scale (raw
  when step 3 skipped the gain match) -- the same two spectra the
  sort sends by itself, which it replaces rather than duplicates. Until
  now it sent both detectors' summed singles unmatched, so CH1 sat on its
  own gain beside CH0 and the summed spectra looked as if the gain
  matching had failed.

### Fixed

- **A maximized matrix panel gives its height to the projection.** On a
  matrix with the "Variance: P + w²R" label (background-subtracted
  sorts), maximizing the panel shared the extra height between the plot
  and the button row and toolbar, which drifted down the window with
  empty space around them. The plot now takes all of it. The calibration
  and efficiency windows had the same layout and get the same fix.


- **Measure and review...** (step 3, gain-shift tracking) did nothing when
  pressed: the button's click handed its "checked" flag to the window as
  "do not show", so the review window never opened and the status line
  under the button never changed. It now opens the review window every time. The
  7.0.2 tests had called the function directly, never through the
  button; a new test presses the button itself.

## [7.0.2] - 2026-12-02

Step 3 of Sort List-Mode γγ Data (gain matching) gets two large windows
for judging the peaks and the fit, and a several-file sort can follow the
gain drift from file to file.

### Added

- **Show spectra...** (Pairing box): a large window with the CH1 and CH0
  singles the peaks come from and CH0 with the gain-matched CH1 over it.
  Every fitted peak is marked -- pairs in the fit as filled numbered
  triangles, pairs left out hollow, and, after **Find and pair peaks**,
  peaks found but not paired as grey crosses.
- **Show fit...** (Fit box): the residuals with error bars and the map,
  large, numbered as the table.
- In both windows a click on a numbered peak or point includes or excludes
  that pair, like its Use box; the fit, the table, the small plots and both
  windows follow at once. Clicks do nothing while zoom or pan is on.
- **Gain-shift tracking** for a sort of several files (step 3, **Later
  files (*n*): gain shift**). The gain match is still made on the first file.
  With tracking on, **Measure and review...** finds the ticked pairs' lines
  in each later file's singles, in both detectors, and fits one straight
  line per detector that puts the file onto the scale of the lines the
  gain match was made from (the first file's own with **This run**; a
  calibration run's or the loaded coefficients' run's otherwise, which the
  first file is taken to share).
  A table and a plot show each file's shift at every line before anything
  is sorted; a file can be sorted uncorrected (untick Use) or removed from
  the sort, and a file whose lines cannot be found or paired is shown as
  failed and sorted uncorrected. Step 5 applies CH0's line and, for CH1, its line and
  then the gain match as one map, so each CH1 value is dithered once rather than
  twice; the summed singles are corrected too. The JSON metadata record,
  for each later file, whether it was corrected and, if so, both straight
  lines (`input_files[].gain_shift`; the CH1 line is the shift before the
  gain match), and whether tracking was on (`gain_shift_tracking`, in a
  sort of several files).

### Changed

- **Dependencies are pinned.** `requirements.txt` and
  `requirements-dev.txt` now name the exact version of every library in
  the build, so rebuilding a tagged release bundles the same libraries.
  Where the Windows and Linux builds differ (each build host resolved its
  own), each has its own line, and the pins record what each released
  build contains. The PySide6 (<6.9) and matplotlib (<3.12) ceilings and
  their reasons are kept.

## [7.0.1] - 2026-11-29

Follow-ups to the list-mode sort: matrices can be rebinned with different
factors on X and Y, the error bars of a random-subtracted matrix now
include the subtraction's own uncertainty, and the gain-matched singles go
straight to the main window. Spectra, fits and calibrations are untouched.

### Added

- **Rebin X and Y independently.** Step 5 of Sort List-Mode γγ Data has
  **Rebin X by** and **and Y by** (×1 to ×64, each axis its own factor) for
  the `.mtx`, the sparse JSON and Open result; the line beside them gives
  the size in bins. A rebinned file carries its binning in its name,
  `<base>_x4.mtx` for ×4 on both axes or `<base>_x2y8.json` for ×2 on X
  and ×8 on Y. The dense CoMPASS-style JSON can give Y its own compression
  factor too (`<base>_x16y32.json`). Counts are summed exactly. In Open
  result and the JSON files each axis reads in ADC channels, so a peak
  keeps its channel; a rebinned `.mtx` records no factor and reopens one
  bin per channel, so open the JSON to keep the ADC axis.
- **Rebin... in the Matrix panel**, for any open matrix (`.mtx`, CoMPASS
  or SpectraTools JSON, ROOT, a sort result, a symmetrized matrix): choose
  the X and Y factors and the result opens in a new window, the original
  left as it is. Bins at the end of an axis that do not fill a whole new
  bin -- a CoMPASS ROOT matrix has 1023 -- are left out and the counts in
  them reported. A symmetrized matrix is rebinned with one factor on both
  axes, so it stays symmetric. Memory is checked first.
- **The subtraction's variance is kept.** The sort now keeps each cell's
  variance, Var = P + w²R, beside S = P − w·R. Step 5's summary gives its
  total; both JSON files store it; Open result and File › Open Matrix hand
  it to the Matrix panel, which shows **Variance: P + w²R**. Projections
  and cuts of such a matrix take their error bars from it, a cut as
  Var(net) = Var(cut) + f²·Var(bg); Symmetrize and Rebin carry it along.
- **Gain-matched singles in the main window.** Leaving step 3 with Next
  adds CH0's singles and CH1's singles mapped onto CH0's scale with the
  gain match (`<run>_CH0_singles_gain_reference`,
  `<run>_CH1_singles_gain-matched_to_CH0`) at once, with no button; with
  gain matching skipped, CH1's go as they are. Counts the map sends off
  either end are reported in the status bar. Going back and changing the
  gain replaces them instead of adding more, and so does sorting the same
  run with the same detectors again in a later Sort List-Mode γγ Data, so
  no "(2)" copies appear; spectra you loaded yourself and those added with
  Send to main window are left alone. With several files, the sums over
  all files are added the same way after Sort and Save, and a later sort of
  the same files replaces them.
- **Step 5 remembers its output folder.** After a save into a folder
  other than the run folder, the next sort's step 5 starts in that folder
  while it still exists; saving into the run folder again goes back to
  each run's own folder.
- **Na-22 source file.** `na22.sou` (511 and 1274.537 keV) ships with the
  other source files, now eleven, so a Na-22 run can pair its peaks by
  energy in step 3. Its intensities follow ENSDF (NNDC NuDat 3:
  annihilation 179.91 %, 1274.537 keV 99.940 %). The 511 keV line carries an
  intensity error of 100000, as in `na24.sou`, so an efficiency fit gives
  the annihilation line, whose yield depends on where the positrons stop,
  no weight.

### Changed

- **Cut error bars on a random-subtracted matrix are right** when it
  carries its variance: 7.0.0 took the counts as their own variance, short
  by w(1 + w)R. A `.mtx` has no room for the variance, so a matrix reopened
  from one -- like a 7.0.0 JSON, a CoMPASS file or a ROOT matrix -- still
  falls back to the counts; open the JSON to keep it.
- **Symmetrize refuses a matrix binned differently on X and Y**, with the
  reason, and folds a matrix that carries a variance only as it stands.
- **Symmetrize refuses a sort whose gain match was skipped**, with the
  reason: its X axis is CH1 on CH1's own scale, so folding it as it stands
  would add counts at different energies together. This holds for Open
  result, for a Rebin... of it and for its JSON file opened with File ›
  Open Matrix (the file records `"gain": "skipped"`). The notes in the
  Symmetrize dialog no longer say every Sort List-Mode result was
  gain-matched.
- **Step 1 lists each file once.** Picking or adding a file already in the
  list (the same file, however its path is written) leaves it out with a
  note naming it. It used to be taken again with a warning, and its events
  were sorted twice, doubling every count; to do that on purpose, copy the
  file under another name.
  For a subtracted (negative or fractional) matrix with a variance, its
  note now also says the variance is folded with it, V + Vᵀ, with 4 V_ii
  on the diagonal in cuts and projections.
- **Open result names what it opens.** The Matrix panel is named after the
  JSON file at the binning it opens; when no such file was written (the
  factors, folder or base name changed after Sort and Save, or only the
  `.mtx` was written), the name ends in `_not_saved`.
- **Changing the first file in step 1** -- or its exclusions, a detector or
  the pairing range -- now places the step-4 time windows afresh at their
  defaults for the new data; 7.0.0 kept the old ones. Adding or removing a
  later file still keeps them.
- The five steps are titled one way, "Sort List-Mode γγ Data — Step 3 of
  5: Gain Matching", and the gain-matching plot titles and fit summary
  name the channels chosen in step 1.
- **The cursor readout shows non-integer counts to six significant
  digits** (-0.333333, not -0.33333333333333326). Integer counts are shown
  as before.
- **Reload Spectrum (F5) on a spectrum made in the program** -- a sum or
  difference, a matrix cut, an efficiency-corrected copy, sorted singles --
  says it was made in SpectraTools and has no file to reload. It used to be
  greyed out with no explanation.

### Fixed

- **Escape or the close button on a progress window** (reading the files
  in step 1, sorting the singles and pairs, step 3's calibration run, peak
  search and gain-matched singles, step 5's Sort and Save, Open Matrix, Rebin...,
  Symmetrize...) no longer ends the wait early. It used to: the window
  closed, the program then hung until the work was done, and the step went
  on with neither a result nor an error -- step 5 wrote its files and then
  failed with an internal error, recording nothing. The window now stays
  until the work is done. Closing the main window while a Matrix panel's
  Rebin... or Symmetrize... runs closes everything and opens nothing
  afterwards.
- **Step 4 with a fine timestamp.** The Δt plot had one bin per timestamp
  tick, built when the step opened: with a 1 ps tick over ±20 µs that is
  4 × 10⁷ bins and 4.7 GiB. Beyond 100,000 bins the plot now shows bins of
  a whole number of ticks (the axis label gives the width); the windows,
  their counts and w are still worked out per tick, unchanged.
- **Closed Matrix panels are destroyed**, and the Rebin..., Symmetrize...
  and progress dialogs are deleted after use; each closed panel used to
  keep about 7 MB for the rest of the session.
- **A JSON matrix that is not one** (for example `"data": null`) is
  reported in **Could not open matrix**, naming the file. It used to fall
  through to a second, silent read as a `.mtx`.
- **A damaged or truncated list-mode file** is reported in one line, "…
  could not be read: the file is damaged or incomplete (…)", instead of the
  reading library's own multi-line text.
- **Step 5 no longer waits on an unreachable network folder.** The
  remembered output folder is checked for at most half a second; a share
  that does not answer in time is treated as gone and the run folder is
  offered instead.
- **Faster and leaner, with every output byte-for-byte unchanged.**
  Symmetrize builds S = M + Mᵀ in 256 × 256 tiles (16384²: 7.1 s → 1.7 s,
  2 GiB less peak memory); the dense JSON is written 256 columns at a time
  and a dense variance stays dense (about 240 MiB less peak memory at
  4096²); the random-subtracted matrix and its variance share one sort
  (1.8× faster on large sorts); sparse cells already in order are no longer
  re-sorted.

### Documented

- HowTo "15. Matrix analysis": Rebin..., the variance label and what it
  changes, and Symmetrize's new refusal. "16. Sorting list-mode γγ data":
  rebinning in step 5, the variance in the summary and the files, the
  gain-matched singles, and the re-placed time windows. The cursor readout
  and Reload Spectrum on spectra made in the program.
- Knowledge Database "Random subtraction in a sorted γγ matrix": the
  variance P + w²R and how projections, cuts and the symmetrized diagonal
  use it; the 7.0.0 limitation now applies only to matrices without it.
  "Bins and channels" covers per-axis factors and Rebin...; the source
  file count is eleven.

### Internal

- A trimmed 30-second Na-22 list-mode file is a test fixture
  (`tests/fixtures/compass/SData_listmode_na22_30s.root`, 389 KB), so reading,
  pairing, the default windows and a one- and two-file sort run with the
  suite; the real-data tests skip by name when their file is absent.
- The helpers gain matching takes from automatic calibration are public;
  `listmode_sort.compress` is gone in favour of
  `json_matrix_io.compress_matrix`; the peak search's maximum width stays at
  60 channels, with the measured reason recorded.
- Test suite: 2388 collected (2278 without `uproot`).

## [7.0.0] - 2026-11-28

A new operation sorts CAEN CoMPASS list-mode data into a random-subtracted
gamma-gamma matrix, and the program now writes matrices for the first time.
Spectra, fits, calibrations and efficiencies are untouched; the changes to
existing features are the matrix ones listed below.

### Added

- **Operations › Sort List-Mode γγ Data…** (Ctrl+Shift+G). Five steps turn
  a CoMPASS list-mode file, `SData_<run>.root`, into a γγ matrix:
  1. **Input** describes the file (stream, events per channel, timestamp
     tick, time order, the run's `info.txt`) and its Flags values, with
     pile-up and saturation events excluded by default. The two detectors
     are chosen here, X = CH1 and Y = CH0 by default, and every label and
     file names the ones chosen; every X event is paired with every Y event
     within the maximum |Δt| (default ±2 µs). A FILTERED stream gets a
     warning: CoMPASS's software coincidence has removed the pairs a random
     window needs, so use the UNFILTERED file.
  2. **Singles** shows both detectors at 16384 channels; **Send to main
     window** adds them as ordinary spectra.
  3. **Gain matching** maps X onto Y's ADC scale with a linear or
     quadratic fit to peaks both detectors see -- from the run itself, from
     a calibration run (another SData file or two spectra), optionally
     paired by energy from a `.sou` file. Peaks below a low-channel cutoff
     start unticked, the map shows where it is extrapolated, and a warning
     appears when a quadratic strays from the straight line by more than a
     FWHM outside the pairs. Coefficients can be saved and loaded.
  4. **Time windows**: drag or type one prompt and any number of random
     windows on the Δt spectrum. The weight w = prompt bins / random bins
     is TV's gate-width rule, shown live with the net prompt and its error.
  5. **Sort and save** writes S = P − w·R, X on the x axis, as `.mtx`
     and/or SpectraTools JSON, and **Open result** opens it in a Matrix
     panel.

  **Several files, one matrix.** Step 1 can list more than one list-mode
  file (Browse… picks several, Add files… adds more, Make first and Remove
  edit the list); the first is the reference on which every setting and
  steps 2-4 are chosen, with totals over all files beside its numbers;
  the Flags ticks apply to every file. A file that cannot be read, or is
  of another stream or timestamp tick, has all-zero timestamps or is not
  time-sorted, is left out, named, with the reason. Add files… also leaves
  out a file without events on a chosen detector; a listed file that lacks
  a detector chosen later is named in red and Next is refused. Adding or
  removing a later file keeps steps 2-4 and drops only a step-5 result.
  Sort and Save sorts each further file in turn with those settings
  (pairs never join two files, and apart from the first file's pairs,
  which step 1 already holds, only one further file's pairs are in
  memory at a time), adds the prompt and
  random counts into one P and one R with the one w, and lists each
  file's counts in the summary and in the JSON; the default base name
  becomes `<run>_<n>files_gg_sub`. **Send summed singles** adds the
  singles summed over all files. File › Open of several SData files offers
  once and starts with all of them.

  Back returns to each step with what was chosen there when you last went
  on with Next (step 3 keeps the gain match but starts its peak-finding
  settings afresh), and Cancel
  before Sort and Save writes nothing, apart from gain coefficients you
  save in step 3.
- **Matrix files are written.** `.mtx` files are byte-compatible with TV's
  libmfile. Since a subtracted matrix holds fractions and the format holds
  whole numbers, each cell is rounded up or down at random with the right
  odds (seeded), so its expected value is kept; plain rounding would erase
  most of the subtraction in a sparsely filled matrix. The JSON keeps the
  exact values: sparse at full resolution, or in CoMPASS's dense layout
  when compressed by 4 or more.
  Both JSON forms record the run, windows, w, seed and gain coefficients.
- **File › Open of an SData file** (and Open ROOT File) offers
  to start the sort with that file already read. File › Open now also
  passes any `.root` file to the ROOT object dialog instead of failing to
  read it as a text spectrum.
- **File › Open Matrix reads SpectraTools JSON**, negative and fractional
  cells included. A compressed one opens in ADC channels, so a peak sits
  at the same channel as in the 16k singles.
- **Memory checks before a 2 GiB matrix.** A 16384 × 16384 result open in a
  Matrix panel took about 2.0 GiB on the development machine (measured
  +2,090 MiB resident, peak +2,118 MiB). Open result,
  and File › Open Matrix of a full-resolution (sparse) JSON, ask the operating
  system first and refuse with the numbers when too little memory is free.

### Changed

- **Symmetrize… folds a subtracted matrix.** A matrix with negative or
  fractional cells, such as a Sort List-Mode result, is now accepted and
  folded exactly as S + Sᵀ, fractions and negative cells kept. Two-line
  matching is switched off for it, with the reason shown, since rebinning
  moves whole counts; a Sort List-Mode result is already gain-matched. It
  used to be refused for any negative cell.
- A symmetrized matrix's doubled diagonal no longer adds negative variance
  to a cut where a diagonal cell is negative.

### Fixed

- **Symmetrize no longer truncates fractional cells.** Both folds turned a
  fractional cell into a whole count without a word. No file the program
  could read held one before 7.0.0, but a SpectraTools JSON does: the
  identity fold now keeps the fractions exactly and the two-line fold
  refuses them with the reason.
- **An unreadable spectrum file is reported again** (since 3.1.0). A file
  that failed to parse in File › Open or Reload Spectrum raised an internal
  error instead of a message naming the file and what was wrong with it.

### Documented

- HowTo: a new section, "16. Sorting list-mode γγ data", walks the five
  steps and the sorting of several files into one matrix; Efficiency
  calibration is now section 17.
- Knowledge Database: "Random subtraction in a sorted γγ matrix" -- the
  weighting and its TV source, why S has negative and fractional cells,
  and a limitation: cut error bars on such a matrix treat its cells as
  Poisson counts and leave out the subtraction's extra variance, P + w²R.

## [6.3.1] - 2026-10-17

From the 6.3.0 audit. Every peak position on a coarsely binned ROOT
histogram moves up by about half a channel: on the CoMPASS Co-60 run the
1332 keV line in a 1k matrix cut goes from ADC 2754.2 to 2754.7 +- 0.9,
against 2755.0 +- 0.4 in the 16k spectrum. Spectra with one bin per channel
are unchanged.

### Fixed

- **Coarse ROOT bins sat half a channel low.** 6.3.0 placed every bin at
  its centre less half a channel. That is right for one bin per channel,
  where bin [n, n+1) holds just the integer n, but a CoMPASS matrix bin is
  16.015 channels wide with edges between integers, so the ADC values it
  collects average its centre. Over 400 simulated lines, positions on a 1k
  cut came out 0.53 channels low (mean pull -5.4); they are now within
  0.03. A bin's channel is now the mean of the whole numbers it holds,
  which keeps one bin per channel exactly as before and keeps keV-binned
  axes (narrower than one unit) on the old rule. The heatmap now spans
  0-16383, as ROOT shows it.
- **Fits saved on one binning load correctly onto another.** A fit file
  stores positions in bins and did not say which binning. Fits saved on a
  1k cut and loaded onto the 16k spectrum landed at the same bin numbers,
  1/16 of the way along. The file now records the channel axis, and fits
  loaded onto a differently binned spectrum are re-run there with their
  marks on the same detector channels. Files from older versions read as
  one bin per channel, as they always were.

### Documented

- Knowledge Database, "Bins and channels": the two limits coarse bins
  carry. A single line's position can sit up to half a channel off (0.27
  RMS), because a 16.015-wide bin holds 16 or 17 integers. And FWHM comes
  out 3-14% wider, depending on how many bins the peak spans. ROOT and HDTV
  share both. Use the 16k spectrum for the most precise positions.

### Internal

- Removed five unused imports in the tests, and corrected a docstring in
  matrix_cut that still said ROOT matrices needed their own mark rounding.

## [6.3.0] - 2026-10-17

ROOT histograms are now shown against their own axes, the way ROOT's
browser and HDTV show them. Nothing changes for a spectrum with one bin per
channel -- every .spe, .spk, .n42, .lzs, .txt, .mtx and CoMPASS .json file
reads, fits and calibrates exactly as in 6.2.1. What moves is every channel
number of a coarse ROOT histogram: on a CoMPASS Co-60 run the 1332 keV line
in a 1k matrix cut used to read bin 172 and now reads ADC 2754.2 +- 0.9,
matching the 16k spectrum's 2755.0 +- 0.4. Areas do not change.

### Changed

- **A coarse ROOT matrix reads 0-16383, not 0-1022.** CoMPASS writes its
  energy-energy matrix with 1023 bins over the same 0-16383 ADC range as its
  16k spectra, about 16 ADC channels per bin. The matrix panel, heatmap,
  cursor readout, cut marks, Go To and Symmetrize now use those ADC
  channels, and every projection or cut sent to the main window keeps them:
  a peak at ADC 4700 in the 16k spectrum is at 4700 in a 1k cut too, and the
  two overlay peak on peak. Fit positions and widths, the Fit Results and
  Fit Parameters panels, reports, the fit log, Calibrate from Fitted Peaks,
  the automatic calibration and efficiency correction all report ADC
  channels, so one energy calibration serves the 16k spectrum and the 1k
  cut. The fit itself still runs on the histogram's own bins, so areas and
  their errors are unchanged.
- **A ROOT axis is no longer turned into an energy calibration.** A 1D ROOT
  histogram binned on a non-unit axis used to switch on a calibration taken
  from its axis, labelled keV. Its axis is now its channel scale instead,
  and the energy calibration stays yours.
- Rebinning a spectrum that has such an axis widens its bins on the same
  scale and leaves the calibration alone. Spectra binned differently -- a 1k
  cut and a 16k spectrum -- can no longer be added or subtracted, since
  their bins do not line up. Normalize reads every visible spectrum over
  the same ADC channels, and marks in progress stay on the same channels
  when you switch the active spectrum between differently binned ones.
- A CoMPASS `.json` matrix is still shown one bin per channel: its axis
  limits are the range CoMPASS had on screen, and it records the bin width
  nowhere. Open the `.root` file of the same run to get ADC channels.
- Help: How To and Knowledge Database describe the new behaviour, with a
  new "Bins and channels" section.

### Fixed

- **Fits on ROOT spectra and ROOT matrix cuts are now logged.** Their
  `<file.root>::<object>` path was taken as a filesystem path, so every
  automatic fit-log write failed with "Could not write fit log: Invalid
  argument" (since 4.0.0). The log now goes next to the `.root` file, named
  after the file and the histogram, e.g.
  `run_ENERGY_ENERGY_EvsE_x_cut_2359_2429_fits.jsonl`. Export Fit Report
  proposes the same location.

## [6.2.1] - 2026-10-13

Almost every fit comes out exactly as in 6.2.0. One rare case can now give a
better fit: when the fit gets stuck and recovers by stepping back. The full
test suite ran unchanged apart from the new test for this.

### Fixed

- **A Gaussian fit no longer stops early after recovering from a stall.**
  When the fitter cannot find a step that lowers chi-square, it tries a last
  half step back. If that half step helps, the fit now keeps going until it
  converges, as TV does (`vsCurFit.c`). Before, it stopped right there and
  could return a fit short of the true minimum. If the half step does not
  help, the fit stops as before. Ordinary fits converge long before reaching
  this point, so their results are unchanged.

## [6.2.0] - 2026-10-13

Nothing measured with 6.1.1 changes: every spectrum, fit, calibration and
efficiency number comes out the same. This version adds two matrix features —
reading gamma-gamma matrices exported by CAEN CoMPASS, and symmetrizing a
matrix — and two fixes to how the plots behave.

### Added

- **CoMPASS JSON matrices.** File › Open Matrix now opens a gamma-gamma
  matrix exported by CAEN CoMPASS as `.json`, alongside `.mtx`. CoMPASS
  writes each row of its data array as one X bin; the reader turns that into
  the app's own layout. This was checked cell for cell against the ROOT file
  CoMPASS saved for the same run, which labels its axes: all 1,048,576 cells
  agree, and read the other way round 228,998 counts would have moved. All
  1024 bins per axis are kept, including the last row and column, which match
  ROOT's overflow bin.
- **The calibration stored in a CoMPASS JSON matrix is ignored**, as ROOT
  matrix calibrations already were. It does not describe the matrix's bins:
  on a Co-60 run it put the 1173 and 1332 keV lines near 388 and 445 keV, and
  one calibration cannot serve two detectors with different gains. Calibrate
  the projections in the app as usual.
- **Symmetrize…** in the matrix panel builds a symmetric matrix,
  S = M + Mᵀ, in a new window and leaves the original as it is. A gate then
  catches an event through either of its gamma rays: on the Co-60 run, a
  gate on 1332 keV gives 11,494 ± 111 counts of 1173 keV against
  5,724 ± 79 before.
  - A matrix from two detectors has a different gain on each axis, so Y is
    first put on X's scale, from two lines typed approximately on both
    projections and refined to the nearby peak centroids. Folding without
    this widened the Co-60 peaks by about three quarters. A single-array
    matrix whose axes already share one scale can skip the matching.
  - The diagonal is counted twice — once with each gamma ray as the gate —
    which keeps a self-coincidence peak at its true intensity; counting it
    once cost a simulated self-coincidence peak about 11% of its area and
    flattened its top. The error bars of every cut allow for the doubled
    diagonal.
  - When Y is rebinned, each count goes whole to one of the channels it
    overlaps, so the matrix keeps whole-number counts and gives the same
    result every time.
  - Refused, with the reason, for a matrix that is not square, holds negative
    counts, or is already symmetric.
  - Runs in the background behind a progress bar; a full 8192 × 8192 matrix
    takes several seconds.
- **The matrix panel shows the cursor position** in its status bar, as the
  main window does: the channel and the counts of the projection on screen,
  plus the energy in keV when a calibration is active.

### Changed

- **Opening another spectrum, or adding one, keeps the X range you are
  looking at** instead of jumping back to the full spectrum. That covers
  File › Open, Recent Files, ROOT spectra, a gate from a matrix panel,
  Add/Subtract and an efficiency correction. The first spectrum still opens
  at full scale, Ctrl+0 still shows the full spectrum, and Rebin still does
  too, because it renumbers the channels.

### Internal

- `matrix_cut.compute_cut_with_variance` takes `diagonal_twice`, the
  diagonal of the folded matrix, to give a symmetrized matrix's diagonal its
  true variance. It changes no counts.
- The CoMPASS JSON and ROOT files from one real Co-60 run are test fixtures
  (`tests/fixtures/compass/`), so the orientation check reruns with the
  suite.
- Test suite: 1940 collected.

## [6.1.1] - 2026-09-23

An efficiency calibration made from a real spectrum reports different numbers
from 6.1.0: different points, different uncertainties, a lower Birge ratio and
a differently shaped band. If you are comparing against a 6.1.0 result, read
this section first.

### Changed — numbers that move

- **An efficiency point's area uncertainty now includes how badly its peak
  was fitted.** A fitted area's error is counting statistics only, which is
  right when the peak shape describes the peak and optimistic when it does
  not — and on real spectra it seldom does: the peak fits of the Ra-226 and
  Eu-152 spectra this was measured on run at a median χ²/ν of 2.5–10, and up
  to about 470 on the strongest peaks. Wherever a peak's fit has χ²/ν above 1,
  the error its efficiency point carries is now the fit's error times
  √(χ²/ν); at or below 1 it is left alone, never narrowed. This is what the
  efficiency window fits with and what the CalEnEff export writes. Fit
  Results, the fit logs and the reports keep the fit's own error.
- **A line's point no longer counts its neighbours.** When two lines of the
  source sit inside one fitted peak, the line the peak is named for now gets
  only its share of the area, in proportion to intensity — after an automatic
  calibration and in Calibrate from Fitted Peaks alike. A listed line with no
  visible peak of its own inside another line's fit window is now fitted
  there as a second peak instead of being counted as the other line's. On
  real spectra: Eu-152's 563.99 keV point is 17% lower (566.44 keV was inside
  its peak), 1085.84 keV 3.4% and 1112.08 keV 1.7% lower, 964.06 keV 1% lower;
  Ra-226's 274.80 keV is 27% lower (Bi-214's 273.79 keV was inside it).
- **The Birge ratio of real efficiency fits falls accordingly**, KRF /
  Radware: 6.21 / 4.56 → 2.32 / 1.53 on an Eu-152 spectrum, 6.30 / 5.87 →
  4.14 / 4.09 and 6.48 / 5.95 → 3.92 / 3.83 on two Ra-226 spectra. What
  remains on Ra-226 is true-coincidence summing, which no smooth curve can
  follow; the Help now says how to recognise it and what to do about it.
- **The band changes shape.** It is widened by a smaller Birge ratio than
  before, but each point now carries its own fit's quality: on the Ra-226
  spectra it came out up to about twice as wide below 1 MeV and about the
  same above.
- **`ra226.sou` lists two more Bi-214 lines**, 273.79 and 386.77 keV (ENSDF),
  each of which sits inside a neighbouring line's peak on real spectra.

### Added

- **Saved efficiency and energy calibrations can be read back in.**
  **Operations > Load Efficiency...** opens a saved `_bins` or `_peaks` file:
  what it holds, a KRF / Radware choice, **Use its energy calibration**, and
  the same Apply / Apply to all as the fitted efficiency window. The
  Calibration dialog's **Load from file...** accepts a saved efficiency too,
  and sets linear or quadratic from it as well as the coefficients. The curve
  applied is read from the saved per-bin table, not from the saved
  parameters, because the program applies the Monte Carlo mean and for
  Radware the single best fit can sit 10% away from it.
- **The Knowledge Database explains the Birge ratio**: what it is, how far
  from 1 is too far for your number of degrees of freedom (a table of 95%
  ranges), what the program does with it, and what to do when it is too high
  or too low — with its references, R. T. Birge, *Phys. Rev.* 40, 207 (1932)
  and the Particle Data Group's scale-factor convention (*J. Phys. G* 37,
  075021 (2010), Sec. 5.2.2), cited as plain text.

### Changed

- **The KFR efficiency model is now called KRF** everywhere — the efficiency
  window, the Help, saved files and the names of corrected spectra. CalEnEff,
  which the model is ported from, calls the same model KFR. Files saved by
  6.1.0 and earlier say KFR and still read.
- **"When B is too high" in the Help** gives true-coincidence summing an entry
  of its own — it was filed under "a smooth trend", which is the one thing it
  is not — and adds room-background lines such as potassium-40's 1460.8 keV,
  with Subtract Spectra as the remedy, and the choice of model at low energy.

### Fixed

- **A per-bin efficiency file saved with the Radware model could be badly
  wrong just below the lowest calibration line** — by up to 527% on a
  reference data set — because the curve was interpolated straight across the
  drop its Monte Carlo mean can have there. Every channel is now within about
  1e-5 of the exact curve. Re-save `_bins` files written by 6.1.0 or earlier
  if you used Radware.
- The Help called a Birge ratio of 0.64 "a hint that the errors are too
  generous". At four degrees of freedom it is well within the ordinary range.

### Internal

- The three copies of the migration skills are checked for drift by the
  suite rather than by memory.
- Suite: 1855 tests.

## [6.1.0] - 2026-09-22

Three things that were reported before are reported differently now. If you
are comparing an efficiency calibration against one made with 6.0.11 or
earlier, read this section first.

### Changed — numbers that move

- **The efficiency curve no longer depends on how the source file scales its
  intensities.** The intensity column is relative, and the bundled `.sou`
  files do not agree on its normalisation — most peak at 10000, `co56.sou`
  at 100000, `na24.sou` at 1000. Both fitted models turned out to depend on
  that arbitrary constant, so the same measurement could give a different
  efficiency depending only on which source file it was matched against.

  The Radware model depends on it by construction: scaling the efficiency
  shifts `ln ε`, and the `min`/`max` blend cannot absorb that shift exactly,
  so each scale describes a genuinely different family of curve shapes.
  Measured on reference data, a 100× change in the constant moved the
  reported curve by up to **12% at the bottom of the range**.

  KFR depends on it through its optimiser instead — its solution is
  scale-invariant, but how well the fit converges is not. Measured across
  150 datasets at the three scales the bundled files span, 6% moved the
  curve by more than 1% and one by **54%**; one case scored chi-squared 37.1
  at one scale and 5438.2 at another on identical data.

  Both are now fitted at a fixed internal scale. Curves that were already
  well determined are unchanged — the three reference datasets move by less
  than 1e-7 — and fits that were landing badly now land well.

- **Uncertainty bands no longer shrink below the Monte Carlo that produced
  them.** The band was scaled by the Birge ratio in both directions, so a
  fit that tracks its points *better* than their stated errors require had
  its band narrowed. On one reference dataset the band was drawn at 89%
  (KFR) and 64% (Radware) of the spread behind it, claiming a precision
  nothing had measured. Scaling now only ever widens, which is the usual
  convention. Expect wider bands wherever the reported Birge ratio is below
  1; bands above 1 are unchanged. The ratio itself is still reported as
  measured, because a value below 1 says something real about the input
  uncertainties.

- **The Radware fit may now be better than it was.** Because it searches
  curves it previously could not reach, it is held to *never worse* than the
  reference implementation rather than identical to it. On one reference
  dataset it reaches chi-squared 1.64 where the reference gets 2.93.

### Changed

- **The Knowledge Database explains the efficiency calibration properly.**
  The Radware function is written out in full, with what each parameter
  does; the uncertainties section covers where a point's own error comes
  from, what the Monte Carlo band is a band *of*, and why Birge scaling only
  widens. Two figures were added: the two models fitted to the same points,
  and the 1-sigma band with its width plotted underneath.

### Fixed

- **The efficiency figures in the Help showed a curve the application no
  longer produced.** They are generated from stored fit parameters, and the
  Radware ones had gone stale. Inside the measured range the difference was
  negligible; below the lowest calibration line — exactly the region that
  figure exists to illustrate — it was total.

### Internal

- The efficiency fit is covered against its reference implementation in more
  places, including where the two now deliberately differ.
- Randomised sweeps over the peak fit, the energy calibration and the matrix
  cuts found no defects; the strongest invariants those sweeps checked are
  kept as tests.
- Unused imports removed, and a source-hygiene check added so the drift is
  visible in the suite rather than invisible.
- Suite: 1775 tests.

## [6.0.11] - 2026-09-21

### Fixed

- **The efficiency window had two Apply buttons, and one was mislabelled.**
  *Apply to active spectrum*, in the bottom row, did not apply to the active
  spectrum — it corrected whichever spectrum the **Apply to:** list had
  selected, exactly as the **Apply** button beside that list already did. It
  predated the target list and has been removed; **Apply** and **Apply to
  all** are unchanged.

### Changed

- **The Help now covers the efficiency calibration as it actually works.**
  The HowTo described only the removed button. It now explains choosing
  which spectrum to correct, **Apply to all** and the two cases it skips,
  how a corrected spectrum is named, that everything below 50 keV is set to
  zero, and reopening a fitted efficiency from **Operations > Show
  Efficiency...**.

  The Knowledge Database explains why only the *shape* of the efficiency can
  be measured, what each term of the KFR curve represents physically, and
  why the correction stops below 50 keV — including the warning that the
  zeroed range is not a measurement of a detector with no low-energy
  response.

- **Clear Calibration is documented**, beside *Toggle Calibration Active*
  rather than apart from it: the two sound alike and differ in the only way
  that matters. The toggle keeps the coefficients and can be switched back
  on; clearing discards them and cannot be undone. Clearing also leaves a
  fitted efficiency alone — the curve stays valid and simply cannot be
  applied until some calibration is active again.

## [6.0.10] - 2026-09-21

### Fixed

- **Windows now stack freely instead of being pinned to one another.**
  In the automatic calibration, the **Calibrate from Fitted Peaks** dialog
  stayed underneath the **Energy Calibration** graph however often it was
  clicked. Each of these windows belonged to another, and Windows keeps a
  window that belongs to another permanently above it, so no amount of
  clicking could reorder them.

  Every window that stays open alongside others is now independent, and
  whichever you click comes to the front — including the main window, which
  previously could never be brought forward at all. This covers the
  calibration dialog and its graph, the **Relative Efficiency** window
  however it was opened, and the main window itself; matrix panels and
  their heatmaps already behaved this way.

  Menus, and dialogs that ask a question and close again, are unchanged:
  those belong in front of the window they interrupt.

- **While the Calibrate dialog is open the main window is no longer
  blocked.** This follows from the above rather than being a separate
  choice: a window blocked by a modal dialog cannot be raised by clicking
  it, so the main window had to stay usable for it to come forward at all.
  OK and Cancel behave exactly as before.

### Changed

- **The first Automatic Calibration no longer pauses before its dialog
  appears.** Opening it the first time took about a second, spent loading
  the numerical library the fitting needs; every later open was instant.
  That loading now happens quietly in the background once the main window
  is up, so the first calibration is as quick as the rest — about a
  fiftieth of the previous wait. Starting the application is unaffected.
  The first peak fit benefits too, for the same reason.

## [6.0.5] - 2026-09-21

### Fixed

- **Clicking a window now brings it to the front.** With several windows
  open and overlapping — the calibration plot, the energy assignment
  dialog, the efficiency window, a matrix panel and its heatmap can all be
  up at once — clicking a half-covered one left it half-covered. A click
  anywhere on a window now raises and activates it, including clicks that
  land on a plot, a button, a table row or a text field rather than on bare
  background. Menus and drop-down lists are unaffected.

- **The efficiency uncertainty band is no longer drawn where there is too
  little behind it.** The band is built from ten thousand fits to resampled
  data, and at energies far outside the fitted range almost all of those
  fits diverge. The band was being drawn from however few remained, so a
  handful of surviving fits produced an envelope that looked no different
  from a well-determined one. It is now left blank there, matching what the
  efficiency curve itself and the examine panel have always done. No data
  in ordinary use reaches this: on the reference datasets every sample
  survives across the whole range.

## [6.0.4] - 2026-09-21

### Changed

- **Applying an efficiency now zeroes every bin below 50 keV.** The
  correction divides counts by the efficiency, and below the energies the
  curve was fitted over that efficiency falls away towards zero, so the
  division explodes: on a 0.5 keV/channel calibration against a curve
  fitted from 121.8 keV, a flat 1000 counts became 5.7e+96 at the second
  channel. A single such bin sets the plot's vertical scale and hides the
  spectrum completely.

  The threshold is in keV rather than a number of channels because how far
  the blow-up reaches depends on the energies the curve is asked about, not
  on channel numbers: the same 50 keV covers 25 channels at 2 keV/channel,
  10 at 5, and 5 at 10. It also costs nothing where it is not needed --
  a spectrum whose first channel already lies above 50 keV keeps every bin.

  The message reporting zeroed bins now appears only when bins were dropped
  for an unexpected reason, since the low-energy band is dropped on every
  correction by design.

## [6.0.3] - 2026-09-21

### Fixed

- **A window the user had closed would not open again.** The efficiency
  window appeared the first time and then, once closed, never came back --
  no window, no error, nothing in any log. **Show Efficiency...** was the
  most visible casualty, since keeping an efficiency after its window is
  closed is precisely what 6.0.2 added it for, but the same defect hit the
  efficiency window opened after a fit and the energy-calibration plot
  window as well. All three now reopen.

  These windows are held on an attribute so they can be reopened, and are
  also set to delete themselves on close so that a second calibration
  cannot leave the first window on screen showing different coefficients.
  Both behaviours are wanted; together they left the owner holding a
  reference to a window Qt had already destroyed, and reaching for it to
  close it raised an error inside a Qt signal handler. A packaged build has
  nowhere to print such an error, which is why it failed in silence.

## [6.0.2] - 2026-09-20

### Added

- **Clear Calibration** (Operations) discards the energy calibration
  coefficients entirely, returning the axis to channels and greying out the
  Toggle Calibration Active entry, since there is then nothing to toggle.
  It asks first: unlike the toggle, which is its own undo, this cannot be
  reversed. The toggle is unchanged and still keeps the coefficients so
  they can be switched back on -- both entries now carry tooltips saying
  which of the two they are.

- **An efficiency is kept after its window is closed**, the way the energy
  calibration already is. **Show Efficiency...** (Operations) reopens it,
  so a spectrum loaded later can be corrected without refitting.

- **The efficiency window can apply to any loaded spectrum**, not only the
  active one, through a target list beside the Apply button; and **Apply to
  all** corrects every loaded spectrum at once. A spectrum that is itself a
  correction is never corrected again, and one whose correction already
  exists is skipped, so pressing Apply to all twice does nothing the second
  time rather than filling the plot with copies.

### Fixed

- **Clear could not reach fit curves on a spectrum that was no longer
  active.** The plot draws committed fits for every visible spectrum, but
  Clear only hid them on the active one. Applying an efficiency correction
  makes the corrected copy active while the original keeps its fits, so
  Clear was faithfully clearing a spectrum that had none while the visible
  curves belonged to one it never looked at -- from the outside, a button
  that did nothing.

  This was never specific to efficiency: Add/Subtract Spectra and Activate
  Cut leave things in exactly the same state, and have since they were
  added. Clear now hides fits on every spectrum, which is what the plot
  draws.

### Changed

- **Switching between the KFR and Radware efficiency models is about three
  times faster**, and no longer slower the first time than afterwards.
  1.25-2.11 s per switch is now a steady 0.60 s. Most of the old cost was
  recomputing the normalisation -- evaluating the Monte Carlo mean across
  all 10,000 stored samples -- on every switch; it is now computed once per
  model, both models are prepared during the Monte Carlo you are already
  waiting on, and the redraw no longer evaluates the same mean twice.

## [6.0.0] - 2026-09-20

### Added

- **Automatic Monte Carlo efficiency calibration.** After an automatic
  energy calibration, **Auto MC Efficiency Calibration...** on the Energy
  Calibration window fits the detector's relative efficiency from the peaks
  that calibration already matched to source lines. It is a port of
  CalEnEff's engine, and it is checked against it: the test suite runs both
  on CalEnEff's own three datasets and requires the fitted curves to agree
  to one part in a million.

  Two independent models are fitted at once -- **KFR** (4 parameters) and
  **Radware** (5 free, following Radford's EFFIT with C and G fixed) -- so
  where they agree the curve is well determined and where they separate it
  is not. Uncertainty comes from a 10,000-iteration Monte Carlo that
  resamples every peak area and every line intensity, refits both models,
  and reports how many samples survived; a band built on two hundred
  survivors means something different from one built on nine thousand, and
  the counts are on screen and in every file header.

  The reported efficiency is the **Monte Carlo mean**, not the best-fit
  curve. The best fit is shown beside it when examining an energy, because
  the two differ and the size of the difference is worth seeing. This is a
  deliberate departure from CalEnEff, which reports its best fit.

  The window runs the fit on a worker thread with a cancellable progress
  dialog -- a minute of frozen window is indistinguishable from a crash.

- **Saving an efficiency** writes two files, one row per calibration peak
  and one per channel, each carrying both curves so the file records the
  whole calibration rather than one choice within it. Neither stores a
  channel column: the energy calibration is available wherever the file is
  read, so a channel column would duplicate a derived value where it can go
  stale.

- **Applying an efficiency to a spectrum** divides it bin by bin and adds
  the result as a new spectrum beside the original, which is left
  untouched. The curve is extrapolated outside its fitted range without
  restriction; a bin is corrected only where the efficiency is finite and
  greater than zero, and is zeroed otherwise, with the count reported. That
  rule is written that way rather than as "at or below zero" because the
  two models fail differently outside their range -- KFR goes negative
  while Radware returns NaN -- and a NaN left in a spectrum spreads into
  everything that touches it afterwards.

### Notes

- The efficiency is **relative**. Only the shape is measured; the scale is
  fixed by normalising the applied curve to peak at 1. A corrected spectrum
  can be compared line against line, but its absolute scale is arbitrary
  and this is not an activity calibration.

- The efficiency's own uncertainty is deliberately not propagated into a
  corrected spectrum. The spectrum's variance is divided by the efficiency
  squared so it still matches the counts, but only the efficiency value
  itself is applied.

## [5.2.6] - 2026-09-19

### Changed

- **Spectra are drawn along a red-to-blue ramp in light theme.** The first
  spectrum is red and the second blue; every one after that falls between
  them, each new colour splitting the widest gap the earlier ones left --
  the third is purple, the fourth and fifth the quarter points, and so on.
  The previous palette was matplotlib's ten-colour default, which wrapped
  after ten spectra and drew the eleventh in the first one's colour.
  Results from a matrix gate are simply the next spectrum, so they take
  the next colour on the same ramp.

  Because every colour now lies between two fixed endpoints, they crowd as
  more spectra are loaded: neighbours are about an eighth of the ramp apart
  by the tenth and a thirty-second by the twentieth. The ordering is chosen
  so the first several stay as far apart as they can be.

- **A matrix panel's projection now follows the theme.** It was fixed to
  the light palette's first colour and never changed, so it drew the same
  blue in both themes. In light theme it now takes the ramp's first colour
  like any other spectrum, and it keeps that blue in dark theme.

### Unchanged

- **Dark theme.** Its palette is TV's own X11 "colored" resource scheme and
  is untouched, entry for entry.

- **The application icon.** Its bars were drawn from the light spectrum
  palette, so this change would have altered the icon on the taskbar and in
  the installer. It now has its own copy of the previous colours and
  renders exactly as before.

## [5.2.5] - 2026-09-19

### Changed

- **The mouse wheel now zooms around the channel under the pointer.** It
  used the cursor's channel as the *centre* of the new view, so the bin
  you pointed at jumped to the middle: zooming into a peak threw that
  peak to the centre on the first notch, and the next notch zoomed into
  whatever had landed under the pointer instead. Following a peak in
  meant chasing it across the window. The channel under the pointer now
  stays where it is.

- **The wheel zooms more gently, and in proportion to how far it turns.**
  One notch changed the view by a third, which is a large step for
  something you roll; it now changes it by a fifth. The toolbar's zoom
  buttons are unchanged -- a button press is one deliberate action, where
  the bigger step is what you asked for. High-resolution wheels and
  trackpads, which send many small scroll events rather than a few large
  ones, were treated as if every event were a full notch, so a light
  flick crossed the whole spectrum; the zoom now follows the actual
  movement.

### Fixed

- **The calibration plot drew an error bar of zero where it had no
  uncertainty to show.** At the turning point of a quadratic calibration
  the energy axis momentarily stops changing with channel, so a centroid
  uncertainty says nothing about the energy there. The reduced
  chi-squared already refused to use such a point; the residual strip
  drew it with a zero-length bar, which reads as a perfectly measured
  point -- the opposite of the truth, on exactly the point least worth
  trusting. It is now drawn with no bar at all.

- **The CalEnEff export's help page described only one of the two
  reasons a peak is skipped**, and did not mention that the export
  refuses outright when a value is not a finite number. Both were added
  in 5.2.4 and neither was documented.

- **The calibration plot's help did not mention the error bars** added to
  the residual strip in 5.2.4, although the page already explained the
  quantity they show.

### Performance

- **The application starts faster, most noticeably the first time it is
  run after switching the computer on.** It was loading its numerical
  optimisation library -- 35 MB across 50 files -- before showing its
  window, although nothing needs that library until a peak is fitted, a
  spectrum searched, or an assignment restored. A cold start had to read
  all of it from disk first. Startup now loads 145 files instead of 209.

## [5.2.4] - 2026-09-15

### Fixed

- **The reduced chi-squared could report a wrong number instead of
  refusing.** The calculation checked that the channel uncertainties
  matched the number of points but never checked the energies. A shorter
  energy list made the sum stop early while the divisor still used the
  full count, so the result was not an error but a plausible value that
  was simply too small. Mismatched inputs are now refused, which is what
  the rest of the module already promised.

- **The CalEnEff export could write a row CalEnEff refuses to load.** The
  export documents that a row whose area error and intensity error are
  both zero is useless -- the efficiency would carry no uncertainty at
  all -- and gave that as its reason for skipping peaks with no matching
  source line. It never applied the rule to the rows it did write. Such
  rows are now skipped and counted like any other.

- **A peak with a non-finite area was exported as the text "nan".**
  CalEnEff reads the file with `np.loadtxt`, which turns that back into a
  number and computes with it. The export now refuses and names the peak
  and the field instead.

- **The calibration plot's residual strip drew no error bars.** The strip
  exists to show whether a point sits further off the line than its own
  uncertainty allows, and without bars a 2-sigma outlier and a 0.2-sigma
  one looked identical. Each point now carries its own uncertainty: the
  centroid uncertainty converted to keV through the calibration's slope,
  combined with the energy uncertainty the source file states -- the same
  combination the reduced chi-squared is weighted with.

- **The fitted coefficients could not be selected for copying.** The call
  meant to make them selectable handed the label its own current setting
  back, so it changed nothing.

### Internal

- The test suite no longer writes into the real per-user settings. Every
  test that opened a dialog was writing to the installed application's
  own stored settings, which put temporary test paths into the remembered
  folders and the recent-files list. On this machine that sent the
  installed application's **Load source...** dialog into a test directory
  instead of the calibration sources shipped with it.

  Fixing it also made the suite **eight times faster** -- a full run falls
  from 16m15s to 2m08s on the machine this was measured on, 11.4x on a
  controlled subset -- because each of those writes was committed to the
  Windows registry one at a time. That accounts for a long-standing and
  previously unexplained difference in suite duration between machines.

- Nine defects parked during the v5.0.0 build are closed, including the
  five user-visible ones above. A developer's absolute path is out of the
  shipped source, and three tests that could not fail now can.

## [5.2.3] - 2026-09-14

### Added

- **The calibration source files now ship with the program.** Both
  calibration dialogs ask for a `.sou` file naming a nuclide's known gamma
  lines, and until now the packages contained none: the feature was
  installed but arrived with no data to work on, so a new installation
  could not calibrate at all until the user found source files elsewhere.
  Ten are now included -- Am-241, Am-243, Ba-133, Co-56, Eu-152, Na-24,
  Ra-226, Se-75, Ta-182 and Y-88 -- rebuilt from evaluated ENSDF data in
  September 2026.

  Packaging them is only half of it, so **Load source...** now opens on
  them. Previously it opened wherever a spectrum was last loaded from,
  which is never where these live; bundled files nobody can find would
  have left the feature exactly as unusable as before.

### Fixed

- **Loading a source file no longer changes where Open Spectrum starts.**
  The two dialogs shared one remembered folder, so picking a `.sou` sent
  the next spectrum browse to the nuclide data instead of the spectra. The
  source folder is now remembered separately, and once you load a source
  of your own the dialog returns there rather than to the shipped files.

### Internal

- The `.sou` files have one tracked home, `sources/`, instead of being
  split between `tests/fixtures/` and ten untracked copies at the
  repository root. Untracked files do not travel in git, which had left
  one machine running the application against the pristine 2018 originals
  while its tests validated against the 2026 ENSDF rebuild, with nothing
  to indicate the two disagreed. The 2018 originals are tracked too, in
  `assets/`, and `*.sou` is pinned to LF so a byte comparison between a
  checkout and an archive answers the question actually being asked.

## [5.2.2] - 2026-09-14

### Fixed

- **Automatic calibration reported an efficiency scatter that included
  the points it had just rejected.** A peak whose area does not sit on
  the efficiency curve is flagged suspect, left out of the calibration
  fit and out of the CalEnEff export, and opens unticked in the dialog.
  The scatter printed beside it, however, was computed before suspects
  were known and never recomputed, so the number described a curve
  nothing downstream uses. It now describes the points that survive.

  This is not cosmetic. On a real Eu-152 spectrum a single peak in the
  crowded 674.64 / 678.62 / 688.67 keV triplet is flagged, correctly,
  and on its own carried the reported scatter from 0.045 to 0.078. That
  inflated figure was the whole evidence against fitting the automatic
  pass with the full peak shape; measured again with the suspect
  excluded it reads 0.049 against 0.045, while identifying 36 lines
  instead of 33 and cutting median reduced chi-squared from 6.6 to 1.6.
  The shape itself is unchanged and still off by default -- that choice
  now needs deciding on evidence rather than on an artifact.

  The hard rejection threshold still sees the uncleaned scatter, which
  is the conservative direction: a genuinely mispaired assignment should
  fail on all of its points, not on the ones left after a trim.

### Internal

- **The test suite could no longer finish on one of the development
  machines**, dying at 52% of a run with a Windows access violation and
  the process holding 3.4 GB. No leak in the application: a matrix
  panel releases its decoded matrix when it closes, and closing the main
  window closes its panels first. Nothing ran those handlers, because
  one Qt application serves the whole session and the tests never closed
  what they opened -- one file alone opens 75 panels and closes none,
  each keeping an 8192x8192 matrix reachable. Tests now close their
  windows at teardown; the suite completes, 1521 passed.

## [5.2.1] - 2026-09-05

### Fixed

- **A half-typed energy in the Calibrate dialog stopped the live plot
  following the table.** `export_points` runs from the table's
  `itemChanged` signal, on every keystroke, and raised on a cell holding
  something that is not a number. Raising there reports nothing: the
  traceback goes to a stderr the packaged executable does not have, and
  the plot silently stops updating until the typo is fixed. Rows that do
  not parse are now simply not plotted, and the typo is still named --
  the calibration itself refuses it, and the reason reaches the status
  line and the plot's summary, which is where it can be acted on.

- **The `_fits.jsonl` log recorded every automatically calibrated line
  twice.** An automatic run commits the identification pass, then
  replaces all of it with a refit of the same peaks. Both passes were
  logged, so the file the HowTo tells people to process with other tools
  carried two records of every line -- exactly the double count the
  in-memory fit list goes to some trouble to avoid. The identification
  pass is now logged only if the review is cancelled and those fits are
  the ones being kept; otherwise the refit is logged, once. Measured on
  a synthetic Eu-152 run: 66 records for 33 fits before, 33 after.

- **The refit judged a fit against a looser rule than the identification
  pass did**, though both describe themselves as applying "the same
  judgement". The refit measured each fitted width and shift against the
  trend through the SEARCH's widths, which are read off a smoothed copy
  and come out about 1.8 times wider -- 5.03 channels against 2.83 at
  channel 551 of a real Eu-152 spectrum. Both now use the trend through
  the fitted widths. Nothing wrong had reached an export, but the export
  is the more consequential of the two paths and had the weaker gate.

- **An unexpected failure during a run had nowhere to go.** Every
  failure the automatic pipeline is designed to have comes back as a
  reason; anything else raised out of a Qt slot, where it printed to a
  stderr the windowed executable does not have and left Run looking as
  though it had done nothing. It now reaches the dialog's status line,
  and the wait cursor is restored either way.

- **"None of the peaks found could be fitted" now says which way they
  went.** It reads as a solver failure and usually is not: on a crowded
  spectrum the fits succeed and are then dropped for landing somewhere
  other than the peak they were seeded on. The reason names the counts.

- **`restore` returned numpy integers as row numbers**, where Qt and
  `range()` comparisons want a Python `int`.

### Changed

- **The matcher's inlier search computes its candidate lines for the
  whole array at once** instead of one scalar `searchsorted` per peak
  inside a loop that runs thousands of times per match. Verified to
  produce byte-identical results -- same pairs, same gains, same
  residuals -- across the real Eu-152 spectrum and forty synthetic ones
  covering five nuclides. Worth about a tenth of the matching time,
  0.377 s to 0.334 s; the profiler had suggested rather more, which the
  wall clock did not bear out.

## [5.2.0] - 2026-09-05

### Added

- **A `Step` option in the Fit Parameters panel: the smoothed shelf that
  sits under every real peak.** Photons that scatter in the detector and
  carry part of their energy away leave a step, not a bump, under the
  photopeak -- anything from nothing to everything can be lost, so the
  deficit fills the whole range below. `gf3` and TV both model it and
  this app did not; `peak_fit.py` said so, "the step-background term is
  out of scope, per the design spec".

  Ported from `srcRW/gf3_subs.c`'s `eval()`, which computes
  `h * STEP * erfc(w) / 200` with STEP in percent of peak height. Here
  it is a fraction, so `amplitude * step * erfc(w) / 2`: the shelf is
  `step` of the peak's height far below it, half that at the centroid,
  and nothing above. It is **background, not peak**, which is `gf3`'s
  own reading -- its background-only branch evaluates this term and
  nothing else from the peak -- so it is excluded from the reported
  volume exactly as the fitted background line is.

  **The option only does its job alongside `Fit background`.** A step
  and a background line are the same thing to a fit that sees one peak:
  both raise the low side. They separate only when fitted together,
  which is how `gf3` does it, having no pre-subtracted background at
  all. With the line subtracted first it was fitted to data that already
  contained the shelf, so it has absorbed most of it -- on a synthetic
  peak with a 1.00% step, the step term recovers 1.03% when the
  background is fitted with it and only 0.34% when it is not.

  **What it is really for is stopping the tail running away.** The shelf
  is in the data whether or not it is modelled, and without a step the
  tail is the only component that can reach it -- and the tail, unlike
  the step, is counted in the volume. On a synthetic peak carrying both
  a 2% tail and a 3% step, the tail alone overstated the volume by
  31.5%; tail and step together gave +0.04%.

  The background-included `full_area` counts the step, since `area` does
  not: the step is background, and a term excluded from both would be
  counted nowhere. Sampled at the centroid, where the step is exactly
  half its asymptotic height, matching the convention that term already
  used for the background line.

### Changed

- **The calibration's reduced chi-squared now counts the source lines'
  own energy uncertainties**, added in quadrature with the centroid's.
  The residual has two sources and the test was only counting one, which
  made it far harsher than the data warranted: on a real Eu-152
  calibration it halved the reported value, 995 to 482. The lines it
  matters for are the ones quoted to a keV rather than a thousandth of
  one -- eu152's 1084.0(10) keV carries an uncertainty eight hundred
  times its centroid's. A hand-typed energy has no stated uncertainty
  and contributes nothing extra, which also means every calibration made
  without a source file reports exactly what it did before.

  A point sitting on a quadratic's turning point is no longer
  automatically undefined either: dE/dch is zero there, but the line's
  own uncertainty still weighs the point.

### Documentation

- **What a large reduced chi-squared means, in both places it is
  reported.** Neither page said, and the number is alarming without it.

  For a **fit**: about 1 is what a good fit gives and a weak peak does
  give it, while a strong peak routinely gives tens or hundreds and is
  not thereby a failed fit. A peak with a million counts is known to
  about a tenth of a percent per channel, and no peak-shape model
  describes a real detector that well, so a mismatch a weak peak hides
  inside its own noise stands out by tens of standard deviations in a
  strong one. On a real Eu-152 spectrum the ten weakest peaks gave a
  median of 1.3 and the ten strongest 66.8. Two consequences are worth
  knowing and are now stated: the reported uncertainties on a strong
  peak are optimistic, because they assume the model is right; and a
  large value on a WEAK peak is the opposite situation and worth
  chasing, since only a real problem can lift it above the noise.

  For a **calibration**: a large value does not mean the fit failed, it
  means a polynomial describes the points less well than the points are
  known. Centroids from strong peaks are good to a hundredth of a
  channel and no detector is exactly linear at that precision, so
  residuals of a tenth of a keV against uncertainties of a hundredth
  give a value in the hundreds while the calibration is perfectly
  usable. The page now says to judge it by the numbers that are in keV,
  and how to read the residual strip: a smooth sweep across zero is
  non-linearity, which the quadratic will partly absorb; scatter with no
  pattern means the fit is already as good as the shape allows.

- **How the three shape options work together.** `Left tail`, `Step` and
  `Fit background` are the full Hypermet description and are what brings
  a strong peak near 1. Singly they can each make matters worse. On the
  real Eu-152 spectrum the median reduced chi-squared over 66 peaks was
  5.83 as fitted by default and 1.54 with all three, and over the strong
  peaks alone 46.1 against 2.0. All three stay OFF by default: turning
  them on changes every reported volume, which is the user's decision.

## [5.1.0] - 2026-09-05

### Added

- **Automatic calibration.** `Operations > Automatic Calibration...`
  (`Ctrl+Shift+L`) calibrates a spectrum of a known source with no fits
  and no calibration to start from. It finds the peaks, fits them, works
  out which line of the `.sou` source each one is, and opens the result
  in the Calibrate from Fitted Peaks dialog with the energies filled in
  and the live plot showing, so a misidentified line is a residual you
  can see and untick before anything is applied.

  Identifying a peak needs a calibration and the calibration needs the
  identifications. The matcher breaks that circle the way a star tracker
  does: every pairing of the strongest peaks with the strongest source
  lines fixes a provisional straight line, each line predicts where
  every other peak should fall, and the pairing that explains the most
  peaks wins. It is confident or it refuses -- when fewer than four
  peaks are explained, when a rival calibration with a clearly different
  gain explains as many, or when most of the strongest peaks stay
  unidentified. A refusal is not a failure of the feature: the peaks are
  still fitted and the dialog still opens, unassigned, with the reason
  in its status line, so two energies typed by hand and *Suggest
  remaining* finish the job as before. On synthetic spectra built from
  the sample sources it recovered every calibration tried -- Eu-152,
  Ba-133, Ra-226 with its daughters, Co-56, Ta-182 -- and refused every
  wrong source it was offered.

  The tolerance for "explained" is half a peak width, but the width of
  the trend through all the fitted widths rather than each peak's own.
  Judged against its own width, a fit component that had run away to a
  hundred channels bought itself a tolerance of twenty keV and was
  matched to a line that far away -- one to three such assignments per
  spectrum, before this was found. Such components are now set aside
  and counted in the status line.

  Each peak is fitted on its own, with its own markers. Nearby peaks
  were first fitted together as a multiplet, and on a real Eu-152
  spectrum that chained the strongest line in it -- 121.78 keV -- to a
  broad Compton feature eight channels away and lost it entirely.
  Candidates far wider than the spectrum's own peaks are now set aside
  before fitting, the fit window stops halfway to any neighbour, and the
  two background windows are searched for on flat stretches clear of
  every found peak, relaxing only in a spectrum too crowded to offer one.

  Three things about that had to be measured on a real spectrum rather
  than reasoned about, because between them they cost five lines of a
  real Eu-152 run: 344.28, 367.79, 411.12, 416.02 and 443.97 keV, the
  first of them the cleanest strong line in the spectrum.

  A broad feature was kept clear of by its own measured width, and a
  Compton structure at channel 643 measured 56 channels wide. That
  blanked out 169 channels: six peaks below it could find no background
  on their right and three above it none on their left, and nine
  photopeaks went unfitted. A broad feature is now kept clear of by the
  width a photopeak has at that channel, and the flatness test -- which
  is what actually detects a window sitting on structure -- decides the
  rest.

  The fit window had a floor under its clipping, measured in a width
  read off a smoothed copy that comes out up to twice the fitted width.
  A close neighbour therefore did not narrow the window but widened it
  back over the neighbour, and the fit ran there: five peaks were lost
  that way, 416.02 keV among them, eight channels from a line twenty
  times stronger. The clip now always wins, and a window clipped to
  nothing gives a fit that fails and is dropped rather than a confident
  wrong answer.

  And a fit that ends up somewhere other than the peak it started from,
  or on a peak another fit already caught, is now dropped instead of
  committed. Ten of that spectrum's 67 fits did one or the other --
  components up to eighteen times the width of its real peaks, three of
  them with a negative area -- and kept, they are peaks in Fit Results
  that are not in the spectrum, which the matcher is then free to name.

  Together: peaks skipped for want of a clear background fell from 11 to
  1, lines identified from 26 to 33, and lines exported for CalEnEff
  from 26 to 33, at the same quality -- 0.11 keV rms about the fitted
  line against 0.12 before, and areas scattering by a factor of 1.11
  about the efficiency curve against 1.10 before.

  The areas must trace one efficiency curve as well. Area over intensity
  is the detector's efficiency times a constant, and an HPGe efficiency
  curve is smooth; under a wrong pairing the ratios scatter by orders of
  magnitude -- a factor 1.3 against 5.7 on the real Eu-152 spectrum. The
  winner is refused if they scatter too widely, a tie between two
  pairings is broken by it, and a point more than three scatters off the
  curve opens UNTICKED: assigned and hollow on the plot, but out of the
  fit until you decide.

  On OK, every source line that is visibly present is refitted, one at a
  time, and those fits replace the identification pass's -- one clean
  area per line, which is the input CalEnEff needs. The plot opens on
  the refitted points. Lines outside the spectrum, with no visible peak,
  or blended into a stronger neighbour are counted, not fitted.

  Fits already on the spectrum are always kept; the automatic fits are
  appended after them and the status bar says how many were there. The
  peak search's sensitivity, in standard deviations above the local
  continuum, has a sensible default and a control in the dialog whose
  count of peaks found updates as it is changed.

- **Click a point on the calibration plot to find out which one it is.**
  Clicking a point on the curve or on the residual strip rings it on
  both, names it under the plot -- channel, energy, and its residual --
  and selects its row in the Calibrate dialog's table. The residual
  strip is where a misidentified line shows up, and until now it did not
  say which line each point was, so the outlier furthest from zero had
  to be found in the table by counting. Clicking empty space clears the
  ring and the selection.

- **A point unticked in the calibration dialog is now left out of the
  CalEnEff refit too, and the residual strip is scaled to the points the
  fit was made through.** In an automatic run a point is unticked
  because its area does not sit on the efficiency curve the others
  trace, and the refit exists to measure areas for that curve; refitting
  it anyway fed CalEnEff the one number the run had already judged
  wrong. It is counted in the status line rather than silently dropped,
  and it still claims its own peak, so a weaker line blended into it
  cannot inherit the peak's whole area.

  The residual strip used to scale to every point drawn, excluded ones
  included. A point excluded for sitting far off the line therefore set
  the scale and squashed every remaining residual onto zero -- the one
  thing the strip exists to show. The excluded point is still drawn and
  still named when clicked; it is simply allowed to fall outside the
  strip's view.

### Changed

- **The calibration plot follows the kind of fit and stays open.**
  Switching linear to quadratic now redraws the live plot in place. It
  used to do nothing until OK, which applied the fit and closed every
  window, so the only way to see the quadratic drawn was to lose the
  dialog. And when the points do not make a fit at the moment -- two
  points under a quadratic, a typo mid-edit -- the plot shows them
  without a curve and says why, instead of closing.

### Fixed

- **A remembered energy sitting exactly on a peak's centroid could still
  be dropped as ambiguous.** The rule that refuses a coin flip between
  two nearby peaks now recognises a distance of exactly zero as the
  stored peak itself. Without this, a peak fitted twice -- once by hand
  and once by the automatic pass -- left both copies blank.

## [5.0.2] - 2026-09-05

### Added

- **Each peak in the calibration dialog now has a tick, and unticking it
  leaves that point out of the fit.** The energy you typed is kept; the
  tick only decides whether the calibration is fitted through that
  point. It is what the residual strip has been asking for since the plot
  arrived in 5.0.0: when one point sits visibly off the line, untick it
  and watch the fit and its residuals redraw without it.

  The excluded point stays on the plot as a hollow marker, with its
  residual against the new fit still shown, so what you rejected remains
  visible and reversible rather than disappearing.

  **Suggest remaining** ignores unticked points as well. Suggesting is
  itself an energy fit, so allowing a point you have called suspect to
  anchor it would push the error into every line proposed from it.

  The tick is remembered with the energies, per spectrum, so a point
  judged an outlier does not quietly rejoin the fit after a refit or a
  reopened dialog. **Clear** puts every tick back along with emptying the
  table.

  One deliberate exception: an excluded point is **still written to the
  CalEnEff export**. The tick expresses a doubt about the energy fit,
  which leaves the peak's area and the intensity matched to it
  untouched.

### Notes

- The `.sou` source files used here during development were rebuilt from
  the evaluated ENSDF decay data that NNDC's NuDat serves. They are not
  part of the application and are not installed with it, so nothing in
  this release changes for anyone using their own -- but the errors found
  are worth checking for in any set of the same vintage. In ours:
  `eu152` was missing the 1085.837 keV line entirely and had 964.057 keV
  recorded 0.074 keV too high; `ba133` had 223.237 keV out by 0.121 keV;
  `co56`'s lines above 3 MeV were low by up to 0.09 keV and it carried no
  511 keV annihilation peak despite a 19.6% positron branch; `ta182`'s
  intensities were uniformly about 7% off relative to its strongest line.
  A new `ra226` set covers Ra-226 in secular equilibrium with its Pb-214
  and Bi-214 daughters, 45 lines from 53 to 2448 keV, whose strongest
  line is the 609.312 keV one CalEnEff's own 226Ra sample normalises
  to 100.

## [5.0.1] - 2026-09-04

### Fixed

- **A remembered energy could land on the wrong peak.** When the
  calibration dialog reopened, each stored assignment was matched to a
  peak by walking the possible pairings nearest-first and taking each as
  it came. In a doublet that is the wrong order to decide in: the first
  pairing considered claims its line, and the peak next to it is left
  with whatever remains, even when swapping the two would have moved
  both less. The pairing is now the one that minimises total
  displacement across all the peaks at once.

  A match whose runner-up is nearly as good is now left blank instead of
  guessed. The two outcomes are not equally bad -- a blank costs one
  retyped energy, while a wrong energy produces a calibration that
  passes through every assigned point, so its coefficients and residuals
  both look reasonable and nothing says otherwise.

  Measured over 154,000 generated peaks with a different width on each,
  as real fits produce: peaks separated by 1.5 x FWHM or more are now
  never restored wrongly, where the old pass erred on some. Closer than
  that the result is improved rather than guaranteed -- 16,453
  misassignments became 1,523 across all separations -- because below
  one width the two peaks are not separable and no rule can settle which
  line belongs to which.

### Internal

- The channel/keV conversion methods and the calibration dialog opener
  were written twice, once in the main window and once in the matrix
  panel, character for character. They now come from one
  `CalibrationViewMixin`, alongside the `GoToMixin` added for the same
  reason in 4.1.1. The two windows keep their own
  `_apply_calibration_change`, which genuinely differs between them.
  The copies had not drifted yet; this same pair had already done so
  once, which is what the 4.1.0 audit found.

- Removed two `MatrixCutState` methods that nothing called and that each
  cleared half of what `reset()` clears -- a field added to `reset()`
  would not have reached them.

- Dropped an unused import and a comprehension that rebuilt each tuple
  unchanged before passing it on.

## [5.0.0] - 2026-09-04

### Added

- **Peak energies can be assigned from a `.sou` source file.** A `.sou`
  file lists the known gamma lines of one calibration nuclide as four
  numbers per line -- energy, energy error, intensity, intensity error --
  and loading one lets a fitted peak be matched to a line instead of
  having its energy typed by hand. The reader is deliberately strict:
  any line that is not four finite numbers is refused, naming the line,
  rather than skipped, because a silently dropped line would leave you
  calibrating against a source quietly missing a peak. The intensity
  column is shown but never relied on -- the sample files normalise
  their strongest line to anything from 1000 to 100000, so there is no
  common scale to trust.

- **A calibration plot window.** Calibrating now opens a window showing
  the fit rather than reporting coefficients in a status line: the
  assigned points with their channel error bars, the fitted curve drawn
  across the whole channel range so extrapolation beyond the assigned
  points is visible, a residual strip beneath it, the coefficients with
  uncertainties, and a reduced chi-squared. Coefficients look equally
  plausible whether or not one point was misidentified; the residual
  strip is where that shows. The window opens as soon as the
  assignments can be fitted and redraws after every change to them --
  an energy typed, a source loaded, a suggestion taken -- so a
  misidentified line is visible while it can still be corrected, rather
  than only once the calibration has been applied.

- **Reduced chi-squared for a calibration.** Channel uncertainties are
  converted to energy through the calibration's own local slope. It is
  reported only when it means something: the underlying fit falls back
  to unweighted if *any* centroid error is unusable, and a chi-squared
  computed from the usable subset would be judging a fit that was never
  performed. In that case, and three others, the window says why instead
  of showing a number.

- **Export to CalEnEff.** A `Finish` button writes the seven
  whitespace-separated columns CalEnEff reads -- channel, channel error,
  net area, area error, energy, intensity in percent, intensity error --
  with absolute uncertainties, as its own source documents. The area
  written is the net area, since CalEnEff computes efficiency as N / I,
  and a gross area would fold the background into the efficiency curve.
  Because `.sou` intensities have no common scale, the strongest line in
  the loaded file is normalised to 100, matching CalEnEff's own sample.
  A constant factor rescales the efficiency curve without changing its
  shape.

- **Energy assignments are remembered per spectrum.** They survive
  closing and reopening the calibration dialog, and are restored after a
  refit by matching each assignment to a peak within that peak's own
  FWHM. A `Clear` button forgets them -- along with the loaded source
  file -- without disturbing the calibration currently in effect.

### Changed

- **The Fit Results panel has been re-columned** to `Position`,
  `Volume`, `FWHM` and `chi^2`. The fit region has moved into a tooltip
  that now covers the whole row, and the row-number column is gone
  entirely -- both were spending width to show something you rarely
  read. Each remaining column is sized to its own contents rather than
  to an equal share of the dock.

- **Values carry their uncertainty in compact notation**, as nuclear
  data tables quote them: `1332.49(12)` is 1332.49 with an uncertainty
  of 0.12, the parenthesised digits being in units of the last decimal
  shown. A parameter held fixed, or one the data does not constrain,
  shows no parenthesis rather than a misleading `(0)` or `(nan)`.
  Position and FWHM are capped at two decimals -- an uncertainty too
  small to write in them is dropped rather than rendered as `(0)`, so a
  well-determined line reads as `352.72` instead of `352.7217(14)`.
  Volume is not capped: it counts events, where the uncertainty is
  routinely larger than one and the parenthesised digits are all of it.

## [4.2.2] - 2026-08-27

### Added

- **A warning when a calibration folds back on itself.** A quadratic
  calibration reverses direction at one channel, and if that channel
  falls inside the loaded spectrum, two different channels end up
  sharing the same energy -- so converting an energy back to a channel
  has two answers, and Go To or an energy typed into the Fit Parameters
  panel may resolve to the wrong one. Nothing else about such a
  calibration looks wrong: it still passes through every assigned point,
  so the coefficients and residuals can both look reasonable. Setting
  one now says so, and suggests the usual causes (a mistyped energy, a
  peak assigned to the wrong line, or points that simply do not support
  a quadratic). A calibration that only bends beyond the last channel is
  ordinary and stays silent, as does a straight line.

### Internal

- The `.mtx` decode-speed guard no longer times one decoder to
  completion before the other. It alternates them, swapping the order
  each round, so background load reaches both sides equally. Timing them
  in sequence put the two measurements minutes apart inside a full suite
  run, and load covering only the first window was enough to fail the
  test with nothing wrong in the code -- which happened once during an
  overnight run, reporting a ratio twice its normal value while three
  immediate re-runs on an idle machine passed. The sample count also
  rose from three to six per side: the control test compares a decoder
  against itself with only 5% of headroom, and three samples were too
  few for a best-of estimate to stay inside that. Both now hold under
  six competing CPU-bound processes, and the guard still fails as it
  should when the optimization is reverted.

## [4.2.1] - 2026-08-26

Support for a new spectrum format, plus a Windows packaging and
documentation overhaul.

### Added

- **`.lzs` spectrum files (labZY / nanoMCA) can now be opened**, from
  **File > Open...** like any other spectrum. The histogram is read
  together with the instrument's own two-point energy calibration,
  which is applied automatically when the file marks it enabled and no
  calibration is already active -- the same rule an N42 file's
  calibration follows. Acquisition times, hardware registers and
  firmware details are ignored, and the format is read-only.

  Two details of the format are worth knowing, because both would
  quietly corrupt a reading if handled naively. A file's `softsize`
  field is **not** the number of valid channels: one of the sample
  files declares 8192 against a hardware size of 16384 while holding
  99.97% of its counts above channel 8192, so the full histogram is
  always read. And the files are not strictly valid XML -- every one
  written by the current firmware closes a tag in its status section
  with a mismatched name, which a conventional XML reader rejects
  outright. Each section is therefore read independently, so a defect
  in a part of the file this app ignores cannot stop the spectrum
  loading.

- **Windows install instructions** (`packaging/windows/INSTALL.md`),
  shipped with each release. They explain the "unknown publisher"
  warning Windows shows — what it does and does not mean, and how to get
  past it — how to install without an administrator prompt, and why the
  very first launch is slower than every launch after it (Windows
  Defender's initial scan and a one-time font-cache build, neither of
  which recurs).
- **A `SHA256SUMS.txt` with every release**, so a download can be checked
  against the file that was actually published. Since the installer is
  not code-signed, this is the meaningful integrity check — and unlike a
  signature prompt, it detects a corrupted or altered download.

### Changed

- **The Windows build ships as a directory rather than a single-file
  executable.** The old `--onefile` build unpacked its entire ~108 MB
  bundle into a temporary folder on *every* launch, with nothing cached
  between runs — a cost the Linux packages never paid, because they were
  already built this way. Repeat launches are now quicker, and the app no
  longer looks like a self-extracting archive to antivirus software,
  which is a shape scanners treat with suspicion. The installer hides the
  difference: it installs and uninstalls exactly as before.
- **The Windows installer download is substantially smaller**, now that
  it compresses its contents. The previous single-file build was already
  compressed internally, so compressing the installer too would have
  gained nothing; a directory of loose runtime files compresses well.

### Internal

- The Windows bundle is no longer UPX-packed. Packing every executable and
  DLL re-creates the self-extracting shape that antivirus heuristics treat
  with suspicion -- which is the same shape leaving the single-file build
  had just removed, and it matters for an unsigned application, where
  scanners have little else to judge by. The setting was inert (UPX is not
  installed on the build machine, so it was silently skipped and no
  released binary was ever packed), but a setting that only waits for a
  tool to appear is a trap rather than a preference.

## [4.2.0] - 2026-08-26

Everything in this release comes out of a full audit of the codebase —
13 findings across correctness, stability and polish, each fixed with its
own regression test, plus randomised sweeps (including the first-ever
sweep of the fitted-background mode: 200 cases, no violations) and a
leak-regression check confirming repeated matrix-panel open/close stays
flat.

### Fixed

- **Multiply and Normalize now propagate uncertainties correctly for
  file-loaded spectra.** Scaling a spectrum's counts by a factor *f* left
  later fits and integrations reading the scaled counts as plain Poisson
  data, which misstates the variance by exactly *f* — every error bar and
  reduced χ² on a multiplied or normalized spectrum was off by √f, with no
  warning. The uncertainty is now derived from the pre-scale counts and
  scaled with the data. Multiplying by exactly 1 changes nothing, as it
  should.
- **Double-clicking a stored fit restores its "Fit background" mode.** It
  used to restore the other two mode flags but not this one, so the
  parameters panel came back without its background rows and a refit
  silently ran in the wrong background mode — producing different areas
  and uncertainties than the fit being revisited.
- **A ROOT histogram bin holding a value too large for a 64-bit count is
  refused with a clear message** instead of silently wrapping to a
  meaningless number on import. (Non-finite bins were already refused.)
- Three crashes from ordinary input are gone: picking a binary file in
  **Load Fits…**, typing `nan`/`inf` — or, with a quadratic calibration
  active, an energy the calibration cannot reach — into the **Fit
  Parameters** panel, and opening an N42 file whose calibration reference
  contains an apostrophe or bracket (legal XML).
- **The heatmap's axes now tick in real channel numbers.** On large
  matrices the display is downsampled, and the axis labels used to show
  the downsampled indices while saying "channel" — off by 8× on an
  8192-channel matrix.
- The Energy Assignment dialog names the offending row when an energy is
  entered as `nan`/`inf`, instead of failing later with a message about
  the whole calibration.
- Activating the same multi-gate cut always produces the same auto-log
  file name regardless of the order the gates were marked in; previously
  each marking order got its own file, splitting one cut's fit log.

### Added

- **Log scale Y in the matrix panel**, on the same Ctrl+Y as the main
  window — the one view control the projection view was missing.
- **Saving a derived spectrum now says what was saved.** No spectrum file
  format stores propagated uncertainties, so saving a matrix cut or an
  Add/Subtract result keeps only the counts — and reloading the file
  re-assumes Poisson uncertainties. A note after such a save says so;
  saving an ordinary file-loaded spectrum is unchanged.

### Internal

- The decoded-matrix disk cache marks an entry as recently used on every
  hit, so its least-recently-used eviction works even where the
  filesystem never updates access times (common on Windows/NTFS).
- LaTeX export escaping is a single pass and can no longer mangle
  backslashes; the fit-plausibility, calibration round-trip, codec
  round-trip and integration self-consistency sweeps were all extended
  and ran clean.

## [4.1.2] - 2026-08-24

### Changed

- Reading a `.mtx` matrix file is a few percent faster. `lc_codec.decode_row`
  built its output through a pre-sized list, on the assumption that this
  avoided per-`append()` growth overhead; a direct A/B — same code, same
  rows, only that one difference — measured it 5–6% *slower* than plain
  `append()`/`extend()` on Python 3.13, so it was removed. Decoded values
  are unchanged, verified byte-for-byte across all 16384 rows of both real
  matrix fixtures and on every decode error path.

### Internal

- The `.mtx` decode-speed regression test no longer asserts an absolute
  wall-clock bound. That bound was calibrated on one machine, which made
  the test a property of the hardware: it failed outright on slower
  hardware with no regression present, and cleared the bar by only ~9%
  even where it passed. It now times the decoder against a frozen copy of
  the pre-optimization implementation in the same process and asserts a
  ratio, which holds on any machine, alongside a control test proving the
  guard can still fail.

## [4.1.1] - 2026-08-22

### Added

- Knowledge Database sections on **how the background line is determined**,
  what <kbd>Ctrl+B</kbd> previews (and that it is unaffected by the "Fit
  background" checkbox — it always shows the same two-point line), and what
  a committed fit draws: the dashed line, the shaded uncertainty band, the
  total model curve and each peak's contribution. The band appears in both
  fitting modes; what differs is whether its width comes from the two region
  means or from the joint fit's own covariance.
- **Go To** (<kbd>Ctrl+G</kbd>, or View &gt; Go To...) jumps the view to one
  place in the spectrum. Type an energy in keV when a calibration is active
  or a channel when one is not — the dialog asks for whichever the x-axis is
  showing, and states the range the spectrum covers. The view centres on the
  target in a 100-channel window with the Y axis rescaled to what is on
  screen, and a dotted marker is left at the spot. Near either end of the
  spectrum the window slides inward rather than being halved, so a line at
  channel 5 still gets context around it. The mark is stored as a channel,
  so toggling the calibration moves it to the matching energy instead of
  stranding it. <kbd>Ctrl+C</kbd> clears it with the other marks. Works the
  same way in a matrix panel's projection.

### Changed

- **Log scale Y moved from <kbd>Ctrl+G</kbd> to <kbd>Ctrl+Y</kbd>**, freeing
  the key every editor and browser uses for "go to". Ctrl+Y is the better
  mnemonic for it in any case. Calibration keeps <kbd>Ctrl+L</kbd>.

### Fixed

- **The dialog flicker returned on AlmaLinux, and the Linux packages were
  the reason.** v4.1.0 stopped forcing the X11 platform so Qt could use
  Wayland, which is what removed the flicker — but neither the .rpm nor
  the .deb declared the Wayland client libraries, because those dependency
  lists dated from when the app always forced X11. AlmaLinux 10 ships
  neither `libwayland-cursor` nor `libwayland-egl` by default, so Qt found
  its own Wayland plugin, failed to load it, silently fell back to
  XWayland, and the flicker came back. Ubuntu happened to have both
  preinstalled, which is why only one distro showed it. Both packages now
  require them.
- **A shortcut sharing a letter with a marking key no longer arms that
  marking.** <kbd>Ctrl+B</kbd> (Preview Background Fit) armed background
  marking, <kbd>Ctrl+R</kbd> (Rebin) armed the fit region, and in a matrix
  panel <kbd>Ctrl+C</kbd> (Clear) armed cut marking — the key filter only
  ever looked at which letter arrived, never at the modifiers. It mattered
  more than a stray flag suggests: the shortcut usually opens a dialog,
  which takes focus, so the key release that would disarm it never arrived
  and the next ordinary click placed a mark nobody asked for. Found while
  adding Go To, which would have been a fourth instance.
- Two HowTo cross-references pointed at "11. Matrix analysis" when that
  section had drifted to 13. The section numbering and every numbered
  cross-reference are now checked by a test.
- The Knowledge Database claimed the background's uncertainty band is
  narrowest **at** the two background regions. It is narrowest *between*
  them — averaging two independent measurements beats either alone, so for
  regions known to ±2.1 and ±2.4 counts the band closes to about ±1.6
  between them.

## [4.1.0] - 2026-08-19

A full audit of the code for scientific correctness, stability and
performance, and the fixes for everything it found. **Several reported
uncertainties change**, and one of them changes by a large factor. None of
the reported *values* change -- areas, positions and widths are unaffected
except where noted under Changed.

### Fixed

- **A multiplet's total area uncertainty was overstated, by up to a factor
  of ten.** The net total added each peak's uncertainty in quadrature,
  which is only valid if the peaks are independent. Overlapping peaks are
  strongly anti-correlated: the data pins down how many counts the group
  holds far better than how they divide between the peaks. The total is
  now propagated through the fit's whole covariance matrix in one step.
  Validated against a 400-realisation Monte Carlo -- refitting the same
  spectrum under fresh noise and measuring the actual spread of the
  fitted total. For a doublet one sigma apart the old figure was 2324
  against a true spread of 233; the new one is 238. Single-peak fits and
  well-separated peaks are unaffected.
- **A fit's region gross-area uncertainty ignored a supplied variance**,
  reporting the Poisson square root even for a matrix cut, whose variance
  exceeds its own counts. Measured a factor of two low, and it left two
  numbers in the same results panel disagreeing about how well one
  spectrum was known.
- **Multiply and Normalize left a derived spectrum's variance untouched**,
  so every later fit on it reported uncertainties too small by the scale
  factor -- silently. Scaling counts by f scales their variance by f squared.
- **Rebin made a derived spectrum impossible to fit.** Its variance kept
  the pre-rebin channel count, which the fitter then rejected outright.
  The variance is now rebinned with the counts.
- **A peak fitted with "Left tail" on could report an absurd area** -- 6e18
  counts for a peak of amplitude 3800. The tail decay length was bounded
  below but not above, so on data with no real tail the tail fraction went
  to nearly zero, the tail stopped contributing to the model, and the decay
  length was left unconstrained and wandered as far as 7e18. The fitted
  curve stayed perfectly good, which is what made this easy to miss, but
  the area formula's tail term grows with that length and the product is
  enormous even for a negligible tail fraction. In a randomised sweep, 16
  of about 150 tailed fits reported an area more than a hundred times their
  own Gaussian core; now none do. The decay length is bounded at 20 times
  the widest peak width, which is permissive enough not to touch a genuine
  tail -- fitting data generated *from* the tailed shape recovers a true
  decay length of 10 sigma as 10.1, with the area correct to better than
  1%. The trade-off: the unbounded fit reached a marginally lower
  chi-square in about 12% of tailed fits (worst case, 0.05 in reduced
  chi-square), because a decay length of 1e18 acts as a flat pedestal that
  absorbs background mismatch. That is the background's job, not the
  tail's.

- **Dialogs no longer vanish and reappear on WSL.** Opening a file or
  matrix dialog made it appear, disappear after about a second, and come
  back a few seconds later. The cause was this app's own workaround: it
  forced the X11 platform under WSL to dodge an older WSLg bug that
  rendered the main window at zero size, and going through XWayland is
  where the flicker came from. It now runs on Wayland, which removes that
  layer, and keeps X11 as an automatic fallback for compositors that still
  need it — detected by measuring the window at startup rather than by
  guessing at versions. The flicker leaves no trace in the X protocol (one
  map, one expose, one unmap, no repeated exposes), which is why it was
  previously documented as unfixable.
- The matrix panel drew its projection with a thinner line (0.8) than the
  main window draws a spectrum (1.5), so the same data looked fainter in
  one view than the other.

### Added

- **Integration can use a derived spectrum's propagated variance**, as
  fitting already did, so the two stop disagreeing about the same data. It
  also means a cut can now be integrated where its counts have gone
  negative -- there is no Poisson variance to read off a negative count,
  but a propagated one is perfectly well defined. Spectra read from a file
  are unaffected and keep TV's exact behaviour.
- **Calibrating from fitted peaks is weighted by each centroid's own
  uncertainty.** The feature's whole claim is that fitted centroids beat a
  cursor position, and an unweighted fit threw that away -- the weakest
  line you assigned pulled as hard as the strongest. The assign dialog
  gained a "± ch" column showing each peak's uncertainty, and the status
  bar now reports the fitted slope with its own uncertainty when more than
  the minimum number of points is assigned.
- Knowledge Database sections on why a derived spectrum's uncertainty is
  not the square root of its counts, and on how the net total's
  uncertainty is propagated.

### Internal

- The drag-pan rule is shared between the main window and the matrix panel
  rather than duplicated, so the panel's second marking controller cannot
  be forgotten in one copy.
- The two drawing hot paths use the cached channel axis that already
  existed for them.

## [4.0.1] - 2026-08-18

Two interaction fixes.

### Fixed

- **The selected entry in the ROOT object list is now visible.** Opening a
  ROOT file preselects the first histogram, and pressing OK always loaded
  it -- but nothing looked selected. Two causes: the dark theme styled
  tables and lists but never tree views, which is what that dialog uses,
  so it fell back to unstyled defaults; and the list did not hold focus,
  and an unfocused list draws its selection in a pale grey in either
  theme.

### Changed

- **Dragging with the left mouse button now slides the spectrum
  sideways**, the same gesture the right button already had: the X axis
  keeps its width and the Y axis rescales to fit what is on screen. Works
  in the main window and in a matrix panel's projection.

  Holding a marking key still marks and never pans -- <kbd>B</kbd>,
  <kbd>R</kbd> or <kbd>P</kbd> in the main window, <kbd>C</kbd> or
  <kbd>G</kbd> in a matrix panel -- so marking is unaffected. Left-drag
  also stands aside while the plot toolbar's own Pan or Zoom tool is
  active. Right-drag is unchanged and still pans even with a marking key
  held.

## [4.0.0] - 2026-08-18

ROOT file support, and a set of corrections to how peak areas and
uncertainties are computed. Both came out of a study of HDTV, the
ROOT-based successor to the TV program this app ports.

**Read this before comparing results against 3.1.4.** Several numbers
this release reports are different, and in every case the old one was
wrong. If you have results from an earlier version that matter, re-run
those fits rather than assuming they still agree.

### Numbers that changed

- **Peak volume now includes the tail.** It was the integral of the
  Gaussian core alone, so any fit with a left tail reported an area
  short by whatever the tail held -- 5% for a small tail, 14% at a
  typical one, and over 40% for a long tail. Volumes with no tail are
  unaffected.
- **Volume uncertainty now accounts for correlations.** It previously
  added relative errors in quadrature, which assumes amplitude and width
  are independent. In a peak fit they are strongly anti-correlated, so
  the reported uncertainties were too large -- by about 14% in a typical
  case.
- **The background now carries its own uncertainty.** It was treated as
  exact, which it is not: both ends of the background line are averages
  of real counts. Background-included ("full") areas therefore have
  slightly larger, and honest, uncertainties.
- **Peak widths are seeded from the region's integral.** The old seed
  was systematically about half the true width. Fits that previously
  failed to converge on crowded multiplets now generally succeed --
  measured over 1200 randomised hard cases, failures fell from 41 to 12.
  Well-behaved fits land in the same place as before.
- **Matrix cuts weight the background by the channels actually summed.**
  A background band left hanging over the edge of a matrix used to
  under-subtract, leaving up to a quarter of the gross counts behind.
  Overlapping background bands also used to count their shared channels
  twice.
- **Rebinning now anchors the calibration on the centre of each group of
  channels** rather than its first channel, correcting an energy offset
  of half a channel at factor 2 and 3.5 channels at factor 8.

### Added

- **ROOT files.** File > Open ROOT File... reads 1D histograms as spectra
  and 2D histograms as matrices, from anywhere in the file's directory
  tree. A calibrated axis is read and applied automatically. Reading only;
  nothing is written back.
- **Save and reload fits.** File > Save Fits... and Load Fits... keep an
  analysis across sessions. Loading offers either restoring the saved
  numbers or re-running each fit from its saved marks with the current
  code -- worth using given the changes above.
- **Calibrate from fitted peaks.** Assign known energies to peaks you have
  already fitted and calibrate from their fitted centroids, which is more
  accurate than positioning a cursor. The worst residual is reported, so a
  mistyped energy is visible rather than silently absorbed.
- **Reload Spectrum (F5)** re-reads the active spectrum from disk while
  keeping its calibration, fits and marks -- for watching a measurement
  that is still running.
- **CSV and LaTeX export** alongside the existing text report, one row per
  peak.
- **Fit background** option, fitting the background line together with the
  peaks instead of subtracting it first. Off by default. Peak
  uncertainties grow when it is on, because they then include how well the
  background itself is known.
- **Several gates per matrix cut**, for gating on more than one member of
  a cascade at once. Hold <kbd>C</kbd> and mark as many as you want; they
  are summed, overlapping gates count their shared channels once, and the
  background weighting totals across all of them.
- **A shaded uncertainty band** around the background line, narrow between
  the background regions and wider outside them.

### Changed

- Matrix cuts and Add/Subtract results now carry their propagated
  per-channel uncertainties, and fits to them are weighted by those rather
  than by assuming Poisson counts. Reported uncertainties on such fits
  grow accordingly.
- Re-opening a matrix is roughly 17x faster, from a cache of the decoded
  data kept outside your data directory.

### Fixed

- Overlapping cut or background regions no longer count their shared
  channels twice.
- A background region marked entirely outside a matrix contributes
  nothing, as a consequence of the weighting rule rather than a special
  case.

## [3.1.4] - 2026-08-17

A refinement to the matrix cut, plus documentation of how its background
subtraction actually works.

### Changed

- **A background region marked entirely outside the matrix is now
  ignored** when activating a cut, contributing neither counts nor
  width. Previously such a region still counted toward the background
  width, which quietly weakened the subtraction even though the region
  had no data under it. If every background region is outside the
  matrix, no subtraction is performed.
- A background region that merely *overlaps* the edge of the matrix is
  unaffected and still counts its full marked width — that is the
  behaviour corrected in 3.1.3 and it remains in place.

### Documentation

- The Knowledge Database now explains the cut's **gate-width weighting**
  in full: the formula used, a worked example, the fact that widths are
  counted inclusively, and why adding more background regions improves
  the statistics rather than weakening the subtraction.
- It also spells out the **matrix-edge caveat**: region widths come from
  where you marked, while counts can only come from data that exists, so
  a background band left hanging over the edge removes less background
  than intended. Mark background bands well inside the data.

## [3.1.3] - 2026-08-17

Corrects two faults in the matrix cut that removed too much background,
and adds a way to slide along a spectrum with the mouse. If you have
activated cuts whose regions reached beyond the edge of the matrix, those
results were wrong and are worth recomputing.

### Added

- **Drag with the right mouse button to slide the spectrum sideways.**
  The X axis keeps its current width and the Y axis rescales as you go to
  fit whatever is on screen, so a small peak is no longer flattened by a
  tall one that has scrolled out of view. Panning stops at the ends of
  the data. Works in the main window and in matrix panels. The left
  button is unchanged — it still places marks.

### Fixed

- **Ctrl+C in a matrix panel now clears the cut and background marks**
  as well, exactly as the Clear Marks button does. It previously cleared
  only fit marks, so cut marks survived it — and since redrawing the plot
  removes their markers from view without forgetting them, it was
  possible to be left with an active cut region you could no longer see.
  An already-activated cut spectrum is separate and is not affected.
- **Activating a cut could subtract far too much background.** Two
  separate causes, both requiring a cut or background region marked
  partly beyond the edge of the matrix — easily done by dragging past
  the end of a projection:
  - The background scale factor was computed from the part of each
    region that overlapped the matrix, rather than from the region as
    marked. That inflated the factor and removed too much: a single
    background region reaching past the low edge left about 7% of the
    correct net counts.
  - A background region lying entirely below channel 0 was summed as
    though it covered nearly the whole matrix, injecting a large
    spurious background that was then subtracted. A region past the
    upper edge was never affected.

  Cuts whose regions lay wholly inside the matrix were already correct
  and are unchanged.

### Notes

- Both faults were found by checking this code against the original TV
  implementation line by line, and the corrected version now reproduces
  TV's results exactly across a wide randomised comparison.
- One consequence, matching TV: a background region marked entirely
  outside the matrix still counts toward the background width, so it
  weakens the subtraction rather than being ignored.

## [3.1.2] - 2026-08-17

Results of a full audit of performance, stability and usability. The
memory fix is the one that matters in a long session.

### Fixed

- **Closing a matrix window now frees its memory.** A closed matrix
  window was still holding its entire decoded matrix — around 500 MB for
  a full-size one — so opening and closing several matrices in one
  session steadily consumed memory until the application was restarted.
- **A failed fit now names the peaks involved**, rather than the
  program's internal parameter names. Where it previously read "could
  not determine amp_0, amp_1, pos_0, ..." it now says "could not
  determine peaks 1, 2, 3, 4", and explains that peaks marked at nearly
  the same position, or too narrow a fit region, are the usual cause.

### Performance

- **Redrawing is faster on spectra carrying many fits.** Fits lying
  entirely outside the visible range are no longer redrawn: with 100
  committed fits, a redraw while zoomed in on part of the spectrum drops
  from about half a second to under a tenth. Viewing the whole spectrum,
  where every fit really is on screen, is unchanged.

### Documentation

- The Knowledge Database now explains **what "± n/a" means** when a fit
  reports it — that the value is real and only its uncertainty could not
  be determined, that a left tail on a peak without one is the usual
  cause, and that unchecking Left tail removes it. It also covers how
  that appears in exported reports and logs.
- The HowTo now describes the progress window shown while a matrix
  loads, and notes that loading is slower from a network share.

## [3.1.1] - 2026-08-16

A performance and responsiveness release, addressing matrix loading and
zooming feeling sluggish — most visibly on Linux.

### Changed

- **Opening a matrix no longer freezes the application.** The decode now
  runs in the background behind a progress dialog, so the window keeps
  responding and shows how far along it is. The decode itself takes
  slightly longer in absolute terms as a result; it no longer blocks
  everything while it runs.
- **Zooming is smoother.** Rapid mouse-wheel zooming previously redrew
  the plot once per wheel click; those redraws are now combined, so a
  burst of ten clicks costs one redraw instead of ten. The difference is
  most noticeable where drawing is slow — a remote desktop, a virtual
  machine, or any system without graphics acceleration.

### Performance

- **Matrices load roughly twice as fast on Linux** and about 10% faster
  on Windows. Three separate causes: the file is now read in one
  operation instead of one per matrix line (which dominated when the
  file lived on a network or virtual filesystem, such as a Windows drive
  seen from WSL), decoded rows are assembled more efficiently, and the
  Linux packages are now built against a newer Python whose loop
  performance is markedly better.

### Notes

- The Linux `.deb` and `.rpm` are built against Python 3.12 rather than
  3.9. The minimum supported system is unchanged — they still run on the
  same RHEL- and Debian-family releases as before.

## [3.1.0] - 2026-08-16

A correctness and robustness release. It fixes everything found by a
full audit of v3.0.0, including five crashes or silent-corruption bugs
reachable in ordinary use, and restores exact agreement with TV in two
places where the fitting maths had drifted.

### Fixed - crashes and data corruption

- **Integration on a spectrum containing negative counts** (most easily
  produced by Subtract Spectra) crashed the application. It now reports
  a clear error instead.
- **Opening a file the app could not read as text** — an image, a PDF,
  anything picked through the "All files" filter — crashed the
  application. Such files are now rejected with a message.
- **A corrupt or truncated .n42 file** could exhaust memory and take the
  application down. Run lengths are now bounded, as they already were
  for .spk and .mtx.
- **A very large or infinite Multiply/Add/Subtract factor** silently
  corrupted the spectrum's counts in place, with no visible error. Such
  factors are now rejected.
- **The matrix panel's Fit Results table never filled in**, so fits made
  on a projection could not be selected, removed or exported from it,
  despite the documentation saying otherwise.
- **A calibration file or .n42 containing "nan" or "inf"** was accepted
  and made every displayed energy blank. Coefficients must now be finite.

### Changed - fitting behaviour

- **Peak fits now start from the same initial width TV uses.** The
  previous starting guess was twice TV's. This changes fitted results
  for closely-spaced multiplets and makes fits converge more reliably:
  across 200 randomised test fits the old guess failed to converge 10
  times where the corrected one never did, and average position error
  roughly halved.
- **A fit whose tail parameters the data cannot pin down is no longer
  thrown away.** Previously the whole fit was rejected. It now reports
  position, width and area normally, showing "n/a" for only the
  uncertainties that could not be determined. Fits where the peak
  parameters themselves are undetermined are still rejected.
- The solver's last-resort recovery step now re-applies its own step
  limits, so a fitted peak can no longer land outside the marked region.
- Background uncertainty for Integration used the wrong statistical
  moment, making the reported background skewness error incorrect
  whenever background regions were marked.

### Changed - other

- The zoom level is now preserved when toggling log scale, toggling a
  spectrum's visibility, or removing a spectrum.
- Save Spectrum always writes a real file extension, instead of an
  extensionless file on Linux.
- Activate Cut labels are now path-safe, so automatic fit logs are no
  longer written to truncated filenames.

### Performance

- Multi-peak fits are substantially faster: the solver no longer
  computes a full derivative matrix for trial steps it then rejects.
- Loading a large 2D matrix is faster.
- Adding or removing spectra no longer rebuilds the whole spectra list;
  with many spectra loaded this is 10x faster at 20 and around 57x at
  200.

### Notes

- Automatic fit logs (`*_fits.jsonl`) now write `null` rather than a
  bare `NaN` for an undetermined uncertainty, so the files are valid
  JSON for other tools.
- matplotlib is now pinned below 3.12; see requirements.txt.

## [3.0.0] - 2026-08-13

### Added

- **Matrix analysis**: `File > Open Matrix...` (`Ctrl+Shift+O`) opens a 2D
  gamma-gamma coincidence matrix (`.mtx`) in its own window. Both the X and Y
  projections are computed up front; pick which one to work on from the
  dropdown, displayed as a histogram like any ordinary spectrum. Hold `C` to
  mark a cut (signal) region and `G` to mark one or more background regions,
  then **Activate Cut** (`Ctrl+Alt+C`) to compute a background-subtracted
  spectrum (region-width-weighted, same convention as Integration) and add
  it to the main window like any other loaded spectrum. **Show
  Heatmap...** opens a separate, view-only 2D intensity map for visual
  reference. The Knowledge Database gained a new section explaining 2D
  matrices, projections, and cuts/gates for anyone unfamiliar with the
  technique.
- **Full fit/integrate/calibrate/zoom parity for the matrix panel**: the
  projection view now supports everything the main window's ordinary-spectrum
  view does. Mark background/fit region/peaks (`B`/`R`/`P`) and fit
  (`Ctrl+F`), integrate (`Ctrl+I`), or preview the background alone
  (`Ctrl+B`) directly on the projection, with its own Fit Results and Fit
  Parameters docks. Calibration (`Ctrl+L`) is shared with the main window --
  calibrating from either window updates every open window's display.
  `Ctrl+=`/`Ctrl+-`/`Ctrl+0` and the scroll wheel zoom the projection's X
  axis. Switching between X and Y projection clears in-progress marks and
  fits, since it's different underlying data.

### Fixed

- **Fits and integrations on a matrix projection, an activated cut, or an
  Add/Subtract result could auto-log to the wrong location** (and default
  "Export Fit Report" to the same wrong place). These spectra only ever had
  a display label as their path (e.g. "gg.mtx x projection", "a.spe +
  b.spe"), not a real one, so both features silently fell back to the
  process's working directory instead of somewhere sensible. All three now
  anchor to a real directory -- the source `.mtx` file's own directory for
  projections and cuts, the first operand's directory for Add/Subtract --
  while the spectrum's displayed name in the Loaded Spectra list is
  unchanged. This bug affected Add/Subtract Spectra since its v2.1.0
  introduction, not just the matrix features new in this release.

## [2.2.2] - 2026-08-13

### Fixed

- **The built-in Save/Home/Pan toolbar icons could get stuck on the wrong
  color after switching theme**, most reliably visible on Windows.
  matplotlib only colors those particular icons once, when the toolbar
  is first built, so toggling dark theme afterward updated everything
  else but silently left those three icons showing whichever color
  matched the theme active at startup. They're now explicitly
  re-rendered on every theme change, matching this app's own
  zoom/calibration toolbar icons, which already did this correctly.

## [2.2.1] - 2026-08-12

### Added

- **N42 file support (read-only)**: `File > Open...` now also accepts
  `.n42` files (ANSI/IEEE N42.42-2011). Only the raw histogram and, if
  present, the embedded energy calibration are read — everything else in
  the file is ignored, and there's no way to save back to `.n42`. If no
  calibration is currently active, an N42 file's own calibration is
  applied automatically; if one is already active, it's left alone. Files
  containing anything other than exactly one spectrum are rejected with a
  clear error rather than guessed at.

## [2.2.0] - 2026-08-11

### Added

- **Integration without background regions**: `Ctrl+I` now works with zero
  background regions marked, not just two — reports the raw gross
  area/centroid/FWHM/skewness with no background subtraction. Marking two
  background regions first still works exactly as before.
- **`Ctrl+B`**: previews the background fit computed from the two marked
  background regions alone — no fit region or peaks needed. Useful for
  sanity-checking the background before marking the rest. It's a preview
  only: nothing is added to Fit Results, logged, or exported. Press
  `Ctrl+B` again to hide it.
- **Status-bar feedback when `Ctrl+F`/`Ctrl+I`/`Ctrl+B` are pressed with
  incomplete marks** — previously silent no-ops, these now name
  specifically what's still missing.
- **Knowledge Database page** gained real formulas: how sigma relates to
  FWHM, how a fit's position/volume/uncertainties are computed (including
  the full-vs-net volume distinction), and how Integration computes
  gross/background/net directly from the data — with two new annotated
  figures.
- **HowTo page** gained documentation of the automatic per-fit JSON-Lines
  log and the `Ctrl+E` text-report export format (neither was documented
  before), and of the new `Ctrl+B` shortcut.

### Changed

- **`Ctrl+C`** ("Clear") now hides the active spectrum's committed fits
  instead of permanently deleting them — grayed out in Fit Results,
  removed from the plot, but recoverable by re-fitting the same marks.
  In-progress B/R/P marks are still cleared as before. `Ctrl+Shift+C`
  remains the permanent-delete option, unchanged.

### Fixed

- **The background line for a committed fit or integration was drawn
  across the fit region instead of the two background regions it's
  actually calculated from** — visually misleading whenever those two
  spans differ, which is the normal case. Now spans the background
  regions correctly, for both a peak fit and an integration.

## [2.1.1] - 2026-08-05

### Fixed

- **Help pages (HowTo, Knowledge Database, About) failed to open on Linux**,
  showing either no browser at all or a crash in the launched browser,
  depending on what was installed on the system. Root cause: the app
  relied entirely on the OS to know how to open an HTML file, which many
  real Linux installs don't have configured, and even when they do, the
  frozen app's own bundled libraries could interfere with the browser it
  launched. The Help menu now always launches a browser directly itself
  on Linux, sidestepping both problems. Confirmed working by the user on
  a real Linux machine after two fix iterations.

## [2.1.0] - 2026-08-05

### Added

- **Add Spectra... / Subtract Spectra...** (`Ctrl+A` / `Ctrl+Shift+A`):
  combine two loaded spectra of equal length into a new spectrum, with
  the second scaled by a user-provided factor (defaulting to 1) first.
  The originals are left untouched. Subtracting can produce negative
  channel counts in the result, which is expected and not an error.
  Picking spectra of different lengths shows an error naming both
  channel counts instead of proceeding.
- Documented in the HowTo page alongside every other Operations-menu
  command.
- The About page now credits Claude Code alongside the copyright line.

### Fixed

- A new spectrum from Add/Subtract could collide in name with an
  existing one if the same operation was repeated with the same
  inputs — since spectra are otherwise identified by that name
  internally, this could cause removing one to silently remove the
  other too. Fixed by auto-disambiguating with a `(2)`, `(3)`, ...
  suffix on collision.
- A `NaN` factor typed into the Add/Subtract dialog was not rejected
  by the "must be greater than zero" check the way it should have
  been, due to a comparison that doesn't behave as expected for `NaN`
  under IEEE-754 rules.

### Known issues

- On WSLg (WSL's GUI subsystem) specifically, a secondary window (a
  dialog such as Multiply by Factor or the file-open dialog) can
  briefly flicker — disappear and reappear — right after opening. This
  is the same underlying WSLg compositor behavior already noted below
  for the main window, just triggered by dialog creation instead of
  app launch. Purely cosmetic and self-resolving; not observed on a
  native Linux desktop, and no application-side fix exists. See
  `packaging/linux/INSTALL.md` for details.

## [2.0.0] - 2026-08-04

### Added

- **Help menu**: HowTo (full keyboard-shortcut reference and
  step-by-step guides for every operation), Knowledge Database (fit
  model, parameter meanings, calibration math, with annotated figures),
  and About (version/build-date display).
- **Native Linux packages**: `.deb` and `.rpm` installers, replacing
  the earlier AppImage. Both automatically install any missing runtime
  libraries as part of the same install command. Built on AlmaLinux 8
  for broad glibc compatibility; verified to also install and run
  correctly on current releases (AlmaLinux 10.2).
- **End-user install documentation**: a real "Installing" section in
  `README.md` (Windows and Linux requirements and commands) and
  `packaging/linux/INSTALL.md` with full Linux install/uninstall
  instructions per distro family.

### Fixed

- The original Linux AppImage release failed to run at all: missing
  FUSE on some systems, a GLIBC version mismatch on others. Replaced
  entirely rather than patched, since AppImage's FUSE requirement made
  it unreliable as a no-install option regardless.
- A packaging bug where `rpmbuild`'s default file-stripping silently
  corrupted a bundled math library, crashing the app on launch despite
  the package installing and its metadata looking correct.
- Two WSLg (Windows Subsystem for Linux GUI) display bugs that could
  leave the app's window invisible (a taskbar icon with no visible
  window) when run under WSL specifically: a Wayland window-sizing
  issue (worked around automatically, no user action needed) and a
  WSLg compositor issue (worked around by restarting WSL).
- Various minor documentation and defensive-coding issues caught during
  code review (see git history for specifics).

### Requirements

- **Windows**: Windows 10 or later.
- **Linux**: RHEL/CentOS/AlmaLinux/Rocky 8 or later, or a current
  Debian/Ubuntu release. RHEL/CentOS 7 and older are not supported —
  PySide6 (the Qt6 binding this app uses) and current numpy/scipy no
  longer publish builds compatible with that old a system, an upstream
  constraint no packaging choice can work around.
