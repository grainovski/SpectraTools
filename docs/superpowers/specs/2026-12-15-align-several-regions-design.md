# Align Spectra to several regions (7.4.4) -- design

Status: approved by the user, 2026-12-15 (keeping the shortcut: Ctrl+J
also takes the R region still marked, so the last Ctrl+K is optional).

## Why

Align Spectra to Peak (7.4.2) uses one marked line and stretches every
other visible spectrum about channel 0 (x' = b*x). That is exact at the
marked line only. When spectra differ by an offset as well as a gain
(a shifted zero, a different threshold), the far end of the spectrum stays
misaligned. With a region at each end of the spectrum, a straight-line map
x' = a + b*x corrects gain and offset together -- gain matching for
already-made single spectra.

## Decided by the user

1. Each region the user marks is the search and fit region, at the same
   detector channels, in every spectrum (as Align has done since 7.4.3).
2. One region: today's one-point stretch about channel 0, unchanged.
3. Undo Alignment reverses the map, as it does the stretch today.
4. Any number of regions (two or more), and the map is **always linear**:
   a weighted least-squares straight line, never a quadratic.
5. The fitted positions' errors carry into a and b, which are reported
   with their errors (as calibration does since 7.4.0).
6. Regions are collected with a new **Add Alignment Region** action (chosen
   over a regions dialog). Release number 7.4.4.

## Approaches considered (how regions are marked)

- **Add Alignment Region action (chosen):** mark a region with R, add it,
  repeat, then Ctrl+J. Works the way marking already works; fitting is
  untouched.
- Regions dialog (a table of channel/keV ranges): exact and reusable, but
  more typing and a new window.
- Letting R hold several regions: rejected, it would change every fit.

## Behaviour

- **Operations > Add Alignment Region (Ctrl+K)**: needs an R region marked
  in the active spectrum. Stores it in detector channels together with the
  two B background regions if both are marked (else its background is read
  just outside it, as today), draws it as a shaded band labelled with its
  number, and clears the R/B marks so the next region can be marked.
  Status bar: "Alignment region 2 added (channels lo-hi). Mark another, or
  Ctrl+J to align."
- **Operations > Clear Alignment Regions (Ctrl+Shift+K)**: forgets them.
- **Align Spectra to Peak (Ctrl+J)** uses the stored regions plus the R
  region currently marked, if it is not already stored:
  - 0 regions and a single R click: today's behaviour (unchanged);
  - 1 region: today's behaviour (stretch about channel 0);
  - 2 or more: the linear map. The active spectrum is the reference and
    never changes. In it each region's line is fitted as today
    (find_line with fit_region); in every other visible spectrum, each
    region's line is fitted in that region, then a and b are fitted from
    the pairs (p_i -> p_ref_i) by weighted least squares, weight
    1 / (err_ref_i^2 + b^2 err_i^2), iterated to convergence on b.
    Errors of a and b from the fit's covariance, scaled the same way the
    calibration fit scales its own.
  - After a successful align the stored regions are cleared (like the
    marks today).
- **The re-binning** generalises `stretch` to the affine map on the
  detector channel (old bin edges map to a + b*edge), with the same
  proportional, count-conserving split and linear variance split; content
  pushed off either end is reported as lost, as today. The one-point
  stretch is the case a = 0.
- **Refusals, per spectrum (it is skipped and named, the others still
  align):** any region whose line cannot be fitted or fails today's
  runaway/width checks (width checked against b); b outside
  ALIGN_FACTOR_BAND. A spectrum is aligned only if **every** region's line
  is found in it (builder's call: no silent dropping of a region).
- **Refusal for the whole command:** two regions whose reference lines lie
  closer than a few FWHM (b would be undetermined), or regions that
  overlap.
- **Message:** "Aligned 3 spectra at 2 regions (channels 412.3, 3105.8):
  run2.spe x' = (1.2 ± 0.3) + (1.0042 ± 0.0002)·x, ..." with the existing
  Skipped / Lost / check-it notes. With 3+ regions also the reduced χ² of
  each straight line, so a poor line (wrong peak, non-linear gain) shows.
- **Undo Alignment**: unchanged mechanism (one level, restores data,
  variance, fits and variance floor).
- Closing or reloading a spectrum does not affect the stored regions (they
  are channels, not tied to a spectrum); calibration off/on does not
  either.

## Also in 7.4.4

Help page for Align (new section with the two-region case and a figure),
CHANGELOG 7.4.4, version number, tests: the affine re-binning (counts
conserved, centroid moved exactly by a + b*x, variance), the least-squares
map and its errors against a hand calculation, the refusals, the UI path
through Ctrl+K / Ctrl+J / Undo (main window, not just the functions), and
a real-data check on two runs with a known gain drift (Na22_112726 vs
Na22_261126, CH1).

## Non-goals

Quadratic or higher maps; aligning matrices or list-mode data; changing
how R/B/P marks or fitting work.

## Left to the builder

Band colour and label placement; the exact "too close" threshold; the
convergence tolerance on b.
