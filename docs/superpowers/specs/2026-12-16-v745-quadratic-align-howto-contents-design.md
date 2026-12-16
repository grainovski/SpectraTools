# 7.4.5: quadratic alignment from four regions, How-to contents

Approved by the user 2026-12-16 ("yes, go ahead").

## Intent

1. The How-to page gets a clickable contents list, like the Knowledge
   Database's (7.4.4), placed immediately after the keyboard-shortcut
   tables, before "Step-by-step guides".
2. Align Spectra (Ctrl+J) with **more than 3** stored/marked regions (4 or
   more) maps each other visible spectrum by a weighted **quadratic**
   x' = a + b*x + c*x^2 instead of the 7.4.4 straight line. 2 or 3 regions:
   the 7.4.4 straight line, unchanged. 1 region: the 7.4.2/7.4.3 stretch,
   unchanged. Version 7.4.5.

Why 4 and not 3: the user wrote "more than 3"; a parabola through exactly
3 points fits them with no residual, so chi2/nu exists only from 4.

## Goals

- Contents list on the How-to page after the shortcut tables: links to the
  shortcut-table sections and the 17 step-by-step guides, nested by
  h2/h3 as in the Knowledge Database; a "Contents" back-link before each
  later h2 and after each guide; built from the page's own headings.
- Quadratic map fitted by weighted least squares, the variance of each
  pair err_ref^2 + (b + 2*c*x)^2 * err^2, iterated until the slope settles;
  absolute covariance inflated only upward by max(1, chi2/nu) (nu = n - 3);
  unweighted fallback for nan/negative errors, exactly as linear_map.
- Errors of a, b, c reported: status bar
  `name x' = a(err) + b(err)·x + c(err)·x², χ²/ν v` (χ²/ν n/a in the
  fallback).
- Re-binning by proportional split with the quadratic map, count
  conserving except what falls off either end (reported as now); variance
  split linearly; the variance floor re-gridded the same way.
- The far-line note uses the residual from the fitted quadratic, > 2 FWHM.
- Undo restores the saved spectra (unchanged mechanism).
- Help: Align procedure (HowTo 5), the Knowledge Database "Aligning
  spectra" section, Align tooltip if it states "straight line"; every
  sentence saying the map is always a straight line rewritten.
  CHANGELOG [7.4.5], installer.iss 7.4.5, INSTALL.md example names,
  SETUP.md counts at the freeze.

## Non-goals / anti-goals

- No option to choose the order; no cubic or higher.
- No change to the 1-, 2- and 3-region paths (bit-identical results).
- No tag, push, build or publish without the user's approval.

## The safeguard

A parabola can turn back. If the fitted map is not strictly increasing
over the whole spectrum (derivative b + 2*c*x <= 0 at either end of the
spectrum's channel range), that spectrum is skipped and named with the
reason ("the quadratic map turns back inside the spectrum"); the others
are aligned. Help says the curve is pinned only between the outermost
regions and can bend beyond them.

## Approaches

- Generalise the re-binning to any increasing map of the channel (chosen):
  one code path, the affine case reuses it with bit-identical output for
  the existing tests.
- A separate quadratic re-binner: duplicates the overlap logic.
- Fit the quadratic in the bins instead of channels: wrong on coarse
  axes with an offset (the 7.4.4 reason to map detector channels).

## Left to the builder

Names of the new functions, how the overlap loop bounds the number of
new bins an old bin reaches for a non-constant slope (use the largest
local slope), message wording beyond the formats above.
