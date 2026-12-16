# 7.4.5 Quadratic Alignment + How-to Contents Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Align Spectra (Ctrl+J) fits a weighted quadratic map when 4 or more regions are used, and the How-to page gets a clickable contents list after the shortcut tables.

**Architecture:** `spectrum_align.py` gains a re-binning for any increasing polynomial map of the detector channel (the affine one becomes a bit-identical wrapper) and a weighted quadratic fit beside `linear_map`. `main_window._align_to_regions` picks the quadratic from 4 regions. `help_content._with_contents` learns to place the list before a chosen heading and is applied to the How-to page.

**Tech Stack:** Python 3.13, numpy, PySide6, pytest. Run tests with `.venv/Scripts/python.exe -m pytest -q <file>`.

**Spec:** `docs/superpowers/specs/2026-12-16-v745-quadratic-align-howto-contents-design.md`

## Global Constraints

- Quadratic from **4 or more** regions (`ALIGN_QUADRATIC_MIN_REGIONS = 4` in main_window.py); 2-3 regions: the 7.4.4 straight line, results unchanged; 1 region: the stretch, unchanged.
- Map in DETECTOR CHANNELS (via `to_channel`/`to_index` with the spectrum's axis), never bins.
- Covariance absolute, inflated only upward by max(1, chi2/nu), nu = n - 3; the unweighted fallback for nan/negative/zero-variance errors as `linear_map`.
- Status format for a quadratic: `name x' = a(err) + b(err)·x + c(err)·x², χ²/ν v` (`χ²/ν n/a` when chi2_ndf is nan), using the existing `_with_error`.
- A map that is not strictly increasing over the spectrum's whole channel range skips that spectrum, named, reason text containing `turns back`.
- Re-binning is count conserving except the content pushed off either end (`lost`); variance split linearly in the fraction.
- Source files are CRLF in the working copy: edit with the Edit tool or Python, never `sed -i`. Stage with `git add <files>`, never `git add -A`.
- No tag, push, build or publish.
- Help text is fact-checked against the code; no vague wording.

## Review Focus

1. Four regions whose lines lie exactly on a straight line: c comes out ~0 within its error and the result matches the straight line within errors.
2. A quadratic whose vertex lies inside the spectrum (turns back): that spectrum is skipped and named; the others still align; nothing changes when all are skipped.
3. Coarse/offset axis on the other spectrum: the map is applied in detector channels (Task 3 test with a 2x axis).
4. 2- and 3-region results bit-identical to 7.4.4 (the existing tests pass unchanged; an explicit equality test on `affine_rebin` vs the new re-binner).
5. How-to contents: every link resolves, the list sits after the last shortcut table and before "Step-by-step guides", the Knowledge Database contents is unchanged.

---

### Task 1: Re-binning by any increasing polynomial map

**Files:**
- Modify: `spectrum_align.py` (affine_rebin / affine_floor area, ~lines 67-135)
- Test: `tests/test_spectrum_align.py`

**Interfaces:**
- Produces: `poly_rebin(data, variance, axis, coeffs) -> (new_data, new_variance, lost)` where `coeffs` = (a, b) or (a, b, c), map c -> a + b*c + c2*c**2 on the detector channel; raises `AlignError` with "turns back" when the map is not strictly increasing on [to_channel(axis, -0.5), to_channel(axis, n - 0.5)]; `poly_floor(floor, axis, coeffs)`. `affine_rebin(data, variance, axis, a, b)` and `affine_floor` stay, now `return poly_rebin(..., (a, b))` -- bit-identical.

- [ ] **Step 1: Write the failing tests**

```python
def test_poly_rebin_linear_equals_affine_bit_for_bit():
    rng = np.random.default_rng(3)
    data = rng.poisson(50, 1000).astype(float)
    for a, b in ((0.0, 1.0), (7.3, 1.0), (0.0, 0.9931), (12.5, 1.0137)):
        exp = affine_rebin(data, None, None, a, b)   # the 7.4.4 values are pinned by its golden test
        got = poly_rebin(data, None, None, (a, b))
        assert np.array_equal(got[0], exp[0]) and np.array_equal(got[1], exp[1]) and got[2] == exp[2]

def test_poly_rebin_quadratic_conserves_counts_and_moves_lines():
    # a narrow line at channel 300 and 1500 moved by c -> 5 + 0.99 c + 4e-6 c^2
    ...
    assert new.sum() + lost == pytest.approx(data.sum(), rel=1e-12)
    # centroids within 0.05 channel of 5 + 0.99*p + 4e-6*p**2 for p in (300, 1500)

def test_poly_rebin_refuses_a_map_that_turns_back():
    with pytest.raises(AlignError, match="turns back"):
        poly_rebin(np.ones(2000), None, None, (0.0, 1.0, -4e-4))   # vertex at 1250 < 1999.5

def test_poly_rebin_variance_split_linearly_and_floor_regridded():
    # explicit variance: new_variance.sum() == variance.sum() - lost-part ; poly_floor of a constant stays that constant
```

Write these out fully (the `...` parts with real data: a Gaussian of sigma 4 channels on a flat 5-count background). Use the module's existing `ChannelAxis`/axis helpers if a coarse-axis case is added; at least one test with a coarse axis (bins of 2 channels, offset 1) asserting the moved centroid is where the map puts it in channels.

- [ ] **Step 2: Run them to see them fail** -- `.venv/Scripts/python.exe -m pytest -q tests/test_spectrum_align.py -k poly` → ImportError / NameError.
- [ ] **Step 3: Implement.** Map the old bin edges through the polynomial (in channels, back to new-bin index); the overlap loop bound is `ceil(max span) + 2` where span is the largest mapped width of one old bin (not `b`). For (a, b) the arithmetic must be exactly what `affine_rebin` did, so `affine_rebin` can delegate.
- [ ] **Step 4: Run** `tests/test_spectrum_align.py tests/test_align_regions.py` → all pass, including the 7.4.4 golden stretch test.
- [ ] **Step 5: Commit** `feat(7.4.5): re-binning by an increasing polynomial channel map`.

### Task 2: Weighted quadratic map fit

**Files:**
- Modify: `spectrum_align.py` (after `linear_map`)
- Test: `tests/test_spectrum_align.py`

**Interfaces:**
- Produces: `QuadraticMap(a, b, c, a_err, b_err, c_err, cov, chi2_ndf)` frozen dataclass (`cov` a 3x3 tuple-of-tuples in channel units) and `quadratic_map(p_ref, err_ref, p, err) -> QuadraticMap`, n >= 4 required (`AlignError` "a quadratic map needs at least four lines"); pair variance err_ref**2 + (b + 2*c*x)**2 * err**2 iterated until the coefficients settle (<= 20 passes); fit in scaled channels for conditioning; inflate-only by max(1, chi2/(n-3)); unweighted fallback with residual-scaled covariance and chi2_ndf nan, as `linear_map`.

- [ ] **Step 1: Failing tests**
  - `test_quadratic_map_recovers_known_coefficients`: p = [200, 700, 1300, 1900], p_ref = 3 + 0.995 p + 2e-6 p², err 0.05 each → a, b, c within 1e-6 relative of truth (exact data), chi2_ndf ≈ 0.
  - `test_quadratic_map_on_straight_line_gives_c_near_zero`: noisy straight-line data (seeded, err 0.1) → |c| < 3 * c_err.
  - `test_quadratic_map_pulls_are_about_one`: Monte Carlo 400 trials, 6 points, errors 0.1: std of (c - c_true)/c_err in 0.8..1.25.
  - `test_quadratic_map_needs_four_lines` and `test_quadratic_map_nan_errors_fall_back_unweighted` (chi2_ndf nan, finite errors when n > 3).
- [ ] **Step 2: Run** → fail.
- [ ] **Step 3: Implement** with `np.vander(t, 3, increasing=True)`; share code with `_line_fit` only if it stays readable.
- [ ] **Step 4: Run** `tests/test_spectrum_align.py` → pass.
- [ ] **Step 5: Commit** `feat(7.4.5): weighted quadratic map with errors`.

### Task 3: Ctrl+J uses the quadratic from four regions

**Files:**
- Modify: `main_window.py` (`_align_to_regions` ~1423-1530, constants near line 183, `align_action` tooltip ~926)
- Test: `tests/test_align_regions.py`

**Interfaces:**
- Consumes: `poly_rebin`, `poly_floor`, `quadratic_map` (Tasks 1-2).
- Produces: `ALIGN_QUADRATIC_MIN_REGIONS = 4`.

- [ ] **Step 1: Failing tests** (reuse `_lines`, `_spectrum`, `_store`, `_message`, `_centroid`):
  - `test_four_regions_fit_a_quadratic_and_report_c`: active lines at 300, 800, 1300, 1800; other spectrum's lines where x' = 10 + 0.99x + 3e-6x² puts them (solve for x); after Ctrl+J the message matches `x' = .*\(\d+\) \+ .*\(\d+\)·x \+ .*\(\d+\)·x², χ²/ν` and every line in the other spectrum is within 0.3 channel of the active one.
  - `test_three_regions_stay_linear`: same as the 7.4.4 three-region test; message has no `x²`.
  - `test_quadratic_that_turns_back_skips_that_spectrum`: monkeypatch `main_window.quadratic_map` to return c making the map decrease inside the spectrum for one spectrum → that spectrum named with "turns back", the other aligned; data of the skipped spectrum unchanged.
  - `test_four_regions_far_line_note_uses_the_quadratic_residual`: lines exactly on a quadratic → no far-line note; one line moved by 10 FWHM → note naming that region.
  - `test_undo_after_quadratic_align_restores_everything`.
  - `test_four_regions_coarse_other_axis_map_in_channels`: the other spectrum with bins of 2 channels; lines land on the active ones within 0.5 channel.
- [ ] **Step 2: Run** → fail.
- [ ] **Step 3: Implement**: with `len(regions) >= ALIGN_QUADRATIC_MIN_REGIONS` fit `quadratic_map`, re-bin with `poly_rebin(..., (a, b, c))`, floor with `poly_floor`, residual a + b p + c p² for `_aligned_line_checks` (its gain argument: the local slope b + 2c·p at the middle of the regions -- or keep passing b if `_aligned_line_checks` only uses it for widths; read it and choose, note the choice in the report); message per Global Constraints; the identity check generalised (all coefficients ~ (0, 1, 0)). Tooltip: "...map gain and offset (a + b·x) through two or three regions, or a + b·x + c·x² through four or more (Ctrl+K)".
- [ ] **Step 4: Run** `tests/test_align_regions.py tests/test_spectrum_align.py` → pass (all 7.4.4 tests unchanged).
- [ ] **Step 5: Commit** `feat(7.4.5): Align Spectra fits a quadratic from four regions`.

### Task 4: Clickable contents on the How-to page

**Files:**
- Modify: `help_content.py` (`_with_contents` ~99-145, `build_howto_html` end ~1832)
- Test: `tests/test_help_content.py` (replace `test_howto_and_about_pages_have_no_contents_block`)

**Interfaces:**
- Produces: `_with_contents(page_html, before=None)`: `before` is the visible text of the h2 to put the list in front of (None: the first h2, today's behaviour -- the Knowledge Database output must stay byte-identical). The list still covers every h2/h3 of the page.

- [ ] **Step 1: Failing tests**
  - `test_howto_contents_sits_after_the_shortcut_tables`: in `build_howto_html()`, `'id="contents"'` occurs once, after the last `<h3 id=` of the shortcut section (Help menu) and before `<h2 id="step-by-step-guides"`.
  - `test_howto_contents_links_every_heading_and_every_anchor_resolves` (mirror of the KB test): all 17 guide h3 ids and both h2 ids are in the list; every `href="#..."` resolves.
  - `test_howto_each_guide_has_a_back_link`: a `#contents` back-link before each of guides 2..17's h3 and at the end.
  - `test_kb_page_unchanged_by_the_before_option`: `build_knowledge_database_html()` equals `_page(..., _with_contents(body))` computed the old way (call with `before=None` explicitly and compare to the default).
  - About page still has no contents block.
- [ ] **Step 2: Run** → fail.
- [ ] **Step 3: Implement**; back-links in the guide section go before each later guide h3 (and at the end), in the shortcut section none.
- [ ] **Step 4: Run** `tests/test_help_content.py` → pass.
- [ ] **Step 5: Commit** `docs(7.4.5): clickable contents on the How-to page`.

### Task 5: Help text, CHANGELOG and version for 7.4.5

**Files:**
- Modify: `help_content.py` (HowTo 5 Align text and procedure ~432-610; Knowledge Database "Aligning spectra" ~520-600, and every sentence that says the multi-region map is always a straight line), `CHANGELOG.md` (new `## [7.4.5] - unreleased` above 7.4.4), `packaging/windows/installer.iss` (`#define AppVersion "7.4.5"`), `packaging/windows/INSTALL.md` (example names v7.4.5)
- Test: `tests/test_help_content.py`

- [ ] **Step 1: Failing tests**: the HowTo and the KB text each mention `four or more` regions and `x&sup2;` (or the page's own notation for c·x²) and "turns back"; no sentence in either page says the regions map is "always" a straight line (`grep`-style assertion on the Align sections only); installer.iss reads 7.4.5.
- [ ] **Step 2: Run** → fail.
- [ ] **Step 3: Write the text**: when the quadratic is used (4+ regions), what is reported (a, b, c with errors, χ²/ν with n - 3 degrees of freedom), that the curve is pinned down only between the outermost regions and can bend beyond them, the turns-back skip, Undo. Fact-check each sentence against Tasks 1-3's code. CHANGELOG: lead with what moves for the user (4+ regions now give a curved map; 2-3 unchanged), then the How-to contents.
- [ ] **Step 4: Run** `tests/test_help_content.py tests/test_help_figures.py` → pass.
- [ ] **Step 5: Commit** `docs(7.4.5): Help, CHANGELOG and version for quadratic alignment`.

The controller runs the full suite and the freeze (CHANGELOG date, SETUP.md counts) after the final review.
