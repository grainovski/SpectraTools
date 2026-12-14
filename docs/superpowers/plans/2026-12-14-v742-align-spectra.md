# Align Spectra to Peak (v7.4.2) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Operations > Align Spectra to Peak stretches every visible spectrum by a gain factor so its line nearest the marked position sits on the active spectrum's line; Operations > Undo Alignment restores them.

**Architecture:** A pure, Qt-free module `spectrum_align.py` (find the line, the factor, the proportional-split re-binning with variance) and a thin `MainWindow` handler modelled on `_normalize_spectra` (same marks, same status-message path, same availability rule).

**Tech Stack:** Python 3.13, numpy, PySide6, matplotlib, pytest (`.venv`).

**Spec:** `docs/superpowers/specs/2026-12-14-align-spectra-design.md`

## Global Constraints

- Work and commit directly on local `master`; never push, tag or build.
- Source files are CRLF: every edit must keep CRLF and never produce `\r\r\n`. New `.py` files: CRLF like their neighbours.
- Never `git add -A` (149 MB of untracked data at the repo root): `git add <explicit paths>`.
- Commit messages end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- Gain is about detector channel 0: channel c -> g*c, g = p_active / p_other, both in detector channels (`channel_axis.to_channel`).
- Each spectrum is re-binned onto its OWN bins and keeps its own `axis` and length.
- Run tests with `.venv/Scripts/python -m pytest ...` from the repo root.

## Review Focus

1. A spectrum on a coarse ChannelAxis (1k cut, offset 8.006, width 16.0147) next to a 16k one: the factor must be computed in channels, the stretch applied in channels -> Task 1 axis test, Task 3 mixed-axis test.
2. Subtracted spectrum with negative counts and propagated variance: no refusal, content conserved, variance from the stored variance not Poisson -> Task 1 tests.
3. Undo after the user changed one aligned spectrum again (Multiply) or closed it: that one is not restored, the others are, and the message says so -> Task 3 test.
4. The marked line lies in only some spectra (a weak or absent line): those are skipped and named, the rest aligned -> Task 3 test.
5. Hidden spectra are never touched, even by Undo -> Task 3 test.

---

### Task 1: `stretch` -- proportional-split re-binning

**Files:**
- Create: `spectrum_align.py`
- Test: `tests/test_spectrum_align.py`

**Interfaces:**
- Consumes: `channel_axis.ChannelAxis`, `spectrum_operations.poisson_variance`.
- Produces: `class AlignError(ValueError)`; `stretch(data, variance, axis, g) -> (new_data: np.ndarray[float], new_variance: np.ndarray[float], lost: float)`. `axis` None = identity. `variance` None = `poisson_variance(data)`. `lost` = content mapped off either end (sum of it, may be negative for negative counts). Raises `AlignError` for g not finite or <= 0.

Algorithm (the tests do not fully pin it): bin i spans index edges [i-0.5, i+0.5]; map each edge e to E = to_index(axis, g * to_channel(axis, e)) (identity axis: E = g*e). Content of bin i spreads uniformly over [E_i, E_{i+1}] and new bin j gets fraction f_ij = overlap([E_i,E_{i+1}], [j-0.5, j+0.5]) / (E_{i+1}-E_i). new_data_j = sum_i f_ij data_i; new_variance_j = sum_i f_ij^2 var_i. Vectorise by looping over the few j offsets each i can reach (ceil(g)+2), not over bins. `abs(g-1) <= 1e-9` returns float copies unchanged with lost 0.

- [ ] **Step 1: Write the failing tests**

```python
def test_stretch_by_one_is_identity():
    d = np.array([1., 5., -2., 7.]); v = np.array([1., 5., 3., 7.])
    nd, nv, lost = stretch(d, v, None, 1.0)
    assert np.array_equal(nd, d) and np.array_equal(nv, v) and lost == 0

def test_stretch_by_two_splits_one_bin_quarter_half_quarter():
    d = np.zeros(10); d[3] = 8.0
    nd, nv, lost = stretch(d, None, None, 2.0)
    assert np.allclose(nd[5:8], [2., 4., 2.]) and np.isclose(nd.sum(), 8.0)
    assert np.allclose(nv[5:8], [0.0625*8, 0.25*8, 0.0625*8])

def test_stretch_conserves_content_plus_lost():
    rng = np.random.default_rng(1); d = rng.poisson(50, 300).astype(float)
    for g in (0.97, 1.013, 1.2):
        nd, _, lost = stretch(d, None, None, g)
        assert np.isclose(nd.sum() + lost, d.sum())
    assert stretch(d, None, None, 1.2)[2] > 0   # pushed off the top

def test_stretch_moves_a_peak_centroid_by_the_factor():
    x = np.arange(400.); d = 1000*np.exp(-(x-150)**2/(2*3**2))
    nd, _, _ = stretch(d, None, None, 1.02)
    assert abs((x*nd).sum()/nd.sum() - 153.0) < 0.02

def test_stretch_works_in_channels_on_a_coarse_axis():
    ax = ChannelAxis(8.0, 16.0); x = np.arange(100.)
    d = 1000*np.exp(-(x-10)**2/(2*1.0**2))          # channel 168
    nd, _, _ = stretch(d, None, ax, 1.1)               # -> channel 184.8 = bin 11.05
    assert abs((x*nd).sum()/nd.sum() - 11.05) < 0.02

def test_stretch_keeps_negative_counts_and_given_variance():
    d = np.array([0., -4., 0., 0., 0.]); v = np.array([1., 9., 1., 1., 1.])
    nd, nv, lost = stretch(d, v, None, 1.0 + 1e-3)
    assert np.isclose(nd.sum() + lost, -4.0) and nv[1] > 8.9

def test_stretch_rejects_bad_factor():
    for g in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(AlignError):
            stretch(np.ones(5), None, None, g)
```

- [ ] **Step 2:** `.venv/Scripts/python -m pytest tests/test_spectrum_align.py -v` -> FAIL (module missing).
- [ ] **Step 3:** Implement `AlignError` and `stretch` in `spectrum_align.py` (module docstring: what alignment is, why proportional split, the neglected covariance).
- [ ] **Step 4:** Same command -> all PASS.
- [ ] **Step 5:** `git add spectrum_align.py tests/test_spectrum_align.py` and commit `feat(7.4.2): proportional-split gain stretch of a spectrum`.

### Task 2: `find_line` and `gain_factor`

**Files:**
- Modify: `spectrum_align.py`
- Test: `tests/test_spectrum_align.py`

**Interfaces:**
- Consumes: `peak_search.search`, `auto_calibrate._fit_one(x, y, peak, found, variance) -> (FitResult|None, reason)` (the project's own one-peak fit; `gain_match` already reuses it), `peak_fit.channel_indices`.
- Produces:
  - `@dataclass(frozen=True) class Line: centroid: float; fwhm: float` -- in the spectrum's BINS.
  - `find_line(counts, variance, near, window=None) -> Line`. Search the whole spectrum once (`peak_search.search(counts)`); candidates are found peaks with `window[0] <= channel <= window[1]`, or, when `window` is None, those with `abs(channel - near) <= 3 * own found fwhm`; take the nearest to `near`; fit it with `_fit_one`; result `Line(peaks[0].position, peaks[0].fwhm)`. Raises `AlignError` with a short reason: `"no peak in the search window"`, `"fit failed"`, `"fitted centroid outside the search window"` (window None: outside +-3 found FWHM of `near`).
  - `gain_factor(p_ref, p) -> float` = p_ref / p; `AlignError("peak at or below channel 0")` when p <= 0 or the result is not finite.
  - `SEARCH_HALF_WIDTH_FWHM = 3.0` (module constant, the spec's +-3 FWHM).

- [ ] **Step 1: Write the failing tests** (helper `_spectrum(peaks, n=1000, bg=20, seed=0)` = Poisson flat background plus Gaussians `(position, sigma, height)`)

```python
def test_find_line_returns_subchannel_centroid_and_fwhm():
    line = find_line(_spectrum([(400.3, 3.0, 800)]), None, near=402)
    assert abs(line.centroid - 400.3) < 0.15 and abs(line.fwhm - 2.3548*3) < 0.6

def test_find_line_takes_the_peak_nearest_the_position_in_the_window():
    c = _spectrum([(380, 3, 800), (420, 3, 2000)])
    assert abs(find_line(c, None, near=385, window=(360, 440)).centroid - 380) < 0.3

def test_find_line_respects_the_window():
    c = _spectrum([(380, 3, 800)])
    with pytest.raises(AlignError, match="no peak"):
        find_line(c, None, near=500, window=(480, 520))

def test_find_line_without_window_needs_the_mark_on_the_peak():
    c = _spectrum([(380, 3, 800)])
    with pytest.raises(AlignError):
        find_line(c, None, near=600)

def test_gain_factor():
    assert gain_factor(1000.0, 980.0) == pytest.approx(1000/980)
    with pytest.raises(AlignError):
        gain_factor(1000.0, 0.0)
```

- [ ] **Step 2:** run `tests/test_spectrum_align.py` -> new tests FAIL.
- [ ] **Step 3:** Implement `Line`, `find_line`, `gain_factor`, `SEARCH_HALF_WIDTH_FWHM`.
- [ ] **Step 4:** run -> all PASS.
- [ ] **Step 5:** commit `feat(7.4.2): find the marked line in a spectrum and its gain factor`.

### Task 3: Menu actions, handler and Undo in the main window

**Files:**
- Modify: `main_window.py` (`_build_menu` after `normalize_action`; new `_align_spectra`, `_undo_alignment`; `_update_operations_availability`)
- Test: `tests/test_align_spectra.py` (reuse the click helpers' pattern of `tests/test_operations_menu.py`)

**Interfaces:**
- Consumes: Task 1/2 `stretch`, `find_line`, `gain_factor`, `AlignError`, `SEARCH_HALF_WIDTH_FWHM`; `channel_axis.axis_of/to_channel/to_index/width_to_channel`.
- Produces:
  - `self.align_action = QAction("Align Spectra to Peak", ...)`, shortcut `Ctrl+J`, disabled until >= 2 visible spectra (same rule as Normalize), triggers `_align_spectra`.
  - `self.undo_alignment_action = QAction("Undo Alignment", ...)`, shortcut `Ctrl+Shift+J`, enabled iff `self._alignment_undo` is non-empty, triggers `_undo_alignment`.
  - `self._alignment_undo`: list of `(spectrum, aligned_data, old_data, old_variance, old_fits)`; set in `__init__` to `[]`.

Behaviour of `_align_spectra` (status messages via `fit_controller._show_status_message(..., 8000)`):
1. Marks as in `_normalize_spectra`: `state.fit_region` (region, bins of the active spectrum) or `state.pending_fit_click` (single bin); neither -> message `"Mark the line (hold r, click) or a region around it to align to."`, return.
2. Active spectrum: `find_line(active.data, active.variance, near, window)` with near = mark (or region centre), window = region or None. `AlignError` -> message `"Align: the marked line could not be fitted in the active spectrum (<reason>)."`, nothing changed.
3. Reference p_ref = to_channel(active axis, centroid); half = SEARCH_HALF_WIDTH_FWHM * width_to_channel(active axis, fwhm) when a single channel was marked, else the region converted to channels.
4. For every other VISIBLE spectrum: window in its own bins = to_index(its axis, channel window); `find_line(s.data, s.variance, near=to_index(axis, p_ref), window=...)`; g = gain_factor(p_ref, to_channel(axis, centroid)); `stretch(s.data, s.variance, axis, g)`. Any `AlignError` -> skipped with name and reason. Spectra with g == 1 (within 1e-9) are counted aligned but unchanged.
5. Only if at least one spectrum changed: replace `_alignment_undo` with the new entries (older undo discarded), assign `s.data`, `s.variance`, `s.fits = []`.
6. `fit_controller.reset_marks()`, `_plot_data(preserve_view=True)`, `_update_operations_availability()`; message `"Aligned N spectra to channel P (x1.0123, ...)."` plus `" Skipped: name (reason); ..."` and `" Lost off the end: X counts in name."` when lost != 0. Channel shown as `f"{p_ref:.2f}"` (with active calibration also the keV: `f"{energy:.2f} keV"`).

`_undo_alignment`: for each entry, restore `old_data/old_variance/old_fits` only if the spectrum is still in `self.spectra` and `spectrum.data is aligned_data`; otherwise list it as not restored ("changed since" or "closed"). Clear `_alignment_undo`, replot keeping view, update availability, message `"Alignment undone for N spectra."` (+ `" Not restored: ..."`).

- [ ] **Step 1: Write the failing tests** (spectra built with `LoadedSpectrum`, Gaussian lines on a flat background; set marks via `main_window.fit_controller.state.pending_fit_click = ...` or `.fit_region = (...)`; call the slot through `main_window.align_action.trigger()` -- the menu path, not the private method)

```python
def test_align_actions_in_operations_menu_with_shortcuts(qapp): ...
    # "Align Spectra to Peak" Ctrl+J and "Undo Alignment" Ctrl+Shift+J present; undo disabled at start
def test_align_disabled_with_fewer_than_two_visible_spectra(qapp): ...
def test_align_without_marks_shows_message_and_changes_nothing(qapp): ...
def test_align_moves_the_other_spectrum_line_onto_the_active_one(qapp):
    # active line at 500.0, other at 490.0 and 980.0 (gain 0.98); mark 500
    # after: other's refitted 500 line within 0.1 of 500; its 980 line within 0.3 of 1000
    # other.fits == []; active.data unchanged (same values)
def test_align_with_region_uses_region_as_window(qapp):
    # two lines 470 and 500 in active; region (490, 510) picks 500 even if 470 is stronger
def test_align_skips_a_spectrum_without_the_line_and_names_it(qapp):
    # third spectrum flat: unchanged, status message contains its basename and "Skipped"
def test_align_leaves_hidden_spectra_alone(qapp):
def test_align_mixed_axes_uses_detector_channels(qapp):
    # active 16k-style identity axis, other with ChannelAxis(8.006, 16.0147) whose line is 2% low
    # after: other's line centroid in CHANNELS within 0.5 channel of the active's
def test_align_when_active_line_cannot_be_fitted_changes_nothing(qapp):
def test_undo_alignment_restores_data_variance_and_fits(qapp):
    # other had a variance array and a _FakeFit; after align + undo all three are the originals (identity)
    # undo action disabled afterwards
def test_undo_alignment_skips_a_spectrum_changed_since(qapp):
    # align two others, multiply one (main_window._apply_multiply), undo: that one keeps its multiplied data,
    # the other restored, message contains "Not restored"
def test_aligned_spectra_can_be_added(qapp):
    # after align, main_window._combine("add", active, other, 1) adds a spectrum (no axis-mismatch warning)
```

- [ ] **Step 2:** `.venv/Scripts/python -m pytest tests/test_align_spectra.py -v` -> FAIL.
- [ ] **Step 3:** Implement the two actions, `_align_spectra`, `_undo_alignment`, `_alignment_undo` init, availability lines.
- [ ] **Step 4:** run the new file, then `tests/test_operations_menu.py tests/test_channel_axis.py` -> PASS.
- [ ] **Step 5:** commit `feat(7.4.2): Align Spectra to Peak and Undo Alignment`.

### Task 4: Help and CHANGELOG

**Files:**
- Modify: `help_content.py` (Operations-menu shortcut table near line 123; HowTo section 5 "Multiply, Rebin, and Normalize" -> add an "Align" paragraph and the heading becomes "Multiply, Rebin, Normalize, and Align")
- Modify: `CHANGELOG.md` (new `## [7.4.2] - unreleased` above `[7.4.1]`, `### Added`, test count "Tests: <collected> (was 2877)")
- Test: existing help tests (`tests/test_help*.py`) must still pass; add one asserting both new shortcuts appear in the shortcut table.

Help text must describe exactly what Task 3 does (fact-check against the code, per project rule): marks, the +-3 FWHM window, gain about channel 0, skipped spectra, counts lost off the end, fits cleared, one-level Undo and when it does not restore, that the aligned spectra share the active spectrum's calibration and can be added. Do NOT touch `SETUP.md`, `packaging/` or the installer version: that is the freeze, which waits for the user.

- [ ] **Step 1:** Write the shortcut-table test -> FAIL.
- [ ] **Step 2:** Edit help and CHANGELOG (CRLF).
- [ ] **Step 3:** `.venv/Scripts/python -m pytest tests -k help -q` -> PASS.
- [ ] **Step 4:** commit `docs(7.4.2): help and changelog for Align Spectra to Peak`.

### Task 5: Full suite

- [ ] Run `.venv/Scripts/python -m pytest -q` in the background (about 11 minutes). Expected: collected = 2877 + new tests, 0 failed (the 2 `.mtx` timing guards may skip). Record the count in the CHANGELOG line and amend nothing: a separate commit if the number changes.
