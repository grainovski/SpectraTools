"""The 7.3.0 audit's fixes to automatic calibration and the gain match
(docs/audits/2026-12-10-v730-audit.md):

- C2: gain_match._extend had neither guard 7.2.1 gave
  auto_calibrate._extend (no pair past the quadratic's turning point,
  none far beyond the paired range). Both now run ONE extension core,
  auto_calibrate.extend_quadratic, so they cannot diverge again. The
  reach differs on purpose: gain_match.EXTEND_REACH (0.75) against
  auto_calibrate's 0.25, which would cost test_gain_match's scintillator
  its top two lines.
- P1 (= C3): calibrate() and refit_source_lines() repeated the peak
  search the dialog had already made for the same sensitivity. They now
  take the dialog's CandidateCache, keyed on the spectrum's CONTENT and
  the sensitivity, so a cached answer is never used for anything else.
- C8 (gain_match part): _fit_significant shares fit_found_peaks' loop.
"""

import os

import numpy as np
import pytest
from PySide6.QtWidgets import QDialog

import auto_calibrate
import calibration as C
import gain_match
import peak_search
from gain_match import GainPeak
from peak_fit import channel_indices
from sou_io import load_sou
from spe_io import load_spe
from synthetic_calibration import source_file

FIXTURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures")


# --- C2: the gain match's quadratic extension has auto_calibrate's guards


def _peak(c):
    return GainPeak(centroid=float(c), centroid_err=0.1, fwhm=10.0, area=1000.0,
                    area_err=30.0, compression=1)


def _gain_extend(pair_ch1, curve, free_ch1):
    """gain_match._extend on four pairs placed exactly on `curve` (CH0 as
    a function of CH1) and one free CH1 peak whose CH0 partner sits
    exactly where the curve maps it. Returns only the pairs added."""
    ch1 = [_peak(c) for c in list(pair_ch1) + [free_ch1]]
    ch0 = [_peak(curve(c)) for c in list(pair_ch1) + [free_ch1]]
    matched = [(k, k) for k in range(len(pair_ch1))]
    return [p for p in gain_match._extend(matched, ch1, ch0) if p not in matched]


def _falling(c):
    return 1000.0 - (c - 1500.0) ** 2 / 1000.0


def _rising(c):
    return 0.5 * c + 1e-5 * c * c


def test_gain_match_makes_no_pair_past_the_turning_point():
    # vertex at CH1 1500, inside the paired 1000-1900; 2100 is past it
    # and within EXTEND_REACH of the paired range
    assert _gain_extend((1000, 1300, 1600, 1900), _falling, 2100) == []


def test_gain_match_makes_no_pair_far_beyond_the_paired_range():
    assert _gain_extend((1000, 1300, 1700, 2000), _rising, 4000) == []


def test_gain_match_still_makes_a_near_rising_pair():
    """The must-fail control for the two above: the same layout with the
    free peak near the paired range and on the rising side is paired."""
    assert _gain_extend((1000, 1300, 1700, 2000), _rising, 2200) == [(4, 4)]


def test_both_extensions_run_the_one_shared_core(monkeypatch):
    calls = []
    real = auto_calibrate.extend_quadratic

    def spy(*args, **kwargs):
        calls.append(args)
        return real(*args, **kwargs)

    monkeypatch.setattr(auto_calibrate, "extend_quadratic", spy)
    _gain_extend((1000, 1300, 1700, 2000), _rising, 2200)
    assert len(calls) == 1
    channels = np.asarray([1000.0, 1300.0, 1700.0, 2000.0, 2200.0])
    pairs = [(k, float(_rising(c))) for k, c in enumerate(channels[:4])]
    energies = np.asarray(sorted([e for _k, e in pairs] + [_rising(2200.0)]))
    auto_calibrate._extend(pairs, channels, np.full(5, 10.0), np.ones(5, bool),
                           energies, auto_calibrate.INLIER_FWHM)
    assert len(calls) == 2


# --- P1: the dialog's cached search is reused, never stale -----------------


def _spectra():
    labr_dir = os.path.join(FIXTURES, "labr_eu152")
    return {
        "eu.spe": np.asarray(load_spe(os.path.join(FIXTURES, "eu.spe")), dtype=float),
        "eu152_real": np.asarray(load_spe(os.path.join(FIXTURES, "eu152_real.spe")),
                                 dtype=float),
        "labr_ch0": np.loadtxt(os.path.join(labr_dir, "ch0_espectrum.txt")),
    }


def _signature(outcome):
    """Everything an AutoCalibration hands the caller, as plain values."""
    m = outcome.match
    return (outcome.compression,
            [(p.channel, p.fwhm) for p in outcome.found],
            [(p.position, p.position_err, p.fwhm, p.area, p.area_err)
             for p in outcome.peaks],
            (outcome.fits.attempted, outcome.fits.failed, outcome.fits.skipped,
             outcome.fits.broad, outcome.fits.runaway, outcome.fits.duplicate),
            m.reason, list(m.pairs), list(m.suspect), m.gain, m.offset,
            m.extended, m.dropped, m.unusable)


def _refit_signature(refit):
    return (refit.compression, list(refit.pairs),
            [[(p.position, p.area, p.area_err) for p in r.peaks] for r in refit.results],
            refit.outside, refit.invisible, refit.alongside, refit.blended,
            refit.skipped, refit.failed, refit.runaway, refit.excluded)


class _CountingSearch:
    def __init__(self, monkeypatch):
        self.calls = []
        self.real = auto_calibrate.find_candidates
        monkeypatch.setattr(auto_calibrate, "find_candidates", self)

    def __call__(self, counts, sensitivity=peak_search.DEFAULT_SENSITIVITY, *noise):
        self.calls.append(float(sensitivity))
        return self.real(counts, sensitivity, *noise)


@pytest.fixture(scope="module")
def eu152_lines():
    return load_sou(source_file("eu152.sou"))


def _lines_for(name, eu152_lines):
    """The LaBr3 run is identified with its own line list (eu152.sou is
    refused on it; test_labr_eu152_source.py)."""
    if name.startswith("labr"):
        return load_sou(os.path.join(os.path.dirname(FIXTURES), os.pardir,
                                     "sources", "152Eu_LaBr.sou"))
    return eu152_lines


@pytest.mark.parametrize("name", ["eu.spe", "eu152_real", "labr_ch0"])
@pytest.mark.parametrize("sensitivity", [3.0, 5.0])
def test_calibrate_with_the_cache_is_identical_and_does_not_search_again(
        monkeypatch, eu152_lines, name, sensitivity):
    counts = _spectra()[name]
    lines = _lines_for(name, eu152_lines)
    x = channel_indices(len(counts))
    plain = auto_calibrate.calibrate(x, counts, lines, sensitivity=sensitivity)
    cache = auto_calibrate.CandidateCache()
    cache.get(counts, sensitivity)
    search = _CountingSearch(monkeypatch)
    cached = auto_calibrate.calibrate(x, counts, lines, sensitivity=sensitivity,
                                      candidates=cache)
    assert search.calls == []
    assert _signature(cached) == _signature(plain)


def test_a_different_sensitivity_is_a_control_that_differs(eu152_lines):
    """Without this, 'identical' above could mean the comparison sees
    nothing."""
    counts = _spectra()["eu152_real"]
    x = channel_indices(len(counts))
    three = auto_calibrate.calibrate(x, counts, eu152_lines, sensitivity=3.0)
    five = auto_calibrate.calibrate(x, counts, eu152_lines, sensitivity=5.0)
    assert _signature(three) != _signature(five)


@pytest.mark.parametrize("name", ["eu152_real", "labr_ch0"])
def test_refit_with_the_cache_is_identical_and_does_not_search_again(
        monkeypatch, eu152_lines, name):
    counts = _spectra()[name]
    lines = _lines_for(name, eu152_lines)
    x = channel_indices(len(counts))
    first = auto_calibrate.calibrate(x, counts, lines)
    if not first.match.ok:
        pytest.fail(f"{name}: no calibration to refit with ({first.match.reason})")
    used = [(c, e) for c, e in first.pairs if e not in first.suspect_energies]
    cal = C.from_points([c for c, _e in used], [e for _c, e in used], False)
    plain = auto_calibrate.refit_source_lines(x, counts, lines, cal)
    cache = auto_calibrate.CandidateCache()
    cache.get(counts, peak_search.DEFAULT_SENSITIVITY)
    search = _CountingSearch(monkeypatch)
    cached = auto_calibrate.refit_source_lines(x, counts, lines, cal,
                                               candidates=cache)
    assert search.calls == []
    assert _refit_signature(cached) == _refit_signature(plain)


def test_the_cache_is_keyed_on_the_spectrum_content_and_the_sensitivity(monkeypatch):
    counts = _spectra()["eu152_real"]
    cache = auto_calibrate.CandidateCache()
    search = _CountingSearch(monkeypatch)
    a = cache.get(counts, 5.0)
    assert cache.get(counts.copy(), 5.0) is a          # same content: a hit
    assert cache.get(counts.astype(np.int64), 5.0) is a   # same values, other dtype
    assert len(search.calls) == 1
    cache.get(counts, 4.5)                            # another sensitivity: a miss
    assert len(search.calls) == 2

    other = counts.copy()
    other[1000] += 500.0                              # another spectrum: a miss
    b = cache.get(other, 5.0)
    assert len(search.calls) == 3
    assert b is not a

    # The same ARRAY changed in place is another spectrum too.
    mutable = counts.copy()
    cache.get(mutable, 5.0)
    calls = len(search.calls)
    mutable[2000:2010] += 1000.0
    cache.get(mutable, 5.0)
    assert len(search.calls) == calls + 1


def test_a_stale_cache_cannot_reach_calibrate(monkeypatch, eu152_lines):
    """A cache filled for one spectrum, handed with another: the other is
    searched afresh and the outcome is the uncached one."""
    counts = _spectra()["eu152_real"]
    x = channel_indices(len(counts))
    cache = auto_calibrate.CandidateCache()
    cache.get(counts, 5.0)
    shifted = np.roll(counts, 40)
    plain = auto_calibrate.calibrate(x, shifted, eu152_lines, sensitivity=5.0)
    search = _CountingSearch(monkeypatch)
    via_cache = auto_calibrate.calibrate(x, shifted, eu152_lines, sensitivity=5.0,
                                         candidates=cache)
    assert search.calls == [5.0]
    assert _signature(via_cache) == _signature(plain)


def test_the_dialog_run_does_not_search_again(qapp, monkeypatch):
    from auto_calibrate_dialog import AutoCalibrateDialog

    counts = _spectra()["eu152_real"]
    dialog = AutoCalibrateDialog(None, counts)
    assert dialog.load_source(source_file("eu152.sou"))
    search = _CountingSearch(monkeypatch)
    dialog._on_run()
    assert dialog.outcome is not None
    assert search.calls == []


def test_the_dialog_keeps_its_own_copy_of_the_counts(qapp):
    """The cache is the dialog's; counts changed under it afterwards must
    not be what Run fits while the cached search says otherwise."""
    from auto_calibrate_dialog import AutoCalibrateDialog

    counts = _spectra()["eu152_real"].copy()
    dialog = AutoCalibrateDialog(None, counts)
    counts[:] = 0.0
    assert np.any(dialog._counts > 0)


def test_the_whole_workflow_searches_once(qapp, tmp_path, monkeypatch):
    """Through the main window: the dialog's live count, Run and the
    CalEnEff refit after OK share one search."""
    import auto_calibrate_dialog as auto_module
    import energy_assign_dialog as assign_module
    from main_window import MainWindow
    from synthetic_calibration import spectrum_from_source

    lines = [(121.7817, 2859.0), (244.6974, 760.0), (344.2785, 2659.0),
             (443.965, 313.0), (778.9045, 1293.0), (964.057, 1459.0),
             (1112.076, 1354.0), (1408.013, 2085.0)]
    sou = tmp_path / "eight.sou"
    sou.write_text("".join(f"{e:12.4f}  .0100  {i:8.1f}  10.\n" for e, i in lines),
                   encoding="utf-8")
    counts = spectrum_from_source(str(sou), 12.5, 0.40, channels=4096)
    path = tmp_path / "cal.txt"
    path.write_text("\n".join(str(int(v)) for v in counts), encoding="utf-8")
    window = MainWindow()
    window._load_files([str(path)])

    def fake_exec(self):
        self.load_source(str(sou))
        self._on_run()
        return (QDialog.DialogCode.Accepted if self.outcome is not None
                else QDialog.DialogCode.Rejected)

    class _Accept(assign_module.EnergyAssignDialog):
        def exec(self):
            self._on_accept()
            return (QDialog.DialogCode.Accepted if self.result_calibration is not None
                    else QDialog.DialogCode.Rejected)

    refits = []
    real_refit = auto_calibrate.refit_source_lines

    def spy_refit(*args, **kwargs):
        refits.append(kwargs)
        return real_refit(*args, **kwargs)

    monkeypatch.setattr(auto_module.AutoCalibrateDialog, "exec", fake_exec)
    monkeypatch.setattr(assign_module, "EnergyAssignDialog", _Accept)
    monkeypatch.setattr(auto_calibrate, "refit_source_lines", spy_refit)
    search = _CountingSearch(monkeypatch)
    window._open_auto_calibrate_dialog()
    assert len(refits) == 1, "the refit did not run, so this proves nothing"
    assert search.calls == [peak_search.DEFAULT_SENSITIVITY]


# --- C8: _fit_significant shares fit_found_peaks' loop --------------------


def _fit_significant_before(x, y, found):
    """gain_match._fit_significant as 7.3.0 shipped it, for comparison."""
    peaks_to_fit, _broad = peak_search.reject_broad(found)
    fitted = []
    for peak in sorted(peaks_to_fit, key=lambda p: p.channel):
        result, reason = peak_search.fit_one(x, y, peak, found, None)
        if reason == "skipped" or result is None or not result.peaks:
            continue
        fitted.append((peak, result))
    results, _runaway, _duplicate = auto_calibrate._settle(
        gain_match._significant(fitted))
    return [one for result in results for one in result.peaks]


def _values(peaks):
    return [(p.position, p.position_err, p.fwhm, p.area, p.area_err) for p in peaks]


@pytest.mark.parametrize("name,factor", [("eu152_real", 1), ("labr_ch0", 8),
                                         ("labr_ch0", 1)])
def test_fit_significant_is_unchanged(name, factor):
    y = peak_search.compress(_spectra()[name], factor)
    found = peak_search.search(y)
    x = np.arange(y.size, dtype=float)
    before = _values(_fit_significant_before(x, y, found))
    after = _values(gain_match._fit_significant(x, y, found))
    assert before, "nothing fitted: the comparison would be empty"
    assert after == before


def test_fit_significant_uses_the_shared_loop(monkeypatch):
    calls = []
    real = auto_calibrate._fit_each

    def spy(*args, **kwargs):
        calls.append(args)
        return real(*args, **kwargs)

    monkeypatch.setattr(auto_calibrate, "_fit_each", spy)
    y = _spectra()["eu152_real"]
    gain_match._fit_significant(np.arange(y.size, dtype=float), y, peak_search.search(y))
    assert len(calls) == 1
