"""Wide-peak spectra: the automatic calibration and the CalEnEff refit
search at the compression the gain match would choose, and fit at full
resolution.

Fixtures: the LaBr3 Eu-152 spectra of tests/fixtures/labr_eu152 (FWHM 35
to 115 channels, which the full-resolution search cannot see above
~450 keV) and the HPGe eu152_real.spe, which must behave as before.
"""

import os

import numpy as np
import pytest

import auto_calibrate
import calibration as C
import peak_search
from peak_fit import channel_indices
from sou_io import load_sou
from spe_io import load_spe
from synthetic_calibration import source_file
from test_auto_calibrate_workflow import _run_and_accept
from test_labr_eu152_source import CHANNEL_SLACK, LABR_SOU, TRUE_CHANNELS, spectrum

FIXTURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures")


def _labr(channel, **kwargs):
    y = spectrum(channel)
    return y, auto_calibrate.calibrate(np.arange(y.size, dtype=float), y,
                                       load_sou(LABR_SOU), **kwargs)


def _hpge():
    counts = np.asarray(load_spe(os.path.join(FIXTURES, "eu152_real.spe")), dtype=float)
    lines = load_sou(source_file("eu152.sou"))
    return counts, lines, auto_calibrate.calibrate(channel_indices(len(counts)),
                                                   counts, lines)


@pytest.mark.parametrize("channel", ["ch0", "ch1"])
def test_labr_calibration_pairs_the_high_lines(channel):
    _y, outcome = _labr(channel)
    assert outcome.match.ok, outcome.match.reason
    assert outcome.compression == 2
    energies = [e for _c, e in outcome.pairs]
    for wanted in (778.70, 964.05, 1408.01):
        assert any(abs(e - wanted) < 0.1 for e in energies), wanted
    assert len(outcome.pairs) >= 10
    for found, energy in outcome.pairs:
        assert abs(found - TRUE_CHANNELS[channel][round(energy)]) <= CHANNEL_SLACK, (
            found, energy)


def test_refit_fits_the_high_lines_too():
    y, outcome = _labr("ch0")
    cal = C.from_points([c for c, _e in outcome.pairs],
                        [e for _c, e in outcome.pairs], False)
    refit = auto_calibrate.refit_source_lines(
        np.arange(y.size, dtype=float), y, load_sou(LABR_SOU), cal)
    assert any(abs(e - 1408.01) < 0.1 for _c, e in refit.pairs)
    assert refit.compression == 2


def test_germanium_calibration_is_unchanged():
    counts, lines, outcome = _hpge()
    assert outcome.compression == 1
    x = channel_indices(len(counts))
    found = peak_search.search(counts, peak_search.DEFAULT_SENSITIVITY)
    fits = auto_calibrate.fit_found_peaks(x, counts, found)
    peaks = [p for _i, p in fits.peaks]
    result = auto_calibrate.match([p.position for p in peaks], [p.fwhm for p in peaks],
                                  [p.area for p in peaks],
                                  [l.energy for l in lines], [l.intensity for l in lines])
    assert outcome.pairs == [(peaks[k].position, e) for k, e in result.pairs]
    assert [(p.channel, p.fwhm) for p in outcome.found] == [(p.channel, p.fwhm) for p in found]


def test_a_variance_array_still_applies():
    y, plain = _labr("ch0")
    _y, weighted = _labr("ch0", variance=y.copy())
    assert weighted.match.ok, weighted.match.reason
    assert ([round(e, 2) for _c, e in weighted.pairs]
            == [round(e, 2) for _c, e in plain.pairs])


def test_the_summary_says_when_it_compressed():
    _y, labr = _labr("ch0")
    assert "2x compression" in labr.summary(0, "152Eu_LaBr.sou")
    _counts, _lines, hpge = _hpge()
    assert "compression" not in hpge.summary(0, "eu152.sou")


def test_the_menu_route_reaches_the_high_lines(qapp, tmp_path, monkeypatch):
    from main_window import MainWindow

    path = tmp_path / "labr.txt"
    path.write_text("\n".join(str(int(v)) for v in spectrum("ch0")), encoding="utf-8")
    window = MainWindow()
    window._load_files([str(path)])
    active = window.spectra[0]
    auto_dialog, _assign = _run_and_accept(window, monkeypatch, LABR_SOU)
    outcome = auto_dialog.outcome
    assert outcome is not None and outcome.match.ok, outcome and outcome.match.reason
    # Accepting the review runs the CalEnEff refit, which then overwrites
    # the stored assignments, so this proves the refit path too.
    assert "refitted for CalEnEff" in window.statusBar().currentMessage()
    # 1408.01 keV is not asserted here: the review dialog's weighted
    # straight line puts it ~50 channels off its peak, outside the refit's
    # 0.5 FWHM reach. Under a non-linear detector the cure is ticking the
    # review's Quadratic box (test_a_quadratic_review_refits_the_1408_kev_line).
    energies = [e for _c, e in active.energy_assignments.pairs]
    for wanted in (778.70, 964.05):
        assert any(abs(e - wanted) < 0.1 for e in energies), wanted


def test_a_quadratic_review_refits_the_1408_kev_line(qapp, tmp_path, monkeypatch):
    from main_window import MainWindow

    path = tmp_path / "labr.txt"
    path.write_text("\n".join(str(int(v)) for v in spectrum("ch0")), encoding="utf-8")
    window = MainWindow()
    window._load_files([str(path)])
    active = window.spectra[0]
    auto_dialog, _assign = _run_and_accept(
        window, monkeypatch, LABR_SOU,
        before_accept=lambda dialog: dialog.quadratic_checkbox.setChecked(True))
    outcome = auto_dialog.outcome
    assert outcome is not None and outcome.match.ok, outcome and outcome.match.reason
    assert "refitted for CalEnEff" in window.statusBar().currentMessage()
    energies = [e for _c, e in active.energy_assignments.pairs]
    assert any(abs(e - 1408.01) < 0.1 for e in energies), (
        energies, window.statusBar().currentMessage())
