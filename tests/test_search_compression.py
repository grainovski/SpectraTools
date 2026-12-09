"""One compression rule (gain_match.best_compression) and a peak search
that reports full-resolution channels (peak_search.search_compressed)."""

import os

import numpy as np

import gain_match
import peak_search
from spe_io import load_spe
from synthetic_calibration import source_file, spectrum_from_source

FIXTURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures")
LABR = os.path.join(FIXTURES, "labr_eu152")


def _labr(name="ch0_espectrum.txt"):
    return np.loadtxt(os.path.join(LABR, name))


def _synthetic():
    return spectrum_from_source(source_file("eu152.sou"), 0.0, 0.25)


def test_factor_one_is_the_plain_search():
    y = _synthetic()
    a = peak_search.search_compressed(y, 1)
    b = peak_search.search(y)
    assert [p.channel for p in a] == [p.channel for p in b]
    assert [p.fwhm for p in a] == [p.fwhm for p in b]


def test_compressed_peaks_are_in_full_resolution_channels():
    y = _labr()
    found = peak_search.search_compressed(y, 2)
    channels = [p.channel for p in found]
    # The search reports the smoothed apex (6056.5 here); 6067 is the fitted
    # centroid, and the peak is ~110 channels wide.
    assert any(abs(c - 6067) <= 15 for c in channels)
    assert any(abs(c - 3371) <= 10 for c in channels)
    plain = [p for p in peak_search.search(y) if p.channel > 3000]
    assert all(p.fwhm < 20 for p in plain)


def test_the_labr_run_chooses_compression_two():
    assert gain_match.best_compression(_labr("ch0_espectrum.txt")) == 2
    assert gain_match.best_compression(_labr("ch1_espectrum.txt")) == 2


def test_germanium_spectra_choose_compression_one():
    real = np.asarray(load_spe(os.path.join(FIXTURES, "eu152_real.spe")), dtype=float)
    assert gain_match.best_compression(real) == 1
    assert gain_match.best_compression(_synthetic()) == 1


def test_odd_and_short_spectra_search_without_error():
    y = _labr()
    for part in (y, y[:1003]):
        found = peak_search.search_compressed(part, 4)
        assert isinstance(found, list)
        limit = (len(part) // 4) * 4 - 1
        assert all(0 <= p.channel <= limit for p in found)
