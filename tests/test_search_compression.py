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


def test_compress_sums_blocks_and_drops_the_short_tail():
    assert list(peak_search.compress(np.arange(10), 4)) == [6, 22]


def test_compress_factor_one_returns_the_input_and_below_one_raises():
    y = np.arange(5)
    assert peak_search.compress(y, 1) is y
    for bad in (0, -2):
        try:
            peak_search.compress(y, bad)
        except ValueError:
            continue
        raise AssertionError("factor %d did not raise" % bad)


def test_full_channel_is_the_block_centre():
    assert peak_search.full_channel(3.0, 4) == 13.5
    assert peak_search.full_channel(7.25, 1) == 7.25


def _reference_peaks(counts, factor, sensitivity):
    """gain_match._peaks_at as it was before the helpers moved."""
    if factor == 1:
        y = counts
    else:
        n = (counts.size // factor) * factor
        y = counts[:n].reshape(-1, factor).sum(axis=1)
    found = peak_search.search(y, sensitivity)
    if not found:
        return []
    k = float(factor)
    return [gain_match.GainPeak(centroid=k * p.position + (k - 1.0) / 2.0,
                                centroid_err=k * p.position_err,
                                fwhm=k * p.fwhm, area=p.area,
                                area_err=p.area_err, compression=factor)
            for p in gain_match._fit_significant(
                np.arange(y.size, dtype=float), y, found)]


def _bit_identity_spectra():
    spe = np.asarray(load_spe(os.path.join(FIXTURES, "eu152_real.spe")),
                     dtype=float)
    return [("ch0", _labr("ch0_espectrum.txt")),
            ("ch1", _labr("ch1_espectrum.txt")), ("spe", spe)]


def test_gain_match_peaks_are_bit_identical_to_the_pre_helper_formula():
    for name, raw in _bit_identity_spectra():
        counts = np.asarray(raw, dtype=float)
        for factor in gain_match.COMPRESSIONS:
            want = _reference_peaks(counts, factor,
                                    peak_search.DEFAULT_SENSITIVITY)
            got = gain_match._peaks_at(counts, factor,
                                       peak_search.DEFAULT_SENSITIVITY)
            assert got == want, (name, factor)
        chosen = gain_match.find_peaks(counts)
        assert chosen == sorted(
            _reference_peaks(counts, chosen[0].compression,
                             peak_search.DEFAULT_SENSITIVITY)
            if chosen else [], key=lambda p: p.centroid)
