"""7.4.2 audit, A5: the peak search can use a propagated variance, so a
spectrum scaled by f (variance f**2 * N, floor f**2) finds the
same peaks as the raw counts; without a variance nothing changes."""

import glob
import hashlib
import os

import numpy as np
import pytest

import auto_calibrate
import peak_search
import spectrum_align

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EU = os.path.join(ROOT, "eu.spe")


def _labr_path():
    found = sorted(glob.glob(os.path.join(
        ROOT, "Ani_Stefan_Eu152_031226", "UNFILTERED", "CH0@*Espectrum*.txt")))
    return found[0] if found else None


def _load(name):
    from spectrum_files import load_spectrum_file
    path = _labr_path() if name == "labr" else EU
    if path is None or not os.path.exists(path):
        pytest.skip(f"{name} spectrum not present")
    return np.asarray(load_spectrum_file(path)[0], dtype=float)


def _channels(found):
    return [p.channel for p in found]


def _scaled(d, f):
    """f * d with its propagated variance and its one-count floor, f**2.

    For f < 1 that is spectrum_operations.scaled_floor(1, f). For f > 1
    scaled_floor caps the floor at 1 (S1 kept fits of spectra scaled up
    bit-identical), and a floor of 1 at x10 is a hundredth of a raw
    count: where the raw continuum is under one count, a single count
    then reads as a 20-sigma peak (LaBr 73 peaks found, eu.spe 90, against
    8 and 76 raw; 305 and 173 with no variance). Invariance needs the
    honest floor, f**2, which is what is tested here."""
    return f * d, dict(variance=f * f * d, variance_floor=f * f)


@pytest.mark.parametrize("f", [0.01, 0.1, 10.0])
@pytest.mark.parametrize("name", ["labr", "eu.spe"])
def test_search_is_scale_invariant_with_variance(name, f):
    d = _load(name)
    raw = _channels(peak_search.search(d))
    assert raw  # a must-fail control: an empty search would pass anything
    y, kw = _scaled(d, f)
    assert _channels(peak_search.search(y, **kw)) == raw
    # The control: without its variance the scaled spectrum does differ
    # (audit A5: LaBr 8 -> 4 / 3 / 305 peaks).
    assert _channels(peak_search.search(y)) != raw


@pytest.mark.parametrize("f", [0.01, 0.1, 10.0])
def test_search_compressed_is_scale_invariant_with_variance(f):
    d = _load("labr")
    raw = _channels(peak_search.search_compressed(d, 4))
    assert raw
    y, kw = _scaled(d, f)
    assert _channels(peak_search.search_compressed(y, 4, **kw)) == raw


@pytest.mark.parametrize("f", [0.01, 10.0])
def test_find_candidates_is_scale_invariant_with_variance(f):
    d = _load("labr")
    found, factor = auto_calibrate.find_candidates(d)
    assert found
    y, kw = _scaled(d, f)
    found_f, factor_f = auto_calibrate.find_candidates(y, **kw)
    assert factor_f == factor
    assert _channels(found_f) == _channels(found)
    # The cache answers for (counts, variance), not the counts alone.
    cache = auto_calibrate.CandidateCache()
    assert _channels(cache.get(y, **kw)[0]) == _channels(found)
    assert cache.get(y)[0] is not cache.get(y, **kw)[0]


def test_search_without_variance_unchanged():
    d = _load("eu.spe")
    found = peak_search.search(d)
    assert _channels(found) == [
        64.0, 73.0, 122.0, 139.0, 187.0, 195.0, 392.0, 403.0, 434.0, 441.0, 474.0,
        505.0, 520.0, 527.0, 551.0, 563.0, 589.0, 643.0, 658.0, 666.0, 711.0, 772.0,
        782.0, 790.0, 806.0, 818.0, 833.0, 855.0, 891.0, 903.0, 938.0, 1051.0, 1079.0,
        1086.0, 1102.0, 1141.0, 1151.0, 1224.0, 1246.0, 1272.0, 1297.0, 1346.0,
        1388.0, 1398.0, 1442.0, 1471.0, 1482.0, 1543.0, 1559.0, 1584.0, 1608.0,
        1727.0, 1738.0, 1744.0, 1779.0, 1900.0, 1941.0, 2000.0, 2018.0, 2039.0,
        2068.0, 2079.0, 2089.0, 2182.0, 2253.0, 2333.0, 2445.0, 2555.0, 2570.0,
        2636.0, 2706.0, 2769.0, 2824.0, 2939.0, 3256.0, 3528.0]
    # Bit-identical: every field of every peak, as 7.4.2 gave them.
    fields = repr([(p.channel, p.fwhm, p.prominence, p.significance, p.height)
                   for p in found])
    assert hashlib.sha256(fields.encode()).hexdigest() == (
        "258f15496553bb55ce92307ad1d3fac3799abe1733b74d175786b942ea95a8a4")


def test_find_line_searches_with_the_spectrums_variance(monkeypatch):
    seen = []
    real = peak_search.search

    def spy(counts, *args, **kwargs):
        seen.append(kwargs)
        return real(counts, *args, **kwargs)

    monkeypatch.setattr(peak_search, "search", spy)
    d = _load("labr")
    y, kw = _scaled(d, 0.01)
    line = spectrum_align.find_line(y, kw["variance"], 1490.0,
                                    variance_floor=kw["variance_floor"])
    assert seen and seen[0]["variance"] is kw["variance"]
    assert seen[0]["variance_floor"] == kw["variance_floor"]
    raw = spectrum_align.find_line(d, None, 1490.0)
    assert line.centroid == pytest.approx(raw.centroid, abs=0.05)
