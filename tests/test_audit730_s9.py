"""Audit 7.3.0, S9: on germanium-width Co-56 spectra with about 2%
curvature the straight-line match swapped 3253.50 and 3273.08 keV on the
TOP peak, and nothing flagged it.

The top pair sits more than RECHECK_REACH (one span of the others) above
the rest, so the 7.2.1 re-check (auto_calibrate._recheck) never judged
it -- and, kept in every other pair's quadratic, it bent them so correct
low pairs (511, 733.5, 846.8 keV) were dropped instead. _recheck_far
judges such a pair by the quadratic through the others, and drops it
only when that curve recognises a different source line there.

The spectra are the audit sweep's (science/s8_autocal_sweep.py),
regenerated here draw for draw: seed s is np.random.default_rng(1000 + s)
walked through runs 0..k, sources cycling eu152, ba133, co56, ra226,
152Eu_LaBr. Of 1200 runs (seeds 1-4), the eight below were the Co-56
swaps on this tree before the fix.
"""

import functools
import os

import numpy as np
import pytest
from scipy.special import erf

import auto_calibrate
from sou_io import load_sou
from synthetic_calibration import source_file

SOURCES = ["eu152.sou", "ba133.sou", "co56.sou", "ra226.sou", "152Eu_LaBr.sou"]
CHANNELS = 8192
X = np.arange(CHANNELS, dtype=float)

#: (seed, run) of the Co-56 swaps: 3273.08 keV on the 3253.50 keV peak, or
#: the reverse (seed 1 run 207, seed 2 run 237).
SWAPS = [(1, 27), (1, 207), (2, 202), (2, 237), (3, 2), (3, 67), (4, 152), (4, 257)]

#: Runs with a CORRECT pair beyond RECHECK_REACH, which must be kept:
#: seed 2 run 263 (Ra-226, six pairs, the far pair 2.05 tolerances off the
#: others' quadratic -- the largest of any correct far pair with five or
#: more others), seed 2 run 216 (Ba-133, four pairs, 9.0 tolerances off:
#: a long extrapolation from too few others).
KEPT = [(2, 263), (2, 216)]


def _gauss_binned(x, area, mu, sigma):
    s2 = sigma * np.sqrt(2.0)
    return area * 0.5 * (erf((x + 0.5 - mu) / s2) - erf((x - 0.5 - mu) / s2))


@functools.lru_cache(maxsize=None)
def _walk(seed, upto):
    """The sweep's runs 0..upto for `seed`: {run: (lines, truth, counts)}
    for the runs this file uses; truth = (offset, gain, quadratic)."""
    wanted = {k for s, k in SWAPS + KEPT if s == seed}
    rng = np.random.default_rng(1000 + seed)
    out = {}
    for k in range(upto + 1):
        src = SOURCES[k % len(SOURCES)]
        lines = load_sou(source_file(src))
        e_max = max(line.energy for line in lines)
        gain = 10 ** rng.uniform(np.log10(max(0.1, e_max / 7800)), np.log10(1.5))
        off = rng.uniform(-15, 15)
        q = 0.0 if rng.random() < 0.5 else rng.uniform(-0.02, 0.02) * e_max / (e_max / gain) ** 2

        def ch_of(energy):
            if q == 0:
                return (energy - off) / gain
            return (-gain + np.sqrt(gain ** 2 + 4 * q * (energy - off))) / (2 * q)

        wscale = 1.0 if rng.random() < 0.6 else rng.uniform(2, 4)
        top = 10 ** rng.uniform(np.log10(3e3), 6)
        cont = 10 ** rng.uniform(np.log10(0.3), np.log10(30))
        decay = rng.uniform(500, 4000)
        lam = cont * 100 * np.exp(-X / decay) + cont * 3
        i_max = max(line.intensity for line in lines)
        for line in lines:
            c = ch_of(line.energy)
            if not (40 < c < CHANNELS - 40) or not np.isfinite(c):
                continue
            eps = ((line.energy / 200.0) ** -0.9 if line.energy > 200
                   else (line.energy / 200.0) ** 1.5)
            area = top * line.intensity / i_max * min(eps, 1.0)
            fwhm_kev = np.sqrt(1.0 + 0.002 * line.energy) * 1.2 * wscale
            lam = lam + _gauss_binned(X, area, c, max(fwhm_kev / 2.355 / gain, 0.6))
        counts = rng.poisson(lam).astype(float)
        if k in wanted:
            out[k] = (src, lines, (off, gain, q), counts)
    return out


def _run(seed, k):
    upto = max(r for s, r in SWAPS + KEPT if s == seed)
    src, lines, truth, counts = _walk(seed, upto)[k]
    return src, truth, auto_calibrate.calibrate(X, counts, lines)


def _wrong(outcome, truth):
    off, gain, q = truth
    wrong = []
    for idx, energy in outcome.match.pairs:
        p = outcome.peaks[idx]
        true_energy = off + gain * p.position + q * p.position ** 2
        if abs(true_energy - energy) > max(3.0, 0.3 * p.fwhm * gain):
            wrong.append((round(p.position, 1), energy, round(true_energy, 1)))
    return wrong


@pytest.mark.parametrize("seed,k", SWAPS)
def test_the_swapped_top_pair_is_dropped(seed, k):
    src, truth, outcome = _run(seed, k)
    assert src == "co56.sou"
    assert outcome.match.ok
    assert _wrong(outcome, truth) == []
    # dropped, never re-made with its own line; the extension may still
    # pair the top peaks correctly in later rounds (seed 1 run 27 does)
    assert outcome.match.dropped >= 1


@pytest.mark.parametrize("seed,k", KEPT)
def test_a_correct_far_pair_is_kept(seed, k):
    _src, truth, outcome = _run(seed, k)
    assert outcome.match.ok
    assert _wrong(outcome, truth) == []
    assert outcome.match.dropped == 0


# --- _recheck_far, on hand-built arrays -------------------------------------


def _clean(c):
    return 0.5 * c + 1e-5 * c * c


def _pairs(channels, top_energy):
    channels = np.asarray(channels, dtype=float)
    pairs = [(k, float(_clean(c))) for k, c in enumerate(channels[:-1])]
    pairs.append((channels.size - 1, top_energy))
    return pairs, channels, np.full(channels.size, 10.0)


SIX = (500.0, 750.0, 1000.0, 1250.0, 1500.0, 1750.0)
TOP = 4500.0  # beyond RECHECK_REACH of SIX (500-1750, reach to 3000)


def test_a_far_pair_on_the_neighbour_line_is_dropped():
    true_top = _clean(TOP)
    neighbour = true_top - 20.0
    pairs, channels, expected = _pairs(SIX + (TOP,), neighbour)
    lines = [_clean(c) for c in SIX] + [neighbour, true_top]
    dropped = auto_calibrate._recheck(pairs, channels, expected,
                                      auto_calibrate.INLIER_FWHM, lines)
    assert dropped == [pairs[-1]]
    # without the source's lines (the 7.2.1 call) the far pair is not judged
    assert auto_calibrate._recheck(pairs, channels, expected,
                                   auto_calibrate.INLIER_FWHM) == []


def test_a_far_miss_with_no_other_line_there_is_kept():
    # the same 20 keV miss, but the curve's prediction lands on no line
    true_top = _clean(TOP)
    neighbour = true_top - 20.0
    pairs, channels, expected = _pairs(SIX + (TOP,), neighbour)
    lines = [_clean(c) for c in SIX] + [neighbour]
    assert auto_calibrate._recheck(pairs, channels, expected,
                                   auto_calibrate.INLIER_FWHM, lines) == []


def test_a_far_pair_with_too_few_others_is_kept():
    true_top = _clean(TOP)
    neighbour = true_top - 20.0
    four = SIX[:auto_calibrate.RECHECK_FAR_OTHERS - 1]
    pairs, channels, expected = _pairs(four + (TOP,), neighbour)
    lines = [_clean(c) for c in four] + [neighbour, true_top]
    assert auto_calibrate._recheck_far(pairs, channels, expected,
                                       auto_calibrate.INLIER_FWHM, lines) == []
