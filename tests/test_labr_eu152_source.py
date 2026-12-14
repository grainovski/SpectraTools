"""sources/152Eu_LaBr.sou: the Eu-152 line list for LaBr3 detectors.

The fixtures are the two singles spectra of the real LaBr3 run
Ani_Stefan_Eu152_031226 (CoMPASS, DT5780, 16k channels, about 0.23
keV/channel). On it eu152.sou fails both routes (2026-12-09): the gain
match's source route cannot identify CH1, and automatic calibration
refuses on both channels. Each failure is kept here as a must-fail
control, so the passing tests below are known to be testing something.
"""

import importlib.util
import os

import numpy as np
import pytest

import auto_calibrate
import gain_match
import peak_search
from sou_io import load_sou

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIXTURES = os.path.join(REPO, "tests", "fixtures", "labr_eu152")
LABR_SOU = os.path.join(REPO, "sources", "152Eu_LaBr.sou")
HPGE_SOU = os.path.join(REPO, "sources", "eu152.sou")

#: Where each line sits in each channel, read off the run by hand: the
#: fitted centroid (full-resolution channels) the right assignment must
#: give each energy. The 1100 keV doublet is in the list but not found
#: by the peak search, so it has no entry.
TRUE_CHANNELS = {
    "ch0": {41: 165, 122: 524, 245: 1059, 344: 1491, 411: 1782, 444: 1926,
            779: 3371, 866: 3753, 964: 4168, 1408: 6067},
    "ch1": {41: 167, 122: 530, 245: 1070, 344: 1505, 411: 1798, 444: 1940,
            779: 3385, 866: 3760, 964: 4176, 1408: 6053},
}
#: A right assignment lands within this many channels of the table above
#: (the 8x compression moves a centroid by up to a few channels).
CHANNEL_SLACK = 8


def spectrum(channel):
    return np.loadtxt(os.path.join(FIXTURES, f"{channel}_espectrum.txt"))


def test_the_file_parses_and_is_normalised_to_the_121_kev_line():
    lines = load_sou(LABR_SOU)
    assert len(lines) == 12
    by_energy = {round(line.energy): line for line in lines}
    assert by_energy[122].intensity == pytest.approx(10000.0)
    # The K X-ray blend: Sm Ka + Kb, 72.1 % per decay against 28.53 %.
    assert by_energy[41].energy == pytest.approx(40.98, abs=0.01)
    assert by_energy[41].intensity == pytest.approx(25517, rel=1e-3)
    # The unresolved 1085.8 / 1089.7 / 1112.1 group is one line.
    assert 1100 in by_energy and 1086 not in by_energy and 1112 not in by_energy


def test_the_committed_file_is_what_the_script_writes(tmp_path):
    spec = importlib.util.spec_from_file_location(
        "make_labr_eu152_sou", os.path.join(REPO, "scripts", "make_labr_eu152_sou.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    out = tmp_path / "out.sou"
    module.main(str(out), verbose=False)
    with open(LABR_SOU, "rb") as committed:
        assert out.read_bytes() == committed.read().replace(b"\r\n", b"\n")


def test_the_gain_match_source_route_pairs_every_peak_with_its_line():
    ch1, ch0 = spectrum("ch1"), spectrum("ch0")
    paired = gain_match.pair_peaks(gain_match.find_peaks(ch1),
                                   gain_match.find_peaks(ch0), load_sou(LABR_SOU))
    assert paired.ok, paired.reason
    assert len(paired.pairs) >= 8
    for pair in paired.pairs:
        e = round(pair.energy)
        assert abs(pair.ch1 - TRUE_CHANNELS["ch1"][e]) <= CHANNEL_SLACK, pair
        assert abs(pair.ch0 - TRUE_CHANNELS["ch0"][e]) <= CHANNEL_SLACK, pair


def test_control_the_hpge_list_fails_the_gain_match_source_route():
    ch1, ch0 = spectrum("ch1"), spectrum("ch0")
    paired = gain_match.pair_peaks(gain_match.find_peaks(ch1),
                                   gain_match.find_peaks(ch0), load_sou(HPGE_SOU))
    assert not paired.ok


@pytest.mark.parametrize("channel", ["ch0", "ch1"])
@pytest.mark.parametrize("factor", [1, 2, 4, 8])
def test_automatic_calibration_assigns_every_peak_correctly(channel, factor):
    y = peak_search.compress(spectrum(channel), factor)
    outcome = auto_calibrate.calibrate(np.arange(y.size, dtype=float), y,
                                       load_sou(LABR_SOU))
    assert outcome.match.ok, outcome.match.reason
    assert len(outcome.match.pairs) >= 5
    for k, energy in outcome.match.pairs:
        found = outcome.peaks[k].position * factor + (factor - 1) / 2.0
        assert abs(found - TRUE_CHANNELS[channel][round(energy)]) <= CHANNEL_SLACK, (
            found, energy)


@pytest.mark.parametrize("channel", ["ch0", "ch1"])
def test_control_the_hpge_list_fails_automatic_calibration(channel):
    y = spectrum(channel)
    outcome = auto_calibrate.calibrate(np.arange(y.size, dtype=float), y,
                                       load_sou(HPGE_SOU))
    assert not outcome.match.ok
