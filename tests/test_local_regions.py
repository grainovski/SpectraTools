"""Local background regions for the refit of a claimed line (7.4.6):
group_regions fits a line together with the neighbours whose tails reach
its windows, 2.5-4.0 found widths out; valley_regions puts the windows in
the valleys when no group can be built. `regions` keeps its old windows.

Peaks are constructed with known channels and widths, so every window
edge is a fact; the valley test searches a synthetic Poisson spectrum.
"""

import os

import numpy as np
import pytest

from peak_search import (
    LOCAL_BG_INNER_FWHM, MAX_GROUP_NEIGHBOURS, VALLEY_WINDOW_FWHM, FoundPeak,
    LocalRegions, _smoothed, group_regions, regions, reject_broad, search,
    valley_regions,
)
from spe_io import load_spe

FIXTURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures")

F = 10.0


def _peak(channel, fwhm=F, prominence=1000.0, broad=False):
    return FoundPeak(channel=channel, fwhm=fwhm, prominence=prominence,
                     significance=50.0, height=prominence, broad=broad)


def _flat(n=2000, level=100.0):
    return np.full(n, level)


def _clean_spectrum(lines, n=2000, level=100.0):
    """Flat continuum plus Gaussians (centre, amplitude, fwhm)."""
    x = np.arange(n, dtype=float)
    clean = np.full(n, level)
    for centre, amplitude, fwhm in lines:
        sigma = fwhm / 2.3548
        clean = clean + amplitude * np.exp(-((x - centre) ** 2) / (2 * sigma * sigma))
    return clean


# --- group_regions -------------------------------------------------------


def test_isolated_peak_gets_windows_2p5_to_4_fwhm_out():
    target = _peak(1000.0)
    local = group_regions(target, _flat(), [target])
    assert isinstance(local, LocalRegions)
    assert local.bg_left == pytest.approx((960.0, 975.0))
    assert local.bg_right == pytest.approx((1025.0, 1040.0))
    assert local.fit_region == pytest.approx((960.0, 1040.0))
    assert local.group == [target]
    assert local.kind == "group"
    assert LOCAL_BG_INNER_FWHM == 2.5


def test_close_neighbour_joins_the_group():
    target = _peak(1000.0)
    neighbour = _peak(1040.0, fwhm=8.0, prominence=300.0)  # 4 F out, 30 %
    local = group_regions(target, _flat(), [target, neighbour])
    assert local.group == [target, neighbour]
    # The right window now sits 2.5-4.0 of the NEIGHBOUR's width beyond it.
    assert local.bg_right == pytest.approx((1060.0, 1072.0))
    assert local.bg_left == pytest.approx((960.0, 975.0))
    assert local.fit_region == pytest.approx((960.0, 1072.0))


def test_weak_neighbour_does_not_join():
    target = _peak(1000.0)
    weak = _peak(1040.0, prominence=30.0)  # 3 %
    local = group_regions(target, _flat(), [target, weak])
    assert local.group == [target]
    assert local.bg_right == pytest.approx((1025.0, 1040.0))


def test_broad_feature_neither_blocks_nor_joins():
    target = _peak(1000.0)
    bump = _peak(1032.0, fwhm=40.0, prominence=2000.0, broad=True)
    local = group_regions(target, _flat(), [target, bump])
    assert local.group == [target]
    assert local.bg_left == pytest.approx((960.0, 975.0))
    assert local.bg_right == pytest.approx((1025.0, 1040.0))


def test_neighbours_join_in_order_on_both_sides():
    target = _peak(1000.0)
    left = _peak(965.0, prominence=500.0)
    right1 = _peak(1035.0, prominence=500.0)
    right2 = _peak(1070.0, prominence=500.0)
    found = [left, target, right1, right2]
    local = group_regions(target, _flat(), found)
    assert local.group == [target, left, right1, right2]
    assert local.bg_left == pytest.approx((925.0, 940.0))
    assert local.bg_right == pytest.approx((1095.0, 1110.0))


def test_more_than_three_neighbours_gives_no_group():
    comb = [_peak(1000.0 + k * 3 * F) for k in (-2, -1, 0, 1, 2)]
    assert MAX_GROUP_NEIGHBOURS == 3
    assert group_regions(comb[2], _flat(), comb) is None
    # Three neighbours are still a group.
    assert group_regions(comb[2], _flat(), comb[1:]) is not None


def test_window_off_the_spectrum_edge_gives_no_group():
    target = _peak(3 * F)
    assert group_regions(target, _flat(), [target]) is None
    target = _peak(2000 - 1 - 3 * F)
    assert group_regions(target, _flat(), [target]) is None


def test_zeroed_channel_in_window_gives_no_group():
    target = _peak(1000.0)
    counts = _flat()
    floor = np.ones(counts.size)
    assert group_regions(target, counts, [target], counts, floor) is not None
    floor[1032] = 0.0
    assert group_regions(target, counts, [target], counts, floor) is None


# --- valley_regions ------------------------------------------------------


def test_valley_windows_sit_at_the_minima():
    """Three equal lines 40 channels apart, 4 found widths, noise-free:
    the valleys are at the true midpoints 980 and 1020.

    Not 5 widths: there the floor between the lines is flat to 1e-8 of
    the peak height, so its lowest smoothed channel is set by the
    Savitzky-Golay filter's undershoot beside each peak (about 1.9 widths
    out, 969 for lines at 950 and 1000), or on Poisson counts by the
    noise -- not by the valley. At 4 widths the overlapping tails set it."""
    counts = _clean_spectrum([(960.0, 4000.0, 10.0), (1000.0, 4000.0, 10.0),
                              (1040.0, 4000.0, 10.0)])
    found = search(counts)
    target = min(found, key=lambda p: abs(p.channel - 1000.0))
    neighbours = sorted((p for p in found if p is not target),
                        key=lambda p: abs(p.channel - target.channel))[:2]
    assert sorted(abs(p.channel - target.channel) for p in neighbours) == \
        pytest.approx([40.0, 40.0], abs=1.0)
    for p in [target] + neighbours:
        assert 40.0 / p.fwhm == pytest.approx(4.0, abs=0.3)
    local = valley_regions(target, counts, found)
    assert local.kind == "valley"
    assert local.group == [target]
    smooth = _smoothed(counts)
    for window, other in ((local.bg_left, min(neighbours, key=lambda p: p.channel)),
                          (local.bg_right, max(neighbours, key=lambda p: p.channel))):
        a, b = sorted((target.channel, other.channel))
        between = np.arange(int(a) + 1, int(np.ceil(b)))
        lowest = between[np.argmin(smooth[between])]
        assert abs(0.5 * (window[0] + window[1]) - lowest) <= 1.0
        assert abs(0.5 * (window[0] + window[1]) - 0.5 * (a + b)) <= 2.0
        assert window[1] - window[0] == pytest.approx(VALLEY_WINDOW_FWHM * target.fwhm)
    assert local.fit_region == (local.bg_left[0], local.bg_right[1])


def test_valley_side_without_a_neighbour_takes_the_plain_window():
    counts = _flat()
    x = np.arange(counts.size)
    counts = np.minimum(counts, 50.0 + 2.0 * np.abs(x - 1025.0))  # a V, lowest at 1025
    target = _peak(1000.0)
    neighbour = _peak(1050.0)
    local = valley_regions(target, counts, [target, neighbour])
    assert local.bg_left == pytest.approx((960.0, 975.0))
    assert 0.5 * (local.bg_right[0] + local.bg_right[1]) == pytest.approx(1025.0, abs=1.0)
    assert local.bg_right[1] - local.bg_right[0] == pytest.approx(F)
    assert local.group == [target]


def test_a_valley_too_narrow_to_clear_both_peaks_gives_none():
    """Two equal lines 1.5 found widths apart: any 1-width window between
    them reaches within a width of one of them -- a flank, not a valley."""
    counts = _clean_spectrum([(1000.0, 4000.0, 10.0), (1015.0, 4000.0, 10.0)])
    target, neighbour = _peak(1000.0), _peak(1015.0)
    assert valley_regions(target, counts, [target, neighbour]) is None


def test_a_zeroed_channel_is_never_the_valley_floor():
    counts = _flat()
    x = np.arange(counts.size)
    counts = np.minimum(counts, 80.0 + np.abs(x - 1025.0))  # a shallow V, lowest at 1025
    counts[1034:1037] = 0.0  # zeroed by the correction: far below the V's floor
    floor = np.ones(counts.size)
    floor[1034:1037] = 0.0
    assert 1001 + np.argmin(_smoothed(counts)[1001:1060]) == 1035  # unmasked, it would win
    target, neighbour = _peak(1000.0), _peak(1060.0)
    local = valley_regions(target, counts, [target, neighbour], counts, floor)
    assert 0.5 * (local.bg_right[0] + local.bg_right[1]) == pytest.approx(1025.0, abs=1.0)


def test_the_nearest_peak_ahead_joins_first():
    """A narrow neighbour just beyond the window, whose own zone does not
    reach it, and a wider one farther out whose zone does: both join, the
    nearer first, so no peak inside the fit region is left unmodelled."""
    target = _peak(1000.0)
    near = _peak(1045.0, fwhm=2.0, prominence=500.0)   # zone 1042-1048, window ends 1040
    far = _peak(1050.0, fwhm=10.0, prominence=500.0)   # zone 1035-1065
    local = group_regions(target, _flat(), [target, far, near])
    assert local.group == [target, near, far]
    assert local.bg_right == pytest.approx((1075.0, 1090.0))


def test_valley_with_no_room_on_a_side_gives_none():
    target = _peak(3 * F)
    assert valley_regions(target, _flat(), [target, _peak(80.0)]) is None


# --- regions is unchanged ------------------------------------------------


def test_regions_unchanged():
    """`regions` (fit_one: identification, gain matching, Align) keeps its
    old windows. Values recorded from peak_search at e9c4886 (v7.4.5) on
    the real Eu-152 fixture: an isolated strong line, a line in a crowded
    stretch, and one that needed the weak-neighbour fallback."""
    counts = np.asarray(load_spe(os.path.join(FIXTURES, "eu152_real.spe")), dtype=float)
    found = search(counts)
    reject_broad(found)  # marks the broad features regions steers clear of
    recorded = {
        122.0: ((90.73356458778132, 100.60717577058722),
                (149.97523168461672, 159.8488428674226),
                (102.2527776343882, 130.5), [122.0]),
        434.0: ((376.16399883497155, 383.54731813263476),
                (449.9971918116036, 457.3805111092668),
                (419.2333614046736, 437.5), [434.0]),
        1079.0: ((1068.07188981243, 1071.522871976926),
                 (1111.7843305627093, 1115.235312727205),
                 (1072.0980356710086, 1085.9019643289914), [1079.0]),
    }
    by_channel = {p.channel: p for p in found}
    for channel, expected in recorded.items():
        got = regions(by_channel[channel], counts, found)
        for part, want in zip(got[:3], expected[:3]):
            assert part == pytest.approx(want, abs=1e-9)
        assert got[3] == expected[3]
