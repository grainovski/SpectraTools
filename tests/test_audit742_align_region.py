"""7.4.2 audit, A2 and C2: a region marked for Align is fitted (with the
marked background regions when both are set, else with a background read
just outside the region), and the single-peak fit that auto-calibration
and Align share is the public peak_search.fit_one."""

import os
import tempfile

import numpy as np
import pytest

import peak_fit
import peak_search
from peak_fit import channel_indices
from spectrum import LoadedSpectrum
from spectrum_align import AlignError, find_line

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EU = os.path.join(ROOT, "eu.spe")

needs_eu = pytest.mark.skipif(not os.path.exists(EU), reason="eu.spe not present")


def _load(path):
    from spectrum_files import load_spectrum_file
    return np.asarray(load_spectrum_file(path)[0], dtype=float)


def _counts(lines, seed, n=2000, background=20.0, sigma=3.0):
    x = np.arange(n, dtype=float)
    mean = np.full(n, background)
    for centroid, area in lines:
        mean += area / (sigma * np.sqrt(2 * np.pi)) * np.exp(-0.5 * ((x - centroid) / sigma) ** 2)
    return np.random.default_rng(seed).poisson(mean).astype(float)


# --- A2: the marked region is fitted -----------------------------------------

# The five eu.spe lines the audit found "no background beside the peak" for
# with automatic regions (s3e.py): a crowded HPGe spectrum.
CROWDED_EU_LINES = (589, 474, 1744, 527, 520)


@needs_eu
def test_crowded_eu_lines_fail_without_a_region():
    """The control: the automatic regions really do refuse these lines, so
    the rescue below is the region fit's doing."""
    data = _load(EU)
    found = {round(p.channel): p for p in peak_search.search(data)}
    refused = 0
    for channel in CROWDED_EU_LINES:
        with pytest.raises(AlignError, match="no background"):
            find_line(data, None, found[channel].channel)
        refused += 1
    assert refused == len(CROWDED_EU_LINES)


@needs_eu
def test_region_rescues_crowded_eu_lines():
    data = _load(EU)
    found = {round(p.channel): p for p in peak_search.search(data)}
    good, results = 0, []
    for channel in CROWDED_EU_LINES:
        peak = found[channel]
        window = (peak.channel - 1.5 * peak.fwhm, peak.channel + 1.5 * peak.fwhm)
        try:
            line = find_line(data, None, peak.channel, window, fit_region=True)
        except AlignError as exc:
            results.append((channel, str(exc)))
            continue
        results.append((channel, line.centroid, line.fwhm))
        if abs(line.centroid - peak.channel) <= 0.5 * peak.fwhm:
            good += 1
    assert good >= 4, results


def test_region_at_spectrum_edge_skips():
    data = _counts([(12.0, 20000)], seed=3)
    with pytest.raises(AlignError, match="room"):
        find_line(data, None, 12.0, (0.0, 30.0), fit_region=True)
    with pytest.raises(AlignError, match="room"):
        find_line(data[::-1].copy(), None, data.size - 13.0,
                  (data.size - 31.0, data.size - 1.0), fit_region=True)


def test_marked_background_is_used(monkeypatch):
    seen = []
    real = peak_fit.fit_peaks

    def spy(*args, **kwargs):
        result = real(*args, **kwargs)
        seen.append(result)
        return result

    monkeypatch.setattr(peak_fit, "fit_peaks", spy)
    data = _counts([(500.0, 20000)], seed=4)
    background = ((440.0, 460.0), (540.0, 565.0))
    line = find_line(data, None, 500.0, (485.0, 515.0), fit_region=True,
                     background=background)
    assert abs(line.centroid - 500.0) < 0.3
    assert len(seen) == 1
    assert tuple(seen[0].left_bg_region) == background[0]
    assert tuple(seen[0].right_bg_region) == background[1]
    assert tuple(seen[0].fit_region) == (485.0, 515.0)


def test_region_background_defaults_to_beside_the_region(monkeypatch):
    seen = []
    real = peak_fit.fit_peaks

    def spy(*args, **kwargs):
        result = real(*args, **kwargs)
        seen.append(result)
        return result

    monkeypatch.setattr(peak_fit, "fit_peaks", spy)
    data = _counts([(500.0, 20000)], seed=5)
    find_line(data, None, 500.0, (480.0, 520.0), fit_region=True)
    # 41 bins: k = max(3, round(0.15 * 41)) = 6 bins outside each edge.
    assert tuple(seen[0].left_bg_region) == (474.0, 479.0)
    assert tuple(seen[0].right_bg_region) == (521.0, 526.0)


def test_region_fit_still_refuses_a_runaway():
    """The region fit goes through the same refusal checks: a window
    holding only a step (no line) does not give a line."""
    x = np.arange(2000.0)
    mean = 50.0 + 400.0 / (1.0 + np.exp(-(x - 1000.0) / 2.0))
    data = np.random.default_rng(6).poisson(mean).astype(float)
    with pytest.raises(AlignError):
        find_line(data, None, 1000.0, (960.0, 1040.0), fit_region=True)


def test_region_without_a_found_peak_seeds_on_the_highest_bin(monkeypatch):
    data = _counts([(500.0, 20000)], seed=7)
    monkeypatch.setattr(peak_search, "search", lambda counts, *a, **k: [])
    line = find_line(data, None, 495.0, (485.0, 515.0), fit_region=True)
    assert abs(line.centroid - 500.0) < 0.3
    assert line.others == 0


# --- A2 in the window ---------------------------------------------------------

def _add(main_window, name, data, active=False):
    path = os.path.join(tempfile.mkdtemp(), name)
    spectrum = LoadedSpectrum(path, data, "#1f77b4")
    spectrum.active = active
    main_window.spectra.append(spectrum)
    main_window._plot_data()
    return spectrum


def _spy_find_line(monkeypatch):
    import main_window as mw
    calls = []
    real = mw.find_line

    def spy(*args, **kwargs):
        calls.append(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(mw, "find_line", spy)
    return calls


def test_align_with_region_fits_the_region_everywhere(qapp, monkeypatch):
    from main_window import MainWindow
    calls = _spy_find_line(monkeypatch)
    main_window = MainWindow()
    _add(main_window, "active.txt", _counts([(500.0, 20000)], seed=1), active=True)
    _add(main_window, "other.txt", _counts([(505.0, 20000)], seed=2))
    main_window.fit_controller.state.fit_region = (485.0, 520.0)
    main_window.align_action.trigger()
    assert len(calls) == 2
    assert all(c.get("fit_region") is True for c in calls)
    assert all(c.get("background") is None for c in calls)
    assert "Aligned 1 spectrum" in main_window.statusBar().currentMessage()


def test_align_passes_marked_background_in_each_spectrums_bins(qapp, monkeypatch):
    from channel_axis import ChannelAxis
    from main_window import MainWindow
    calls = _spy_find_line(monkeypatch)
    main_window = MainWindow()
    _add(main_window, "active.txt", _counts([(500.0, 20000)], seed=1), active=True)
    # The other spectrum is binned by 2: channel c is bin c/2.
    other_full = _counts([(505.0, 40000)], seed=2, n=4000)
    other = _add(main_window, "other.txt", other_full.reshape(-1, 2).sum(axis=1))
    other.axis = ChannelAxis(0.0, 2.0)
    state = main_window.fit_controller.state
    state.fit_region = (470.0, 530.0)
    state.bg_regions = [(540.0, 560.0), (440.0, 460.0)]
    main_window.align_action.trigger()
    assert len(calls) == 2
    assert calls[0]["background"] == ((440.0, 460.0), (540.0, 560.0))
    left, right = calls[1]["background"]
    assert left == pytest.approx((220.0, 230.0), abs=0.6)
    assert right == pytest.approx((270.0, 280.0), abs=0.6)


def test_align_with_single_mark_is_unchanged(qapp, monkeypatch):
    from main_window import MainWindow
    calls = _spy_find_line(monkeypatch)
    main_window = MainWindow()
    _add(main_window, "active.txt", _counts([(500.0, 20000)], seed=1), active=True)
    _add(main_window, "other.txt", _counts([(505.0, 20000)], seed=2))
    state = main_window.fit_controller.state
    state.pending_fit_click = 500.0
    state.bg_regions = [(440.0, 460.0), (540.0, 560.0)]
    main_window.align_action.trigger()
    assert len(calls) == 2
    assert not any(c.get("fit_region") for c in calls)
    assert all(c.get("background") is None for c in calls)


# --- C2: one public single-peak fit -------------------------------------------

# auto_calibrate._fit_one on eu.spe's ten strongest found peaks, variance None,
# captured on bc82798+6256ff2 before the move: (found channel, position,
# fwhm, area, position_err).
# (the position errors are those of 7.5.0, which include the background regions)
BEFORE_MOVE = [
    (195.0, 194.76042141971405, 2.666218476574814, 1354728.8423962092, 0.0009937040607148563),
    (551.0, 551.0342989494472, 2.862720867586906, 1172485.0931577927, 0.0011432146572563247),
    (392.0, 391.5586000924313, 2.716194290418349, 422722.69270491926, 0.0018960982330409478),
    (1246.0, 1246.3749607361822, 3.3714983923890935, 284139.7134604525, 0.002871512669237803),
    (1543.0, 1542.61134466073, 3.6692409796031584, 272291.43001261924, 0.0031445028378575828),
    (2253.0, 2252.9469973181317, 4.3212511641563, 284595.1219228077, 0.0034943926843108313),
    (1779.0, 1779.428415912139, 3.9120457425604553, 226652.74903445828, 0.003627961121345029),
    (1738.0, 1737.5312766836817, 3.9747022340758735, 174737.64446990576, 0.004350399759369827),
    (711.0, 710.5622689738527, 2.980406777678453, 111239.5863403207, 0.004155282303381568),
    (658.0, 658.0135471161645, 2.920536005682207, 84690.42655099943, 0.0047682356699214395),
]


def test_auto_calibrate_has_no_private_fit_one():
    import auto_calibrate
    assert not hasattr(auto_calibrate, "_fit_one")
    assert callable(peak_search.fit_one)


@needs_eu
def test_auto_calibrate_uses_public_fit_one():
    data = _load(EU)
    found = peak_search.search(data)
    strongest = sorted(found, key=lambda p: -data[int(p.channel)])[:10]
    x = channel_indices(data.size)
    assert len(strongest) == len(BEFORE_MOVE)
    for peak, before in zip(strongest, BEFORE_MOVE):
        assert peak.channel == before[0]
        result, reason = peak_search.fit_one(x, data, peak, found, None)
        assert reason is None
        one = result.peaks[0]
        got = (one.position, one.fwhm, one.area, one.position_err)
        assert got == pytest.approx(before[1:], rel=1e-9), (peak.channel, got)


def test_fit_one_keeps_the_variance_floor(monkeypatch):
    floors = []
    real = peak_fit.fit_peaks

    def spy(*args, **kwargs):
        floors.append(kwargs.get("variance_floor"))
        return real(*args, **kwargs)

    monkeypatch.setattr(peak_fit, "fit_peaks", spy)
    data = _counts([(500.0, 20000)], seed=8)
    found = peak_search.search(data)
    peak = min(found, key=lambda p: abs(p.channel - 500.0))
    peak_search.fit_one(channel_indices(data.size), data, peak, found,
                        data.copy(), variance_floor=0.25)
    assert floors == [0.25]
