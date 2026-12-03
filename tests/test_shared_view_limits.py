"""Show Full / drag-pan / Y autoscale: the main window and a matrix
panel's projection view share one implementation (7.1.0,
calibration_view.SpectrumViewMixin) where each used to keep its own copy.

GOLDEN holds the axis limits the two separate copies produced before the
refactor (recorded from the 7.0.4 code by running _measure on it), for
an uncalibrated, a calibrated and a descending (negative-b) calibrated
view, a 1:1 and a compressed (ChannelAxis) spectrum, linear and log Y.
The refactor must reproduce them, and the two windows must agree with
each other on the same data -- the copies were logically the same.
"""

import os
from types import SimpleNamespace

import numpy as np
import pytest

from calibration import Calibration
from channel_axis import ChannelAxis
from main_window import MainWindow
from matrix_panel import MatrixPanel
from spectrum import LoadedSpectrum

AXES = {"identity": None, "compressed": ChannelAxis(offset=3.5, width=4.0)}
CALIBRATIONS = {
    "raw": None,
    "keV": Calibration(kind="linear", a=10.0, b=0.5),
    "descending": Calibration(kind="linear", a=500.0, b=-0.5),
}


def _data():
    rng = np.random.default_rng(710)
    data = rng.integers(0, 30, size=300).astype(np.int64)
    data[40:60] = 0                     # zero-count channels (log floor)
    data[120] = 4000
    data[200:205] += np.array([300, 900, 1500, 900, 300])
    return data


def _window(kind, axis, calibration, log, tmp_path):
    main = MainWindow()
    main._calibration = calibration
    main._calibration_active = calibration is not None
    path = os.path.join(str(tmp_path), "s.txt")
    if kind == "main":
        spectrum = LoadedSpectrum(path, _data(), "#1f77b4")
        spectrum.axis = axis
        spectrum.active = True
        main.spectra.append(spectrum)
        view = main
    else:
        matrix = np.vstack([_data(), np.zeros(300, dtype=np.int64)])
        view = MatrixPanel(main, os.path.join(str(tmp_path), "m.json"),
                           matrix=matrix, axes=(axis, axis))
    view.resize(900, 600)
    view.show()
    view.log_scale_action.setChecked(log)
    view._plot_data()
    return main, view


def _drag(view, from_x, to_x):
    """A drag-pan from data x `from_x` to `to_x`. The press and the
    release go through the windows' own handlers; the motion's pixel x is
    passed unrounded (matplotlib's MouseEvent rounds it to an int, which
    would make the result depend on each window's plot width)."""
    def px(x):
        return float(view.axes.transData.transform((x, 0))[0])
    view._pan_last_px = px(from_x)      # what _on_pan_press records
    view._pan_to(SimpleNamespace(x=px(to_x)))
    view._on_pan_release(None)


def _full(view):
    (view._show_full_spectrum if isinstance(view, MainWindow) else view._show_full_view)()


def _measure(kind, axis, calibration, log, tmp_path):
    """[(xlim, ylim)] after: Full View; autoscale over a sub-range; a pan;
    a pan into the far edge; Full View again."""
    main, view = _window(kind, axis, calibration, log, tmp_path)
    out = []

    def record():
        out.append((tuple(map(float, view.axes.get_xlim())),
                    tuple(map(float, view.axes.get_ylim()))))
    _full(view)
    record()
    a, b = view.axes.get_xlim()
    sub = (a + 0.55 * (b - a), a + 0.65 * (b - a))
    view.axes.set_xlim(sub)
    view._autoscale_y(sub)
    record()
    span = sub[1] - sub[0]
    _drag(view, sub[0] + 0.8 * span, sub[0] + 0.2 * span)     # walk on
    record()
    lo, hi = view.axes.get_xlim()
    _drag(view, lo + 0.5 * (hi - lo), lo - 50 * span)        # into the edge
    record()
    _full(view)
    record()
    if view is not main:
        view.close()
    main.close()
    return out


CASES = [(a, c, log) for a in AXES for c in CALIBRATIONS for log in (False, True)]


def _close(got, want):
    assert len(got) == len(want)
    for (gx, gy), (wx, wy) in zip(got, want):
        assert gx == pytest.approx(wx, rel=1e-9, abs=1e-9)
        assert gy == pytest.approx(wy, rel=1e-9, abs=1e-9)


@pytest.mark.parametrize("axis,calibration,log", CASES)
@pytest.mark.parametrize("kind", ["main", "panel"])
def test_limits_match_the_pre_refactor_code(qapp, tmp_path, kind, axis, calibration, log):
    got = _measure(kind, AXES[axis], CALIBRATIONS[calibration], log, tmp_path)
    _close(got, GOLDEN[(kind, axis, calibration, log)])


@pytest.mark.parametrize("axis,calibration,log", CASES)
def test_the_main_window_and_a_panel_agree(qapp, tmp_path, axis, calibration, log):
    main = _measure("main", AXES[axis], CALIBRATIONS[calibration], log, tmp_path)
    panel = _measure("panel", AXES[axis], CALIBRATIONS[calibration], log, tmp_path)
    _close(main, panel)


def test_the_check_can_fail(qapp, tmp_path):
    # A must-fail control: a different view gives different limits, so
    # the comparisons above are not vacuous.
    got = _measure("main", None, None, False, tmp_path)
    other = _measure("main", None, None, True, tmp_path)
    with pytest.raises(AssertionError):
        _close(got, other)


# Recorded from the 7.0.4 code (the two separate copies) by _measure.
GOLDEN = {
    ('main', 'identity', 'raw', False): [
        ((0.0, 299.0), (-200.0, 4200.0)),
        ((164.45000000000002, 194.35), (-0.40000000000000013, 30.4)),
        ((182.39, 212.28999999999996), (-73.95, 1574.95)),
        ((269.10000000000014, 299.0), (-1.4500000000000002, 30.45)),
        ((0.0, 299.0), (-200.0, 4200.0)),
    ],
    ('main', 'identity', 'raw', True): [
        ((0.0, 299.0), (0.9090909090909091, 4400.0)),
        ((164.45000000000002, 194.35), (0.9090909090909091, 31.900000000000002)),
        ((182.39, 212.28999999999996), (0.9090909090909091, 1650.0000000000002)),
        ((269.10000000000014, 299.0), (0.9090909090909091, 31.900000000000002)),
        ((0.0, 299.0), (0.9090909090909091, 4400.0)),
    ],
    ('main', 'identity', 'keV', False): [
        ((10.0, 159.5), (-200.0, 4200.0)),
        ((92.22500000000001, 107.175), (-0.40000000000000013, 30.4)),
        ((101.19500000000002, 116.14500000000001), (-73.95, 1574.95)),
        ((144.55000000000007, 159.5), (-1.4500000000000002, 30.45)),
        ((10.0, 159.5), (-200.0, 4200.0)),
    ],
    ('main', 'identity', 'keV', True): [
        ((10.0, 159.5), (0.9090909090909091, 4400.0)),
        ((92.22500000000001, 107.175), (0.9090909090909091, 31.900000000000002)),
        ((101.19500000000002, 116.14500000000001), (0.9090909090909091, 1650.0000000000002)),
        ((144.55000000000007, 159.5), (0.9090909090909091, 31.900000000000002)),
        ((10.0, 159.5), (0.9090909090909091, 4400.0)),
    ],
    ('main', 'identity', 'descending', False): [
        ((500.0, 350.5), (-200.0, 4200.0)),
        ((417.775, 402.825), (-0.40000000000000013, 30.4)),
        ((408.80500000000006, 393.855), (-73.95, 1574.95)),
        ((365.45000000000005, 350.5), (-1.4500000000000002, 30.45)),
        ((500.0, 350.5), (-200.0, 4200.0)),
    ],
    ('main', 'identity', 'descending', True): [
        ((500.0, 350.5), (0.9090909090909091, 4400.0)),
        ((417.775, 402.825), (0.9090909090909091, 31.900000000000002)),
        ((408.80500000000006, 393.855), (0.9090909090909091, 1650.0000000000002)),
        ((365.45000000000005, 350.5), (0.9090909090909091, 31.900000000000002)),
        ((500.0, 350.5), (0.9090909090909091, 4400.0)),
    ],
    ('main', 'compressed', 'raw', False): [
        ((3.5, 1199.5), (-200.0, 4200.0)),
        ((661.3000000000001, 780.9), (-0.40000000000000013, 30.4)),
        ((733.0600000000002, 852.6600000000001), (-73.95, 1574.95)),
        ((1079.9000000000005, 1199.5), (-1.4500000000000002, 30.45)),
        ((3.5, 1199.5), (-200.0, 4200.0)),
    ],
    ('main', 'compressed', 'raw', True): [
        ((3.5, 1199.5), (0.9090909090909091, 4400.0)),
        ((661.3000000000001, 780.9), (0.9090909090909091, 31.900000000000002)),
        ((733.0600000000002, 852.6600000000001), (0.9090909090909091, 1650.0000000000002)),
        ((1079.9000000000005, 1199.5), (0.9090909090909091, 31.900000000000002)),
        ((3.5, 1199.5), (0.9090909090909091, 4400.0)),
    ],
    ('main', 'compressed', 'keV', False): [
        ((11.75, 609.75), (-200.0, 4200.0)),
        ((340.65000000000003, 400.45), (-0.40000000000000013, 30.4)),
        ((376.53, 436.3299999999999), (-73.95, 1574.95)),
        ((549.9500000000003, 609.75), (-1.4500000000000002, 30.45)),
        ((11.75, 609.75), (-200.0, 4200.0)),
    ],
    ('main', 'compressed', 'keV', True): [
        ((11.75, 609.75), (0.9090909090909091, 4400.0)),
        ((340.65000000000003, 400.45), (0.9090909090909091, 31.900000000000002)),
        ((376.53, 436.3299999999999), (0.9090909090909091, 1650.0000000000002)),
        ((549.9500000000003, 609.75), (0.9090909090909091, 31.900000000000002)),
        ((11.75, 609.75), (0.9090909090909091, 4400.0)),
    ],
    ('main', 'compressed', 'descending', False): [
        ((498.25, -99.75), (-200.0, 4200.0)),
        ((169.34999999999997, 109.55000000000001), (-0.40000000000000013, 30.4)),
        ((133.46999999999997, 73.67), (-73.95, 1574.95)),
        ((-39.95000000000027, -99.75), (-1.4500000000000002, 30.45)),
        ((498.25, -99.75), (-200.0, 4200.0)),
    ],
    ('main', 'compressed', 'descending', True): [
        ((498.25, -99.75), (0.9090909090909091, 4400.0)),
        ((169.34999999999997, 109.55000000000001), (0.9090909090909091, 31.900000000000002)),
        ((133.46999999999997, 73.67), (0.9090909090909091, 1650.0000000000002)),
        ((-39.95000000000027, -99.75), (0.9090909090909091, 31.900000000000002)),
        ((498.25, -99.75), (0.9090909090909091, 4400.0)),
    ],
    ('panel', 'identity', 'raw', False): [
        ((0.0, 299.0), (-200.0, 4200.0)),
        ((164.45000000000002, 194.35), (-0.40000000000000013, 30.4)),
        ((182.39000000000001, 212.29), (-73.95, 1574.95)),
        ((269.10000000000014, 299.0), (-1.4500000000000002, 30.45)),
        ((0.0, 299.0), (-200.0, 4200.0)),
    ],
    ('panel', 'identity', 'raw', True): [
        ((0.0, 299.0), (0.9090909090909091, 4400.0)),
        ((164.45000000000002, 194.35), (0.9090909090909091, 31.900000000000002)),
        ((182.39000000000001, 212.29), (0.9090909090909091, 1650.0000000000002)),
        ((269.10000000000014, 299.0), (0.9090909090909091, 31.900000000000002)),
        ((0.0, 299.0), (0.9090909090909091, 4400.0)),
    ],
    ('panel', 'identity', 'keV', False): [
        ((10.0, 159.5), (-200.0, 4200.0)),
        ((92.22500000000001, 107.175), (-0.40000000000000013, 30.4)),
        ((101.19500000000001, 116.145), (-73.95, 1574.95)),
        ((144.55000000000007, 159.5), (-1.4500000000000002, 30.45)),
        ((10.0, 159.5), (-200.0, 4200.0)),
    ],
    ('panel', 'identity', 'keV', True): [
        ((10.0, 159.5), (0.9090909090909091, 4400.0)),
        ((92.22500000000001, 107.175), (0.9090909090909091, 31.900000000000002)),
        ((101.19500000000001, 116.145), (0.9090909090909091, 1650.0000000000002)),
        ((144.55000000000007, 159.5), (0.9090909090909091, 31.900000000000002)),
        ((10.0, 159.5), (0.9090909090909091, 4400.0)),
    ],
    ('panel', 'identity', 'descending', False): [
        ((500.0, 350.5), (-200.0, 4200.0)),
        ((417.775, 402.825), (-0.40000000000000013, 30.4)),
        ((408.805, 393.855), (-73.95, 1574.95)),
        ((365.45, 350.5), (-1.4500000000000002, 30.45)),
        ((500.0, 350.5), (-200.0, 4200.0)),
    ],
    ('panel', 'identity', 'descending', True): [
        ((500.0, 350.5), (0.9090909090909091, 4400.0)),
        ((417.775, 402.825), (0.9090909090909091, 31.900000000000002)),
        ((408.805, 393.855), (0.9090909090909091, 1650.0000000000002)),
        ((365.45, 350.5), (0.9090909090909091, 31.900000000000002)),
        ((500.0, 350.5), (0.9090909090909091, 4400.0)),
    ],
    ('panel', 'compressed', 'raw', False): [
        ((3.5, 1199.5), (-200.0, 4200.0)),
        ((661.3000000000001, 780.9), (-0.40000000000000013, 30.4)),
        ((733.0600000000001, 852.66), (-73.95, 1574.95)),
        ((1079.9000000000005, 1199.5), (-1.4500000000000002, 30.45)),
        ((3.5, 1199.5), (-200.0, 4200.0)),
    ],
    ('panel', 'compressed', 'raw', True): [
        ((3.5, 1199.5), (0.9090909090909091, 4400.0)),
        ((661.3000000000001, 780.9), (0.9090909090909091, 31.900000000000002)),
        ((733.0600000000001, 852.66), (0.9090909090909091, 1650.0000000000002)),
        ((1079.9000000000005, 1199.5), (0.9090909090909091, 31.900000000000002)),
        ((3.5, 1199.5), (0.9090909090909091, 4400.0)),
    ],
    ('panel', 'compressed', 'keV', False): [
        ((11.75, 609.75), (-200.0, 4200.0)),
        ((340.65000000000003, 400.45), (-0.40000000000000013, 30.4)),
        ((376.53, 436.3299999999999), (-73.95, 1574.95)),
        ((549.9500000000003, 609.75), (-1.4500000000000002, 30.45)),
        ((11.75, 609.75), (-200.0, 4200.0)),
    ],
    ('panel', 'compressed', 'keV', True): [
        ((11.75, 609.75), (0.9090909090909091, 4400.0)),
        ((340.65000000000003, 400.45), (0.9090909090909091, 31.900000000000002)),
        ((376.53, 436.3299999999999), (0.9090909090909091, 1650.0000000000002)),
        ((549.9500000000003, 609.75), (0.9090909090909091, 31.900000000000002)),
        ((11.75, 609.75), (0.9090909090909091, 4400.0)),
    ],
    ('panel', 'compressed', 'descending', False): [
        ((498.25, -99.75), (-200.0, 4200.0)),
        ((169.34999999999997, 109.55000000000001), (-0.40000000000000013, 30.4)),
        ((133.46999999999997, 73.67), (-73.95, 1574.95)),
        ((-39.95000000000027, -99.75), (-1.4500000000000002, 30.45)),
        ((498.25, -99.75), (-200.0, 4200.0)),
    ],
    ('panel', 'compressed', 'descending', True): [
        ((498.25, -99.75), (0.9090909090909091, 4400.0)),
        ((169.34999999999997, 109.55000000000001), (0.9090909090909091, 31.900000000000002)),
        ((133.46999999999997, 73.67), (0.9090909090909091, 1650.0000000000002)),
        ((-39.95000000000027, -99.75), (0.9090909090909091, 31.900000000000002)),
        ((498.25, -99.75), (0.9090909090909091, 4400.0)),
    ],
}
