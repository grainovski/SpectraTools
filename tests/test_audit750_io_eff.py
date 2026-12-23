"""The file-format, efficiency and How-To findings of the 7.5.0 audit."""

import types

import numpy as np
import pytest

import caleneff_export
import efficiency
import n42_io
import spk_io
from atomic_write import write_atomically
from calibration import Calibration
from calibration_plot_dialog import CalibrationPlotDialog
from main_window import MainWindow
from histogram_io import ParseError
from sou_io import load_sou


@pytest.fixture
def window(qapp):
    w = MainWindow()
    yield w
    w.close()


# -------------------------------------------------------------------- formats

def _n42(path, coefficients="0 1.5 0", encoding="utf-8"):
    path.write_bytes(f"""<?xml version="1.0" encoding="{encoding}"?>
<RadInstrumentData xmlns="http://physics.nist.gov/N42/2011/N42">
<EnergyCalibration id="c"><CoefficientValues>{coefficients}</CoefficientValues></EnergyCalibration>
<RadMeasurement id="m"><Spectrum id="s" energyCalibrationReference="c">
<ChannelData>1 2 3 4</ChannelData></Spectrum></RadMeasurement></RadInstrumentData>""".encode("ascii"))
    return str(path)


def test_n42_zero_cubic_terms_and_a_real_cubic(tmp_path):
    from spectrum_files import load_spectrum_file_with_notes
    _d, cal, notes = load_spectrum_file_with_notes(_n42(tmp_path / "a.n42", "0 1.5 0 0"))
    assert cal.apply(10.0) == 15.0 and notes == []
    _d, cal, notes = load_spectrum_file_with_notes(_n42(tmp_path / "b.n42", "0 1.5 0 1e-9"))
    assert cal is None and "order 3" in notes[0] and notes[0].startswith("b.n42")


@pytest.mark.parametrize("encoding", ["gb2312", "windows-1251x"])
def test_an_unknown_n42_encoding_fails_that_file_only(window, tmp_path, monkeypatch, encoding):
    bad = _n42(tmp_path / "bad.n42", encoding=encoding)
    with pytest.raises(ParseError):
        n42_io.load_n42(bad)
    boxes = []
    monkeypatch.setattr("main_window.QMessageBox.warning", lambda *a: boxes.append(a[2]))
    for n in "ac":
        (tmp_path / f"{n}.txt").write_text("1\n2\n3\n")
    window._load_files([str(tmp_path / "a.txt"), bad, str(tmp_path / "c.txt")])
    assert len(window.spectra) == 2 and "bad.n42" in boxes[0]


def test_a_failed_save_leaves_the_old_file(window, tmp_path, monkeypatch):
    path = tmp_path / "keep.spe"
    window._add_combined_spectrum("s", np.arange(100))
    spectrum = window.spectra[0]
    window._write_spectrum(spectrum, str(path), "")
    old = path.read_bytes()
    boxes = []
    monkeypatch.setattr("main_window.QMessageBox.warning", lambda *a: boxes.append(a[2]))

    def half(p, _data):
        with open(p, "wb") as f:
            f.write(b"x")
        raise OSError(28, "No space left on device")
    monkeypatch.setattr("main_window.save_spe", half)
    window._write_spectrum(spectrum, str(path), "")
    assert path.read_bytes() == old and "No space" in boxes[0]
    assert [p.name for p in tmp_path.iterdir()] == ["keep.spe"]
    assert write_atomically(path, lambda p: p.write_bytes(b"abc")) == 3


def test_spk_refuses_what_its_cells_cannot_hold(tmp_path):
    p = str(tmp_path / "a.spk")
    top = 2 ** 31 - 1
    spk_io.save_spk(p, [top, top - 1])
    assert list(spk_io.load_spk(p)) == [top, top - 1]
    with pytest.raises(ValueError, match="32-bit"):
        spk_io.save_spk(p, [2_000_000_000, 4_000_000_000])


# ----------------------------------------------------------------- efficiency

def _rows(name="tests/fixtures/caleneff/demo2.txt"):
    t = np.loadtxt(name)
    return t[:, 4], t[:, 2], t[:, 3], t[:, 5], t[:, 6]


@pytest.fixture(scope="module")
def demo2():
    E, N, dN, I, dI = _rows()
    fit = efficiency.fit_efficiency(E, N, dN, I, dI)
    mc = efficiency.run_monte_carlo(fit, N, dN, I, dI, iterations=250)
    return fit, mc, (E, N, dN, I, dI)


def test_radware_draws_reach_the_deterministic_minimum(monkeypatch):
    """No stored refit may be worse than the refit of the same draw from
    the deterministic fit's own parameters."""
    from scipy.optimize import leastsq

    E, N, dN, I, dI = _rows()
    fit = efficiency.fit_efficiency(E, N, dN, I, dI)
    draws = []
    real = efficiency._refit_radware

    def recording(energies, eff, weight, start):
        out = real(energies, eff, weight, start)
        draws.append((eff.copy(), np.array(weight), out))
        return out

    monkeypatch.setattr(efficiency, "_refit_radware", recording)
    mc = efficiency.run_monte_carlo(fit, N, dN, I, dI, iterations=250)
    checked = lost = 0
    for eff, weight, stored in draws:
        residual = lambda p: weight * (efficiency.f_radware_5p(E, *p) - eff)
        p, status = leastsq(residual, fit.rw_params, maxfev=efficiency.MC_MAXFEV,
                            ftol=efficiency.MC_TOL, xtol=efficiency.MC_TOL,
                            gtol=efficiency.MC_TOL)
        if status in (1, 2, 3, 4) and np.all(np.isfinite(p)) and np.all(np.abs(p) < 500):
            if stored is None:
                # Same curve, but the solver ran along the flat direction
                # of a1 and a2 past the |p| < 500 guard: rounding decides.
                lost += 1
                continue
            assert np.sum(residual(stored) ** 2) <= np.sum(residual(p) ** 2) * 1.0011
            checked += 1
    assert checked > 100 and lost <= 0.2 * checked
    assert mc.rw_accepted > 0.6 * (250 - mc.rejected)


def test_examine_and_the_band_agree(demo2):
    fit, mc, _d = demo2
    r = efficiency.EfficiencyResult(fit, mc)
    e = float(np.median(fit.E))
    lo, hi = r.band(np.array([e]))
    _m, sigma, _b = r.predict(e)
    assert sigma == pytest.approx((hi[0] - lo[0]) / 2, rel=0.25)


def test_the_mean_curve_is_evaluated_once_per_grid(demo2, monkeypatch):
    fit, mc, _d = demo2
    monkeypatch.setattr(efficiency, "MIN_MC_SAMPLES", 10)
    big = types.SimpleNamespace(**vars(mc))
    big.krf_samples = np.repeat(mc.krf_samples, 40, axis=0)
    r = efficiency.EfficiencyResult(fit, big)
    grid = np.linspace(-5, 3000, 1500)
    first = r.curve(grid)
    one = np.concatenate([r._mc_mean_raw(grid[k:k + 200], "krf") for k in range(0, 1500, 200)])
    np.testing.assert_array_equal(first, one * r.normalisation)     # threads change nothing
    calls = []
    real = r._mc_mean_raw
    monkeypatch.setattr(r, "_mc_mean_raw", lambda *a: (calls.append(1), real(*a))[1])
    np.testing.assert_array_equal(r.curve(grid.copy()), first)
    assert not calls
    r.curve(grid + 1)
    assert calls == [1]


def test_placeholder_intensities_are_not_points():
    import glob
    left = {}
    for path in glob.glob("sources/*.sou") or glob.glob("**/*.sou", recursive=True):
        lines = load_sou(path)
        points = [(100.0, .1, 1000.0, 30.0, ln.energy) for ln in lines]
        exported, _ = caleneff_export.build_rows(points, lines)
        dialog = types.SimpleNamespace(_points=points, _source_lines=lines, _excluded=())
        rows = CalibrationPlotDialog._efficiency_rows(dialog)
        skipped = len(exported) - len(rows)     # the export keeps them all
        left[path.replace("\\", "/").rsplit("/", 1)[-1]] = (len(rows), skipped)
    assert left["na24.sou"] == (3, 4)
    assert all(s == 0 for n, (_r, s) in left.items() if n not in ("na24.sou", "na22.sou")), left


@pytest.mark.parametrize("scale", [1, 1e-3, 1e-6])
def test_export_keeps_small_areas(tmp_path, scale):
    row = caleneff_export.ExportRow(channel=100.0, channel_err=.01, area=15787.6 * scale,
                                    area_err=125.4 * scale, energy=186.18,
                                    intensity_pct=9.07, intensity_pct_err=.14)
    p = str(tmp_path / "x.txt")
    caleneff_export.write_caleneff(p, [row])
    t = np.loadtxt(p)
    assert t[2] == pytest.approx(row.area, rel=1e-6) and t[3] == pytest.approx(row.area_err, rel=1e-5)


# ---------------------------------------------------------------- worst residual

def test_the_status_bar_reports_the_worst_residual(window, monkeypatch):
    import energy_assign_dialog
    from PySide6.QtWidgets import QDialog
    said = []
    window._add_combined_spectrum("s", np.ones(1000))
    monkeypatch.setattr(window.fit_controller, "_show_status_message", lambda t, *a: said.append(t))
    cal = Calibration("linear", 0.0, 0.5)

    def accept(self):
        self.result_calibration, self.worst_residual = cal, 0.123
        return QDialog.DialogCode.Accepted
    monkeypatch.setattr(energy_assign_dialog.EnergyAssignDialog, "exec", accept)
    monkeypatch.setattr(energy_assign_dialog.EnergyAssignDialog, "fit_assignments",
                        lambda self: ([1, 2, 3], [1, 2, 3], [0, 0, 0]))
    monkeypatch.setattr(window, "_show_calibration_plot", lambda *a: None)
    monkeypatch.setattr(window, "_store_energy_assignments", lambda *a: None)
    window._assign_energies(window.spectra[0], [], None, show_plot=False)
    assert not said         # the automatic run reports its own result
    window._assign_energies(window.spectra[0], [], None)
    assert any("Calibrated from 3 peaks, worst residual 0.123 keV" in t for t in said)
