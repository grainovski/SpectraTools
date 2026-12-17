"""X3: assign known energies to fitted peaks, then calibrate from them."""

import math

import numpy as np
import pytest

from energy_assign_dialog import EnergyAssignDialog
from main_window import MainWindow
from peak_fit import fit_peaks


def _spectrum_with_two_peaks(tmp_path):
    x = np.arange(600, dtype=float)
    clean = np.full(600, 30.0)
    for centre, amplitude in ((150.0, 900.0), (420.0, 700.0)):
        clean = clean + amplitude * np.exp(-((x - centre) ** 2) / (2 * 4.0 ** 2))
    y = np.random.default_rng(9).poisson(clean).astype(float)
    path = tmp_path / "src.txt"
    path.write_text("\n".join(str(int(v)) for v in y), encoding="utf-8")
    return path, x, y


def _window_with_two_fits(tmp_path):
    path, x, y = _spectrum_with_two_peaks(tmp_path)
    main_window = MainWindow()
    main_window._load_files([str(path)])
    active = main_window.spectra[0]
    data = active.data
    axis = np.arange(len(data), dtype=float)
    for centre in (150.0, 420.0):
        active.fits.append(
            fit_peaks(axis, data, (centre - 90, centre - 50),
                      (centre + 50, centre + 90), (centre - 30, centre + 30), [centre])
        )
    return main_window, active


def test_peak_choices_are_listed_in_channels_even_when_calibrated(qapp, tmp_path):
    """The user is assigning energies in order to DETERMINE the
    calibration, so offering positions a previous calibration already
    converted would be circular."""
    from calibration import Calibration

    main_window, _ = _window_with_two_fits(tmp_path)
    main_window._apply_calibration_change(Calibration(kind="linear", a=5.0, b=3.0), True)

    choices = main_window.fitted_peak_choices()
    assert len(choices) == 2
    assert choices[0][1] == pytest.approx(150.0, abs=2.0)
    assert choices[1][1] == pytest.approx(420.0, abs=2.0)


def test_context_peaks_are_not_offered_and_the_numbering_still_matches(qapp, tmp_path):
    """A context peak (PeakResult.context) is a neighbour fitted only so
    the line beside it is not biased; it is never an efficiency point. So
    Calibrate from Fitted Peaks does not list it -- otherwise "Suggest
    remaining" could give it an energy and export_points would send its
    area to CalEnEff. The labels keep counting it, so they still name the
    peak Fit Results shows."""
    import dataclasses

    main_window, active = _window_with_two_fits(tmp_path)
    line = active.fits[1].peaks[0]
    neighbour = dataclasses.replace(line, position=line.position + 40.0, context=True)
    active.fits[1].peaks = [neighbour, line]
    active.fits[0].peaks[0].context = True

    choices = main_window.fitted_peak_choices()
    assert [choice[0] for choice in choices] == ["Fit 2, peak 2"]
    assert choices[0][1] == pytest.approx(420.0, abs=2.0)
    # One real peak is not enough to draw a line through.
    main_window._update_operations_availability()
    assert main_window.calibrate_from_peaks_action.isEnabled() is False


def test_the_action_needs_at_least_two_fitted_peaks(qapp, tmp_path):
    main_window = MainWindow()
    main_window._update_operations_availability()
    assert main_window.calibrate_from_peaks_action.isEnabled() is False

    main_window, active = _window_with_two_fits(tmp_path)
    main_window._update_operations_availability()
    assert main_window.calibrate_from_peaks_action.isEnabled() is True

    del active.fits[1]
    main_window._update_operations_availability()
    assert main_window.calibrate_from_peaks_action.isEnabled() is False


def test_dialog_builds_a_calibration_from_the_typed_energies(qapp):
    dialog = EnergyAssignDialog(None, [("Fit 1, peak 1", 100.0), ("Fit 2, peak 1", 500.0)])
    dialog.table.item(0, EnergyAssignDialog.ENERGY_COLUMN).setText("60")
    dialog.table.item(1, EnergyAssignDialog.ENERGY_COLUMN).setText("260")
    dialog._on_accept()

    assert dialog.result_calibration is not None
    assert dialog.result_calibration.a == pytest.approx(10.0)
    assert dialog.result_calibration.b == pytest.approx(0.5)


def test_blank_rows_are_skipped_but_unparseable_ones_are_reported(qapp):
    """A typo silently dropped would produce a calibration quietly fitted
    to fewer points than the user believes."""
    dialog = EnergyAssignDialog(
        None,
        [("a", 100.0), ("b", 300.0), ("c", 500.0)],
    )
    dialog.table.item(0, EnergyAssignDialog.ENERGY_COLUMN).setText("60")
    dialog.table.item(1, EnergyAssignDialog.ENERGY_COLUMN).setText("   ")
    dialog.table.item(2, EnergyAssignDialog.ENERGY_COLUMN).setText("260")
    channels, energies, _errors = dialog.assignments()
    assert channels == [100.0, 500.0]
    assert energies == [60.0, 260.0]

    dialog.table.item(1, EnergyAssignDialog.ENERGY_COLUMN).setText("66l")
    dialog._on_accept()
    assert dialog.result_calibration is None
    assert "not a number" in dialog.status.text()
    assert "b:" in dialog.status.text()


def test_non_finite_energy_is_reported_with_its_row(qapp):
    """float() alone accepts "nan" and "inf"; from_points would only
    reject those later, with a message about the whole fit's coefficients.
    The offending ROW is named instead, exactly like a typo."""
    dialog = EnergyAssignDialog(
        None,
        [("a", 100.0), ("b", 300.0), ("c", 500.0)],
    )
    dialog.table.item(0, EnergyAssignDialog.ENERGY_COLUMN).setText("60")
    dialog.table.item(1, EnergyAssignDialog.ENERGY_COLUMN).setText("nan")
    dialog.table.item(2, EnergyAssignDialog.ENERGY_COLUMN).setText("260")
    dialog._on_accept()
    assert dialog.result_calibration is None
    assert "not a finite energy" in dialog.status.text()
    assert "b:" in dialog.status.text()

    dialog.table.item(1, EnergyAssignDialog.ENERGY_COLUMN).setText("inf")
    dialog._on_accept()
    assert dialog.result_calibration is None
    assert "not a finite energy" in dialog.status.text()


def test_too_few_assignments_is_reported_rather_than_accepted(qapp):
    dialog = EnergyAssignDialog(None, [("a", 100.0), ("b", 300.0)])
    dialog.table.item(0, EnergyAssignDialog.ENERGY_COLUMN).setText("60")
    dialog._on_accept()
    assert dialog.result_calibration is None
    assert "at least 2" in dialog.status.text()


def test_the_dialog_records_the_worst_residual(qapp):
    """The number that says whether to believe the calibration; the
    coefficients alone look equally plausible either way."""
    dialog = EnergyAssignDialog(
        None, [("a", 100.0), ("b", 300.0), ("c", 700.0)]
    )
    for row, energy in enumerate(("60", "160", "400")):  # 400 should be 360
        dialog.table.item(row, EnergyAssignDialog.ENERGY_COLUMN).setText(energy)
    dialog._on_accept()

    assert dialog.result_calibration is not None
    assert dialog._worst_residual > 5.0


def test_calibrating_from_peaks_applies_the_result(qapp, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QDialog

    main_window, active = _window_with_two_fits(tmp_path)
    positions = [p.position for f in active.fits for p in f.peaks]

    def fake_exec(self):
        # Assign energies consistent with E = 20 + 1.5*channel.
        for row, channel in enumerate(positions):
            self.table.item(row, EnergyAssignDialog.ENERGY_COLUMN).setText(
                str(20.0 + 1.5 * channel)
            )
        self._on_accept()
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(EnergyAssignDialog, "exec", fake_exec)
    main_window._open_calibrate_from_peaks_dialog()

    assert main_window._calibration_active is True
    assert main_window._calibration.a == pytest.approx(20.0, abs=1e-6)
    assert main_window._calibration.b == pytest.approx(1.5, abs=1e-9)


# ---------------------------------------------------------------------------
# v4.1.0 audit S6: the fit's own centroid precision must reach the
# calibration, and be visible while assigning energies.
# ---------------------------------------------------------------------------


def test_fitted_peak_choices_carry_the_centroid_uncertainty(qapp, tmp_path):
    main_window, active = _window_with_two_fits(tmp_path)
    choices = main_window.fitted_peak_choices()
    # Widened by the calibration-workflow task to also carry FWHM and net
    # area (restore-matching and the CalEnEff export); the centroid
    # uncertainty this test covers is still the third element.
    assert all(len(choice) == 6 for choice in choices)
    for _label, _channel, error, _fwhm, _area, _area_err in choices:
        assert error is not None
        assert error > 0.0


def test_the_dialog_shows_and_uses_the_uncertainties(qapp):
    """Weighted against unweighted on the same three points, one of which
    is displaced and carries an uncertainty that says so."""
    peaks = [("a", 100.0, 0.05), ("b", 300.0, 8.0), ("c", 500.0, 0.05)]
    dialog = EnergyAssignDialog(None, peaks)

    # The uncertainty is on screen, not merely used behind the scenes.
    assert dialog.table.item(1, 2).text() == "8.000"

    for row, energy in enumerate(("60", "185", "260")):  # 185 should be 160
        dialog.table.item(row, EnergyAssignDialog.ENERGY_COLUMN).setText(energy)
    dialog._on_accept()

    weighted = dialog.result_calibration
    assert weighted is not None
    # The badly-known middle point barely moves the line, so the slope
    # stays near the 0.5 the two precise points imply.
    assert weighted.b == pytest.approx(0.5, abs=0.02)


def test_a_peak_without_a_usable_uncertainty_still_calibrates(qapp):
    """A fixed position reports 0.0 and an undetermined one NaN. Neither
    may break the dialog; both fall back to an unweighted fit."""
    for unusable in (0.0, float("nan"), None):
        dialog = EnergyAssignDialog(
            None, [("a", 100.0, 0.05), ("b", 300.0, unusable), ("c", 500.0, 0.05)]
        )
        assert dialog.table.item(1, 2).text() == "\u2014"
        for row, energy in enumerate(("60", "160", "260")):
            dialog.table.item(row, EnergyAssignDialog.ENERGY_COLUMN).setText(energy)
        dialog._on_accept()
        assert dialog.result_calibration is not None
        assert dialog.result_calibration.b == pytest.approx(0.5, abs=1e-6)


def test_two_tuple_choices_are_still_accepted(qapp):
    """The uncertainty is optional information about a peak, so a caller
    with none should not have to invent one."""
    dialog = EnergyAssignDialog(None, [("a", 100.0), ("b", 500.0)])
    assert dialog.table.item(0, 2).text() == "\u2014"
    for row, energy in enumerate(("60", "260")):
        dialog.table.item(row, EnergyAssignDialog.ENERGY_COLUMN).setText(energy)
    dialog._on_accept()
    assert dialog.result_calibration is not None
    assert dialog.result_calibration.b == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# 6.1.1: the area uncertainty offered for the efficiency is widened where
# the peak fit is poor -- and only there, never in the fit itself.
# ---------------------------------------------------------------------------


def test_fitted_peak_choices_widen_the_area_error_of_a_poor_fit(qapp, tmp_path):
    main_window, active = _window_with_two_fits(tmp_path)
    poor, good = active.fits
    poor.reduced_chi2, good.reduced_chi2 = 4.0, 0.5
    own = (poor.peaks[0].area_err, good.peaks[0].area_err)

    choices = main_window.fitted_peak_choices()
    assert choices[0][5] == pytest.approx(2.0 * own[0])
    assert choices[1][5] == pytest.approx(own[1]), "a good fit's error was narrowed"
    # The fit itself -- what Fit Results shows -- is untouched.
    assert (poor.peaks[0].area_err, good.peaks[0].area_err) == own


# ---------------------------------------------------------------------------
# 6.1.1: a peak that holds two lines of the loaded source gives the line it
# is named for only that line's share -- by hand exactly as automatically.
# ---------------------------------------------------------------------------


def _blend_dialog(tmp_path, load_source=True):
    """Three peaks, energy == channel; the middle one also holds a line at
    201 keV that nobody assigns, 0.2 of the peak's width away."""
    sou = tmp_path / "blend.sou"
    sou.write_text(
        "".join(f"{e:12.4f}  0.0100  {i:8.1f}  {di:6.1f}\n" for e, i, di in (
            (100.0, 1000.0, 10.0), (200.0, 1000.0, 10.0),
            (201.0, 300.0, 30.0), (300.0, 1000.0, 10.0))),
        encoding="utf-8")
    peaks = [("a", 100.0, 0.05, 5.0, 1000.0, 30.0),
             ("b", 200.0, 0.05, 5.0, 1300.0, 40.0),
             ("c", 300.0, 0.05, 5.0, 1000.0, 30.0)]
    dialog = EnergyAssignDialog(None, peaks)
    if load_source:
        dialog.load_source(str(sou))
    for row, energy in enumerate(("100", "200", "300")):
        dialog.table.item(row, EnergyAssignDialog.ENERGY_COLUMN).setText(energy)
    return dialog


def test_a_peak_holding_an_unassigned_line_gives_only_its_share(qapp, tmp_path):
    points = _blend_dialog(tmp_path).export_points()
    assert [p[4] for p in points] == [100.0, 200.0, 300.0]
    share = 1000.0 / 1300.0
    assert points[1][2] == pytest.approx(1300.0 * share)
    assert points[1][3] == pytest.approx(
        math.hypot(40.0 * share, 1300.0 * share * 30.0 / 1300.0))
    # Peaks holding one line are untouched.
    assert (points[0][2], points[0][3]) == (1000.0, 30.0)
    assert (points[2][2], points[2][3]) == (1000.0, 30.0)


def test_without_a_source_the_peak_is_passed_through_whole(qapp, tmp_path):
    """CONTROL: the same peaks and energies with no source loaded -- the old
    behaviour, and the number the test above must differ from."""
    points = _blend_dialog(tmp_path, load_source=False).export_points()
    assert points[1][2] == 1300.0
