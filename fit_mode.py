import math
import os
import sys
import time
from collections import namedtuple
from datetime import datetime

import numpy as np
from PySide6.QtCore import QEvent, QObject, Qt
from PySide6.QtGui import QAction, QColor
from PySide6.QtWidgets import (
    QCheckBox, QDockWidget, QFileDialog, QHeaderView, QMenu, QTableWidget,
    QTableWidgetItem, QToolBar, QVBoxLayout, QWidget,
)

import fit_export
from calibration import CalibrationError
from channel_axis import (
    as_calibration, axis_of, compose, result_in_channels, to_channel, to_index, width_to_channel,
)
from peak_fit import (
    FWHM_FACTOR, FitError, IntegrationResult, channel_indices, compute_background, fit_peaks,
    measured_channels,
    fit_result_values_by_name, hypermet_left_tail, hypermet_step, integrate_region,
    integration_background,
    parameter_names,
)
from spectrum import active_spectrum
from theme import NEUTRAL_LINE_COLOR, fit_drawing_colors
from value_format import compact, compact_capped

BG_REGION_CAP = 2

BG_REGION_COLOR = "tab:green"
BG_REGION_ALPHA = 0.3
FIT_REGION_COLOR = "tab:blue"
FIT_REGION_ALPHA = 0.2
#: Stored alignment regions (Operations > Add Alignment Region).
ALIGN_REGION_COLOR = "tab:orange"
ALIGN_REGION_ALPHA = 0.25


class FitModeState:
    """Tracks in-progress background/fit-region/peak marks made via
    independent b/r/p click actions -- order-free, no Qt/matplotlib
    dependency. Each of add_bg_click/add_fit_click counts its own
    pending point independently, so interleaving a different key's
    clicks never disturbs an in-progress pair."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.bg_regions = []
        self.pending_bg_click = None
        self.fit_region = None
        self.pending_fit_click = None
        self.peak_positions = []
        self.show_background_preview = False

    def add_bg_click(self, x):
        """Returns the completed (lo, hi) region if this click
        completed a pair, else None (this click becomes the pending
        first point). A 3rd completed pair evicts the oldest region.
        Also clears a stale background-preview flag if one was
        showing, since it's now computed from since-changed regions."""
        if self.pending_bg_click is None:
            self.pending_bg_click = x
            return None
        region = (min(self.pending_bg_click, x), max(self.pending_bg_click, x))
        self.pending_bg_click = None
        self.bg_regions.append(region)
        if len(self.bg_regions) > BG_REGION_CAP:
            self.bg_regions.pop(0)
        self.show_background_preview = False
        return region

    def add_fit_click(self, x):
        """Returns the completed (lo, hi) region if this click
        completed a pair, else None. A newly completed pair always
        replaces any existing fit region and drops any already-marked
        peak position that falls outside the new region -- marks persist
        across a committed fit (so re-fitting or tweaking the same
        region doesn't require re-marking peaks), but a peak position
        left over from a now-abandoned region is stale, not intentional,
        and silently breaks the next fit_peaks() call (an out-of-region
        initial guess) if carried along uncleaned."""
        if self.pending_fit_click is None:
            self.pending_fit_click = x
            return None
        region = (min(self.pending_fit_click, x), max(self.pending_fit_click, x))
        self.pending_fit_click = None
        self.fit_region = region
        lo, hi = region
        self.peak_positions = [p for p in self.peak_positions if lo <= p <= hi]
        return region

    def toggle_peak(self, x, proximity):
        """Adds a peak at x, or removes an existing one within
        `proximity` of x. Returns ("added", x), ("removed", old_x), or
        None if there's no fit region yet or x falls outside it."""
        if self.fit_region is None:
            return None
        lo, hi = self.fit_region
        if not (lo <= x <= hi):
            return None
        for i, pos in enumerate(self.peak_positions):
            if abs(pos - x) <= proximity:
                del self.peak_positions[i]
                return ("removed", pos)
        self.peak_positions.append(x)
        return ("added", x)

    def ready_to_fit(self):
        return self.fit_blocked_reason() is None

    def ready_to_integrate(self):
        return self.integrate_blocked_reason() is None

    def preview_is_for_integration(self):
        """Whether the Ctrl+B preview should show Integration's background
        line rather than the fit's: a fit region is marked but no peaks,
        so Ctrl+I can run and Ctrl+F cannot. With peaks marked, or before
        any fit region, the preview stays the fit path's two-point line."""
        return self.fit_region is not None and not self.peak_positions

    def fit_blocked_reason(self):
        """Human-readable explanation of what's still missing before
        ready_to_fit() would return True, or None if it's already
        ready. Checked in the order a user would naturally complete
        marks in -- toggle_peak() itself refuses to add a peak before
        fit_region exists, so checking fit_region first always points
        at genuinely the next missing thing, never a redundant one.
        Returns None under exactly the condition ready_to_fit()
        returns True (the same three checks, so a caller that already
        confirmed ready_to_fit() is False can call this directly with
        no further guard)."""
        if self.fit_region is None:
            return "Mark the fit region (hold R and click twice) before fitting"
        if len(self.bg_regions) != BG_REGION_CAP:
            return "Mark two background regions (hold B and click twice per region) before fitting"
        if len(self.peak_positions) == 0:
            return "Mark at least one peak (hold P and click) before fitting"
        return None

    def integrate_blocked_reason(self):
        """Same as fit_blocked_reason(), but for ready_to_integrate()
        -- Integration accepts zero or two background regions, never
        exactly one."""
        if self.fit_region is None:
            return "Mark the fit region (hold R and click twice) before integrating"
        if len(self.bg_regions) not in (0, BG_REGION_CAP):
            return "Mark zero or two background regions (not one) before integrating"
        return None

    def background_blocked_reason(self):
        """Same shape as fit_blocked_reason()/integrate_blocked_reason()
        -- the background preview needs only the two background
        regions, independent of fit_region or peaks."""
        if len(self.bg_regions) != BG_REGION_CAP:
            return "Mark two background regions (hold B and click twice per region) before previewing the background"
        return None

    def ready_to_preview_background(self):
        return self.background_blocked_reason() is None

    def ordered_bg_regions(self):
        """Returns (left, right) background regions ordered by mean
        x-coordinate, regardless of which was marked first. Returns
        (None, None) when no background regions are marked -- a valid,
        deliberate state now that Integration allows a zero-background
        run. Only meaningful when len(bg_regions) is 0 or BG_REGION_CAP;
        any other count (e.g. exactly 1) is not a state
        ready_to_integrate() would ever let a caller reach."""
        if not self.bg_regions:
            return (None, None)
        a, b = self.bg_regions
        a_mid = (a[0] + a[1]) / 2
        b_mid = (b[0] + b[1]) / 2
        return (a, b) if a_mid <= b_mid else (b, a)


PEAK_CLICK_PIXEL_PROXIMITY = 8

_KEY_TO_MARK_TYPE = {
    Qt.Key.Key_B: "b",
    Qt.Key.Key_R: "r",
    Qt.Key.Key_P: "p",
}

# Windows "Scan Code Set 1" values for the physical B/R/P key positions.
# A scan code identifies which physical key was pressed, assigned by the
# keyboard hardware before any software layout translation -- unlike
# QKeyEvent.key(), which some non-Latin Windows input languages (e.g.
# Bulgarian) remap away from Qt.Key.Key_B/R/P entirely for those keys,
# breaking b/r/p marking outright for anyone using that layout even
# though their physical keyboard still has "B"/"R"/"P" printed on it.
# Used only as a fallback when the primary Qt.Key lookup misses.
_WINDOWS_SCAN_CODE_TO_MARK_TYPE = {
    0x30: "b",
    0x13: "r",
    0x19: "p",
}

_MARK_TYPE_LABEL = {
    "b": "background region",
    "r": "fit region",
    "p": "peak",
}


def is_bare_key_event(event):
    """True when this key event carries no Ctrl/Alt/Meta modifier.

    Marking keys are BARE keypresses -- hold B and click. Without this
    check a shortcut that happens to share the letter also arms marking,
    because the filter only ever looked at which key came through. Three
    were live before Go To existed: Ctrl+B (Preview Background Fit) armed
    background marking, Ctrl+R (Rebin) armed the fit region, and the matrix
    panel's Ctrl+C (Clear) armed cut marking. Ctrl+G for Go To would have
    been a fourth.

    It matters more than a stray armed flag suggests, because the release
    that would disarm it may never arrive: the shortcut usually opens a
    dialog, which takes focus, so the canvas sees the press and never the
    KeyRelease. The mark type stays armed and the next ordinary click on
    the plot silently places a mark the user did not ask for.

    Shift is deliberately NOT excluded -- it does not change which letter
    was pressed, and no shortcut here is Shift-plus-letter alone.
    """
    blocking = (
        Qt.KeyboardModifier.ControlModifier
        | Qt.KeyboardModifier.AltModifier
        | Qt.KeyboardModifier.MetaModifier
    )
    return not (event.modifiers() & blocking)


def _mark_type_for_key_event(event):
    """Resolves a key event to "b"/"r"/"p" (or None), preferring the
    normal Qt.Key lookup and falling back to a Windows-only physical
    scan-code match when the active keyboard layout has remapped the
    key away from what Qt expects (see _WINDOWS_SCAN_CODE_TO_MARK_TYPE)."""
    mark_type = _KEY_TO_MARK_TYPE.get(event.key())
    if mark_type is not None:
        return mark_type
    if sys.platform.startswith("win"):
        return _WINDOWS_SCAN_CODE_TO_MARK_TYPE.get(event.nativeScanCode())
    return None


def _show_exactly(item, value):
    """Write `value` in a Value cell to six digits, and keep it whole beside
    the text, for _read_panel_values."""
    text = f"{value:.6g}"
    item.setText(text)
    item.setData(Qt.ItemDataRole.UserRole, (text, float(value)))


def _fit_region_line(main_window, result):
    """The fit region in detector channels, like the row it belongs to."""
    axis = _active_axis(main_window)
    lo, hi = (float(to_channel(axis, edge)) for edge in result.fit_region)
    return f"fit region: [{lo:.1f}, {hi:.1f}]"


def _parameter_label(name, calibrated=False):
    """Human-readable row label for a canonical parameter name from
    peak_fit.parameter_names() -- e.g. "amp_0" -> "Peak 1 amplitude".
    Sigma-family names are labeled as FWHM: the panel displays and
    accepts FWHM, converting to/from the fitting engine's internal
    sigma at the UI boundary (see _display_value/_panel_value_to_internal
    below) -- peak_fit.py's own parameter naming and optimizer are
    untouched. `calibrated=True` appends " (keV)" to position/FWHM
    labels -- the only rows whose displayed/accepted unit changes when
    calibration is active; amplitude and the tail parameters have no
    energy-axis equivalent and are never converted."""
    if name == "sigma":
        return "Shared FWHM (keV)" if calibrated else "Shared FWHM"
    if name == "tail_fraction":
        return "Tail fraction (r)"
    if name == "tail_beta":
        return "Tail beta (β)"
    if name == "step_fraction":
        # Named before the rsplit below, which would otherwise try
        # int("fraction") and raise on the way to building a panel row.
        return "Step (fraction of height)"
    if name == "bg_c0":
        # Named for what it is to a user -- the height of the background
        # line -- rather than for the centred coefficient it is internally.
        # No " (keV)" suffix: this is a count level, not a position.
        return "Background level"
    if name == "bg_c1":
        return "Background slope"
    prefix, index = name.rsplit("_", 1)
    peak_num = int(index) + 1
    kind = {"amp": "amplitude", "pos": "position", "sigma": "FWHM"}[prefix]
    suffix = " (keV)" if calibrated and prefix in ("pos", "sigma") else ""
    return f"Peak {peak_num} {kind}{suffix}"


# The per-spectrum drawing state draw_committed_fits() computes once and
# its three _draw_* helpers all read. A named tuple rather than five
# positional arguments threaded through each helper: these five always
# travel together, and naming them at the call site is what keeps the
# split readable.
_FitDrawContext = namedtuple(
    "_FitDrawContext", "axes label_transform fit_color bg_line_color to_display axis"
)


def _err_text(err, spec=".2f"):
    """An uncertainty, or "n/a" when the fit could not determine it.

    peak_fit reports NaN for a parameter this data does not constrain
    (most often the tail pair once tail_fraction reaches ~0) instead of
    discarding the whole fit over it, so every place an uncertainty is
    displayed has to say so in words. Formatting NaN with "%.2f" would
    print a bare "nan", which reads like a number that went wrong rather
    than a quantity that was never available."""
    if not math.isfinite(err):
        return "n/a"
    return format(err, spec)


def _active_axis(main_window):
    """The active spectrum's ChannelAxis. getattr so a bare test double
    standing in for the window is treated as one bin per channel."""
    fn = getattr(main_window, "_active_axis", None)
    return fn() if fn is not None else None


def _energy_calibration_in_bins(main_window):
    """The active energy calibration as a function of the active
    spectrum's BIN (composed with its channel axis), or None."""
    if not main_window._calibration_active or main_window._calibration is None:
        return None
    return compose(main_window._calibration, _active_axis(main_window))


def _display_units_calibration(main_window):
    """Bin -> the unit on display: keV when calibrated, otherwise the
    detector channel (None when that is the bin itself)."""
    energy = _energy_calibration_in_bins(main_window)
    if energy is not None:
        return energy
    return as_calibration(_active_axis(main_window))


def _bins_to_channels(main_window, value, err, is_width):
    """A bin-space value and its error as detector channels."""
    axis = _active_axis(main_window)
    shown = width_to_channel(axis, value) if is_width else to_channel(axis, value)
    return shown, width_to_channel(axis, err)


def _to_energy(main_window, channel_value, channel_err, is_width, reference_position=None):
    """(energy, energy_err) in keV, or None when no calibration is
    active -- in which case the caller keeps its channel-space values.

    This is the conversion _dual_unit_value and _unit_switched_value
    share; only their output SHAPE differs (the spec deliberately wants
    "ch (keV)" in the roomy Integration tooltip and a bare unit-switched
    number in the narrow results-table column), never the arithmetic.
    Keeping the math in one place matters more than usual here because
    it is a scientific claim, not formatting: a width (`is_width=True`)
    scales by the calibration's local derivative evaluated at
    `reference_position` -- the peak's own position, NOT the width's
    numeric value, which has no location on the calibration curve --
    while a position converts through the full calibration including
    the offset. Uncertainty is first-order propagation through that
    same local derivative: exact for a linear calibration, a good
    approximation for a quadratic one at realistic peak-width
    uncertainties -- plus, for a position only, the calibration's own
    uncertainty (Calibration.energy_error). Previously duplicated verbatim in both formatters,
    so any correction would have had to be made twice.
    """
    cal = _energy_calibration_in_bins(main_window)
    if cal is None:
        return None
    if is_width:
        slope = abs(cal.derivative(reference_position))
        return slope * channel_value, slope * channel_err
    # A position's error also carries the calibration's own uncertainty,
    # v^T C v (v7.3.0 audit, S4). The covariance describes the CHANNEL-space
    # fit -- compose() does not carry it into bins -- so the whole error is
    # taken from the channel calibration at the detector channel: the same
    # energy, and the same centroid term, since dE/dbin * err_bin equals
    # dE/dch * err_ch. Without a covariance this is the centroid term alone.
    channel, channel_error = _bins_to_channels(main_window, channel_value, channel_err, False)
    return (cal.apply(channel_value),
            main_window._calibration.energy_error(channel, channel_error))


def _dual_unit_value(main_window, channel_value, channel_err, is_width, reference_position=None):
    """Formats a channel-space value+error as "X.XX ± Y.YY ch (E.EE ±
    F.FF keV)" when calibration is active, or plain "X.XX ± Y.YY"
    otherwise. `is_width=False` (a position, e.g. peak centroid)
    converts through the full calibration (cal.apply, including the
    offset `a`), with its own local derivative used for error
    propagation. `is_width=True` (e.g. FWHM) scales by the calibration's
    local derivative evaluated at `reference_position` -- the peak's own
    position, NOT the width's numeric value, which has no location on
    the calibration curve of its own; required when is_width is True.
    keV uncertainty is first-order error propagation through the
    calibration's local derivative in both cases, plus the calibration's
    own uncertainty for a position (see _to_energy) -- exact for linear
    calibration, a good approximation for quadratic given realistic
    peak-width uncertainties are small relative to the calibration's
    curvature scale."""
    converted = _to_energy(main_window, channel_value, channel_err, is_width, reference_position)
    # The arguments are BINS; what is shown as "ch" is the detector channel.
    shown, shown_err = _bins_to_channels(main_window, channel_value, channel_err, is_width)
    if converted is None:
        return f"{shown:.2f} ± {_err_text(shown_err)}"
    energy, energy_err = converted
    return (f"{shown:.2f} ± {_err_text(shown_err)} ch "
            f"({energy:.2f} ± {_err_text(energy_err)} keV)")


def _unit_switched_value(main_window, channel_value, channel_err, is_width, reference_position=None):
    """Formats a channel-space value+error in compact notation (e.g.
    "352.7217(14)"), in keV when calibration is active or channels
    otherwise. Unlike _dual_unit_value (used for the Integration
    tooltip's supplementary detail, where there's room for both
    units), the Fit Results table's columns are too narrow for a
    combined "ch (keV)" string -- the caller is responsible for
    indicating the active unit via the column header instead of
    repeating it in every cell.
    `is_width`/`reference_position` mean the same as in
    _dual_unit_value -- a width converts via the calibration's local
    derivative evaluated at reference_position, never at the width's
    own value."""
    converted = _to_energy(main_window, channel_value, channel_err, is_width, reference_position)
    if converted is None:
        return compact_capped(
            *_bins_to_channels(main_window, channel_value, channel_err, is_width))
    value, err = converted
    return compact_capped(value, err)


def _integration_tooltip(main_window, result):
    """Full gross/background/net breakdown for an IntegrationResult's Fit
    Results row tooltip -- mirrors the level of detail the existing
    left-tail-info tooltip gives for a Gaussian fit. Centroid/FWHM show
    dual units when calibration is active; area has no energy-axis
    equivalent and stays channel-only, matching the results table. With
    no background marked, gross/background/net collapse to one number
    each (net == gross exactly), so a single unlabeled line is shown
    instead of a three-way breakdown -- reading from gross_* directly
    rather than relying on that equality, matching TV's own choice to
    report the total/gross row in this case."""
    if not result.has_background:
        return (
            f"Area={result.gross_area:.1f}±{_err_text(result.gross_area_err, '.1f')}, "
            f"centroid={_dual_unit_value(main_window, result.gross_centroid, result.gross_centroid_err, is_width=False)}, "
            f"FWHM={_dual_unit_value(main_window, result.gross_fwhm, result.gross_fwhm_err, is_width=True, reference_position=result.gross_centroid)}, "
            f"skewness={result.gross_skewness:.3g}±{_err_text(result.gross_skewness_err, '.3g')}"
        )
    lines = []
    for label, prefix in (("Gross", "gross"), ("Background", "background"), ("Net", "net")):
        area = getattr(result, f"{prefix}_area")
        area_err = getattr(result, f"{prefix}_area_err")
        centroid = getattr(result, f"{prefix}_centroid")
        centroid_err = getattr(result, f"{prefix}_centroid_err")
        fwhm = getattr(result, f"{prefix}_fwhm")
        fwhm_err = getattr(result, f"{prefix}_fwhm_err")
        skewness = getattr(result, f"{prefix}_skewness")
        skewness_err = getattr(result, f"{prefix}_skewness_err")
        lines.append(
            f"{label}: area={area:.1f}±{_err_text(area_err, '.1f')}, "
            f"centroid={_dual_unit_value(main_window, centroid, centroid_err, is_width=False)}, "
            f"FWHM={_dual_unit_value(main_window, fwhm, fwhm_err, is_width=True, reference_position=centroid)}, "
            f"skewness={skewness:.3g}±{_err_text(skewness_err, '.3g')}"
        )
    return "\n".join(lines)


def _weighting_tooltip_line(result):
    """The Fit Results tooltip's line about how the fit was weighted, or
    None for TV's default counts weighting (said nothing about before
    7.1.0, and still the default, so it adds no line)."""
    weighting = getattr(result, "weighting", "counts")
    if weighting == "model":
        return "model weights (errors from the fitted curve, iterated)"
    if getattr(result, "model_weights", False) and weighting == "variance":
        return "model weights not applied: the spectrum's propagated errors were used"
    return None


#: Fit Results / export wording for S2's flag (audit 7.3.0).
ITERATION_LIMIT_WARNING = (
    "WARNING: stopped at the iteration limit (restarted once, then stopped "
    "again with chi^2 still falling) -- the values may not be at the minimum"
)


def _iteration_limit_tooltip_line(result):
    """The Fit Results tooltip's warning when the solver's restart ended at
    the iteration cap too (S2, audit 7.3.0), or None. getattr: a restored
    or hand-built result predates the flag."""
    if getattr(result, "stopped_at_iteration_limit", False):
        return ITERATION_LIMIT_WARNING
    return None


def _export_writer_for(path, chosen_filter):
    """Which writer an Export should use.

    The file's own EXTENSION decides, and the chosen filter only breaks a
    tie when the name has no recognised one -- the same rule
    _open_save_spectrum_dialog already applies to spectra, so a user who
    types "results.csv" while the Text filter happens to be selected gets
    the CSV they asked for rather than a text file wearing a .csv name.
    """
    lower = path.lower()
    if lower.endswith(".csv"):
        return fit_export.write_csv
    if lower.endswith(".tex"):
        return fit_export.write_latex
    if lower.endswith(".txt"):
        return fit_export.write_text_report
    if chosen_filter.startswith("CSV"):
        return fit_export.write_csv
    if chosen_filter.startswith("LaTeX"):
        return fit_export.write_latex
    return fit_export.write_text_report


def _peak_component(x_dense, peak, result):
    """One peak's own shape (Gaussian or hypermet-tail, matching
    result.tail_fraction, plus the step when the fit carried one),
    evaluated over x_dense -- shared by the total-curve accumulation and
    the per-peak decomposition overlay in draw_committed_fits, so the two
    can never silently diverge.

    The step is drawn with the peak even though it is background in the
    area sense: it was fitted as part of this peak's shape and scales
    with this peak's amplitude, so a curve without it would not lie on
    the data the fit was judged against."""
    if result.tail_fraction is not None:
        component = peak.amplitude * hypermet_left_tail(
            x_dense, peak.position, peak.sigma, result.tail_fraction, result.tail_beta,
        )
    else:
        component = peak.amplitude * np.exp(
            -((x_dense - peak.position) ** 2) / (2 * peak.sigma ** 2))
    if result.step_fraction is not None:
        component = component + peak.amplitude * hypermet_step(
            x_dense, peak.position, peak.sigma, result.step_fraction)
    return component


def _is_sigma_name(name):
    return name == "sigma" or name.startswith("sigma_")


def _panel_reference_position(name, values_by_name):
    """The peak position (channel-space) a sigma/FWHM row's keV
    conversion should be evaluated at -- that same peak's own "pos_i"
    entry, or "pos_0" for the single shared "sigma" row used when
    widths are linked (a shared width has no one position of its own
    to anchor to). None if the needed position isn't in values_by_name."""
    reference_name = "pos_0" if name == "sigma" else f"pos_{name.split('_', 1)[1]}"
    return values_by_name.get(reference_name)


def _display_value(main_window, name, value, values_by_name):
    """Converts a canonical parameter's internal (always channel-space)
    value to what the Fit Parameters panel displays. Sigma-family
    values are shown as FWHM (fwhm = sigma * FWHM_FACTOR) regardless of
    calibration. When calibration is active, position and FWHM values
    are further converted to keV -- a FWHM row's derivative reference
    point is the corresponding peak's own position (never the FWHM's
    own value, and never a different peak's position -- see
    _panel_reference_position). Amplitude and the tail parameters have
    no energy-axis equivalent and are returned unconverted regardless
    of calibration state."""
    if name == "tail_beta":
        # A length along x, never converted to keV (it never was), but
        # shown in detector channels like every other channel quantity.
        return width_to_channel(_active_axis(main_window), value)
    if name == "bg_c1":
        # Counts per bin per BIN -> per detector channel.
        axis = _active_axis(main_window)
        return value if axis is None else value / axis.width
    fwhm_value = value * FWHM_FACTOR if _is_sigma_name(name) else value
    # keV when calibrated, detector channels otherwise -- either way a
    # function of the bin; None only when bins ARE the numbers shown.
    cal = _display_units_calibration(main_window)
    if cal is None:
        return fwhm_value
    if name.startswith("pos_"):
        return cal.apply(fwhm_value)
    if _is_sigma_name(name):
        reference_position = _panel_reference_position(name, values_by_name)
        if reference_position is None:
            return fwhm_value
        return abs(cal.derivative(reference_position)) * fwhm_value
    return fwhm_value


def _panel_value_to_internal(main_window, name, value, values_by_name):
    """Inverse of _display_value -- converts a value read back from the
    panel (in whichever unit is currently displayed: keV if calibration
    is active, channels/FWHM otherwise) to the sigma-space channel
    value fit_peaks() expects. Uses the same reference-position lookup
    as _display_value for FWHM rows, from values_by_name (the panel's
    last-known channel-space values from the last fit or refresh, not
    a freshly re-parsed position cell -- editing a peak's position and
    its own FWHM in keV in the same batch before re-fitting uses the
    pre-edit position as the reference; a narrow, accepted
    simplification, not a general live-recompute)."""
    if name == "tail_beta":
        axis = _active_axis(main_window)
        return value if axis is None else value / axis.width
    if name == "bg_c1":
        return width_to_channel(_active_axis(main_window), value)
    fwhm_value = value
    cal = _display_units_calibration(main_window)
    if cal is not None:
        if name.startswith("pos_"):
            fwhm_value = cal.invert(value)
        elif _is_sigma_name(name):
            reference_position = _panel_reference_position(name, values_by_name)
            if reference_position is not None:
                slope = abs(cal.derivative(reference_position))
                if slope != 0:
                    fwhm_value = value / slope
    return fwhm_value / FWHM_FACTOR if _is_sigma_name(name) else fwhm_value


class HeldKeyFilter(QObject):
    """A marking key held down on a plot canvas: hold the key, then click
    or drag. One rule for every canvas that marks this way -- fit mode's
    B/R/P, the matrix panel's C/G and the time-window dialog's P/R:

    - a bare press (see is_bare_key_event) of a key that
      resolve_held_key() recognises arms it; auto-repeat is ignored;
    - only releasing THAT key disarms it, so letting go of an unrelated
      key while the marking key is still down keeps it armed.

    The armed value is `_held_key` (also readable as `held`). Subclasses
    override resolve_held_key and may override held_key_pressed and
    held_key_released. A Qt event filter is used rather than matplotlib's
    MouseEvent.key, which is unreliable when the canvas lacked focus when
    the key went down; entering the figure gives the canvas focus."""

    def __init__(self, canvas, parent=None):
        super().__init__(parent)
        self._held_key = None
        self._held_key_canvas = canvas
        canvas.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        canvas.installEventFilter(self)
        canvas.mpl_connect("figure_enter_event", lambda _event: canvas.setFocus())

    @property
    def held(self):
        return self._held_key

    @held.setter
    def held(self, value):
        self._held_key = value

    def resolve_held_key(self, event):
        """The marking value this key event stands for, or None."""
        return None

    def held_key_pressed(self, key):
        pass

    def held_key_released(self, key):
        pass

    def eventFilter(self, obj, event):
        if obj is self._held_key_canvas:
            if (event.type() == QEvent.Type.KeyPress and not event.isAutoRepeat()
                    and is_bare_key_event(event)):
                key = self.resolve_held_key(event)
                if key is not None:
                    self._held_key = key
                    self.held_key_pressed(key)
            elif event.type() == QEvent.Type.KeyRelease and not event.isAutoRepeat():
                key = self.resolve_held_key(event)
                if key is not None and self._held_key == key:
                    self._held_key = None
                    self.held_key_released(key)
        return False


class FitModeController(HeldKeyFilter):
    """Qt/matplotlib-facing wrapper around FitModeState: tracks which of
    b/r/p is currently held via a Qt event filter on the canvas (not
    matplotlib's own MouseEvent.key, which is documented as unreliable
    if the canvas lacked focus when the key was pressed), owns the
    in-progress marking artists, draws committed fits, and drives
    fit_peaks() when the user clicks "Fit". There is no exclusive
    "fit mode" -- marking is always available alongside normal
    pan/zoom, since b/r/p+click never collides with a plain click-drag."""

    def __init__(self, main_window):
        super().__init__(main_window.canvas)
        self.main_window = main_window
        self.state = FitModeState()
        self._progress_artists = []
        self._status_message_until = 0.0
        self._parameter_names_shown = []
        self._parameters_panel_values_shown = {}
        self._parameters_panel_calibrated = False
        self._parameters_panel_scale = None
        # (positions, width ties, context flags) of a double-clicked fit.
        self._restored_fit = None
        # (marks, spectrum, result) of the last commit.
        self._committed = None
        self._results_row_fit_index = []

    def resolve_held_key(self, event):
        return _mark_type_for_key_event(event)

    def held_key_pressed(self, key):
        self._show_status_message(
            f"Marking {_MARK_TYPE_LABEL[key]}: click to place", 60000
        )

    def held_key_released(self, key):
        # The "Marking ...: click to place" hint above is shown with a 60s
        # duration so it survives however long the key is held -- but that
        # also means the mouse-hover readout stays suppressed for up to 60s
        # after release unless we explicitly end the suppression window here.
        self._status_message_until = 0.0

    def _show_status_message(self, message, duration_ms):
        self.main_window.statusBar().showMessage(message, duration_ms)
        self._status_message_until = time.monotonic() + duration_ms / 1000.0

    def clear(self):
        self.reset_marks()
        # EVERY spectrum, not just the active one. main_window._plot_data
        # draws committed fits for every visible spectrum, so hiding them on
        # the active one alone leaves the others' overlays on screen with no
        # control that can remove them.
        #
        # That is not a corner case: it happens the moment any operation
        # adds a NEW active spectrum while the original keeps its fits --
        # applying an efficiency correction, Add/Subtract Spectra, Activate
        # Cut. The user is then looking at fit curves belonging to a
        # spectrum that is no longer selected, and Clear appears to do
        # nothing because the spectrum it clears has no fits.
        for spectrum in self.main_window.spectra:
            for result in getattr(spectrum, "fits", ()):
                result.visible = False
        # Go To's mark is a mark on the plot, so the one control that clears
        # marks clears it too. redraw=False: the replot below covers it.
        # getattr because `main_window` here is a duck-typed view -- the real
        # ones both carry GoToMixin, but test doubles need not.
        clear_goto = getattr(self.main_window, "clear_goto_marker", None)
        if clear_goto is not None:
            clear_goto(redraw=False)
        self.main_window._plot_data(preserve_view=True)

    def reset_marks(self):
        """Public entry point for resetting in-progress marking state
        (in-progress background/fit-region/peak clicks and their drawn
        artists) without touching committed fits or replotting -- used
        by clear() (Ctrl+C) and by Multiply/Rebin/Normalize
        (main_window.py) after they change a spectrum's data, per the
        design spec's "Fits/Marks Clearing Semantics"."""
        self._clear_progress()

    def _remove_progress_artists(self):
        """Detaches every in-progress marking artist and empties the
        list. Shared by _clear_progress() (which then also resets the
        marking state) and _redraw_progress() (which then rebuilds the
        artists from that same state) -- the two differ in what happens
        after the removal, never in the removal itself."""
        for artist in self._progress_artists:
            try:
                artist.remove()
            except NotImplementedError:
                # The artist may already have been invalidated by an
                # unrelated full-axes clear (main_window._plot_data(),
                # e.g. triggered by the results panel's context menu
                # while a fit was still being marked) -- matplotlib's
                # Axes.clear() sets an artist's _remove_method to None
                # for every child it had, making a later .remove() call
                # on that same (now-stale) reference raise this. Since
                # the artist is already gone from the axes either way,
                # there's nothing left to do for it here.
                pass
        self._progress_artists = []

    def _clear_progress(self):
        self._remove_progress_artists()
        self.state.reset()
        self.parameters_table.setRowCount(0)
        self._parameter_names_shown = []

    def draw_alignment_bands(self):
        """Draws each stored alignment region as a numbered band. Called
        by MainWindow._plot_data after it clears the axes, so the bands
        survive every redraw. The regions are in detector channels; they
        are carried into the active spectrum's bins, then to display."""
        mw = self.main_window
        regions = getattr(mw, "_alignment_regions", None)
        active = active_spectrum(mw.spectra)
        if not regions or active is None:
            return
        axis = axis_of(active)
        for n, region in enumerate(regions, start=1):
            lo = mw.channel_to_display(to_index(axis, region.lo))
            hi = mw.channel_to_display(to_index(axis, region.hi))
            mw.axes.axvspan(lo, hi, color=ALIGN_REGION_COLOR, alpha=ALIGN_REGION_ALPHA)
            mw.axes.text(0.5 * (lo + hi), 1.0, str(n), color=ALIGN_REGION_COLOR,
                         ha="center", va="top", fontweight="bold",
                         transform=mw.axes.get_xaxis_transform(), clip_on=True)

    def _redraw_progress(self):
        """Clears and fully rebuilds every in-progress marking artist
        from the current FitModeState fields. Trades a little redundant
        redraw work (never more than a handful of artists) for avoiding
        any incremental per-artist bookkeeping -- no risk of a stale
        artist left behind by an evicted background region or a
        removed peak. FitModeState itself always stays channel-based;
        to_display converts to keV for drawing only, when calibrated."""
        self._draw_progress()
        self.main_window.canvas.draw_idle()

    def _marks(self):
        """The in-progress marks as one comparable value."""
        s = self.state
        return (list(s.bg_regions), s.pending_bg_click, s.fit_region,
                s.pending_fit_click, list(s.peak_positions),
                bool(s.show_background_preview))

    def redraw_marks_after_replot(self):
        """_plot_data has cleared the axes: put the marks back on them
        (7.5.0). They were gone from the plot but still set, so Fit went on
        using marks nobody could see. Not when the committed result they
        made is drawn: it shows the same regions."""
        self._remove_progress_artists()
        active = active_spectrum(self.main_window.spectra)
        if active is None or not active.visible:
            return
        if self._committed is not None:
            marks, spectrum, result = self._committed
            if (marks == self._marks() and result.visible
                    and spectrum is active
                    and any(r is result for r in spectrum.fits)):
                return
        self._draw_progress(report=False)

    def _draw_progress(self, report=True):
        """The marks, without a repaint. `report=False` keeps a background
        preview that fails out of the status bar: during a replot that line
        belongs to whatever caused it."""
        self._remove_progress_artists()

        axes = self.main_window.axes
        state = self.state
        to_display = self.main_window.channel_to_display

        if state.pending_bg_click is not None:
            self._progress_artists.append(
                axes.axvline(
                    to_display(state.pending_bg_click), color="gray", linestyle="--", linewidth=1
                )
            )
        for lo, hi in state.bg_regions:
            self._progress_artists.append(
                axes.axvspan(
                    to_display(lo), to_display(hi), color=BG_REGION_COLOR, alpha=BG_REGION_ALPHA
                )
            )

        if state.pending_fit_click is not None:
            self._progress_artists.append(
                axes.axvline(
                    to_display(state.pending_fit_click), color="tab:blue", linestyle="--", linewidth=1
                )
            )
        if state.fit_region is not None:
            lo, hi = state.fit_region
            self._progress_artists.append(
                axes.axvspan(
                    to_display(lo), to_display(hi), color=FIT_REGION_COLOR, alpha=FIT_REGION_ALPHA
                )
            )

        for x in state.peak_positions:
            self._progress_artists.append(
                axes.axvline(to_display(x), color="red", linestyle=":", linewidth=1)
            )

        if state.show_background_preview and len(state.bg_regions) == BG_REGION_CAP:
            active = active_spectrum(self.main_window.spectra)
            if active is not None:
                left, right = state.ordered_bg_regions()
                x = channel_indices(len(active.data))
                try:
                    if state.preview_is_for_integration():
                        # Ctrl+I is what these marks are ready for, so show
                        # the line Integration will subtract: fitted through
                        # both regions (S6, audit 7.3.0), not the fit
                        # path's two-point line through their means.
                        slope, intercept = integration_background(
                            x, active.data, left, right,
                            variance=getattr(active, "variance", None),
                            variance_floor=getattr(active, "variance_floor", 1.0),
                        )
                    else:
                        # Without the channels an efficiency correction
                        # zeroed, as fit_peaks reads it.
                        measured_x, measured_y, _variance, _floor = measured_channels(
                            x, active.data, getattr(active, "variance", None),
                            getattr(active, "variance_floor", 1.0), (left, right))
                        slope, intercept = compute_background(
                            measured_x, measured_y, left, right)
                except FitError as exc:
                    state.show_background_preview = False
                    if report:
                        self._show_status_message(f"Background preview failed: {exc}", 5000)
                else:
                    bg_lo_x, bg_hi_x = left[0], right[1]
                    bg_lo_y = slope * bg_lo_x + intercept
                    bg_hi_y = slope * bg_hi_x + intercept
                    line = axes.plot(
                        [to_display(bg_lo_x), to_display(bg_hi_x)], [bg_lo_y, bg_hi_y],
                        color=NEUTRAL_LINE_COLOR, linestyle="--", linewidth=1.2,
                    )[0]
                    self._progress_artists.append(line)

    def _pixel_proximity_to_data(self, event):
        """Converts the fixed PEAK_CLICK_PIXEL_PROXIMITY pixel threshold
        into a data-coordinate distance at the current zoom level, so
        the "close enough to hit an existing peak" tolerance stays
        visually consistent regardless of zoom."""
        axes = self.main_window.axes
        inverse = axes.transData.inverted()
        x0 = inverse.transform((event.x, event.y))[0]
        x1 = inverse.transform((event.x + PEAK_CLICK_PIXEL_PROXIMITY, event.y))[0]
        return abs(x1 - x0)

    def _reset_parameters_panel(self):
        """Discards the Fit Parameters panel's rows. Called whenever the
        underlying region/peak marks change, since a row's Value cell is
        read as either a fixed value or an initial-guess override for
        the *next* fit_peaks() call (fixed_params_from_panel /
        initial_guess_overrides_from_panel) -- left in place across a
        change to the marks, it silently carries a stale value from a
        now-abandoned fit configuration into the next one. This was the
        concrete cause of a fit at a newly-marked region failing
        outright: a leftover position override from the previous fit
        placed the optimizer's starting point outside the new region.
        A no-op if the panel is already empty (the common case, since
        it's normally only populated after a fit succeeds)."""
        self.parameters_table.setRowCount(0)
        self._parameter_names_shown = []

    def on_click(self, event):
        if event.inaxes != self.main_window.axes or event.xdata is None:
            return
        if event.button != 1:
            return
        key = self._held_key
        channel_x = self.main_window.display_to_channel(event.xdata)
        if key == "b":
            self.state.add_bg_click(channel_x)
            self._redraw_progress()
        elif key == "r":
            completed = self.state.add_fit_click(channel_x)
            if completed is not None:
                self._reset_parameters_panel()
            self._redraw_progress()
        elif key == "p":
            proximity = self._pixel_proximity_to_data(event)
            # Convert the proximity *distance* to channel units by
            # inverting both endpoints and taking their difference,
            # rather than scaling by the calibration's derivative --
            # reuses the exact same, already-tested invert() with no
            # extra approximation math. Exact for a linear calibration;
            # for quadratic, this is a one-sided estimate (only the
            # rightward endpoint is inverted), so the resulting
            # hit-test tolerance is very slightly asymmetric -- fine
            # for a fuzzy "close enough" click radius.
            proximity_channels = abs(
                self.main_window.display_to_channel(event.xdata + proximity) - channel_x
            )
            result = self.state.toggle_peak(channel_x, proximity_channels)
            if result is None:
                self._show_status_message(
                    "Mark the fit region (hold R and click twice) before marking peaks", 3000
                )
                return
            self._reset_parameters_panel()
            self._redraw_progress()
        else:
            return
        self.main_window._update_fit_mode_availability()

    def _result_is_off_view(self, result, context, view_xlim):
        """True when nothing this result draws could land inside
        `view_xlim`, so building its artists would be wasted work.

        Spans the BACKGROUND regions as well as the fit region: the
        background line and its shading are drawn from the left region's
        start to the right region's end, well outside fit_region itself,
        and culling on fit_region alone would clip them at the edge of
        the view.

        Compared in display space, and both ends are normalised, because
        a negative-b calibration makes channel_to_display decreasing --
        the axis is then legitimately inverted and a raw lo/hi compare
        would be backwards.
        """
        if view_xlim is None:
            return False
        to_display = context.to_display
        lo, hi = result.fit_region
        if result.left_bg_region is not None:
            lo = min(lo, result.left_bg_region[0])
            hi = max(hi, result.right_bg_region[1])
        a, b = to_display(lo), to_display(hi)
        span_lo, span_hi = min(a, b), max(a, b)
        view_lo, view_hi = min(view_xlim), max(view_xlim)
        return span_hi < view_lo or span_lo > view_hi

    def draw_committed_fits(self, spectrum, view_xlim=None):
        """Draws every visible committed result for `spectrum`.

        `view_xlim` (display space) lets results that fall entirely
        outside the visible range be skipped. Building a result's artists
        costs ~5 ms -- region shading, the background line, a 200-point
        model curve, a per-peak decomposition curve each, and labels --
        and this runs on EVERY replot, so a spectrum carrying 100 fits
        spent over half a second redrawing them all whether or not they
        were on screen. Callers that do not know their final limits yet
        can omit it and everything is drawn, exactly as before.

        Split into three helpers below, which are called in exactly the
        order their artists must layer in -- matplotlib stacks artists
        in call order, so the region shading has to go down before the
        curves and labels drawn on top of it. Each result is either an
        Integration (annotation only) or a Fit (background line, total
        curve, per-peak decomposition, peak labels), never both.
        """
        context = self._fit_draw_context(spectrum)
        for result in spectrum.fits:
            if not result.visible:
                continue
            if self._result_is_off_view(result, context, view_xlim):
                continue
            self._draw_result_regions(result, context)
            if isinstance(result, IntegrationResult):
                self._draw_integration_annotation(result, context)
            else:
                self._draw_fit_curves(result, context)

    def _fit_draw_context(self, spectrum):
        """The per-spectrum drawing state every _draw_* helper needs.
        Built once per draw_committed_fits() call rather than per
        result: the theme colors and the transform are the same for
        every result belonging to one spectrum."""
        axes = self.main_window.axes
        theme = getattr(self.main_window, "_theme", "light")
        fit_color, bg_line_color = fit_drawing_colors(spectrum.color, theme)
        return _FitDrawContext(
            axes=axes,
            # x in data coordinates, y in axes-fraction -- keeps peak
            # labels pinned near the top of the visible plot regardless
            # of the current y-axis scale (linear or log) or zoom level.
            label_transform=axes.get_xaxis_transform(),
            fit_color=fit_color,
            bg_line_color=bg_line_color,
            # The fits are THIS spectrum's, in its bins, so they go
            # through its own channel axis -- not the active spectrum's,
            # which may be binned differently. getattr fallback for test
            # doubles that only implement channel_to_display.
            to_display=(
                (lambda bins: self.main_window.spectrum_to_display(spectrum, bins))
                if hasattr(self.main_window, "spectrum_to_display")
                else self.main_window.channel_to_display
            ),
            axis=axis_of(spectrum),
        )

    def _draw_result_regions(self, result, context):
        """Background-region and fit-region shading, common to both
        result kinds. Drawn first so everything else layers on top."""
        axes = context.axes
        to_display = context.to_display
        if result.left_bg_region is not None:
            left_lo, left_hi = result.left_bg_region
            axes.axvspan(
                to_display(left_lo), to_display(left_hi), color=BG_REGION_COLOR, alpha=BG_REGION_ALPHA
            )
            right_lo, right_hi = result.right_bg_region
            axes.axvspan(
                to_display(right_lo), to_display(right_hi), color=BG_REGION_COLOR, alpha=BG_REGION_ALPHA
            )
        fit_lo, fit_hi = result.fit_region
        axes.axvspan(
            to_display(fit_lo), to_display(fit_hi), color=FIT_REGION_COLOR, alpha=FIT_REGION_ALPHA
        )

    def _draw_integration_annotation(self, result, context):
        """An Integration result draws no model curve -- just its
        background level (when it has background regions) and a summary
        annotation, which reports gross or net quantities depending on
        whether a background was subtracted."""
        axes = context.axes
        to_display = context.to_display
        fit_color = context.fit_color
        bg_line_color = context.bg_line_color
        label_transform = context.label_transform
        if result.has_background:
            # The fitted background line through both regions (S6, audit
            # 7.3.0) -- sloped, not TV's flat pooled density.
            (bg_line_lo, bg_level_lo), (bg_line_hi, bg_level_hi) = (
                result.background_line_ends()
            )
            axes.plot(
                [to_display(bg_line_lo), to_display(bg_line_hi)],
                [bg_level_lo, bg_level_hi],
                color=bg_line_color, linestyle="--", linewidth=1,
            )
            # Centroid and FWHM in CHANNELS of the detector scale, like
            # every other channel number shown -- the result holds bins.
            axes.annotate(
                f"centroid={to_channel(context.axis, result.net_centroid):.1f}\n"
                f"FWHM={width_to_channel(context.axis, result.net_fwhm):.1f}\n"
                f"full={result.gross_area:.0f}\nnet={result.net_area:.0f}",
                xy=(to_display(result.net_centroid), 0.95),
                xycoords=label_transform,
                ha="center", va="top",
                fontsize=7, color=fit_color,
            )
        else:
            axes.annotate(
                f"centroid={to_channel(context.axis, result.gross_centroid):.1f}\n"
                f"FWHM={width_to_channel(context.axis, result.gross_fwhm):.1f}\n"
                f"area={result.gross_area:.0f}",
                xy=(to_display(result.gross_centroid), 0.95),
                xycoords=label_transform,
                ha="center", va="top",
                fontsize=7, color=fit_color,
            )

    def _draw_fit_curves(self, result, context):
        """A Fit result's own drawing: the fitted linear background, the
        total model curve, each peak's individual contribution, and the
        per-peak position labels -- in that order, which is also their
        layering order."""
        axes = context.axes
        to_display = context.to_display
        fit_color = context.fit_color
        label_transform = context.label_transform

        lo, hi = result.fit_region
        bg_line_lo, bg_line_hi = result.left_bg_region[0], result.right_bg_region[1]
        background_lo = result.background_slope * bg_line_lo + result.background_intercept
        background_hi = result.background_slope * bg_line_hi + result.background_intercept
        axes.plot(
            [to_display(bg_line_lo), to_display(bg_line_hi)], [background_lo, background_hi],
            color=context.bg_line_color, linestyle="--", linewidth=1,
        )

        # x_dense stays in channel space -- the model below (linear
        # background + Gaussian/hypermet peaks) is defined in terms
        # of the fitted channel-space parameters (peak.position,
        # peak.sigma, background_slope). Only the final plotted
        # x-coordinates are converted, via to_display(x_dense),
        # never the values used in the model math itself.
        x_dense = np.linspace(lo, hi, 200)
        background_dense = result.background_slope * x_dense + result.background_intercept

        # How well the background itself is determined. The band is
        # narrowest BETWEEN the two background regions -- not at their
        # centroids, as this comment used to claim: averaging two
        # independent measurements beats either on its own, so the minimum
        # of (1-t)^2*var1 + t^2*var2 sits at t = var1/(var1+var2), strictly
        # below both endpoints. Measured on one fit: +-2.08 counts at the
        # left centroid, +-2.41 at the right, +-1.59 between them. It then
        # widens outward, so a fit region far from both marked regions
        # visibly shows that its background is extrapolated. Drawn first so
        # it sits UNDER the model curves rather than veiling them.
        #
        # Colour comes from bg_line_color, which the theme already
        # supplies, rather than a literal -- a hard-coded shade is how the
        # background line itself ended up invisible in the dark theme
        # during v2.2.0.
        bg_err = np.asarray(result.background_level_error(x_dense), dtype=float)
        if np.any(bg_err > 0):
            axes.fill_between(
                to_display(x_dense),
                background_dense - bg_err,
                background_dense + bg_err,
                color=context.bg_line_color, alpha=0.18, linewidth=0,
            )

        total = background_dense.copy()
        for peak in result.peaks:
            total = total + _peak_component(x_dense, peak, result)
        axes.plot(to_display(x_dense), total, color=fit_color, linewidth=1.5)

        # Peak decomposition: each peak's own contribution (background
        # + that single peak), so a multi-peak fit visually shows how
        # the total curve above decomposes into its components.
        for peak in result.peaks:
            component = _peak_component(x_dense, peak, result)
            axes.plot(
                to_display(x_dense), background_dense + component,
                color=fit_color, linewidth=0.75, linestyle="--", alpha=0.6,
            )

        for peak in result.peaks:
            label_x = to_display(peak.position)
            axes.axvline(label_x, color=fit_color, linestyle=":", linewidth=1)
            axes.annotate(
                f"{label_x:.1f}",
                xy=(label_x, 0.95),
                xycoords=label_transform,
                ha="center", va="top",
                fontsize=7, color=fit_color,
            )

    def build_results_panel(self):
        mw = self.main_window
        self.results_table = QTableWidget(0, 4)
        self.results_table.setHorizontalHeaderLabels(
            ["Position", "Volume", "FWHM", "chi^2"]
        )
        # Sized to what is in them rather than to equal shares of the
        # dock: the columns carry numbers of very different widths, and
        # a fixed split left chi^2 padded while Position was clipped.
        self.results_table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.ResizeToContents
        )
        self.results_table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.results_table.customContextMenuRequested.connect(self._on_results_context_menu)
        self.results_table.itemDoubleClicked.connect(self._on_result_double_clicked)

        self.clear_all_fits_action = QAction("Clear All Fits", mw)
        self.clear_all_fits_action.setShortcut("Ctrl+Shift+C")
        self.clear_all_fits_action.triggered.connect(self._clear_all_fits)
        mw.addAction(self.clear_all_fits_action)

        self.export_all_fits_action = QAction("Export All Fits...", mw)
        self.export_all_fits_action.setShortcut("Ctrl+E")
        self.export_all_fits_action.triggered.connect(self._export_all_fits)
        mw.addAction(self.export_all_fits_action)

        self.results_dock = QDockWidget("Fit Results", mw)
        self.results_dock.setWidget(self.results_table)
        mw.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.results_dock)

        self.toggle_results_panel_action = QAction("Fit Results", mw)
        self.toggle_results_panel_action.setShortcut("Ctrl+2")
        self.toggle_results_panel_action.setCheckable(True)
        self.toggle_results_panel_action.setToolTip("Show/hide fit results")
        self.toggle_results_panel_action.toggled.connect(self.results_dock.setVisible)
        self.results_dock.visibilityChanged.connect(
            self.toggle_results_panel_action.setChecked
        )
        self.results_dock.setVisible(False)

        results_tab_bar = QToolBar("Fit Results Tab", mw)
        results_tab_bar.setMovable(False)
        results_tab_bar.setFloatable(False)
        results_tab_bar.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
        results_tab_bar.addAction(self.toggle_results_panel_action)
        mw.addToolBar(Qt.ToolBarArea.RightToolBarArea, results_tab_bar)

    def build_parameters_panel(self):
        mw = self.main_window
        mw.independent_widths_action = QCheckBox("Independent widths")
        mw.independent_widths_action.setToolTip(
            "Fit each peak's width independently instead of sharing one FWHM"
        )
        mw.left_tail_action = QCheckBox("Left tail")
        mw.left_tail_action.setToolTip(
            "Allow a small low-channel tail contribution to each peak's shape"
        )
        mw.step_action = QCheckBox("Step")
        mw.step_action.setToolTip(
            "Add the smoothed step under each peak: the background just "
            "below a peak is higher than just above it. Fitted as "
            "background, so it is not counted in the peak's area"
        )
        mw.fit_background_action = QCheckBox("Fit background")
        mw.fit_background_action.setToolTip(
            "Fit the background line together with the peaks instead of "
            "subtracting it first. Peak uncertainties grow, because they then "
            "include how well the background itself is known"
        )
        mw.model_weights_action = QCheckBox("Model weights")
        mw.model_weights_action.setToolTip(
            "Weight each channel by the fitted curve instead of by its own "
            "counts: fit once, recompute every channel's error from the fit, "
            "and refit until the result stops changing. Removes the low bias "
            "that counts weighting gives the areas of weak peaks (a few "
            "percent on peaks of a few hundred counts). Off by default -- "
            "the default is TV's weighting, sqrt(counts). A matrix cut or "
            "other derived spectrum keeps its own propagated errors either way"
        )

        self.parameters_table = QTableWidget(0, 3)
        self.parameters_table.setHorizontalHeaderLabels(["Parameter", "Value", "Fix"])

        container = QWidget()
        layout = QVBoxLayout(container)
        layout.addWidget(mw.independent_widths_action)
        layout.addWidget(mw.left_tail_action)
        layout.addWidget(mw.step_action)
        layout.addWidget(mw.fit_background_action)
        layout.addWidget(mw.model_weights_action)
        layout.addWidget(self.parameters_table)

        self.parameters_dock = QDockWidget("Fit Parameters", mw)
        self.parameters_dock.setWidget(container)
        mw.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.parameters_dock)

        self.toggle_parameters_panel_action = QAction("Fit Parameters", mw)
        self.toggle_parameters_panel_action.setShortcut("Ctrl+3")
        self.toggle_parameters_panel_action.setCheckable(True)
        self.toggle_parameters_panel_action.setToolTip("Show/hide fixable fit parameters")
        self.toggle_parameters_panel_action.toggled.connect(self.parameters_dock.setVisible)
        self.parameters_dock.visibilityChanged.connect(
            self.toggle_parameters_panel_action.setChecked
        )
        # Unlike the Fit Results panel (pure post-fit output, fine to
        # start tucked away), this panel now also holds the
        # Independent-widths/Left-tail checkboxes -- controls needed
        # *before* marking/fitting even starts. Starting it hidden
        # would make them undiscoverable without first finding the
        # tab toggle.
        self.parameters_dock.setVisible(True)

        parameters_tab_bar = QToolBar("Fit Parameters Tab", mw)
        parameters_tab_bar.setMovable(False)
        parameters_tab_bar.setFloatable(False)
        parameters_tab_bar.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
        parameters_tab_bar.addAction(self.toggle_parameters_panel_action)
        mw.addToolBar(Qt.ToolBarArea.RightToolBarArea, parameters_tab_bar)

    def update_parameters_panel(self, names, values_by_name):
        """Rebuilds the Fit Parameters table (resetting every Fix
        checkbox) when the set of parameter names OR the calibration
        active/inactive state has changed since the last call;
        otherwise updates displayed values in place, preserving Fix
        checkbox state and any user-edited value. Every row's Value
        cell is always editable: a checked row's edited value is read
        as a fixed value for the next fit (fixed_params_from_panel);
        an unchecked row's edited value is read as that parameter's
        starting guess for the next fit
        (initial_guess_overrides_from_panel) -- the parameter stays
        free, the optimizer can still move it. Position/FWHM rows
        display and accept keV when calibration is active (their row
        label gains a "(keV)" suffix to say so), channels otherwise --
        a value read back through this boundary is always converted to
        channels before reaching fit_peaks(), which never sees
        calibration. Toggling calibration is treated like a names
        change (a full rebuild, clearing Fix checkboxes) rather than
        trying to re-interpret already-displayed text in the new unit
        -- simpler and safer than risking a silently wrong
        reinterpretation of a hand-edited value, at the minor cost of
        needing to re-fix a row if calibration happens to be toggled
        between fixing it and the next fit."""
        calibrated = self.main_window._calibration_active and self.main_window._calibration is not None
        # The calibration itself and the spectrum's channel axis, not just
        # on or off (7.5.0): a ticked row keeps its text, and the text of
        # one calibration read through another is another channel.
        scale = (self.main_window._calibration if calibrated else None,
                 _active_axis(self.main_window))
        if (names != self._parameter_names_shown or calibrated != self._parameters_panel_calibrated
                or scale != self._parameters_panel_scale):
            self._parameters_panel_scale = scale
            self.parameters_table.setRowCount(0)
            self._parameter_names_shown = list(names)
            self._parameters_panel_calibrated = calibrated
            for name in names:
                row = self.parameters_table.rowCount()
                self.parameters_table.insertRow(row)

                label_item = QTableWidgetItem(_parameter_label(name, calibrated))
                label_item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
                self.parameters_table.setItem(row, 0, label_item)

                value_item = QTableWidgetItem()
                _show_exactly(value_item, _display_value(
                    self.main_window, name, values_by_name[name], values_by_name))
                value_item.setFlags(
                    Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable | Qt.ItemFlag.ItemIsEditable
                )
                self.parameters_table.setItem(row, 1, value_item)

                fix_checkbox = QCheckBox()
                fix_checkbox.setToolTip(
                    "Lock this parameter at its current Value for the next fit. "
                    "Leave unchecked to use the Value as a starting guess the fit can still adjust"
                )
                self.parameters_table.setCellWidget(row, 2, fix_checkbox)
        else:
            for row, name in enumerate(names):
                fix_checkbox = self.parameters_table.cellWidget(row, 2)
                if not fix_checkbox.isChecked():
                    _show_exactly(self.parameters_table.item(row, 1), _display_value(
                        self.main_window, name, values_by_name[name], values_by_name))
        self._parameters_panel_values_shown = dict(values_by_name)

    def refresh_parameters_panel_calibration(self):
        """Re-renders the Fit Parameters panel for the current
        calibration state, reusing whatever values were last shown --
        called when calibration is toggled so an already-populated
        panel doesn't lag behind the plot and Fit Results table, which
        both already refresh immediately via
        MainWindow._apply_calibration_change's own _plot_data() call.
        Since update_parameters_panel treats a calibration-state
        change as a full rebuild, this also resets any Fix checkboxes
        -- see its docstring for why. A no-op if nothing has been
        shown yet."""
        if self._parameter_names_shown:
            self.update_parameters_panel(self._parameter_names_shown, self._parameters_panel_values_shown)

    def _read_panel_values(self, want_checked, error_label):
        """Shared by fixed_params_from_panel/initial_guess_overrides_from_panel:
        reads every row's current Value cell, filtered to rows whose Fix
        checkbox matches `want_checked` (True for fixed_params_from_panel's
        checked rows, False for initial_guess_overrides_from_panel's
        unchecked rows), into a {name: value} dict. Empty when nothing
        matches `want_checked` (including the first fit for a fresh set
        of marks, before the panel has ever been populated). A
        sigma-family row's Value cell holds FWHM; a position/FWHM row's
        Value cell holds keV when calibration is active --
        _panel_value_to_internal converts either back to the sigma-space
        channel value fit_peaks() expects. `error_label` ("Fixed value" or
        "Value") distinguishes the two callers' error-message wording.
        Raises FitError if a selected row's Value cell isn't a valid
        number."""
        result = {}
        calibrated = self.main_window._calibration_active and self.main_window._calibration is not None
        for row, name in enumerate(self._parameter_names_shown):
            fix_checkbox = self.parameters_table.cellWidget(row, 2)
            if fix_checkbox is not None and fix_checkbox.isChecked() == want_checked:
                item = self.parameters_table.item(row, 1)
                text = item.text()
                try:
                    value = float(text)
                    # Not edited: the value itself, not its six digits
                    # (7.5.0; at channel 12345.678 they are 5 sigma off).
                    shown = item.data(Qt.ItemDataRole.UserRole)
                    if want_checked and shown is not None and shown[0] == text:
                        value = shown[1]
                except ValueError:
                    raise FitError(
                        f"{error_label} for '{_parameter_label(name, calibrated)}' is not a valid number: {text!r}"
                    )
                # float() alone accepts "nan" and "inf", which would poison
                # the fit as a fixed value or seed with a confusing
                # downstream failure instead of naming the bad field here.
                if not math.isfinite(value):
                    raise FitError(
                        f"{error_label} for '{_parameter_label(name, calibrated)}' must be a finite number: {text!r}"
                    )
                try:
                    result[name] = _panel_value_to_internal(
                        self.main_window, name, value, self._parameters_panel_values_shown
                    )
                except CalibrationError as exc:
                    # A quadratic calibration legitimately cannot invert a
                    # keV value below its vertex -- report it like any other
                    # invalid field instead of crashing.
                    raise FitError(
                        f"{error_label} for '{_parameter_label(name, calibrated)}' is outside "
                        f"the active calibration's range: {exc}"
                    )
        return result

    def fixed_params_from_panel(self):
        """Reads the current Fix checkboxes/values from the Fit
        Parameters panel into a {name: value} dict for the next
        fit_peaks() call. See _read_panel_values for the shared
        conversion/error-message logic."""
        return self._read_panel_values(want_checked=True, error_label="Fixed value")

    def initial_guess_overrides_from_panel(self):
        """Mirrors fixed_params_from_panel for unchecked rows: reads
        each unfixed row's current Value cell as the starting guess for
        that parameter in the next fit (the parameter stays free -- the
        optimizer can still move it). See _read_panel_values for the
        shared conversion/error-message logic."""
        return self._read_panel_values(want_checked=False, error_label="Value")

    def _populate_results_row(self, row, values, tooltip, grayed):
        """Fills one Fit Results row. Both branches of
        update_results_list() (Integration, and one row per peak of a
        Fit) built these cells with byte-identical code: read-only
        flags, the tooltip, and gray text for a hidden (Ctrl+C'd)
        result.

        The tooltip is set on every cell. It used to sit on column 0
        alone, which was the row-number cell; with that column gone the
        only anchor left would have been Position, making the detail
        reachable from one narrow cell instead of anywhere on the row."""
        for col, text in enumerate(values):
            item = QTableWidgetItem(text)
            item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
            item.setToolTip(tooltip)
            if grayed:
                item.setForeground(QColor("gray"))
            self.results_table.setItem(row, col, item)

    def update_results_list(self):
        calibrated = self.main_window._calibration_active and self.main_window._calibration is not None
        self.results_table.setHorizontalHeaderLabels([
            "Position (keV)" if calibrated else "Position",
            "Volume",
            "FWHM (keV)" if calibrated else "FWHM",
            "chi^2",
        ])
        self.results_table.setRowCount(0)
        self._results_row_fit_index = []
        active = active_spectrum(self.main_window.spectra)
        if active is None:
            return
        for fit_index, result in enumerate(active.fits):
            if isinstance(result, IntegrationResult):
                tooltip = "\n".join([
                    _fit_region_line(self.main_window, result),
                    _integration_tooltip(self.main_window, result),
                ])
                row = self.results_table.rowCount()
                self.results_table.insertRow(row)
                self._results_row_fit_index.append(fit_index)
                values = [
                    _unit_switched_value(
                        self.main_window, result.net_centroid, result.net_centroid_err, is_width=False
                    ),
                    compact(result.net_area, result.net_area_err),
                    _unit_switched_value(
                        self.main_window, result.net_fwhm, result.net_fwhm_err,
                        is_width=True, reference_position=result.net_centroid,
                    ),
                    "—",  # no chi^2 concept for a direct-sum Integration result
                ]
                self._populate_results_row(row, values, tooltip, grayed=not result.visible)
                continue

            shared_tooltip_lines = [
                _fit_region_line(self.main_window, result),
                f"region full (no bg subtracted): {result.gross_area:.1f} ± {_err_text(result.gross_area_err, '.1f')}",
                f"region net (bg subtracted): {result.net_area:.1f} ± {_err_text(result.net_area_err, '.1f')}",
                f"reduced chi^2: {result.reduced_chi2:.3g}" if result.reduced_chi2 is not None
                else "reduced chi^2: undefined (zero degrees of freedom)",
            ]
            if not result.link_widths:
                shared_tooltip_lines.append("independent widths")
            weighting_line = _weighting_tooltip_line(result)
            if weighting_line:
                shared_tooltip_lines.append(weighting_line)
            limit_line = _iteration_limit_tooltip_line(result)
            if limit_line:
                shared_tooltip_lines.append(limit_line)
            if result.step_fraction is not None:
                shared_tooltip_lines.append(
                    f"step: {result.step_fraction * 100:.3g}% of peak height"
                    f"±{_err_text(result.step_fraction_err * 100)} "
                    f"(background, not counted in the volume)"
                )
            if result.tail_fraction is not None:
                # beta is a length along x, so in channels like a width.
                axis = _active_axis(self.main_window)
                shared_tooltip_lines.append(
                    f"left tail: r={result.tail_fraction:.2f}"
                    f"±{_err_text(result.tail_fraction_err)}, "
                    f"β={width_to_channel(axis, result.tail_beta):.1f}"
                    f"±{_err_text(width_to_channel(axis, result.tail_beta_err), '.1f')} "
                    f"(volume includes tail)"
                )

            for peak in result.peaks:
                row = self.results_table.rowCount()
                self.results_table.insertRow(row)
                self._results_row_fit_index.append(fit_index)

                peak_tooltip_lines = [
                    f"peak full (no bg subtracted): {peak.full_area:.1f} ± {_err_text(peak.full_area_err, '.1f')}",
                    f"peak net (bg subtracted): {peak.area:.1f} ± {_err_text(peak.area_err, '.1f')}",
                    *shared_tooltip_lines,
                ]
                tooltip = "\n".join(peak_tooltip_lines)

                values = [
                    _unit_switched_value(
                        self.main_window, peak.position, peak.position_err, is_width=False
                    ),
                    compact(peak.area, peak.area_err),
                    _unit_switched_value(
                        self.main_window, peak.fwhm, peak.fwhm_err,
                        is_width=True, reference_position=peak.position,
                    ),
                    f"{result.reduced_chi2:.3g}" if result.reduced_chi2 is not None else "—",
                ]
                self._populate_results_row(row, values, tooltip, grayed=not result.visible)

    def _on_results_context_menu(self, position):
        mw = self.main_window
        item = self.results_table.itemAt(position)
        active = active_spectrum(mw.spectra)
        menu = QMenu(mw)
        remove_action = menu.addAction("Remove Fit") if item is not None else None
        export_one_action = menu.addAction("Export This Fit...") if item is not None else None
        export_all_action = (
            menu.addAction("Export All Fits...") if active is not None and active.fits else None
        )
        clear_action = menu.addAction("Clear All Fits")
        chosen = menu.exec(self.results_table.viewport().mapToGlobal(position))
        if active is None:
            return
        if item is not None and chosen == remove_action:
            fit_index = self._results_row_fit_index[item.row()]
            del active.fits[fit_index]
            mw._plot_data(preserve_view=True)
        elif item is not None and chosen == export_one_action:
            fit_index = self._results_row_fit_index[item.row()]
            self._export_fits(active, [fit_index])
        elif export_all_action is not None and chosen == export_all_action:
            self._export_all_fits()
        elif chosen == clear_action:
            self._clear_all_fits()

    def _clear_all_fits(self):
        active = active_spectrum(self.main_window.spectra)
        if active is None:
            return
        active.fits.clear()
        self.main_window._plot_data(preserve_view=True)

    def _export_all_fits(self):
        active = active_spectrum(self.main_window.spectra)
        if active is None or not active.fits:
            return
        self._export_fits(active, list(range(len(active.fits))))

    def _export_fits(self, active, fit_indices):
        """Opens a save-file dialog and writes a plain-text report
        covering the given 0-based indices into active.fits -- used by
        both "Export This Fit..." (a single index) and "Export All
        Fits..." (every index, in Fit Results order)."""
        # Shared with the fit log, which is what makes a ROOT object's
        # "<file>::<object>" path land next to its file.
        directory, stem = fit_export.output_location(active.path)
        if len(fit_indices) == 1:
            default_name = f"{stem}_fit{fit_indices[0] + 1}_report.txt"
        else:
            default_name = f"{stem}_fits_report.txt"
        path, chosen_filter = QFileDialog.getSaveFileName(
            self.main_window, "Export Fit Report", os.path.join(directory, default_name),
            "Text files (*.txt);;CSV files (*.csv);;LaTeX table (*.tex);;All files (*)",
        )
        if not path:
            return
        # Reports print what they are given, so the results go out in
        # detector channels (not bins) with the calibration as a function
        # of the channel -- see channel_axis.result_in_channels.
        results = [(i + 1, result_in_channels(active.fits[i], axis_of(active)))
                   for i in fit_indices]
        calibration = self.main_window._calibration if self.main_window._calibration_active else None
        try:
            _export_writer_for(path, chosen_filter)(
                path, results, active.path, calibration
            )
        except OSError as exc:
            self._show_status_message(f"Could not write export: {exc}", 5000)

    def _on_result_double_clicked(self, item):
        active = active_spectrum(self.main_window.spectra)
        if active is None:
            return
        fit_index = self._results_row_fit_index[item.row()]
        result = active.fits[fit_index]

        self._clear_progress()

        # Bypasses the click-pairing API (add_bg_click/add_fit_click)
        # deliberately -- this restores a previously-computed,
        # already-valid state wholesale, not a fresh in-progress click
        # sequence. An empty list (not [None, None]) is bg_regions'
        # own canonical "no background" representation everywhere else
        # in FitModeState (see ordered_bg_regions()) -- restoring a
        # zero-background result must produce [], or _redraw_progress()'s
        # `for lo, hi in state.bg_regions:` unpack crashes on None.
        self.state.bg_regions = (
            [] if result.left_bg_region is None
            else [result.left_bg_region, result.right_bg_region]
        )
        self.state.fit_region = result.fit_region
        self._restored_fit = None

        if isinstance(result, IntegrationResult):
            self.state.peak_positions = []
            self._redraw_progress()
            self.main_window._update_fit_mode_availability()
            return

        self.state.peak_positions = [peak.position for peak in result.peaks]
        # Width ties and context peaks (7.4.6) belong to these very marks: a
        # refit with them unchanged keeps both (run_fit, 7.5.0).
        self._restored_fit = (
            list(self.state.peak_positions),
            dict(getattr(result, "width_ties", None) or {}),
            [bool(getattr(peak, "context", False)) for peak in result.peaks])

        self.main_window.independent_widths_action.setChecked(not result.link_widths)
        self.main_window.left_tail_action.setChecked(result.tail_fraction is not None)
        self.main_window.step_action.setChecked(result.step_fraction is not None)
        # The third mode flag, restored like the other two. Leaving it out
        # meant double-clicking a fitted-background result showed the panel
        # WITHOUT its bg_c0/bg_c1 rows and left the checkbox on whatever the
        # previous fit used -- so a refit from that panel silently ran in
        # the other background mode.
        self.main_window.fit_background_action.setChecked(result.fit_background)
        # And the weighting option, so a refit from the restored panel uses
        # the weighting this result was fitted with. getattr: a result
        # restored from a pre-7.1.0 fit file has no such attribute set
        # beyond the dataclass default, which is TV's weighting.
        self.main_window.model_weights_action.setChecked(
            bool(getattr(result, "model_weights", False))
        )

        names = parameter_names(
            len(result.peaks), result.link_widths, result.tail_fraction is not None,
            result.fit_background, result.step_fraction is not None,
        )
        self._parameter_names_shown = []  # force a full rebuild below
        self.update_parameters_panel(names, fit_result_values_by_name(result))
        for row, name in enumerate(names):
            if name in result.fixed_params:
                self.parameters_table.cellWidget(row, 2).setChecked(True)

        self._redraw_progress()
        self.main_window._update_fit_mode_availability()

    def append_auto_log(self, active, result):
        """Write one fit to the spectrum's `_fits.jsonl`, reporting a
        failure without invalidating the fit itself.

        Separate from _commit_result because the automatic calibration
        commits a pass it may be about to throw away: it logs only once
        it knows which fits the user is keeping. See
        main_window._open_auto_calibrate_dialog.
        """
        calibration = (self.main_window._calibration
                       if self.main_window._calibration_active else None)
        try:
            fit_export.append_auto_log(
                active.path, result_in_channels(result, axis_of(active)), calibration)
        except OSError as exc:
            self._show_status_message(f"Could not write fit log: {exc}", 5000)

    def _commit_result(self, active, result, log=True):
        """Shared by run_fit/run_integration. Re-fitting/re-integrating
        the exact same marks (e.g. after toggling a checkbox) is a
        supported workflow, not a mistake -- but drawing every attempt
        at the identical region on top of the others is just visual
        clutter. Only the latest attempt at a given region is drawn;
        every attempt stays listed in Fit Results. Marks are read from
        self.state unchanged between re-fits of the same region, so
        exact tuple equality is reliable here -- no float-tolerance
        comparison needed (see the 2026-07-15 spec's "Fit Visibility
        Model")."""
        for earlier in active.fits:
            if (
                earlier.left_bg_region == result.left_bg_region
                and earlier.right_bg_region == result.right_bg_region
                and earlier.fit_region == result.fit_region
            ):
                earlier.visible = False
        active.fits.append(result)
        self._committed = (self._marks(), active, result)
        if log:
            self.append_auto_log(active, result)

    def run_fit(self):
        if not self.state.ready_to_fit():
            self._show_status_message(self.state.fit_blocked_reason(), 5000)
            return
        active = active_spectrum(self.main_window.spectra)
        if active is None:
            return
        left, right = self.state.ordered_bg_regions()
        x = channel_indices(len(active.data))
        y = active.data
        link_widths = not self.main_window.independent_widths_action.isChecked()
        enable_left_tail = self.main_window.left_tail_action.isChecked()
        enable_step = self.main_window.step_action.isChecked()
        fit_background = self.main_window.fit_background_action.isChecked()
        model_weights = self.main_window.model_weights_action.isChecked()
        try:
            # A Fix checkbox (or an edited value) from a since-changed
            # row set (e.g. independent widths or left tail toggled
            # since the last fit) names a parameter that no longer
            # exists under the current configuration -- drop it rather
            # than let fit_peaks() reject the whole fit, since
            # update_parameters_panel() would reset that row anyway
            # once this fit succeeds and rebuilds the row set.
            current_names = set(
                parameter_names(len(self.state.peak_positions), link_widths,
                                enable_left_tail, fit_background, enable_step)
            )
            fixed_params = {
                name: value for name, value in self.fixed_params_from_panel().items()
                if name in current_names
            }
            initial_guess_overrides = {
                name: value for name, value in self.initial_guess_overrides_from_panel().items()
                if name in current_names
            }
            restored = self._restored_fit
            if restored is not None:
                # A width held by its Fix box is not tied as well.
                restored = (restored[0], {i: tie for i, tie in restored[1].items()
                                          if f"sigma_{i}" not in fixed_params}, restored[2])
            if restored is None or restored[0] != list(self.state.peak_positions):
                restored = None
            result = fit_peaks(
                x, y, left, right, self.state.fit_region, list(self.state.peak_positions),
                width_ties=(restored[1] or None) if restored and not link_widths else None,
                link_widths=link_widths, enable_left_tail=enable_left_tail,
                fixed_params=fixed_params, initial_guess_overrides=initial_guess_overrides,
                # None for a spectrum read from a file, which is Poisson in
                # its own counts. Set for a matrix cut or an Add/Subtract
                # result, where it is not -- see
                # matrix_cut.compute_cut_with_variance.
                variance=getattr(active, "variance", None),
                # One count in this spectrum's own units (S1, audit 7.4.2).
                variance_floor=getattr(active, "variance_floor", 1.0),
                fit_background=fit_background,
                enable_step=enable_step,
                model_weights=model_weights,
            )
        except FitError as exc:
            self._show_status_message(f"Fit failed: {exc}", 5000)
            return
        if restored:
            for peak, context in zip(result.peaks, restored[2]):
                peak.context = context
        result.timestamp = datetime.now().isoformat(timespec="seconds")
        self._commit_result(active, result)
        names = parameter_names(len(result.peaks), result.link_widths,
                                result.tail_fraction is not None, result.fit_background,
                                result.step_fraction is not None)
        self.update_parameters_panel(names, fit_result_values_by_name(result))
        self.main_window._plot_data(preserve_view=True)

    def run_integration(self):
        if not self.state.ready_to_integrate():
            self._show_status_message(self.state.integrate_blocked_reason(), 5000)
            return
        active = active_spectrum(self.main_window.spectra)
        if active is None:
            return
        left, right = self.state.ordered_bg_regions()
        x = channel_indices(len(active.data))
        y = active.data
        try:
            result = integrate_region(
                x, y, left, right, self.state.fit_region,
                # Same propagated variance the fit path already uses, so
                # Integration and Fit stop disagreeing about how well one
                # spectrum is known. None for anything read from a file,
                # which keeps TV's Poisson behaviour exactly.
                variance=getattr(active, "variance", None),
                variance_floor=getattr(active, "variance_floor", 1.0),
            )
        except FitError as exc:
            self._show_status_message(f"Integration failed: {exc}", 5000)
            return
        result.timestamp = datetime.now().isoformat(timespec="seconds")
        self._commit_result(active, result)
        self.main_window._plot_data(preserve_view=True)

    def toggle_background_preview(self):
        if not self.state.ready_to_preview_background():
            self._show_status_message(self.state.background_blocked_reason(), 5000)
            return
        self.state.show_background_preview = not self.state.show_background_preview
        self._redraw_progress()
