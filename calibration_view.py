"""The calibration half of the view surface both spectrum windows share.

MainWindow and MatrixPanel each draw a spectrum against an x axis that is
either channels or keV, and each has to convert between the two in every
place that draws or reads an x-coordinate. That conversion, and the dialog
that changes which calibration is in force, were written twice -- once per
class, character for character.

They had not drifted when this was factored out, but the same pair had
already done exactly that once: the v4.1.0 audit found the drag-pan
predicate copied into both windows with the copies no longer agreeing.
`goto_view.GoToMixin` was the reaction to that finding, and this is the
same remedy applied to the calibration methods it left behind.

What deliberately stays per-class is `_apply_calibration_change`: the two
windows genuinely differ there, since the main window keeps the same
detector-channel region in view across a unit change while the panel has
its own replot path. The mixin calls it through `self`, so each class
keeps its own.

Requires of its host: `_calibration`, `_calibration_active`, and an
`_apply_calibration_change(calibration, active)` method.

`SpectrumViewMixin` (7.1.0) does the same for Show Full, the drag-pan and
the Y autoscale, which were also written once per window.
"""

import os
import re

import numpy as np
from PySide6.QtWidgets import QDialog

from dialog_utils import release
from calibration_dialog import CalibrationDialog
from channel_axis import axis_of, to_channel, to_index
from spectrum import active_spectrum, panned_xlim


class CalibrationViewMixin:
    """Channel/display conversion and the calibration dialog.

    Three coordinates are in play. A BIN is an index into a spectrum's
    data, which is what the fit engine and every stored mark and result
    use. A CHANNEL is where that bin sits on the detector's own scale --
    the same number for a 1:1 spectrum, but ~16 ADC channels per bin on a
    CoMPASS 1k matrix (see channel_axis). The DISPLAY coordinate is what
    the x axis shows: the channel, or its energy when a calibration is
    active, the calibration always being a function of the channel.

    For historical reasons the pair below is named channel_to_display /
    display_to_channel but takes and returns BINS of the active spectrum
    -- every marking, fitting and Go To path already works in those, and
    all of them stay correct by having the axis folded in here. For an
    ordinary spectrum bin and channel coincide and nothing changes.
    """

    def _active_axis(self):
        """The ChannelAxis of the spectrum marks and fits refer to: the
        active one, or None (identity) when there is none."""
        return axis_of(active_spectrum(getattr(self, "spectra", [])))

    def channel_to_display(self, channel):
        """Converts a bin of the active spectrum (or a numpy array of
        them) to whatever's on the x-axis right now. Every place that
        draws an x-coordinate for the active spectrum routes through
        this; see spectrum_to_display for any other spectrum."""
        return self.raw_to_display(to_channel(self._active_axis(), channel))

    def display_to_channel(self, display_x):
        """Inverse of channel_to_display -- converts an x-axis
        coordinate back to a bin of the active spectrum. Every place that
        reads a click/hover x-coordinate routes through this."""
        return to_index(self._active_axis(), self.display_to_raw(display_x))

    def spectrum_to_display(self, spectrum, bins):
        """channel_to_display for a given spectrum rather than the active
        one -- what drawing an overlaid spectrum needs."""
        return self.raw_to_display(to_channel(axis_of(spectrum), bins))

    def raw_to_display(self, channel):
        """A detector CHANNEL -> the display coordinate."""
        if not self._calibration_active or self._calibration is None:
            return channel
        return self._calibration.apply(channel)

    def display_to_raw(self, display_x):
        """The display coordinate -> a detector CHANNEL."""
        if not self._calibration_active or self._calibration is None:
            return display_x
        return self._calibration.invert(display_x)

    def _calibration_default_path(self):
        """Where Save to file... starts: next to the current spectrum's
        file, named for it. "" when there is none (the host overrides)."""
        return ""

    @staticmethod
    def _calibration_path_for(spectrum_path):
        """<folder>/<stem>_calibration.txt for a spectrum's path. A derived
        spectrum's name can carry a " (2)" suffix, dropped first."""
        folder, name = os.path.split(spectrum_path)
        stem = os.path.splitext(re.sub(r" \(\d+\)$", "", name))[0]
        return os.path.join(folder, stem + "_calibration.txt")

    def _open_calibration_dialog(self):
        dialog = CalibrationDialog(
            self, initial=self._calibration, initially_active=self._calibration_active,
            default_path=self._calibration_default_path(),
        )
        accepted = dialog.exec() == QDialog.DialogCode.Accepted
        release(dialog)
        if accepted:
            self._apply_calibration_change(dialog.result_calibration, dialog.result_active)


def zoomed_limits(xlim, factor, center, display_lo, display_hi):
    """New (lo, hi) for a zoom step, anchored on `center`.

    The channel under `center` keeps its place in the view instead of
    jumping to the middle. Zooming into a peak with the wheel leaves that
    peak under the pointer, so the next tick goes on zooming into the
    same peak rather than into whatever the last one moved there.

    `center` of None means the middle of the current view, which is what
    the keyboard zoom passes. Anchoring on the midpoint is the same
    symmetric zoom as before, so that path is unchanged.

    `xlim` may be descending: a negative-b calibration makes
    channel_to_display decreasing and matplotlib honours the inversion,
    so the input's orientation is preserved on the way out rather than
    silently flipping the axis on every step.

    Clamped to [display_lo, display_hi] -- no zoom may show channels the
    data does not have. Clamping an end necessarily breaks the anchor
    there, which is the honest outcome: beyond the data there is nothing
    to hold still.

    Shared by the main window and the matrix panel's projection, which
    had their own copies of this arithmetic and would otherwise have to
    be corrected in step.
    """
    ascending = xlim[0] <= xlim[1]
    view_lo, view_hi = (xlim[0], xlim[1]) if ascending else (xlim[1], xlim[0])
    if center is None:
        center = (view_lo + view_hi) / 2.0
    new_lo = max(display_lo, center - (center - view_lo) * factor)
    new_hi = min(display_hi, center + (view_hi - center) * factor)
    if new_hi <= new_lo:
        new_hi = min(display_hi, new_lo + 1)
    return (new_lo, new_hi) if ascending else (new_hi, new_lo)


class SpectrumViewMixin:
    """Show Full, the drag-pan and the Y autoscale of a spectrum view.

    The main window and a matrix panel's projection view each kept their
    own copy of these until 7.1.0. The copies were logically the same:
    the panel's one spectrum (its projection) is always active and
    visible and on its own ChannelAxis, which is exactly the main
    window's case of one visible spectrum; the main window's code, which
    spans every visible spectrum, each on its own axis, is the one kept.
    tests/test_shared_view_limits.py pins the limits both copies gave.

    Requires of its host: `spectra` (each with `data`, `visible` and
    optionally `axis`), `axes`, `canvas`, `nav_toolbar`,
    `log_scale_action`, `_pan_last_px` (the drag's last pixel x, None when
    no drag is on), `_pan_button_is_active(event)` (whether a press starts
    a drag-pan), and CalibrationViewMixin's raw_to_display /
    display_to_raw.
    """

    def _visible_spectra(self):
        return [s for s in self.spectra if s.visible]

    def _full_display_limits(self, visible):
        """(first, last) display coordinate spanning every visible
        spectrum, each on its own channel axis. In the orientation the
        calibration gives -- a negative-b calibration makes it descending,
        exactly as channel_to_display(0)/(max) did before axes existed."""
        raw_lo = min(to_channel(axis_of(s), 0.0) for s in visible)
        raw_hi = max(to_channel(axis_of(s), float(len(s.data) - 1)) for s in visible)
        return (self.raw_to_display(raw_lo), self.raw_to_display(raw_hi))

    def _show_full_view(self):
        """Show Full Spectrum (main window) / Show Full View (panel)."""
        visible = self._visible_spectra()
        if not visible:
            return
        full_xlim = self._full_display_limits(visible)
        self.axes.set_xlim(full_xlim)
        self._autoscale_y(full_xlim)
        self.canvas.draw()
        self.nav_toolbar.push_current()

    def _on_pan_press(self, event):
        if not self._pan_button_is_active(event):
            return
        self._pan_last_px = event.x

    def _on_pan_release(self, event):
        if self._pan_last_px is None:
            return
        self._pan_last_px = None
        # Record the panned view so Home/Back/Forward know about it, the
        # same way the zoom actions do.
        self.nav_toolbar.push_current()

    def _pan_to(self, event):
        """Drags the view with the cursor. Returns True if it panned.

        Works from the PIXEL delta between motion events, not from the
        data coordinate the drag started at: xlim changes as the drag
        proceeds, so event.xdata is expressed in a frame that has already
        moved, and differencing against the original press point drifts.
        An incremental pixel delta converted through the current span is
        stable however far the drag goes.
        """
        if self._pan_last_px is None or event.x is None:
            return False
        visible = self._visible_spectra()
        if not visible:
            return False
        width_px = self.axes.bbox.width
        if not width_px:
            return False
        xlim = self.axes.get_xlim()
        # Content follows the cursor: dragging right moves the view left.
        delta = -(event.x - self._pan_last_px) * (xlim[1] - xlim[0]) / width_px
        self._pan_last_px = event.x
        new_xlim = panned_xlim(xlim, delta, *self._full_display_limits(visible))
        if new_xlim == xlim:
            return True
        self.axes.set_xlim(new_xlim)
        # The X span is deliberately preserved while Y re-fits whatever
        # is now on screen -- the whole point of the gesture is to walk
        # along a spectrum at one zoom level without small peaks being
        # flattened by a tall one that has scrolled off.
        self._autoscale_y(new_xlim)
        self.canvas.draw_idle()
        return True

    def _autoscale_y(self, xlim):
        """Fit Y to what the visible spectra hold between xlim's ends."""
        visible = self._visible_spectra()
        if not visible:
            return
        raw_a = self.display_to_raw(xlim[0])
        raw_b = self.display_to_raw(xlim[1])
        slices = []
        for spectrum in visible:
            # Each spectrum's own bins under the view, on its own axis.
            axis = axis_of(spectrum)
            channel_lo, channel_hi = sorted((to_index(axis, raw_a), to_index(axis, raw_b)))
            lo_bound = max(0, int(np.floor(channel_lo)))
            hi_bound = int(np.ceil(channel_hi)) + 1
            lo = min(lo_bound, len(spectrum.data))
            hi = min(hi_bound, len(spectrum.data))
            if lo < hi:
                slices.append(spectrum.data[lo:hi])
        if not slices:
            return
        combined = np.concatenate(slices)
        y_min = float(np.min(combined))
        y_max = float(np.max(combined))
        if self.log_scale_action.isChecked():
            # A log-scaled axis silently ignores set_ylim() with a
            # non-positive bound, so a plain "y_min - margin" (common
            # here since spectra often have zero-count channels) would
            # leave the Y-axis un-rescaled. Floor to a small positive
            # value and use a multiplicative margin instead.
            y_min = max(y_min, 1.0)
            y_max = max(y_max, y_min * 1.1)
            self.axes.set_ylim(y_min / 1.1, y_max * 1.1)
        else:
            margin = (y_max - y_min) * 0.05 or 1.0
            self.axes.set_ylim(y_min - margin, y_max + margin)


#: How much one wheel notch changes the visible width. Deliberately
#: gentler than the toolbar buttons' ZOOM_FACTOR of 1.5: a button is one
#: deliberate action, where a big step is what you asked for, while the
#: wheel is rolled continuously and a third of the view per notch lands
#: somewhere different from where you were looking. At 1.25 a notch moves
#: 20%, so following a peak in is a smooth roll rather than three or four
#: lurches -- about twice the notches for the same total zoom.
WHEEL_ZOOM_FACTOR = 1.25


def wheel_zoom_factor(event, per_notch=WHEEL_ZOOM_FACTOR):
    """Zoom factor for one scroll event, scaled by how far it actually
    scrolled.

    matplotlib reports a signed `step`: +1 and -1 for an ordinary wheel
    notch, but a FRACTION for high-resolution wheels and trackpads, which
    send many small events instead of a few big ones. Reading only
    `button` -- as this did -- treats every one of those as a full notch,
    so a trackpad flick crosses the whole spectrum. Raising the factor to
    the step makes the zoom proportional to the gesture.

    `step` is 0 on a synthetic event that carries only a button, and on
    backends that do not report one, so the button decides the direction
    in that case.
    """
    step = getattr(event, "step", 0) or 0.0
    if not step:
        step = 1.0 if event.button == "up" else -1.0
    return per_notch ** -step
