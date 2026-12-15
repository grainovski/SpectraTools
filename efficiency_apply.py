"""Divide a spectrum by an efficiency curve, bin by bin.

Pure: counts in, counts out. Nothing here knows about Qt, and nothing here
builds a LoadedSpectrum -- main_window does that with the result.

The curve is evaluated outside the range it was fitted over. That is the
user's explicit choice, made with the divergence risk stated: both models
can run away when extrapolated. The one exception is the low-energy end:
everything below ZEROED_BELOW_KEV is zeroed outright, because extrapolating
that far below the lowest calibration line produces efficiencies near zero
and so corrected counts large enough to swamp the whole spectrum.
"""

from dataclasses import dataclass

import numpy as np

from spectrum_operations import poisson_variance

#: Energy below which every bin is zeroed, whatever the efficiency there
#: works out to.
#:
#: The correction divides by the efficiency, and below the energies the
#: curve was fitted over the efficiency falls away towards zero, so the
#: division explodes. On a 0.5 keV/channel calibration against a curve
#: fitted from 121.8 keV up, channel 1 corrects a flat 1000 counts to
#: 5.7e+96 -- a value that sets the plot's autoscale and hides the spectrum
#: entirely.
#:
#: Stated in keV rather than as a channel count on purpose. How far the
#: blow-up reaches is a property of the ENERGIES the curve is asked about,
#: so a fixed number of channels covers it only at one gain: ten channels
#: was enough at 2 keV/channel and left 14 ruined bins at 0.5. A threshold
#: in keV holds at any gain, and self-limits -- a spectrum that starts
#: above it loses nothing.
#:
#: These bins hold no usable signal to lose: they sit below the lowest
#: calibration line of any ordinary source set and, on a real detector,
#: at or below the noise threshold.
ZEROED_BELOW_KEV = 50.0


@dataclass
class CorrectedSpectrum:
    counts: np.ndarray
    variance: np.ndarray
    #: One count in each channel's own units: the spectrum's variance_floor.
    variance_floor: np.ndarray
    zeroed_nonpositive: int
    zeroed_nonfinite: int
    zeroed_low: int = 0

    @property
    def zeroed(self):
        return self.zeroed_nonpositive + self.zeroed_nonfinite + self.zeroed_low


def apply_efficiency(counts, calibration, curve, variance=None, model=None,
                     variance_floor=1.0):
    """counts / eps(E(channel)), with non-usable efficiencies zeroed.

    A bin is corrected only where eps is **finite and > 0**, and is zeroed
    otherwise. Stating it that way rather than as `eps <= 0` is deliberate:
    under IEEE comparison `NaN <= 0` is False, so a literal test of the
    user's rule would let a NaN efficiency through and leave a NaN count --
    which then spreads through autoscaling, plotting, fitting and
    integration. `eps = +inf` already divides to about zero, so zeroing it
    changes nothing and keeps one rule instead of three.

    Every bin below ZEROED_BELOW_KEV is zeroed as well, whatever its
    efficiency evaluates to -- see that constant for why.

    `variance_floor` is the source spectrum's own (a scalar or one value
    per channel); the result's is one value per channel, see below.

    Returns a CorrectedSpectrum. `counts` is never modified in place.
    """
    counts = np.asarray(counts, dtype=float)
    channels = np.arange(len(counts), dtype=float)
    energies = np.asarray(calibration.apply(channels), dtype=float)

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        eff = np.asarray(curve.curve(energies, model), dtype=float)

    # NaN energies (a calibration can produce them) are not "below" the
    # threshold under IEEE comparison, so they fall through to the finite
    # test below and are caught there.
    below = energies < ZEROED_BELOW_KEV
    usable = np.isfinite(eff) & (eff > 0.0)
    usable &= ~below

    # The three counts are DISJOINT, so they add up to `zeroed` and the
    # message built from them is arithmetic the user can check. A bin below
    # the threshold usually ALSO has a non-finite or non-positive
    # efficiency -- counting it twice would report more zeroed bins than
    # the spectrum has.
    low = int(np.count_nonzero(below))
    nonfinite = int(np.count_nonzero(~below & ~np.isfinite(eff)))
    nonpositive = int(np.count_nonzero(
        ~below & np.isfinite(eff) & (eff <= 0.0)))

    # np.divide with where= leaves the untouched entries at the `out` value,
    # which is why out is pre-filled with zeros rather than left empty.
    corrected = np.zeros_like(counts)
    np.divide(counts, eff, out=corrected, where=usable)

    # var(N / eps) = var(N) / eps**2. A spectrum with no variance array
    # (loaded from a file) means "Poisson in THESE counts", and that stops
    # being true once they are divided: read as Poisson, N/eps claims a
    # variance N/eps where the truth is N/eps**2, so every later fit and
    # integration understated its errors by 1/sqrt(eps) -- area pull std
    # 2.7 at eps 0.05-0.3 (v7.3.0 audit, S1). So the Poisson variance is
    # materialized here from the uncorrected counts, floored at zero for a
    # subtracted spectrum's negative bins, exactly as
    # spectrum_operations.scaled_variance does for a multiply.
    if variance is None:
        variance = poisson_variance(counts)
    new_variance = np.zeros_like(corrected)
    np.divide(np.asarray(variance, dtype=float), eff * eff,
              out=new_variance, where=usable)

    # One count in channel i is now 1/eps_i, a variance of 1/eps_i**2, so
    # that is the least variance the channel may carry in a fit. With the
    # source's floor of 1 instead, an empty channel of a sparse background
    # weighed 1/eps**2 times too much: reduced chi2 1412 for 0.68 at
    # eps 0.01, areas 4.4 sigma low, and 260 found peaks for 6. A zeroed
    # bin's floor is 0 like its counts and variance: it holds no
    # measurement (spectrum_operations.measured_channels).
    new_floor = np.zeros_like(corrected)
    np.divide(np.broadcast_to(np.asarray(variance_floor, dtype=float), counts.shape),
              eff * eff, out=new_floor, where=usable)

    return CorrectedSpectrum(
        counts=corrected, variance=new_variance, variance_floor=new_floor,
        zeroed_nonpositive=nonpositive, zeroed_nonfinite=nonfinite,
        zeroed_low=low,
    )
