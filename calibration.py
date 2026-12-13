"""Channel-to-energy calibration: linear or quadratic, ported from TV's
own position calibration (tv-1.9.13/lib/tv/vsCal.c). Pure Python, no Qt
dependency -- calibration_dialog.py is the thin Qt layer on top of this."""

import math
from dataclasses import dataclass, field

import numpy as np

# TV's own Newton's-method precision/iteration-cap constants
# (vsCal.c:15-16), reused verbatim rather than re-derived, for exact
# parity with an already source-verified reference.
_NEWTON_PRECISION = 0.01
_NEWTON_MAXITER = 10000


class CalibrationError(Exception):
    """Raised when a Calibration's coefficients are invalid."""


class CalibrationFileError(Exception):
    """Raised when an ASCII calibration coefficient file can't be parsed."""


@dataclass
class Calibration:
    kind: str  # "linear" or "quadratic"
    a: float
    b: float
    c: float = 0.0  # unused for "linear"
    #: (a_err, b_err, c_err) when this calibration was FITTED from assigned
    #: peaks and had enough to estimate them from; empty otherwise -- a
    #: calibration typed in by hand or read from a file has no uncertainty
    #: to report. A WEIGHTED fit has them from the centroid errors even at
    #: the minimum number of points; an unweighted one needs scatter about
    #: the curve to estimate from, and at the minimum there is none (see
    #: from_points).
    #:
    #: compare=False deliberately: this is provenance, not identity. Two
    #: calibrations with the same coefficients transform channels
    #: identically and must compare equal whether or not one of them
    #: happens to remember how well its points were known.
    coefficient_errors: tuple = field(default=(), compare=False)
    #: The full covariance of the coefficients, lowest power first, as a
    #: tuple of row tuples the same size as coefficient_errors (whose
    #: squares are its diagonal), or () when there are no errors.
    #:
    #: Needed because the diagonal alone cannot give the uncertainty of an
    #: ENERGY: a and b are strongly anti-correlated over a typical channel
    #: range, so a**2 + x**2 * b**2 overstates it, sometimes many times
    #: over. energy_error() uses the whole matrix.
    #:
    #: repr=False keeps the dataclass repr as it was -- the saved-efficiency
    #: header writes that repr (efficiency_io), and reads back only a, b, c.
    #: A calibration read back from any file therefore has no covariance,
    #: and energy_error() falls back to the centroid term alone, which is
    #: exactly what every earlier version reported.
    covariance: tuple = field(default=(), compare=False, repr=False)

    def __post_init__(self):
        # TV's own inversion (CalC, vsCal.c:1047-1082) divides by b for
        # its initial guess with no guard, silently producing NaN if
        # b == 0. This is a new UI entry point, not a raw port of an
        # existing TV-driven flow, so it's validated here instead of
        # replicating that silent failure mode.
        #
        # Finiteness is checked FIRST, and here in __post_init__ rather
        # than at each parse site, because every way a Calibration can
        # come into existence funnels through this constructor: the
        # dialog's own text fields (float("nan")/float("inf") both parse
        # happily), an ASCII coefficients file, and an N42 file's
        # CoefficientValues. A non-finite coefficient isn't caught by the
        # b == 0.0 test below either -- nan == 0.0 is False -- and would
        # otherwise sail through to make apply() return NaN for every
        # channel, i.e. an active calibration that silently displays a
        # blank/NaN energy everywhere.
        for name in ("a", "b", "c"):
            value = getattr(self, name)
            if not math.isfinite(value):
                raise CalibrationError(
                    f"Calibration coefficient '{name}' must be a finite number, got {value!r}"
                )
        if self.b == 0.0:
            raise CalibrationError("Calibration coefficient 'b' must not be zero")

    def apply(self, channel):
        """channel -> energy (keV). E = a + b*channel + c*channel**2,
        Horner's method. Matches TV's CalP (vsCal.c:981-988). Works on
        a scalar or a numpy array via broadcasting."""
        return self.a + channel * (self.b + channel * self.c)

    def derivative(self, channel):
        """dE/dchannel at `channel` -- b + 2*c*channel. Matches the
        gradient computation inside TV's CalC (vsCal.c:1066-1068), used
        there for Newton's-method inversion and here for both that and
        keV-uncertainty propagation in the results display."""
        return self.b + 2.0 * self.c * channel

    def calibration_variance(self, channel):
        """The variance of E(channel) that comes from the coefficients
        alone: v^T C v with v = (1, x, x**2), lowest power first to match
        `covariance`. 0.0 when there is no covariance (typed in, or read
        from a file), so callers fall back to the centroid term by
        themselves."""
        size = len(self.covariance)
        if size == 0:
            return 0.0
        x = float(channel)
        v = [x ** power for power in range(size)]
        return float(sum(v[i] * self.covariance[i][j] * v[j]
                         for i in range(size) for j in range(size)))

    def energy_error(self, channel, channel_err):
        """The uncertainty of E(channel) for a POSITION known to
        `channel_err`: the centroid's own term |dE/dch| * channel_err and
        the calibration's v^T C v, added in quadrature.

        Leaving the second out (everything before 7.3.1) made energy pulls
        1.7 for a line through six points and 3.1 for a quadratic --
        v7.3.0 audit, S4. Not for a WIDTH: a width has no offset, and
        scales by the local slope alone.

        A calibration without a covariance (see that field) gives the
        centroid term alone, as before. A NaN channel_err -- a position the
        fit could not determine -- stays NaN, so the display says "n/a"
        instead of quoting the calibration's part as if it were the whole.
        """
        centroid = abs(float(self.derivative(channel))) * float(channel_err)
        # max(0, ...): v^T C v of a positive semi-definite C can round to a
        # hair below zero, and math.sqrt would raise on it.
        return math.sqrt(max(0.0, self.calibration_variance(channel)) + centroid * centroid)

    def invert(self, energy):
        """energy (keV) -> channel, via Newton-Raphson. Ported from TV's
        CalC (vsCal.c:1047-1082, the non-start-channel branch, since this
        app has no "start channel" concept). Initial guess is the linear
        approximation x0 = (energy - a) / b regardless of `kind`,
        matching TV exactly; refines against the polynomial's own
        derivative until the residual is within _NEWTON_PRECISION or
        _NEWTON_MAXITER iterations are exhausted. Scalar input only (this
        app only ever calls it with a single click/mouse-move
        coordinate). Raises CalibrationError if an iterate lands exactly
        on the calibration curve's vertex (zero derivative), where
        Newton's method cannot proceed -- same reasoning as the b=0
        guard in __post_init__: fail clearly rather than propagate a
        divide-by-zero crash or silent NaN."""
        x = (energy - self.a) / self.b
        de = self.apply(x) - energy
        iterations = 0
        while abs(de) > _NEWTON_PRECISION and iterations < _NEWTON_MAXITER:
            gradient = self.derivative(x)
            if gradient == 0.0:
                raise CalibrationError(
                    f"Cannot invert energy={energy!r}: Newton's-method "
                    "iteration reached the calibration curve's vertex "
                    "(zero derivative), where inversion is undefined"
                )
            x -= de / gradient
            de = self.apply(x) - energy
            iterations += 1
        return x

    def rescaled(self, factor):
        """A new Calibration equivalent to this one after rebinning by
        `factor`.

        Rebinning sums old channels [k*n, k*n + n - 1] into new channel k,
        so new channel k sits at the CENTRE of that group -- old channel
        k*n + (n-1)/2, not k*n. Substituting

            ch_old = ch_new * n + d,    d = (n - 1) / 2

        into E = a + b*ch_old + c*ch_old**2 gives

            a' = a + b*d + c*d**2
            b' = n * (b + 2*c*d)
            c' = c * n**2

        This previously mapped new channel k to old channel k*n exactly,
        i.e. to the FIRST old channel of the group rather than its centre,
        leaving every rebinned spectrum's energy axis low by b*(n-1)/2 --
        half a channel at factor 2, three and a half at factor 8. The
        centre is the right anchor because a rebinned bin's counts come
        from the whole group, and it is the convention used everywhere
        else here: root_io derives a calibration from a ROOT axis as
        edges[0] + width/2, the centre of bin 0.
        """
        offset = (factor - 1) / 2.0
        # The map (a, b, c) -> (a', b', c') above is linear, with Jacobian
        # J = [[1, d, d**2], [0, n, 2nd], [0, 0, n**2]], so the covariance
        # carries over exactly as J C J^T. Dropping it (as before 7.3.1)
        # took the calibration's own uncertainty out of every energy error
        # the moment a spectrum was rebinned.
        errors, covariance = (), ()
        size = len(self.covariance)
        if size:
            jacobian = np.array([[1.0, offset, offset ** 2],
                                 [0.0, factor, 2.0 * factor * offset],
                                 [0.0, 0.0, float(factor) ** 2]])[:size, :size]
            carried = jacobian @ np.asarray(self.covariance, dtype=float) @ jacobian.T
            covariance = _as_tuples(carried)
            errors = tuple(math.sqrt(max(0.0, v)) for v in np.diag(carried))
        return Calibration(
            kind=self.kind,
            a=self.a + self.b * offset + self.c * offset ** 2,
            b=factor * (self.b + 2.0 * self.c * offset),
            c=self.c * factor ** 2,
            coefficient_errors=errors, covariance=covariance,
        )


def from_points(channels, energies, quadratic=False, channel_errors=None,
                energy_errors=None):
    """Least-squares Calibration through (channel, energy) pairs.

    This is what turns calibration from a clerical job into a physics one:
    the channels come from FITTED peak centroids rather than from reading
    a cursor position off the screen, so the calibration inherits the
    fit's precision instead of the user's aim.

    A quadratic needs at least three points and a line at least two --
    fewer would pass exactly through them and describe nothing. Exactly
    the minimum is allowed but is an interpolation, not a fit: it cannot
    disagree with the data, so it says nothing about how good it is.

    `channel_errors` are the fitted centroids' own uncertainties, and
    passing them is what makes the sentence above true rather than merely
    aspirational: unweighted, a barely-visible line pulls the calibration
    exactly as hard as the strongest peak in the spectrum, and those two
    centroids routinely differ in precision by an order of magnitude.

    Note the errors are on the CHANNEL while the fit is of energy against
    channel, so they are errors in x, not y. Converting one to the other
    scales by dE/dch, which for a near-linear calibration is the same
    factor at every point -- and a weighted least-squares solution is
    invariant under scaling every weight by one constant. So 1/sigma_ch is
    the correct relative weighting without needing to know the slope
    first, which is fortunate, because the slope is what is being fitted.

    Weighting is all-or-nothing: an error that is zero, negative or
    non-finite (a peak whose position was held fixed, or one the fit could
    not determine) has no usable weight, and inventing one for it would be
    worse than weighting none of them. Those cases fall back to the plain
    unweighted fit, which is what this function always did.

    `energy_errors`, the line energies' literature uncertainties, are
    optional. When any is positive, each point is weighted by its TOTAL
    energy uncertainty, 1/sqrt((dE/dch * sigma_ch)**2 + dE_lit**2), so a
    line quoted to a keV no longer pulls the fit as hard as one quoted to
    an eV (it used to enter the covariance only, and the 2 keV pull of
    such a line showed up as a Birge ratio in the hundreds). dE/dch comes
    from the fit itself, so the weights are iterated -- see
    _weight_by_total for the rule. Without them, or with all of them
    zero, the fit is exactly the 1/sigma_ch one above, to the last bit.
    The unweighted fallback ignores them, as it always has.

    The result carries coefficient_errors and the full covariance: from
    the point uncertainties, inflated by max(1, Birge), for a weighted
    fit; from the scatter about the curve for an unweighted one -- see
    _absolute_covariance and _residual_covariance.
    """
    channels = np.asarray(channels, dtype=float)
    energies = np.asarray(energies, dtype=float)
    if channels.size != energies.size:
        raise CalibrationError("Each channel needs exactly one energy")

    weights = None
    if channel_errors is not None:
        errors = np.asarray(channel_errors, dtype=float)
        if errors.size != channels.size:
            raise CalibrationError("Each channel needs exactly one uncertainty")
        if np.all(np.isfinite(errors)) and np.all(errors > 0.0):
            weights = 1.0 / errors

    degree = 2 if quadratic else 1
    needed = degree + 1
    if channels.size < needed:
        raise CalibrationError(
            f"A {'quadratic' if quadratic else 'linear'} calibration needs at least "
            f"{needed} assigned peaks; {channels.size} given"
        )
    if len(set(channels.tolist())) < needed:
        # Two peaks at the same channel constrain one point, not two, and
        # numpy would return a fit with a silently meaningless slope.
        raise CalibrationError(
            "Assigned peaks must be at different channels to determine a calibration"
        )

    coefficients = np.polyfit(channels, energies, degree, w=weights)
    if not np.all(np.isfinite(coefficients)):
        raise CalibrationError("Could not determine a calibration from those points")
    fit_weights = None  # None: the 1/sigma_ch weights, computed as before
    literature = _usable_literature(energy_errors, channels.size)
    if weights is not None and literature is not None:
        coefficients, fit_weights = _weight_by_total(
            channels, energies, degree, 1.0 / weights, literature, coefficients)

    # polyfit returns highest power first; this app stores lowest first.
    lowest_first = [float(v) for v in coefficients[::-1]]
    if not quadratic:
        lowest_first.append(0.0)
    a, b, c = lowest_first
    fitted = Calibration(kind="quadratic" if quadratic else "linear", a=a, b=b, c=c)

    # Coefficient uncertainties. A covariance is a nicety: failing to get
    # one must never cost the user the calibration itself, hence the broad
    # fallbacks to () below.
    try:
        if weights is not None:
            covariance = _absolute_covariance(
                fitted, channels, energies, 1.0 / weights, literature, degree,
                fit_weights)
        else:
            covariance = _residual_covariance(channels, energies, degree)
    except (np.linalg.LinAlgError, ValueError):
        covariance = None
    errors, stored = (), ()
    if covariance is not None:
        diagonal = np.diag(covariance)
        if np.all(np.isfinite(covariance)) and np.all(diagonal >= 0.0):
            errors = tuple(float(v) for v in np.sqrt(diagonal))
            stored = _as_tuples(covariance)
    return Calibration(kind=fitted.kind, a=a, b=b, c=c,
                       coefficient_errors=errors, covariance=stored)


def _as_tuples(matrix):
    return tuple(tuple(float(v) for v in row) for row in np.asarray(matrix, dtype=float))


#: At most this many re-weightings in _weight_by_total.
_TOTAL_WEIGHT_ITERATIONS = 5
#: ...stopping early once no fitted energy moves by more than this
#: fraction of its point's total uncertainty.
_TOTAL_WEIGHT_TOLERANCE = 1e-9


def _usable_literature(energy_errors, count):
    """The literature uncertainties as an array, anything missing, zero,
    negative or non-finite taken as 0 (an energy typed with no error is
    an honest 'nothing beyond the centroid'), or None when none is
    positive or the count does not match -- the cases in which from_points
    behaves exactly as without them."""
    if energy_errors is None:
        return None
    extra = np.asarray(energy_errors, dtype=float)
    if extra.size != count:
        return None
    extra = np.where(np.isfinite(extra) & (extra > 0.0), extra, 0.0)
    return extra if np.any(extra > 0.0) else None


def _weight_by_total(channels, energies, degree, sigma_ch, literature, coefficients):
    """(coefficients, weights) of the fit weighted by each point's TOTAL
    energy uncertainty, sqrt((dE/dch * sigma_ch)**2 + dE_lit**2).

    dE/dch is the fit's own slope at the point, so this is a fixed-point
    iteration. The rule: start from the 1/sigma_ch fit (`coefficients`,
    highest power first, as polyfit returns them); take the slope at each
    point from the current coefficients, refit with 1/sigma_total, and
    repeat -- at most _TOTAL_WEIGHT_ITERATIONS times, stopping as soon as
    no fitted energy moves by more than _TOTAL_WEIGHT_TOLERANCE of its
    point's total uncertainty. It converges fast: the weights depend on
    the slope only through dE/dch, which one refit changes by a part in a
    thousand or so, so each pass shrinks the change by about that factor
    and two or three passes reach the tolerance.

    If a pass meets a point with no total uncertainty at all (a
    quadratic's turning point with no literature error) or a non-finite
    refit, the iteration stops and the last good fit stands -- the
    1/sigma_ch one if that was the first pass.
    """
    weights = 1.0 / sigma_ch
    for _ in range(_TOTAL_WEIGHT_ITERATIONS):
        slope = np.polyval(np.polyder(coefficients), channels)
        total = np.sqrt((slope * sigma_ch) ** 2 + literature ** 2)
        if not np.all(np.isfinite(total)) or np.any(total <= 0.0):
            break
        refit = np.polyfit(channels, energies, degree, w=1.0 / total)
        if not np.all(np.isfinite(refit)):
            break
        moved = np.max(np.abs(np.polyval(refit, channels)
                              - np.polyval(coefficients, channels)) / total)
        coefficients, weights = refit, 1.0 / total
        if moved <= _TOTAL_WEIGHT_TOLERANCE:
            break
    return coefficients, weights


def _absolute_covariance(fitted, channels, energies, sigma_ch, literature, degree,
                         fit_weights=None):
    """Covariance of the weighted fit, lowest power first, from what the
    points are KNOWN to -- inflated by max(1, Birge**2).

    This used to be numpy's residual-scaled covariance, which multiplies
    by chi2/ndf whatever its value. At a handful of points chi2/ndf
    scatters wildly, and a fit that happens to pass close to its points
    reported coefficients known far better than the centroids allow: the
    pull std of b was 71 for a line through three points and 201 for a
    quadratic through four (v7.3.0 audit, S5). Now the covariance starts
    from the centroid errors and is scaled only UP, by the Birge ratio
    chi2/ndf when that exceeds 1 -- the inflate-only rule (PDG) the
    efficiency fit already follows. Whenever chi2/ndf > 1 the result is
    the same number the old estimate gave; only the shrinking is gone.

    The errors are on the CHANNEL but the fit is of energy, so each point's
    energy error is |dE/dch| * sigma_ch at that point -- for a quadratic the
    slope differs along the range. `literature` (from _usable_literature,
    or None) adds each line's own uncertainty in quadrature, giving the
    total energy variances S. The covariance is the sandwich
    (X^T W X)^-1 X^T W S W X (X^T W X)^-1 with W the weights the fit
    actually used (`fit_weights`; 1/sigma_ch when omitted): the exact
    covariance of that estimator. With only centroid errors the weights
    are 1/sigma_ch, and for a line, whose slope is one constant, this is
    the textbook b**2 (X^T W X)^-1. With literature errors the weights
    are 1/sqrt(S) from _weight_by_total's last pass, so the sandwich is
    (X^T S^-1 X)^-1 to within the iteration's tolerance. The chi2 behind
    the Birge inflation uses the same S.

    At exactly the minimum number of points there is no chi2 to inflate
    by, and the absolute covariance is reported as it stands: two
    centroids known to 0.1 channel fix a line to a known precision even
    though nothing is left over to test it with.
    """
    root_w = 1.0 / sigma_ch if fit_weights is None else np.asarray(fit_weights, dtype=float)
    slope = np.asarray(fitted.derivative(channels), dtype=float)
    variance = (slope * sigma_ch) ** 2
    if literature is not None:
        variance = variance + literature ** 2
    if not np.all(np.isfinite(variance)) or np.any(variance <= 0.0):
        # A point at a quadratic's turning point maps its channel error to
        # no energy error at all -- no absolute scale exists there.
        return _residual_covariance(channels, energies, degree, root_w)

    # Solve in scaled channels t = x / scale: x**2 at 16k channels makes
    # the normal equations of a quadratic numerically hopeless otherwise.
    scale = float(np.max(np.abs(channels))) or 1.0
    design = np.vander(channels / scale, degree + 1, increasing=True)
    solver = np.linalg.pinv(design * root_w[:, None]) * root_w[None, :]
    covariance = solver @ np.diag(variance) @ solver.T
    unscale = np.diag([scale ** -power for power in range(degree + 1)])
    covariance = unscale @ covariance @ unscale

    dof = channels.size - (degree + 1)
    if dof > 0:
        chi2 = float(np.sum((energies - fitted.apply(channels)) ** 2 / variance))
        covariance = covariance * max(1.0, chi2 / dof)
    return covariance


def _residual_covariance(channels, energies, degree, weights=None):
    """numpy's residual-scaled covariance of the fit, lowest power first,
    or None at the minimum number of points -- the estimate every version
    before 7.3.1 reported.

    The fallback when the centroid errors are unusable (so the fit is
    unweighted) and there is no absolute scale to start from: the scatter
    of the points about the line is then the only estimate there is. At
    exactly the minimum the fit interpolates and there is no scatter, so
    nothing is reported rather than a fabricated zero. (Also the fallback
    for a weighted fit with a point at a quadratic's turning point; see
    _absolute_covariance.)
    """
    if channels.size <= degree + 1:
        return None
    _, covariance = np.polyfit(channels, energies, degree, w=weights, cov=True)
    return np.asarray(covariance, dtype=float)[::-1, ::-1]


def turning_point(calibration):
    """The channel at which a quadratic calibration reverses direction,
    or None when it never does (a line, or c == 0).

    E = a + b*ch + c*ch**2 has dE/dch = b + 2c*ch, which is zero at
    ch = -b/(2c). Either side of that channel the energy axis runs the
    opposite way, so a calibration whose turning point falls INSIDE a
    spectrum's channel range folds that axis back on itself: two
    different channels share one energy, and converting an energy back
    to a channel has two answers.

    That is not a hypothetical. `from_points` fits whatever points it is
    given, and a mistyped energy or a peak assigned to the wrong line can
    produce a parabola that turns inside the data -- it will still pass
    through the assigned points, so the coefficients and even the
    residuals can look reasonable. A randomised sweep of quadratic
    calibrations hit exactly this: `invert` returned the OTHER branch,
    which is not a bug in the inversion (both channels genuinely have
    that energy) but a sign the calibration itself is unusable over the
    range in question.

    Returned as a plain channel number so the caller can decide what
    counts as "inside the range" -- this module knows nothing about how
    many channels any particular spectrum has.
    """
    if calibration is None or calibration.c == 0.0:
        return None
    return -calibration.b / (2.0 * calibration.c)


def residuals(calibration, channels, energies):
    """Assigned energy minus what the calibration predicts, per point.

    Worth showing rather than just the coefficients: a single mistyped
    energy, or a peak assigned to the wrong line, moves the whole fit and
    is obvious in the residuals while being invisible in a and b."""
    channels = np.asarray(channels, dtype=float)
    energies = np.asarray(energies, dtype=float)
    return energies - np.array([calibration.apply(ch) for ch in channels])


def write_coefficients_file(path, calibration):
    """Writes a, b (and c for a quadratic) to `path`, one per line, with
    repr() so read_coefficients_file gets back the very same floats. The
    line count carries the kind; there is no header. Raises OSError."""
    values = [calibration.a, calibration.b]
    if calibration.kind == "quadratic":
        values.append(calibration.c)
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write("".join(f"{repr(float(v))}\n" for v in values))


def read_coefficients_file(path):
    """Reads a, b (and c) from `path`, one coefficient per line, blank
    lines ignored. Two numbers mean a linear calibration, three a
    quadratic one: the count says the kind. Raises CalibrationFileError on
    any other count, non-numeric content, or an unreadable file."""
    try:
        with open(path, "r", encoding="utf-8-sig") as f:
            lines = [line.strip() for line in f if line.strip()]
    except OSError as exc:
        reason = exc.strerror or str(exc)
        raise CalibrationFileError(f"Could not read {path}: {reason}") from exc
    except UnicodeDecodeError as exc:
        raise CalibrationFileError(f"Could not read {path}: not a text file ({exc})") from exc
    if len(lines) not in (2, 3):
        raise CalibrationFileError(
            f"Expected 2 (linear) or 3 (quadratic) coefficients, one per "
            f"line, found {len(lines)} in {path}"
        )
    try:
        values = [float(line) for line in lines]
    except ValueError as exc:
        raise CalibrationFileError(f"Non-numeric value in {path}: {exc}") from exc
    # float() accepts "nan"/"inf"/"-inf" as valid numbers, so the parse
    # above can succeed on a corrupted file and still yield a coefficient
    # set that makes every displayed energy NaN. Calibration.__post_init__
    # rejects these too, but only once the user presses OK -- catching it
    # here names the offending file in the message instead.
    for value in values:
        if not math.isfinite(value):
            raise CalibrationFileError(
                f"Non-finite coefficient ({value!r}) in {path}: "
                "calibration coefficients must be finite numbers"
            )
    return values
