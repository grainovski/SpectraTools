"""Gain-shift tracking for a several-file list-mode sort (7.0.2).

The gain match of step 3 is always made on the FIRST file. A detector's
gain and offset drift with temperature and rate, so a later file of the
same source can see the same lines a few channels away from where the
first file saw them. Summed without correction, each line is broadened
in the matrix by the drift between the files, and a gate set on the
first file's position catches a different part of each file's peak.

Tracking puts every later file back onto the first file's scale, both
detectors separately:

    Y (CH0, the gain reference): y_ref  = D0(y_file)
    X (CH1, the mapped one):     ch0'   = P(D1(x_file))

where D0 and D1 are straight lines fitted, per file, from the peaks the
later file shows to the same peaks in the first file, and P is step 3's
gain map. The reference peaks are exactly the INCLUDED pairs of step 3's
gain match -- the lines the user already accepted as lines both detectors
see -- so tracking needs nothing the user has not already checked: the
CH0 centroids of those pairs for D0, the CH1 centroids for D1.

Each later file's singles are searched with gain_match.find_peaks, and
its peaks are paired with the reference peaks by gain_match.pair_peaks,
the same pairing machinery as step 3, which refuses rather than guesses.
D is always order 1: a drift is a change of gain and offset, and Na-22's
two lines fix a straight line and nothing more.

Like gain_match, Qt-free and pure, so every step is tested against
spectra whose drift is known. The dialog (gain_shift_dialog) shows a
table of the results and lets the user decide per file before anything
is sorted.
"""

import dataclasses
import math

import numpy as np

import gain_match
import peak_search

#: Seeds of the Y-axis dither of a tracked later file sit this far from
#: the file's X seeds (listmode_output_dialog.file_seeds), and the
#: singles' corrections a further step away: streams of their own, apart
#: from the X dither (seed, seed + 1 per file, stride 3), the .mtx
#: rounding (seed + 2) and the singles (seed + 1000).
Y_SEED_OFFSET = 500_000
SINGLES_SHIFT_SEED_OFFSET = 700_000


class GainShiftError(ValueError):
    """A gain shift that cannot be measured or applied, with a message
    meant for the user."""


# ---------------------------------------------------------------- reference


#: Where the tracking reference comes from: the gain match's included
#: pairs (the lines both detectors see) or file 1's own peaks (needed when
#: the gain match was made on another source than the data files).
GAIN_PAIRS = "gain pairs"
FIRST_FILE = "first file"


@dataclasses.dataclass
class Reference:
    """The peaks later files are measured against, per detector (x = CH1,
    y = CH0), with the key that says what they were taken from."""

    mode: str
    key: tuple
    x: list
    y: list


def reference_key(gain, mode=GAIN_PAIRS, first_path=None, sensitivity=None,
                  cutoff=None):
    """What a measured shift depends on: in GAIN_PAIRS mode the included
    pairs' centroids of step 3's gain match, in FIRST_FILE mode file 1's
    path with the sensitivity and cutoff its peaks were searched with
    (None: the defaults) and the X cutoff the gain's straight-line part
    carries that cutoff to (file 1's and the later files' CH1 peaks are
    kept above it, so a new gain match changes them). A different key means the shifts were measured against other
    reference peaks and must be measured again. None without a gain."""
    if gain is None:
        return None
    if mode == FIRST_FILE:
        sens = peak_search.DEFAULT_SENSITIVITY if sensitivity is None else sensitivity
        low = float(0.0 if cutoff is None else cutoff)
        return (FIRST_FILE, str(first_path), round(float(sens), 6), round(low, 6),
                round(float(gain_match.x_cutoff(gain, low)), 6))
    return tuple((round(float(p.ch1), 6), round(float(p.ch0), 6))
                 for p in gain.pairs if p.included)


def reference_peaks(gain, axis):
    """The reference peaks of `axis` ("x" = the mapped channel's CH1
    centroids, "y" = the reference channel's CH0 centroids) as
    gain_match.GainPeak, from the gain match's included pairs."""
    if axis not in ("x", "y"):
        raise ValueError(f"axis must be 'x' or 'y', not {axis!r}")
    out = []
    for p in gain.pairs:
        if not p.included:
            continue
        if axis == "x":
            c, e, f, a = p.ch1, p.ch1_err, p.fwhm1, p.area1
        else:
            c, e, f, a = p.ch0, p.ch0_err, p.fwhm0, p.area0
        out.append(gain_match.GainPeak(
            centroid=float(c), centroid_err=float(e),
            fwhm=float(f) if math.isfinite(f) else float("nan"),
            area=float(a) if math.isfinite(a) else 1.0,
            area_err=float("nan")))
    return sorted(out, key=lambda q: q.centroid)


def pairs_reference(gain):
    """Reference of the gain match's included pairs."""
    return Reference(GAIN_PAIRS, reference_key(gain),
                     reference_peaks(gain, "x"), reference_peaks(gain, "y"))


def first_file_reference(path, singles, gain, x_channel=1, y_channel=0,
                         nchan=gain_match.DEFAULT_NCHAN,
                         sensitivity=peak_search.DEFAULT_SENSITIVITY, cutoff=0.0):
    """Reference of file 1's own peaks, found in its `singles` above the
    cutoffs (the X cutoff carried through the gain's straight-line part,
    as measure_file does)."""
    if gain is None:
        raise GainShiftError("Gain shifts are measured against step 3's gain "
                             "match; there is none.")
    if singles is None:
        raise GainShiftError("file 1's singles are not sorted yet")
    n = int(nchan)
    x_cutoff = gain_match.x_cutoff(gain, cutoff)
    found = {}
    for axis, channel, low in (("y", y_channel, float(cutoff)),
                               ("x", x_channel, x_cutoff)):
        try:
            peaks = gain_match.find_peaks(_padded(singles[int(channel)], n), sensitivity)
        except gain_match.GainMatchError as exc:
            raise GainShiftError(f"file 1, {axis.upper()} detector: {exc}") from exc
        found[axis] = sorted((p for p in peaks if p.centroid >= low),
                             key=lambda q: q.centroid)
        if len(found[axis]) < 2:
            raise GainShiftError(
                f"file 1 shows only {len(found[axis])} peak(s) above channel "
                f"{low:g} in the {axis.upper()} detector; at least two are needed")
    return Reference(FIRST_FILE, reference_key(gain, FIRST_FILE, path, sensitivity, cutoff),
                     found["x"], found["y"])


# ---------------------------------------------------------------- measuring


@dataclasses.dataclass
class AxisShift:
    """One detector of one later file: the map D (a GainMatch of order 1
    from the file's channels to the first file's, None when it could not
    be measured), the pairs it was fitted to (ch1 = this file's centroid,
    ch0 = the first file's), and the reason when it failed."""

    shift: object = None            # gain_match.GainMatch or None
    pairs: list = dataclasses.field(default_factory=list)
    reason: str = None
    n_found: int = 0                # peaks found in this file's spectrum

    @property
    def ok(self):
        return self.shift is not None

    def shifts_at_lines(self):
        """[(reference centroid, reference - file centroid)] of the
        included pairs: how far each line moved, in channels, positive
        when the line sits LOWER in this file than in the first."""
        return [(float(p.ch0), float(p.ch0 - p.ch1)) for p in self.pairs if p.included]

    def largest_shift(self):
        """The largest |shift| at a line, or None."""
        values = [abs(d) for _c, d in self.shifts_at_lines()]
        return max(values) if values else None


@dataclasses.dataclass
class FileShift:
    """Both detectors of one later file. `use` is the user's choice:
    apply this file's correction or sort it uncorrected. A file whose
    measurement failed in either detector cannot be used."""

    path: str
    x: AxisShift
    y: AxisShift
    key: tuple = None               # reference_key it was measured against
    use: bool = True

    @property
    def ok(self):
        return self.x.ok and self.y.ok

    @property
    def applied(self):
        return self.ok and self.use

    def status(self, x_name="CH1", y_name="CH0"):
        """One short sentence for the table."""
        if self.ok:
            return "Corrected" if self.use else "Not corrected (your choice)"
        parts = []
        if not self.y.ok:
            parts.append(f"{y_name}: {self.y.reason}")
        if not self.x.ok:
            parts.append(f"{x_name}: {self.x.reason}")
        return "Failed, not corrected -- " + "; ".join(parts)


def measure_axis(spectrum, reference, sensitivity=peak_search.DEFAULT_SENSITIVITY,
                 cutoff=0.0, nchan=gain_match.DEFAULT_NCHAN):
    """D for one detector: this file's `spectrum` against the first
    file's `reference` peaks (reference_peaks).

    Peaks below `cutoff` (the low-channel cutoff of step 3, in this
    detector's channels) are not searched for a partner: below it sit the
    threshold edge and noise, which can be the strongest "peaks" of a
    spectrum and would then decide the pairing. The pairing is
    gain_match.pair_peaks, so it refuses an ambiguous assignment. Only
    the pairs the matcher trusts are fitted; a doubted one is kept,
    unticked, for the table. Returns an AxisShift."""
    if len(reference) < 2:
        return AxisShift(reason=(f"{len(reference)} reference line(s); "
                                 f"at least two reference lines are needed"))
    try:
        found = gain_match.find_peaks(spectrum, sensitivity)
    except gain_match.GainMatchError as exc:
        return AxisShift(reason=str(exc))
    found = [p for p in found if p.centroid >= cutoff]
    if len(found) < 2:
        return AxisShift(reason=(f"only {len(found)} peak(s) found above channel "
                                 f"{cutoff:g}; at least two are needed"),
                         n_found=len(found))
    paired = gain_match.pair_peaks(found, reference)
    if not paired.ok:
        return AxisShift(reason=paired.reason, n_found=len(found))
    try:
        shift = gain_match.fit_gain(paired.pairs, order=1, source="gain shift",
                                    nchan=nchan)
    except gain_match.GainMatchError as exc:
        return AxisShift(pairs=paired.pairs, reason=str(exc), n_found=len(found))
    # The peaks of a spectrum that has lost a line can be paired one line
    # off (Na-22's backscatter peak with 511 and 511 with 1274.5).
    reason = gain_match.not_a_drift(shift)
    if reason:
        return AxisShift(pairs=list(shift.pairs), reason=reason, n_found=len(found))
    return AxisShift(shift=shift, pairs=list(shift.pairs), n_found=len(found))


def measure_file(path, singles, gain, x_channel=1, y_channel=0,
                 nchan=gain_match.DEFAULT_NCHAN,
                 sensitivity=peak_search.DEFAULT_SENSITIVITY, cutoff=0.0,
                 reference=None):
    """FileShift of one later file from its `singles` ({channel:
    counts}), against step 3's `gain`. `cutoff` is step 3's low-channel
    cutoff in CH0 channels; on X it is carried to CH1 channels through
    the inverse of the gain's straight-line part. `reference` (a Reference)
    defaults to the gain match's pairs."""
    if gain is None:
        raise GainShiftError("Gain shifts are measured against step 3's gain "
                             "match; there is none.")
    if reference is None:
        reference = pairs_reference(gain)
    n = int(nchan)
    xs = _padded(singles[int(x_channel)], n)
    ys = _padded(singles[int(y_channel)], n)
    x_cutoff = gain_match.x_cutoff(gain, cutoff)
    y = measure_axis(ys, reference.y, sensitivity, cutoff, n)
    x = measure_axis(xs, reference.x, sensitivity, x_cutoff, n)
    shift = FileShift(path=str(path), x=x, y=y, key=reference.key)
    shift.use = shift.ok
    return shift


def _padded(counts, nchan):
    counts = np.asarray(counts, dtype=float).ravel()
    if counts.size < nchan:
        counts = np.concatenate([counts, np.zeros(nchan - counts.size)])
    return counts


# ---------------------------------------------------------------- applying


def composed_x_map(gain, x_shift):
    """P(D1(x)) as one GainMatch: a later file's X channels straight onto
    CH0's scale, so each event is dithered once, by the same placement
    rule as an uncorrected file (GainMatch.apply). D1 is linear, so the
    composition keeps P's order."""
    p = np.polynomial.Polynomial(gain.coefficients)
    d = np.polynomial.Polynomial(x_shift.coefficients)
    coefficients = list(p(d).coef)
    while len(coefficients) > gain.order + 1:   # numerically zero terms
        coefficients.pop()
    while len(coefficients) < 2:
        coefficients.append(0.0)
    return gain_match.GainMatch(coefficients, source="gain match after gain shift",
                                nchan=gain.nchan)


def map_with_dither(shift, nchan, seed):
    """An x_map / y_map for listmode_sort.sort_matrix: integer channels
    through `shift` (a GainMatch) with GainMatch.apply's dither, -1 for
    those that leave 0 ... nchan-1 (dropped and counted there)."""
    n = int(nchan)

    def apply(e):
        channels, ok = shift.apply(np.asarray(e).astype(np.int64), seed=seed, nchan=n)
        return np.where(ok, channels, -1)
    return apply


def corrected_singles(singles, file_shift, x_channel, y_channel, nchan, seed):
    """A later file's singles on the first file's scales: Y through D0,
    X through D1 (still on CH1's scale -- step 3's P is applied to the
    sum afterwards, as for any file), count by count with the sort's
    dither (GainMatch.map_histogram). Other channels are kept as they
    are. Counts the correction sends off the channel range are added to
    the channel's `overflow`, as the sorter counts energies outside the
    range. Returns a listmode_sort.Singles."""
    from listmode_sort import Singles

    hists = {k: v for k, v in singles.items()}
    overflow = dict(getattr(singles, "overflow", {}) or {})
    for channel, axis, offset in ((int(y_channel), file_shift.y, 0),
                                  (int(x_channel), file_shift.x, 1)):
        counts = np.asarray(singles[channel])
        mapped, below, above = axis.shift.map_histogram(
            np.rint(counts).astype(np.int64), seed=int(seed) + offset, nchan=int(nchan))
        hists[channel] = mapped
        overflow[channel] = int(overflow.get(channel, 0)) + int(below + above)
    return Singles(hists, overflow=overflow,
                   excluded=int(getattr(singles, "excluded", 0)))


def describe(shift, x_name="CH1", y_name="CH0"):
    """The two maps as text for the table and the metadata."""
    def line(axis, name):
        if not axis.ok:
            return f"{name}: not measured"
        a, b = axis.shift.coefficients[:2]
        return f"{name}_ref = {a:+.3f} + {b:.6f}·{name}"
    return f"{line(shift.y, y_name)}; {line(shift.x, x_name)}"


def to_meta(shift):
    """The file's entry for a written matrix's metadata."""
    if shift is None:
        return "not tracked"
    if not shift.applied:
        return {"applied": False,
                "reason": "user choice" if shift.ok else "measurement failed"}
    return {"applied": True,
            "y_coefficients": list(shift.y.shift.coefficients),
            "x_coefficients": list(shift.x.shift.coefficients),
            "mapping": "channel_ref = c0 + c1 * channel_file, per detector; "
                       "X then mapped by the gain match"}
