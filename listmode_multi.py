"""Sorting three or more detectors in one gamma-gamma sort (7.5.0).

How many detectors there are is never asked: step 1 reads them from the
list-mode data (every digitizer input with events, listmode_io's detector
ids) and, with more than two, sorts them all. This module holds what that
needs beyond the two-detector sort, with no GUI in it:

- **One gain reference.** Every other detector d has its own map
  P_d onto the reference's ADC scale, made exactly as the two-detector
  gain match is (gain_match), so every detector pair can be added into one
  matrix.

- **Every detector with every other one.** N detectors give N(N-1)/2
  detector pairs. A coincidence of two of them is one count, at column
  E(X), row E(Y), where X is the detector later in the list (reference
  first, then ascending). Two events of the same detector never pair. The
  sum of the pairs is NOT symmetrized, as for two detectors: Symmetrize
  does that afterwards, to the subtracted matrix.

- **One time axis.** Cable lengths and electronics give every detector
  its own time offset, so without a correction the summed time spectrum
  has one prompt peak per detector pair and no single prompt window fits.
  align_times measures the prompt position of every detector pair that
  shows one and solves for the offsets o_d (the reference's is 0) by
  weighted least squares, d_XY = o_X - o_Y; they are rounded to whole
  timestamp ticks, so dt stays on the tick grid the windows count in.

- **One weight.** After the alignment every detector pair is summed over
  the same prompt and random bins of the same range, and the random rate
  of each is flat, so w = N_prompt / N_random holds for each and for their
  sum: S = P - w R as before.
"""

import dataclasses
import math

import numpy as np

import gain_match
import gain_shift
import peak_search
from listmode_io import channel_label
from listmode_sort import (
    MatrixSort, Singles, SortError, dt_bin_index, sort_matrix, window_mask,
)

#: Half-width of the window a prompt peak is looked for and centred in.
PROMPT_HALF_WIDTH_PS = 30_000
#: A prompt peak must hold at least this many pairs, ...
MIN_PROMPT_PAIRS = 10
#: ... and be this improbable as a fluctuation of the randoms anywhere in
#: the range (Poisson tail times the number of independent windows).
MAX_FALSE_PROMPT = 1e-6

#: First words of the seed sequences, so that no two uses share a stream.
_SEED_MATRIX, _SEED_SHIFT, _SEED_SINGLES = 1, 2, 3


def detector_order(channels, reference):
    """The sort's detector list: the reference, then the others ascending."""
    reference = int(reference)
    return (reference,) + tuple(sorted({int(c) for c in channels} - {reference}))


def detector_pairs(detectors):
    """[(X, Y)] of every detector pair, X the later one in the list."""
    return [(detectors[i], detectors[j])
            for i in range(1, len(detectors)) for j in range(i)]


def pair_label(x, y):
    return f"{channel_label(x)}-{channel_label(y)}"


# ---------------------------------------------------------------- time offsets


@dataclasses.dataclass
class TimeAlignment:
    """What align_times found. `offsets` (ps, whole ticks, one per
    detector); `measured` says which detectors' offsets rest on a prompt
    peak (the reference counts as measured); `peaks` is
    {(X, Y): (prompt position ps, pairs in it above the randoms)}."""
    detectors: tuple
    offsets: tuple
    measured: tuple
    peaks: dict

    def text(self):
        parts = []
        for d, o, m in zip(self.detectors[1:], self.offsets[1:], self.measured[1:]):
            parts.append(f"{channel_label(d)} " + (
                f"{o / 1000:+g} ns" if m else "not measured (no prompt peak), left as it is"))
        return f"Time offsets against {channel_label(self.detectors[0])}: " + ", ".join(parts) + "."


def prompt_position(dt, granularity_ps, max_dt_ps):
    """(position in ps, pairs above the randoms) of the prompt peak in the
    dt values `dt`, or None when no window holds significantly more pairs
    than the randoms explain.

    In whole ticks: the fullest window of 2h + 1 ticks is found, then
    re-centred on the mean of what it holds until it stays put. A window
    symmetric in ticks leaves a flat random floor with no pull on the mean."""
    g = int(granularity_ps)
    k = int(max_dt_ps) // g
    b = np.sort(dt_bin_index(dt, g))
    b = b[(b >= -k) & (b <= k)]
    if b.size < MIN_PROMPT_PAIRS:
        return None
    h = max(1, int(round(PROMPT_HALF_WIDTH_PS / g)))
    width = 2 * h + 1
    count = np.searchsorted(b, b + width, side="left") - np.arange(b.size)
    centre = int(b[int(np.argmax(count))]) + h

    def inside(c, half):
        return np.searchsorted(b, [c - half, c + half + 1], side="left")

    for _ in range(50):
        lo, hi = inside(centre, h)
        if hi <= lo:
            return None
        new = int(round(float(b[lo:hi].mean())))
        if new == centre:
            break
        centre = new
    lo, hi = inside(centre, h)
    n = int(hi - lo)
    # Randoms: everything beyond three half-widths of the peak.
    flo, fhi = inside(centre, 3 * h)
    away_bins = (2 * k + 1) - (min(k, centre + 3 * h) - max(-k, centre - 3 * h) + 1)
    # With no room beside the peak there is no random level to test against.
    if away_bins < width or n < MIN_PROMPT_PAIRS:
        return None
    expected = max(b.size - int(fhi - flo), 1) * width / away_bins
    from scipy.stats import poisson
    windows = max(1.0, (2 * k + 1) / width)
    # The scan slides tick by tick, so it tries more than the independent
    # windows; the factor 10 covers that, and the threshold has room.
    if poisson.sf(n - 1, expected) * windows * 10 > MAX_FALSE_PROMPT:
        return None
    return float(b[lo:hi].mean()) * g, float(n - expected)


def align_times(pairs, granularity_ps, max_dt_ps):
    """TimeAlignment from a DetectorPairs made with no offsets."""
    detectors = pairs.detectors
    n = len(detectors)
    code = pairs.ix.astype(np.int32) * n + pairs.iy
    order = np.argsort(code, kind="stable")
    edges = np.searchsorted(code[order], np.arange(n * n + 1))
    rows, values, weights, peaks = [], [], [], {}
    for i in range(1, n):
        for j in range(i):
            c = i * n + j
            found = prompt_position(pairs.dt[order[edges[c]:edges[c + 1]]],
                                    granularity_ps, max_dt_ps)
            if found is None:
                continue
            position, net = found
            peaks[(detectors[i], detectors[j])] = (position, net)
            rows.append((i, j))
            values.append(position)
            weights.append(math.sqrt(max(net, 1.0)))
    # Only detectors tied to the reference through prompt peaks, directly
    # or by way of others, have an offset.
    linked = {0}
    grew = True
    while grew:
        grew = False
        for i, j in rows:
            if (i in linked) != (j in linked):
                linked |= {i, j}
                grew = True
    offsets = np.zeros(n)
    used = [k for k, (i, _j) in enumerate(rows) if i in linked]
    if used:
        free = sorted(linked - {0})
        column = {d: k for k, d in enumerate(free)}
        a = np.zeros((len(used), len(free)))
        y = np.zeros(len(used))
        for r, k in enumerate(used):
            i, j = rows[k]
            if i in column:
                a[r, column[i]] += weights[k]
            if j in column:
                a[r, column[j]] -= weights[k]
            y[r] = values[k] * weights[k]
        offsets[free] = np.linalg.lstsq(a, y, rcond=None)[0]
    g = int(granularity_ps)
    whole = tuple(int(round(o / g)) * g for o in offsets)
    return TimeAlignment(tuple(detectors), whole,
                         tuple(k in linked for k in range(n)), peaks)


# --------------------------------------------------------------- gain matching


def match_detector(peaks, reference_peaks, cutoff, nchan, source_lines=None,
                   source=None):
    """(GainMatch, note) of one detector's fitted `peaks` onto the
    reference's, with the choices the two-detector step 3 starts from:
    pairs the matcher doubts and pairs below `cutoff` left out, order 2
    with at least four pairs. One thing is stricter, because nobody looks
    at each map before it is used: a quadratic that leaves the straight
    line by more than a peak width outside the pairs -- where that step
    warns -- gives way to the straight line, and `note` says so. Raises
    gain_match.GainMatchError with the reason when there is no map."""
    from gain_match_dialog import extrapolation_check

    paired = gain_match.pair_peaks(peaks, reference_peaks, source_lines)
    if not paired.ok:
        raise gain_match.GainMatchError(
            f"the peaks could not be paired: {paired.reason}")
    pairs = [dataclasses.replace(p) for p in paired.pairs]
    for p in pairs:
        p.included = bool(p.matcher_ok and p.ch0 >= float(cutoff))
    linear = gain_match.fit_gain([dataclasses.replace(p) for p in pairs], order=1,
                                 source=source, nchan=nchan)
    if sum(p.included for p in pairs) < gain_match.MIN_PAIRS_QUADRATIC:
        return linear, ""
    try:
        quadratic = gain_match.fit_gain(pairs, order=2, source=source, nchan=nchan)
    except gain_match.GainMatchError:
        return linear, "straight line: the quadratic turns over inside the range"
    check = extrapolation_check(quadratic, linear, pairs, nchan)
    if check is not None and check.warn:
        return linear, (f"straight line: the quadratic leaves it by "
                        f"{check.deviation:.0f} channels outside the pairs")
    return quadratic, ""


def match_all(spectra, detectors, sensitivity, cutoff, nchan, source_lines=None,
              source=None, anchor_spectra=None, progress=lambda d, t: None):
    """({detector: GainMatch}, {detector: note or reason}) for every
    detector but the first, the reference. `spectra` is {detector: counts}.
    A detector that cannot be matched is missing from the first dict and
    has its reason in the second; the others are not affected.
    `anchor_spectra` (file 1's singles) re-anchors each map to that file's
    own lines when `spectra` are a calibration run's
    (gain_match.anchor_to_data)."""
    detectors = tuple(detectors)
    total = len(detectors)
    progress(0, total)
    reference_peaks = gain_match.find_peaks(_padded(spectra[detectors[0]], nchan),
                                            sensitivity)
    progress(1, total)
    gains, notes = {}, {}
    for k, d in enumerate(detectors[1:], 2):
        try:
            peaks = gain_match.find_peaks(_padded(spectra[d], nchan), sensitivity)
            gain, note = match_detector(peaks, reference_peaks, cutoff, nchan,
                                        source_lines, source)
            if anchor_spectra is not None:
                anchored, why = gain_match.anchor_to_data(
                    gain, _padded(anchor_spectra[d], nchan),
                    _padded(anchor_spectra[detectors[0]], nchan),
                    sensitivity, cutoff, nchan)
                if anchored is None:
                    note = "; ".join(t for t in (note, f"not re-anchored ({why})") if t)
                else:
                    gain = anchored
            gains[d] = gain
            notes[d] = note
        except gain_match.GainMatchError as exc:
            notes[d] = str(exc)
        progress(k, total)
    return gains, notes


def _padded(counts, nchan):
    counts = np.asarray(counts, dtype=float).ravel()
    if counts.size < nchan:
        counts = np.concatenate([counts, np.zeros(int(nchan) - counts.size)])
    return counts


# ------------------------------------------------------ gain shifts (files 2-)


@dataclasses.dataclass
class FileShifts:
    """One later file's gain shift, per detector: {detector:
    gain_shift.AxisShift}, measured under `key` (shifts_key). `use` is the
    user's choice for the file. A detector whose shift could not be
    measured is sorted uncorrected; the others of the file are corrected."""
    path: str
    axes: dict
    key: tuple
    use: bool = True

    def axis(self, detector):
        """The map to apply to `detector`, or None."""
        a = self.axes.get(int(detector))
        return a.shift if self.use and a is not None and a.ok else None


def detector_cutoff(session, detector, cutoff):
    """The low-channel `cutoff` (reference channels) in `detector`'s own
    channels, through the straight-line part of its map."""
    gain = session.gains.get(int(detector))
    return float(cutoff) if gain is None else gain_match.x_cutoff(gain, cutoff)


def shifts_key(session, sensitivity, cutoff):
    """What a measured FileShifts depends on: file 1, the search settings
    and the cutoff in each detector's channels."""
    return (str(session.path), round(float(sensitivity), 6), tuple(
        (int(d), round(detector_cutoff(session, d, cutoff), 3))
        for d in session.detectors))


def current_shifts_key(session):
    state = session.multi_gain_state
    return shifts_key(session, state.get("sensitivity", peak_search.DEFAULT_SENSITIVITY),
                      state.get("cutoff", 0.0))


def measure_shifts(session, singles_of, sensitivity, cutoff,
                   progress=lambda d, t: None):
    """{path: FileShifts} of the later files in `singles_of` ({path:
    Singles}), each detector against the peaks of the same detector in
    file 1 (its own lines, whatever the gain match was made on)."""
    nchan = int(session.nchan)
    key = shifts_key(session, sensitivity, cutoff)
    total = len(session.detectors) * (1 + len(singles_of))
    done = 0
    out = {p: FileShifts(str(p), {}, key) for p in singles_of}
    for d in session.detectors:
        d = int(d)
        low = detector_cutoff(session, d, cutoff)
        try:
            found = gain_match.find_peaks(_padded(session.singles[d], nchan), sensitivity)
            reference = sorted((p for p in found if p.centroid >= low),
                               key=lambda q: q.centroid)
        except gain_match.GainMatchError:
            reference = []
        done += 1
        progress(done, total)
        for path, singles in singles_of.items():
            out[path].axes[d] = gain_shift.measure_axis(
                _padded(singles[d], nchan), reference, sensitivity, low, nchan)
            done += 1
            progress(done, total)
    return out


def tracked_shifts(session, path):
    """The FileShifts to sort later file `path` with, or None when the
    shifts are not tracked. Raises when it was not measured against what
    step 3 shows now, like ListModeSession.tracked_shift."""
    if not session.track_gain_shift:
        return None
    shifts = session.detector_shifts.get(str(path))
    if shifts is None or shifts.key != current_shifts_key(session):
        raise gain_shift.GainShiftError(
            f"The gain shift of {path} has not been measured against the "
            f"current gain match; go back to step 3 and measure it, or turn "
            f"tracking off there.")
    return shifts


# -------------------------------------------------------------------- sorting


def check_gains(session):
    """Raise unless every detector but the reference is matched or skipped."""
    missing = [d for d in session.detectors[1:]
               if d not in session.gains and d not in session.gain_skips]
    if missing:
        raise SortError(
            "Gain matching has not been done for "
            + ", ".join(channel_label(d) for d in missing)
            + "; go back to step 3, or skip it there explicitly.")


def event_map(session, detector, shifts=None):
    """The one map (a GainMatch) from `detector`'s recorded channels to
    the reference's scale: its gain match after its file's gain shift, one
    of them, or None when there is nothing to apply."""
    detector = int(detector)
    gain = None if detector in session.gain_skips else session.gains.get(detector)
    shift = None if shifts is None else shifts.axis(detector)
    if gain is None or shift is None:
        return gain if shift is None else shift
    return gain_shift.composed_x_map(gain, shift)


def _mapped(session, energies, ranks, maps, seed):
    """`energies` on the reference's scale, each by its detector's map
    with a dither stream of its own; -1 for what leaves the range."""
    out = np.asarray(energies).astype(np.int64)
    n = int(session.nchan)
    for r, m in enumerate(maps):
        if m is None:
            continue
        idx = np.flatnonzero(ranks == r)
        if idx.size:
            channels, ok = m.apply(out[idx], seed=list(seed) + [r], nchan=n)
            out[idx] = np.where(ok, channels, -1)
    return out


def sort_file_pairs(session, pairs, seed, index, shifts=None, per_pair=False,
                    progress=lambda fraction: None):
    """(P, R, counts, {(X, Y): (P, R)}) of one file's DetectorPairs: the
    prompt and random MatrixSort of all detector pairs added up, the
    file's counts (listmode_output_dialog's per-file dict) and, with
    `per_pair`, each detector pair's own two. The sum and the parts come
    from the same mapped channels, so they add up exactly."""
    s = session
    check_gains(s)
    nchan = int(s.nchan)
    g = int(s.granularity_ps)
    detectors = pairs.detectors
    n = len(detectors)
    maps = [event_map(s, d, shifts) for d in detectors]
    wanted = [(i, j) for i in range(1, n) for j in range(i)]
    sums, parts = [], {(detectors[i], detectors[j]): [] for i, j in wanted}
    in_window, by_pair = [], {pair_label(detectors[i], detectors[j]): [] for i, j in wanted}
    for w, windows in enumerate((s.prompt_window, s.random_windows)):
        mask = window_mask(pairs.dt, windows, g)
        in_window.append(int(np.count_nonzero(mask)))
        ix, iy = pairs.ix[mask], pairs.iy[mask]
        x = _mapped(s, pairs.ex[mask], ix, maps, (seed, _SEED_MATRIX, index, w, 0))
        y = _mapped(s, pairs.ey[mask], iy, maps, (seed, _SEED_MATRIX, index, w, 1))
        sums.append(sort_matrix(x, y, shape=(nchan, nchan)))
        progress(0.35 + 0.35 * w)
        code = ix.astype(np.int32) * n + iy
        each = np.bincount(code, minlength=n * n)
        for i, j in wanted:
            by_pair[pair_label(detectors[i], detectors[j])].append(int(each[i * n + j]))
        if per_pair:
            order = np.argsort(code, kind="stable")
            edges = np.searchsorted(code[order], np.arange(n * n + 1))
            for i, j in wanted:
                c = i * n + j
                sel = order[edges[c]:edges[c + 1]]
                parts[(detectors[i], detectors[j])].append(
                    sort_matrix(x[sel], y[sel], shape=(nchan, nchan)))
        progress(0.5 + 0.5 * w)
    P, R = sums
    counts = {
        "pairs_in_windows": {"prompt": in_window[0], "random": in_window[1]},
        "totals": {"prompt": int(P.matrix.total()), "random": int(R.matrix.total())},
        "dropped": {"prompt": int(P.dropped), "random": int(R.dropped)},
        "detector_pairs": {name: {"prompt": c[0], "random": c[1]}
                           for name, c in by_pair.items()},
        "seeds": {"file_index": int(index)},
    }
    return P, R, counts, ({k: tuple(v) for k, v in parts.items()} if per_pair else {})


def add_sorts(a, b):
    """Two MatrixSort added."""
    from listmode_sort import add_matrices
    return MatrixSort(add_matrices(a.matrix, b.matrix), a.dropped + b.dropped)


def corrected_singles(session, singles, shifts, seed, index):
    """A later file's singles with each detector's gain shift taken out
    (still on that detector's own scale)."""
    hists = dict(singles.items())
    overflow = dict(singles.overflow)
    for r, d in enumerate(session.detectors):
        m = shifts.axis(d)
        if m is None:
            continue
        mapped, below, above = m.map_histogram(
            np.asarray(singles[d]), seed=[seed, _SEED_SHIFT, index, r],
            nchan=int(session.nchan))
        hists[d] = mapped
        overflow[d] = int(overflow.get(d, 0)) + int(below + above)
    return Singles(hists, overflow=overflow, excluded=singles.excluded)


def matched_spectra(session, singles, seed):
    """([(detector, counts on the reference's scale)], below, above)."""
    out, below, above = [], 0, 0
    for r, d in enumerate(session.detectors):
        m = event_map(session, d)
        counts = np.asarray(singles[d])
        if m is not None:
            counts, lo, hi = m.map_histogram(counts, seed=[seed, _SEED_SINGLES, r],
                                             nchan=int(session.nchan))
            below, above = below + lo, above + hi
        out.append((d, counts))
    return out, below, above
