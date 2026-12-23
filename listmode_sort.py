"""Sorting CoMPASS list-mode events into singles, a time-difference
spectrum and random-subtracted gamma-gamma matrices.

No GUI here: this is the arithmetic the v7.0.0 Sort List-Mode dialogs
drive. The plan, and the measurements behind each choice, are in
docs/superpowers/plans/2026-11-27-v7-listmode-gg-sorting-plan.md. The
short version:

- **Input is duck-typed.** Events arrive as an iterable of chunks, each
  with `.channel`, `.timestamp` (int64 picoseconds, non-decreasing over
  the whole stream), `.energy` (integer ADC) and `.flags`. That is
  listmode_io.EventChunk, but nothing here imports it, so the sorting can
  be tested on synthetic streams and fed from any reader.

- **All combinations.** Every Y-channel event is paired with every
  X-channel event within the maximum |dt|, not just the nearest. With two
  detectors that is the standard rule; nearest-partner pairing would bias
  the random floor, because a random partner competes with the true one.

- **dt = t(X) - t(Y)**, i.e. t(CH1) - t(CH0) by default, the same sign
  as CoMPASS's own TOF spectrum with CH1 as the stop.

- **Window weights count inclusive dt bins actually summed.** That is
  TV's MrkRange convention (Sum(x2 - x1) + number of marks, vsMark.c:29),
  with the clipping rule matrix_cut takes from HDTV: a window is first
  clipped to the sorted range, and only the bins left are counted.

- **Matrices are sparse while sorting.** A dense 16384 x 16384 float64 or
  int64 array is 2 GiB; the pair lists are a few MB. Cells are flat
  indices row * ncols + col with counts (`SparseMatrix`). Index
  convention is the app's [y][x]: rows are Y (CH0 energy), columns are
  X (CH1 energy), so a pair (x = a, y = b) lands at row b, column a.

- **Subtraction is exact; integer output is stochastically rounded.**
  S = P - w R is kept in float64. For the integer-only .mtx format each
  cell becomes floor(S) + Bernoulli(S - floor(S)) from a fixed seed, so
  E[cell] = S. Plain rounding would send every -1/3 to 0 and
  systematically under-subtract.
"""

import math
from typing import Any, NamedTuple

import numpy as np

from matrix_cut import as_region_list
from matrix_symmetrize import DEFAULT_SEED

#: Full resolution of the DT5780's 14-bit ADC.
NCHAN = 16384


class SortError(ValueError):
    """A sorting parameter or an input stream that cannot be used, with a
    message meant for the user."""


# ----------------------------------------------------------------------
# Input helpers
# ----------------------------------------------------------------------

def _chunk_arrays(chunk, exclude_flags):
    """(channel, timestamp, energy) of one chunk with excluded events
    removed, as plain numpy arrays.

    Exclusion happens here, before pairing, so an excluded event can
    neither form a pair nor occupy a slot in the carried-over window.

    `exclude_flags` is either an int bit MASK (drop an event when
    ``flags & mask`` is non-zero) or a set/frozenset/list of flag VALUES
    (drop an event whose flags value is one of them). The dialog works in
    values, and the two are not interchangeable: OR-ing the default
    excluded values {0x80, 0x480, 0xC80, 0x8000, 0x8800} gives a mask that
    contains 0x800 and would also drop every good 0x800 event.
    """
    channel = np.asarray(chunk.channel)
    timestamp = np.asarray(chunk.timestamp, dtype=np.int64)
    energy = np.asarray(chunk.energy).astype(np.int64, copy=False)
    if not (len(channel) == len(timestamp) == len(energy)):
        raise SortError("An event chunk has branches of different lengths.")
    if isinstance(exclude_flags, (set, frozenset, list, tuple)):
        if exclude_flags:
            flags = np.asarray(chunk.flags).astype(np.uint64, copy=False)
            values = np.fromiter((int(v) for v in exclude_flags), dtype=np.uint64)
            keep = ~np.isin(flags, values)
            channel, timestamp, energy = channel[keep], timestamp[keep], energy[keep]
    elif exclude_flags:
        flags = np.asarray(chunk.flags).astype(np.uint64, copy=False)
        keep = (flags & np.uint64(exclude_flags)) == 0
        channel, timestamp, energy = channel[keep], timestamp[keep], energy[keep]
    return channel, timestamp, energy


# ----------------------------------------------------------------------
# Singles
# ----------------------------------------------------------------------

class Singles(dict):
    """channel -> int64 histogram of energy, plus what did not fit.

    A dict so callers can index it by channel directly; `overflow` maps
    each channel to the number of its events whose energy fell outside
    0..nchan-1. Those are reported, never clipped into the last bin,
    where they would masquerade as a peak at the top of the range.
    `excluded` is the number of events (all channels) skipped by
    `exclude_flags`.
    """

    def __init__(self, *args, overflow=None, excluded=0, **kwargs):
        super().__init__(*args, **kwargs)
        self.overflow = dict(overflow or {})
        self.excluded = int(excluded)


def detector_channels(x_channel, y_channel):
    """The channels whose singles a sort keeps: X's and Y's, sorted and
    without repeats -- the one place that rule is written (7.1.0)."""
    return tuple(sorted({int(x_channel), int(y_channel)}))


class SinglesAccumulator:
    """sort_singles one chunk at a time: add(chunk) for each, then
    singles(). Lets one read of a file feed the singles and the pairing
    (listmode_operation.sort_singles_and_pairs, 7.1.0)."""

    def __init__(self, channels=(0, 1), nchan=NCHAN, exclude_flags=0):
        if nchan < 1:
            raise SortError("The number of channels must be at least 1.")
        self.channels = tuple(int(c) for c in channels)
        self.nchan = int(nchan)
        self.exclude_flags = exclude_flags
        self.hists = {c: np.zeros(self.nchan, dtype=np.int64) for c in self.channels}
        self.overflow = {c: 0 for c in self.channels}
        self.excluded = 0

    def add(self, chunk):
        n_all = len(np.asarray(chunk.channel))
        channel, _t, energy = _chunk_arrays(chunk, self.exclude_flags)
        self.excluded += n_all - len(channel)
        nchan = self.nchan
        for c in self.channels:
            e = energy[channel == c]
            inside = (e >= 0) & (e < nchan)
            self.overflow[c] += int(np.count_nonzero(~inside))
            self.hists[c] += np.bincount(e[inside], minlength=nchan)

    def feed(self, chunks):
        """Pass `chunks` through unchanged, adding each on the way."""
        for chunk in chunks:
            self.add(chunk)
            yield chunk

    def singles(self):
        return Singles(self.hists, overflow=self.overflow, excluded=self.excluded)


def sort_singles(chunks, channels=(0, 1), nchan=NCHAN, exclude_flags=0):
    """Singles spectra of `channels` at `nchan` bins (bin = ADC value).

    Events on channels not listed are ignored. Returns a `Singles` dict.
    """
    acc = SinglesAccumulator(channels, nchan, exclude_flags)
    for chunk in chunks:
        acc.add(chunk)
    return acc.singles()


# ----------------------------------------------------------------------
# Pairing
# ----------------------------------------------------------------------

class Pairs(NamedTuple):
    """All-combination pairs: dt = t(x) - t(y) in ps, and the two
    energies. Element i of each array belongs to the same pair."""
    dt: np.ndarray
    ex: np.ndarray
    ey: np.ndarray


class PackedPairs(NamedTuple):
    """A Pairs kept in less memory (7.3.0 audit, P5): each array in the
    narrowest of uint16 / int32 that holds all its values (else as it
    was), with the original dtypes to restore. unpack() gives back arrays
    equal to the original element for element, dtype and order included.
    `key` records what the pairs were made with (the caller's choice;
    ListModeSession.pairing_key), so a cache can refuse stale ones."""
    dt: np.ndarray
    ex: np.ndarray
    ey: np.ndarray
    dtypes: tuple
    key: Any = None
    # A DetectorPairs' (ix, iy, detectors, offsets), None for a Pairs.
    detectors: Any = None

    @property
    def nbytes(self):
        own = 0 if self.detectors is None else (
            self.detectors[0].nbytes + self.detectors[1].nbytes)
        return int(self.dt.nbytes + self.ex.nbytes + self.ey.nbytes + own)

    def unpack(self):
        arrays = [a.astype(d) for a, d in
                  zip((self.dt, self.ex, self.ey), self.dtypes)]
        if self.detectors is None:
            return Pairs(*arrays)
        return DetectorPairs(*arrays, *self.detectors)


def _narrowest(a):
    """`a` in uint16 or int32 when every value fits (an empty array
    always does), else `a` itself."""
    for dtype in (np.uint16, np.int32):
        info = np.iinfo(dtype)
        if a.dtype.kind in "iu" and (a.size == 0 or (
                int(a.min()) >= info.min and int(a.max()) <= info.max)):
            return a.astype(dtype)
    return a


def pack_pairs(pairs, key=None):
    """`pairs` as a PackedPairs (dt within +-2^31 ps and energies below
    65536 take 8 bytes a pair instead of 24)."""
    arrays = (pairs.dt, pairs.ex, pairs.ey)
    return PackedPairs(*(_narrowest(np.asarray(a)) for a in arrays),
                       dtypes=tuple(np.asarray(a).dtype for a in arrays), key=key,
                       detectors=(tuple(pairs[3:]) if isinstance(pairs, DetectorPairs)
                                  else None))


class DetectorPairs(NamedTuple):
    """The pairs of three or more detectors (7.5.0), every detector with
    every other one: Pairs' three arrays plus, per pair, which detector is
    X and which Y, as positions in `detectors`. X is always the detector
    that comes later in `detectors`, so with (CH0, CH1) this is Pairs'
    X = CH1, Y = CH0. `offsets` are the time offsets (ps, one per
    detector) already taken off dt = (t_X - o_X) - (t_Y - o_Y)."""
    dt: np.ndarray
    ex: np.ndarray
    ey: np.ndarray
    ix: np.ndarray          # uint8, position of the X detector
    iy: np.ndarray          # uint8, position of the Y detector
    detectors: tuple
    offsets: tuple
    # listmode_multi.TimeAlignment the offsets came from, or None.
    alignment: Any = None


#: The most detectors one sort takes: positions are kept in a uint8.
MAX_DETECTORS = 255


def _pairs_in_buffer(t, ch, e, n_old, max_dt_ps, x_channel, y_channel):
    """(dt, ex, ey) of the X-Y pairs in one buffer (_ranked_pairs)."""
    rank = (ch == x_channel).astype(np.uint8)
    dt, ex, ey, _ix, _iy = _ranked_pairs(t, rank, e, n_old, max_dt_ps)
    return dt, ex, ey


def _ranked_pairs(t, rank, e, n_old, max_dt_ps):
    """Pairs in one buffer of events where at least one member is new.

    The buffer is the carried-over events (the first `n_old`) followed by
    the new chunk, time-sorted. Pairs whose members are both old were
    counted when those events were new, so they are excluded here --
    that, and nothing about timestamps, is what makes a pair straddling a
    chunk edge count exactly once, ties included.

    A neighbour scan (7.3.0 audit, P2): event i is compared with event
    i + k for k = 1, 2, ... while any such pair is still within
    max_dt_ps, so the work is the close pairs, not a bisection per event.
    The pairs come out in the order the dither downstream consumes its
    random numbers in -- by Y event, then by X event, both in buffer
    order -- which one lexsort restores; the output, order included, is
    what the bisection version gave.

    `rank` is each event's detector as its position in the sort's detector
    list; two events pair when their ranks differ, and the higher one is X
    (7.5.0; with two detectors, Y is 0 and X is 1). Returns
    (dt, ex, ey, rank of X, rank of Y).
    """
    n = len(t)
    first, second = [], []
    alive = np.arange(n - 1) if n > 1 else np.zeros(0, dtype=np.intp)
    k = 1
    while alive.size:
        j = alive + k
        within = j < n
        alive, j = alive[within], j[within]
        # t is sorted, so once i + k is too far, so is every later k.
        near = (t[j] - t[alive]) <= max_dt_ps
        alive, j = alive[near], j[near]
        if not alive.size:
            break
        pair = rank[alive] != rank[j]
        if n_old:
            pair &= j >= n_old          # j > i: at least one new member
        if pair.any():
            first.append(alive[pair])
            second.append(j[pair])
        k += 1
    if not first:
        empty = np.zeros(0, dtype=np.int64)
        none = np.zeros(0, dtype=rank.dtype)
        return empty, empty.copy(), empty.copy(), none, none.copy()
    i_ = np.concatenate(first)
    j_ = np.concatenate(second)
    i_is_x = rank[i_] > rank[j_]
    x_of_pair = np.where(i_is_x, i_, j_)
    y_of_pair = np.where(i_is_x, j_, i_)
    order = np.lexsort((x_of_pair, y_of_pair))
    x_of_pair, y_of_pair = x_of_pair[order], y_of_pair[order]
    return (t[x_of_pair] - t[y_of_pair], e[x_of_pair], e[y_of_pair],
            rank[x_of_pair], rank[y_of_pair])


def pair_events(chunks, max_dt_ps, x_channel=1, y_channel=0, exclude_flags=0):
    """All-combination pairs with |t(x) - t(y)| <= max_dt_ps.

    Chunks are processed one at a time with the trailing `max_dt_ps` of
    events carried into the next, so a pair is never lost at a boundary
    and memory stays bounded by the chunk size plus that window. The
    stream must be time-sorted; a timestamp that goes backwards is
    refused rather than silently mis-paired (searchsorted needs sorted
    input, and a backwards step would drop or double pairs).
    """
    max_dt_ps = int(max_dt_ps)
    if max_dt_ps < 0:
        raise SortError("The maximum time difference must not be negative.")
    if x_channel == y_channel:
        raise SortError("The X and Y detectors must be different channels.")
    out_dt, out_ex, out_ey = [], [], []
    carry_t = np.zeros(0, dtype=np.int64)
    carry_ch = np.zeros(0, dtype=np.int64)
    carry_e = np.zeros(0, dtype=np.int64)
    last_t = None
    for chunk in chunks:
        ch, t, e = _chunk_arrays(chunk, exclude_flags)
        if len(t) == 0:
            continue
        if np.any(np.diff(t) < 0) or (last_t is not None and t[0] < last_t):
            raise SortError(
                "The events are not in time order. Sort the list-mode data "
                "by timestamp before pairing.")
        last_t = int(t[-1])
        sel = (ch == x_channel) | (ch == y_channel)
        ch, t, e = ch[sel].astype(np.int64), t[sel], e[sel]
        n_old = len(carry_t)
        bt = np.concatenate([carry_t, t])
        bch = np.concatenate([carry_ch, ch])
        be = np.concatenate([carry_e, e])
        dt, ex, ey = _pairs_in_buffer(bt, bch, be, n_old, max_dt_ps,
                                      x_channel, y_channel)
        if len(dt):
            out_dt.append(dt)
            out_ex.append(ex)
            out_ey.append(ey)
        if len(bt):
            # Later events have t >= bt[-1], so only events within
            # max_dt of it can still find a partner.
            keep_from = int(np.searchsorted(bt, bt[-1] - max_dt_ps, side="left"))
            carry_t, carry_ch, carry_e = bt[keep_from:], bch[keep_from:], be[keep_from:]
    if not out_dt:
        empty = np.zeros(0, dtype=np.int64)
        return Pairs(empty, empty.copy(), empty.copy())
    return Pairs(np.concatenate(out_dt), np.concatenate(out_ex),
                 np.concatenate(out_ey))


def pair_detectors(chunks, max_dt_ps, detectors, exclude_flags=0, offsets=None):
    """pair_events for any number of detectors (7.5.0): every event of one
    detector with every event of every other one within |dt| <= max_dt_ps,
    as DetectorPairs. Two events of the SAME detector never pair.

    `offsets` (ps, one per detector; None = all 0) are each detector's
    time offset. The events are paired in recorded time within a range
    widened by the largest difference of two offsets, the offsets are
    taken off dt, and only then is |dt| <= max_dt_ps applied -- so every
    detector pair covers the whole range, and the random windows mean the
    same number of bins for each."""
    max_dt_ps = int(max_dt_ps)
    if max_dt_ps < 0:
        raise SortError("The maximum time difference must not be negative.")
    detectors = tuple(int(d) for d in detectors)
    if len(set(detectors)) != len(detectors) or len(detectors) < 2:
        raise SortError("Pairing needs at least two different detectors.")
    if len(detectors) > MAX_DETECTORS:
        raise SortError(f"At most {MAX_DETECTORS} detectors can be sorted together.")
    offsets = (tuple(0 for _ in detectors) if offsets is None
               else tuple(int(o) for o in offsets))
    if len(offsets) != len(detectors):
        raise SortError("There must be one time offset per detector.")
    reach = max_dt_ps + max(offsets) - min(offsets)
    off = np.array(offsets, dtype=np.int64)
    none = len(detectors)
    rank_of = np.full(65536, none, dtype=np.uint8)
    rank_of[list(detectors)] = np.arange(len(detectors), dtype=np.uint8)
    parts = []
    carry = (np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.uint8),
             np.zeros(0, dtype=np.int64))
    last_t = None
    for chunk in chunks:
        ch, t, e = _chunk_arrays(chunk, exclude_flags)
        if len(t) == 0:
            continue
        if np.any(np.diff(t) < 0) or (last_t is not None and t[0] < last_t):
            raise SortError(
                "The events are not in time order. Sort the list-mode data "
                "by timestamp before pairing.")
        last_t = int(t[-1])
        rank = rank_of[ch]
        sel = rank != none
        n_old = len(carry[0])
        bt = np.concatenate([carry[0], t[sel]])
        br = np.concatenate([carry[1], rank[sel]])
        be = np.concatenate([carry[2], e[sel]])
        dt, ex, ey, ix, iy = _ranked_pairs(bt, br, be, n_old, reach)
        if len(dt):
            if reach != max_dt_ps:
                dt = dt - (off[ix] - off[iy])
                keep = np.abs(dt) <= max_dt_ps
                dt, ex, ey, ix, iy = (a[keep] for a in (dt, ex, ey, ix, iy))
            parts.append((dt, ex, ey, ix, iy))
        if len(bt):
            keep_from = int(np.searchsorted(bt, bt[-1] - reach, side="left"))
            carry = (bt[keep_from:], br[keep_from:], be[keep_from:])
    if not parts:
        e64, e8 = np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.uint8)
        parts = [(e64, e64, e64, e8, e8)]
    return DetectorPairs(*(np.concatenate(a) for a in zip(*parts)),
                         detectors=detectors, offsets=offsets)


# ----------------------------------------------------------------------
# Time-difference spectrum and windows
# ----------------------------------------------------------------------

def _check_dt_axis(granularity_ps, max_dt_ps):
    if not granularity_ps or granularity_ps <= 0 or int(granularity_ps) != granularity_ps:
        raise SortError("The time granularity must be a positive whole number of picoseconds.")
    if max_dt_ps < 0:
        raise SortError("The maximum time difference must not be negative.")
    return int(granularity_ps), int(max_dt_ps)


def _n_half_bins(granularity_ps, max_dt_ps):
    """K, so that the dt bins are -K..K (centres k * granularity)."""
    return int(dt_bin_index(np.array([max_dt_ps]), granularity_ps)[0])


def dt_bin_index(dt, granularity_ps):
    """The dt bin each value falls in: bin k is centred on k * granularity.

    Rounded half away from zero (matrix_cut._nint, TV's NINT), so the
    binning is symmetric about dt = 0: +g/2 and -g/2 go to bins +1 and -1.
    With 10 ns timestamps every dt is an exact multiple of the
    granularity and the bin is simply dt / g.
    """
    g = int(granularity_ps)
    dt = np.asarray(dt, dtype=np.int64)
    mag = (2 * np.abs(dt) + g) // (2 * g)
    return np.where(dt < 0, -mag, mag)


def dt_histogram(dt, granularity_ps, max_dt_ps):
    """(bin centres in ps, int64 counts) over -max..+max.

    Bins are `granularity_ps` wide and centred on its multiples, so with
    10 ns timestamps each bin holds exactly one tick value. Pairs beyond
    the range (which pair_events with the same max never produces) are
    left out.
    """
    g, m = _check_dt_axis(granularity_ps, max_dt_ps)
    k = _n_half_bins(g, m)
    centres = np.arange(-k, k + 1, dtype=np.int64) * g
    b = dt_bin_index(dt, g)
    inside = (b >= -k) & (b <= k)
    counts = np.bincount(b[inside] + k, minlength=2 * k + 1).astype(np.int64)
    return centres, counts


def window_bins(window, granularity_ps, max_dt_ps=None):
    """Inclusive bin-index range (ilo, ihi) of the dt bins whose centres
    lie inside the window (lo_ps, hi_ps), clipped to the sorted range
    when `max_dt_ps` is given.

    Returns None if no bin is inside -- either the window is narrower than
    a bin and holds no bin centre, or it lies wholly outside the range.
    Reversed windows are normalised, as matrix_cut does.
    """
    g = int(granularity_ps)
    lo, hi = min(window), max(window)
    ilo = math.ceil(lo / g)
    ihi = math.floor(hi / g)
    if max_dt_ps is not None:
        k = _n_half_bins(g, int(max_dt_ps))
        ilo, ihi = max(ilo, -k), min(ihi, k)
    if ihi < ilo:
        return None
    return ilo, ihi


def _resolved_bins(window, granularity_ps, max_dt_ps, label):
    g = int(granularity_ps)
    if window_bins(window, g) is None:
        raise SortError(
            f"The {label} window {_fmt_window(window)} contains no dt bin; it "
            f"must span at least one multiple of {g / 1000:g} ns.")
    bins = window_bins(window, g, max_dt_ps)
    if bins is None:
        raise SortError(
            f"The {label} window {_fmt_window(window)} lies outside the sorted "
            f"range of +/-{max_dt_ps / 1000:g} ns.")
    return bins


def _fmt_window(window):
    lo, hi = min(window), max(window)
    return f"[{lo / 1000:g}, {hi / 1000:g}] ns"


def window_weight(prompt, randoms, granularity_ps, max_dt_ps):
    """(w, n_prompt_bins, n_random_bins), w = n_prompt_bins / n_random_bins.

    Widths are inclusive counts of the dt bins actually summed, after
    clipping each window to the sorted range -- the same quantity that
    window_mask selects, so counts and widths cannot disagree about which
    bins were involved (matrix_cut's HDTV rule). Several random windows
    are summed, as TV sums several background marks.

    Refused, with a message for the user: a window holding no bin, a
    window wholly outside the range, and any two windows sharing a bin
    (prompt with random, or random with random). An overlap would count
    the shared bins as both signal and background, or as background
    twice.
    """
    g, m = _check_dt_axis(granularity_ps, max_dt_ps)
    prompt_list = as_region_list(prompt)
    if len(prompt_list) != 1:
        raise SortError("Exactly one prompt window is needed.")
    random_list = as_region_list(randoms)
    if not random_list:
        raise SortError("At least one random window is needed.")
    p = _resolved_bins(prompt_list[0], g, m, "prompt")
    rs = [_resolved_bins(r, g, m, "random") for r in random_list]
    for i, r in enumerate(rs):
        if r[0] <= p[1] and p[0] <= r[1]:
            raise SortError(
                f"The random window {_fmt_window(random_list[i])} overlaps the "
                f"prompt window {_fmt_window(prompt_list[0])}.")
        for j in range(i):
            q = rs[j]
            if r[0] <= q[1] and q[0] <= r[1]:
                raise SortError(
                    f"The random windows {_fmt_window(random_list[j])} and "
                    f"{_fmt_window(random_list[i])} overlap.")
    n_prompt = p[1] - p[0] + 1
    n_random = sum(r[1] - r[0] + 1 for r in rs)
    return n_prompt / n_random, n_prompt, n_random


def window_mask(dt, windows, granularity_ps=1):
    """Boolean mask of the dt values whose bin lies in any of `windows`.

    Selection is by dt bin (dt_bin_index), not by raw time, so that what
    is summed is exactly the bins window_weight counted. The default
    granularity of 1 ps makes each integer dt its own bin, which is plain
    lo <= dt <= hi.
    """
    g = int(granularity_ps)
    b = dt_bin_index(dt, g)
    mask = np.zeros(len(b), dtype=bool)
    for w in as_region_list(windows):
        bins = window_bins(w, g)
        if bins is not None:
            mask |= (b >= bins[0]) & (b <= bins[1])
    return mask


# ----------------------------------------------------------------------
# Sparse matrices
# ----------------------------------------------------------------------

class SparseMatrix(NamedTuple):
    """A [y][x] matrix as sorted unique flat indices (row * ncols + col)
    and their values. Cells not listed are zero."""
    shape: tuple
    index: np.ndarray
    values: np.ndarray

    @property
    def rows(self):
        return self.index // self.shape[1]

    @property
    def cols(self):
        return self.index % self.shape[1]

    def total(self):
        return self.values.sum()


def _group(index):
    """(np.unique(index), inverse) -- what np.unique(index,
    return_inverse=True) gives -- or None for no index: the grouping
    _accumulate sums by, computed once when two value arrays share one
    index (subtract_with_variance).

    By a stable argsort (7.3.0 audit, C10): every caller passes two
    sorted runs end to end (two SparseMatrix indices), which a stable
    sort merges in about linear time, where np.unique sorts from
    scratch. The result is the same arrays, so the sums are too."""
    if len(index) == 0:
        return None
    index = np.asarray(index)
    order = np.argsort(index, kind="stable")
    ordered = index[order]
    starts = np.empty(ordered.size, dtype=bool)
    starts[0] = True
    np.not_equal(ordered[1:], ordered[:-1], out=starts[1:])
    inverse = np.empty(ordered.size, dtype=np.intp)
    inverse[order] = np.cumsum(starts) - 1
    return ordered[starts], inverse


def _accumulate(shape, index, values, grouped=None):
    """SparseMatrix with duplicate flat indices summed and zeros dropped.
    `grouped` is _group(index), when the caller already has it."""
    if len(index) == 0:
        return SparseMatrix(tuple(shape), np.zeros(0, dtype=np.int64),
                            np.zeros(0, dtype=np.asarray(values).dtype))
    uniq, inv = _group(index) if grouped is None else grouped
    values = np.asarray(values)
    summed = np.bincount(inv, weights=values.astype(np.float64), minlength=len(uniq))
    if values.dtype.kind in "iu":
        # float64 sums of integers are exact below 2**53 counts per cell.
        summed = np.rint(summed).astype(np.int64)
    keep = summed != 0
    return SparseMatrix(tuple(shape), uniq[keep], summed[keep])


class MatrixSort(NamedTuple):
    """sort_matrix's result: the counts and how many pairs fell off the
    matrix (energy outside the shape, before or after x_map)."""
    matrix: SparseMatrix
    dropped: int


def sort_matrix(ex, ey, mask=None, shape=(NCHAN, NCHAN), x_map=None, y_map=None):
    """Sparse int64 counts of the pairs selected by `mask`, at row ey,
    column ex (the app's [y][x]; X = CH1, Y = CH0 by default).

    `x_map`, if given, maps the selected X energies to integer channels
    -- gain matching CH1 onto CH0 plugs in here, with its dithering. It is
    applied to the selected pairs only. `y_map` does the same for Y: a
    later file of a several-file sort whose gain shift is tracked (7.0.2)
    has its Y channels put back onto the first file's scale here. Entries
    outside the shape are dropped and counted rather than clipped onto
    the edge, where they would pile up as a false ridge. Never builds a
    dense array.
    """
    ex = np.asarray(ex)
    ey = np.asarray(ey)
    if mask is not None:
        mask = np.asarray(mask, dtype=bool)
        ex, ey = ex[mask], ey[mask]
    if x_map is not None:
        ex = np.asarray(x_map(ex))
    if y_map is not None:
        ey = np.asarray(y_map(ey))
    if ex.dtype.kind == "f":
        if np.any(ex != np.floor(ex)):
            raise SortError("The X energy map must return whole channel numbers.")
    if ey.dtype.kind == "f":
        if np.any(ey != np.floor(ey)):
            raise SortError("The Y energy map must return whole channel numbers.")
    ex = ex.astype(np.int64)
    ey = ey.astype(np.int64)
    nrows, ncols = int(shape[0]), int(shape[1])
    inside = (ex >= 0) & (ex < ncols) & (ey >= 0) & (ey < nrows)
    dropped = int(np.count_nonzero(~inside))
    flat = ey[inside] * ncols + ex[inside]
    if len(flat):
        uniq, counts = np.unique(flat, return_counts=True)
    else:
        uniq, counts = np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    return MatrixSort(SparseMatrix((nrows, ncols), uniq.astype(np.int64),
                                   counts.astype(np.int64)), dropped)


def add_matrices(a, b):
    """a + b, cell by cell, for two SparseMatrix of the same shape.

    How the matrices of several list-mode files are summed: each file is
    sorted on its own (its pairs never meet another file's) and the
    counts are added. Integer counts stay integer and exact (below 2**53
    per cell, see _accumulate)."""
    if tuple(a.shape) != tuple(b.shape):
        raise SortError("The matrices to add have different shapes.")
    index = np.concatenate([a.index, b.index])
    values = np.concatenate([np.asarray(a.values), np.asarray(b.values)])
    return _accumulate(a.shape, index, values)


def add_singles(a, b):
    """The channel-by-channel sum of two Singles (same channels and
    length), with their overflow and excluded counts added too."""
    if set(a) != set(b):
        raise SortError("The singles to add are of different channels.")
    hists = {}
    for c in a:
        ha, hb = np.asarray(a[c]), np.asarray(b[c])
        if ha.shape != hb.shape:
            raise SortError("The singles to add have different lengths.")
        hists[c] = ha + hb
    overflow = {c: int(a.overflow.get(c, 0)) + int(b.overflow.get(c, 0))
                for c in a}
    return Singles(hists, overflow=overflow,
                   excluded=int(a.excluded) + int(b.excluded))


def subtract(prompt, random, w):
    """S = P - w * R in float64 over the union of P's and R's cells.

    Exact: no rounding happens here (JSON stores these floats). Cells that
    come out exactly zero are dropped.
    """
    return subtract_with_variance(prompt, random, w, variance=False)[0]


def subtraction_variance(prompt, random, w):
    """Var(S) = P + w**2 * R per cell, float64, over the union of P's and
    R's cells -- the exact variance of S = P - w R for Poisson P and R.

    Kept beside S (7.0.1) because S is not Poisson: a cell with randoms
    has more variance than its counts, and a cell where S is zero or
    negative still has P + w**2 R. Several files sum P and R first, so
    this is also the per-file variances summed exactly. Unlike S, no cell
    cancels: every cell of P or R has a positive variance."""
    return subtract_with_variance(prompt, random, w, subtract=False)[1]


def subtract_with_variance(prompt, random, w, subtract=True, variance=True):
    """(subtract(prompt, random, w), subtraction_variance(prompt, random,
    w)) from ONE np.unique of the union of the cells -- the sort of up to
    2 * 10**7 indices that each would otherwise do on its own. Either can
    be left out (None in its place). Bit-identical to the two computed
    apart: the same cells summed by the same np.bincount in the same
    order."""
    if tuple(prompt.shape) != tuple(random.shape):
        raise SortError("The prompt and random matrices have different shapes.")
    index = np.concatenate([prompt.index, random.index])
    pv = prompt.values.astype(np.float64)
    rv = random.values.astype(np.float64)
    grouped = _group(index)
    s = v = None
    if subtract:
        s = _accumulate(prompt.shape, index, np.concatenate([pv, -float(w) * rv]),
                        grouped)
    if variance:
        w2 = float(w) ** 2
        v = _accumulate(prompt.shape, index, np.concatenate([pv, w2 * rv]), grouped)
    return s, v


def stochastic_round(sparse, seed=DEFAULT_SEED):
    """int64 SparseMatrix: floor(S) + Bernoulli(S - floor(S)) per cell.

    E[cell] = S exactly, so the total and every projection keep their
    expected values, where plain rounding is biased (every -1/3 rounds to
    0 and the matrix is under-subtracted). Seeded, so writing the same
    result twice gives the same file.
    """
    rng = np.random.default_rng(seed)
    v = np.asarray(sparse.values, dtype=np.float64)
    fl = np.floor(v)
    up = rng.random(len(v)) < (v - fl)
    out = fl.astype(np.int64) + up.astype(np.int64)
    keep = out != 0
    return SparseMatrix(tuple(sparse.shape), sparse.index[keep], out[keep])


def to_dense(sparse, shape=None, dtype=None):
    """The dense [y][x] array, for consumers that need one (the matrix
    panel, dense JSON). Only call this at a resolution that fits."""
    shape = tuple(sparse.shape if shape is None else shape)
    if tuple(shape) != tuple(sparse.shape):
        raise SortError("to_dense: the requested shape differs from the matrix's.")
    dtype = sparse.values.dtype if dtype is None else dtype
    out = np.zeros(shape[0] * shape[1], dtype=dtype)
    out[sparse.index] = sparse.values
    return out.reshape(shape)


# There is no compress here any more (7.0.1). Every compressed output --
# the dense JSON, Open result, the Matrix panel's Rebin... -- goes through
# json_matrix_io.compress_matrix, which takes this module's sparse
# (shape, index, values) triple directly and refuses a factor that does
# not divide the axis (a ragged last bin would sit off the ChannelAxis
# that describes the others). The sparse block-sum that lived here kept a
# ragged last block instead, and nothing but its own test called it.
