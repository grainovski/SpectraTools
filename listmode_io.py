"""Read-only reader for CoMPASS list-mode ("SData") ROOT files.

CAEN's CoMPASS acquisition software can save every event, not just the
histograms built from them, as a ROOT TTree: one entry per event with the
channel, a picosecond timestamp, the ADC energy and a word of flags. That
list is what gamma-gamma sorting needs (v7 plan, Task 1); the histogram
files beside it (Hcompass*.root) are handled by root_io instead.

CoMPASS writes one tree per "stream", and the tree NAME is the only thing
that says which stream a file holds:

    Data_R  RAW         everything the board sent
    Data    UNFILTERED  RAW minus pile-up and saturated events
    Data_F  FILTERED    UNFILTERED after CoMPASS's energy/PSD/time cuts and
                        its software coincidence

(The RAW -> UNFILTERED difference is measured, not assumed: in the Na-22
reference run RAW has exactly the 0x8000 + 0x80 flagged events more, see
FLAG_BITS.) The file is never loaded whole: the description is built in one
chunked pass, and events are handed out as chunks, because a long run is
easily tens of millions of events.

Like root_io, built on uproot (pure Python, freezable) and imported lazily.
"""

import math
import os
import re
from pathlib import Path
from typing import NamedTuple

import numpy as np

from histogram_io import ParseError

# Tree name -> stream kind. Recognised by name, then validated by branches.
STREAMS = {"Data_R": "RAW", "Data": "UNFILTERED", "Data_F": "FILTERED"}

# The six branches CoMPASS 2.x writes, with their element types (stored
# big-endian; uproot reports the native type it converts to). All six are
# required even though sorting reads only four: a file that lacks one is
# not the format this reader was checked against, and saying so up front
# beats a half-working sort.
REQUIRED_BRANCHES = {
    "Channel": np.dtype(np.uint16),
    "Timestamp": np.dtype(np.uint64),
    "Board": np.dtype(np.uint16),
    "Energy": np.dtype(np.uint16),
    "CalibEnergy": np.dtype(np.float64),
    "Flags": np.dtype(np.uint32),
}

# What iter_events reads. CalibEnergy (= C0 + C1*Energy, recomputable) is
# not needed to sort, so it is not read. Board is (7.5.0): Channel counts
# from 0 on every digitizer board, so without it channel 0 of two boards
# would be sorted as one detector.
_EVENT_BRANCHES = ["Channel", "Timestamp", "Energy", "Flags", "Board"]

# ----------------------------------------------------------------- detectors
#
# A detector is one digitizer input: (board, channel), carried through the
# whole sort as ONE integer, board * CHANNELS_PER_BOARD + channel. On board
# 0, the only one of a single-board setup, that is the channel number
# itself, so nothing changes for such data (7.5.0).

#: Inputs an id leaves room for per board (CAEN's largest have 64).
CHANNELS_PER_BOARD = 256


def detector_id(board, channel):
    """The one integer that stands for input `channel` of `board`."""
    return int(board) * CHANNELS_PER_BOARD + int(channel)


def channel_label(detector):
    """The name a detector goes by everywhere: 'CH3' on board 0, 'B1CH3'
    on board 1."""
    board, channel = divmod(int(detector), CHANNELS_PER_BOARD)
    return f"B{board}CH{channel}" if board else f"CH{channel}"

DEFAULT_STEP_SIZE = 1_000_000          # entries per chunk (~19 MB of arrays)
DEFAULT_GRANULARITY_SAMPLE = 200_000   # events feeding the timestamp gcd

_INT64_MAX = np.iinfo(np.int64).max

# --------------------------------------------------------------------- flags
#
# Meaning of the CoMPASS list-mode `Flags` bits.
#
# Source: CAEN, "User Manual UM5960 - CoMPASS: Multiparametric DAQ Software
# for Physics Applications", list-file flag table. The manual itself is
# behind CAEN's documentation area (https://www.caen.it/support-services/
# documentation-area/); the text was read from the copy at
# https://docplayer.net/89228693-User-manual-um5960-compass-multiparametric-
# daq-software-for-physics-applications.html (revision not visible there).
# Only the bits listed below could be read from that source; every other bit
# is reported as "unknown" rather than guessed.
#
# Independent cross-checks, 2026-11-27:
#  * The Berkeley Nuclear Data software's CoMPASS event class
#    (https://nucleardata.berkeley.edu/nsd_software/doxy/html/d7/dcd/
#    classcompass_ev_strct.html) tests bit 15 for pile-up, bit 10 for ADC
#    (input) saturation and bit 7 for trapezoid saturation in DPP-PHA
#    (QDC saturation in DPP-PSD) -- the same three bits.
#  * CoMPASS's own <run>_info.txt for the Na-22 reference run: per channel,
#    'Pile up counts' equals the number of RAW events with 0x8000 set
#    (206 / 243), and 'Saturation counts' the number with 0x80 set
#    (174 / 208). Every 0x400 event in that run also has 0x80.
FLAG_BITS = {
    0x00000080: "saturating inside the gate (clipping)",
    0x00000400: "input saturating",
    0x00000800: "N triggers counted (N set by register 0x1n84 bits [17:16])",
    0x00004000: "event with fine time stamp",
    0x00008000: "piled-up event",
}

# Bits the source names as pile-up or saturation. Nothing else is excluded
# by default: 0x800 is a trigger-counter marker on an otherwise good event
# (UNFILTERED keeps it), and 0x4000 says only that a fine time is present.
PILEUP_SATURATION_BITS = 0x00000080 | 0x00000400 | 0x00008000


def describe_flags(value):
    """List of descriptions, one per bit set in `value`, lowest bit first.
    Bits the source does not document come back as 'unknown (bit 0x...)'
    so they are visible, not silently dropped."""
    value = int(value)
    out = []
    bit = 1
    while bit <= value:
        if value & bit:
            out.append(FLAG_BITS.get(bit, f"unknown (bit 0x{bit:08X})"))
        bit <<= 1
    return out


def default_excluded_flags(flag_values):
    """The subset of `flag_values` to exclude by default: every value with a
    pile-up or saturation bit set (0x8000, 0x400, 0x80), as UM5960 names
    them. CoMPASS's UNFILTERED stream drops exactly these, so applying the
    default to a RAW file reproduces UNFILTERED's event selection."""
    return {int(v) for v in flag_values if int(v) & PILEUP_SATURATION_BITS}


# ------------------------------------------------------------------- reading


class EventChunk(NamedTuple):
    """One block of consecutive events, in file order.

    Timestamps are int64 picoseconds (the file stores uint64): signed so
    that time differences can be taken directly without wrap-around.
    Consumers rely on exactly these four field names.
    """
    channel: np.ndarray    # uint16, the detector id (detector_id)
    timestamp: np.ndarray  # int64, ps
    energy: np.ndarray     # uint16, ADC channel
    flags: np.ndarray      # uint32


class ListModeFile:
    """Description of one SData file, built by open_listmode().

    Holds only numbers, not an open handle: the file is reopened by
    iter_events, so a description can be kept in a dialog for as long as
    needed without pinning the file.

    Attributes:
        path               Path of the file
        tree_name          'Data', 'Data_F' or 'Data_R'
        stream             'UNFILTERED', 'FILTERED' or 'RAW'
        n_entries          number of events
        events_per_channel {channel: count}, channels present only
        flag_counts        {flags value: count}, values present only
        granularity_ps     gcd of the non-zero timestamps in the first
                           granularity_sample events; None if all were 0
        is_sorted          True if timestamps never decrease over the file
        rate               RateHistogram of the events on the run clock
                           (7.3.0), or None (no events, or not built)
    """

    def __init__(self, path, tree_name, n_entries, events_per_channel,
                 flag_counts, granularity_ps, is_sorted, rate=None,
                 clocks=None, stamp=None):
        self.path = Path(path)
        self.tree_name = tree_name
        self.stream = STREAMS[tree_name]
        self.n_entries = n_entries
        self.events_per_channel = events_per_channel
        self.flag_counts = flag_counts
        self.granularity_ps = granularity_ps
        self.is_sorted = is_sorted
        self.rate = rate
        self.clocks = dict(clocks or {})
        self.stamp = stamp

    def time_grid(self, detectors):
        """(tick, phases): the grid the time differences of `detectors`
        lie on (7.5.0). granularity_ps is the gcd of EVERY timestamp in the
        file; a finer channel that is not sorted, or a constant offset
        between two channels, makes it finer than any time difference the
        sorted detectors can have. Most dt bins could then never fill, and
        w = prompt bins / random bins would be wrong.

        `phases` (ps, one per detector, the first one's 0) is each
        detector's constant offset from the first one's grid, less than
        half its tick; with it taken off, every dt is a multiple of the
        tick of its own detector pair. The tick is the coarsest of those
        (their least common multiple), so every pair fills every bin
        evenly. The whole file's tick and no phases when a detector has
        too few timestamps to tell."""
        detectors = [int(d) for d in detectors]
        whole = (self.granularity_ps, tuple(0 for _ in detectors))
        clocks = [self.clocks.get(d) for d in detectors]
        if len(detectors) < 2 or any(c is None for c in clocks):
            return whole
        t0 = clocks[0][0]
        phases = tuple((t - t0 + g // 2) % g - g // 2 for t, g in clocks)
        tick = 1
        for i in range(len(clocks)):
            for j in range(i):
                tick = math.lcm(tick, math.gcd(clocks[i][1], clocks[j][1]))
        return tick, phases

    def __repr__(self):
        return (f"ListModeFile({str(self.path)!r}, tree={self.tree_name!r}, "
                f"entries={self.n_entries}, granularity_ps="
                f"{self.granularity_ps}, sorted={self.is_sorted})")


#: Timestamps a detector must have before its own tick is trusted: the gcd
#: of n random whole numbers of ticks is too large with a chance of about
#: 2**-n.
MIN_CLOCK_EVENTS = 64


class _Clocks:
    """Each detector's first timestamp and the gcd of its others' distances
    to it, from its first `sample` timestamps other than 0."""

    def __init__(self, sample):
        self.sample = int(sample)
        self.first, self.gcd, self.n = {}, {}, {}

    def add(self, chunk, present):
        for c in present:
            seen = self.n.get(c, 0)
            if seen >= self.sample:
                continue
            t = chunk.timestamp[chunk.channel == c]
            t = t[t != 0][:self.sample - seen]
            if not t.size:
                continue
            first = self.first.setdefault(c, int(t[0]))
            self.gcd[c] = math.gcd(self.gcd.get(c, 0),
                                   int(np.gcd.reduce(np.abs(t - first))))
            self.n[c] = seen + t.size

    def result(self):
        return {c: (self.first[c], g) for c, g in self.gcd.items()
                if g > 0 and self.n[c] >= MIN_CLOCK_EVENTS}


def file_stamp(path):
    """(size, modification time in ns) of `path`, or None: what tells a
    file from another written later under the same name (7.5.0)."""
    try:
        info = Path(path).stat()
    except OSError:
        return None
    return int(info.st_size), int(info.st_mtime_ns)


# ------------------------------------------------------------ counting rate

PS_PER_S = 1_000_000_000_000

#: Longest run-clock span binned per second (7.3.0). Beyond it the 1 s
#: histogram is not kept (RateHistogram.counts is None): a corrupt
#: timestamp far in the future would otherwise make it huge.
MAX_RATE_SPAN_S = 7 * 24 * 3600


class RateHistogram(NamedTuple):
    """Events per second on the run's own clock, per Flags value and
    channel, built by open_listmode in its one pass (7.3.0).

    Bin k of `counts` holds the events with origin_s + k <= t <
    origin_s + k + 1 (t the timestamp in s), so the time axis is the
    raw timestamps: a CoMPASS subrun file, whose clock continues the
    previous file's, starts where that one ended.

    Attributes:
        origin_s     floor of the earliest timestamp, in whole seconds
        t_first_s    earliest timestamp, s
        t_last_s     latest timestamp, s
        flag_values  the Flags values present, ascending
        channels     the channels present, ascending
        counts       int64 [len(flag_values), len(channels), n_bins], or
                     None when the timestamps span more than
                     MAX_RATE_SPAN_S
        totals       int64 [len(flag_values), len(channels)], events per
                     Flags value and channel (always kept)
    """
    origin_s: int
    t_first_s: float
    t_last_s: float
    flag_values: tuple
    channels: tuple
    counts: object
    totals: np.ndarray


def _grow(array, shape, offsets=None):
    """`array` copied into a zero array of `shape` (each axis at least as
    long) at `offsets` (default all 0); `array` itself when the shape
    already matches and nothing moves."""
    offsets = offsets or (0,) * array.ndim
    if tuple(array.shape) == tuple(shape) and not any(offsets):
        return array
    out = np.zeros(shape, dtype=array.dtype)
    out[tuple(slice(o, o + n) for o, n in zip(offsets, array.shape))] = array
    return out


class _RateAccumulator:
    """Builds a RateHistogram chunk by chunk (open_listmode's pass).

    Each chunk's per-second block is kept as it is and the blocks are
    added into one array once, in result(): growing and copying the
    whole histogram on every chunk cost time quadratic in the run's span
    (7.3.0 audit, P3)."""

    def __init__(self):
        self.flags = []            # Flags values, in order of first sight
        self.row = {}              # value -> row of counts / totals
        self.totals = np.zeros((0, 0), dtype=np.int64)
        self.pieces = []           # (rows, n_channels, first second, block)
        self.cells = 0             # cells in self.pieces
        self.too_long = False      # span beyond MAX_RATE_SPAN_S: no counts
        self.t_min = None          # ps
        self.t_max = None

    def add(self, chunk, values, index, n_channels, chunk_sorted):
        """Count `chunk`: `values` are its distinct Flags values
        (ascending), `index` each event's position in `values` (None
        when there is only one), n_channels - 1 its largest channel, and
        `chunk_sorted` whether its timestamps never decrease (then the
        second of each event is found by bisection, not division)."""
        ts = chunk.timestamp
        if not ts.size:
            return
        if chunk_sorted:
            tmin, tmax = int(ts[0]), int(ts[-1])
        else:
            tmin, tmax = int(ts.min()), int(ts.max())
        self.t_min = tmin if self.t_min is None else min(self.t_min, tmin)
        self.t_max = tmax if self.t_max is None else max(self.t_max, tmax)
        for v in values.tolist():
            if v not in self.row:
                self.row[v] = len(self.flags)
                self.flags.append(v)
        rows = np.array([self.row[v] for v in values.tolist()], dtype=np.int64)
        k = values.size
        nc = max(n_channels, self.totals.shape[1])
        self.totals = _grow(self.totals, (len(self.flags), nc))
        # Each event's (Flags value, channel) as one small integer.
        if index is None:
            key = chunk.channel.astype(np.intp)
        else:
            key = index * np.intp(n_channels)
            key += chunk.channel
        lo, hi = tmin // PS_PER_S, tmax // PS_PER_S
        if self.t_max - self.t_min > MAX_RATE_SPAN_S * PS_PER_S:
            self.too_long = True
            self.pieces = []
            self.cells = 0
        if self.too_long:
            totals = np.bincount(key, minlength=k * n_channels)
            self.totals[rows, :n_channels] += totals.reshape(k, n_channels)
            return
        nb = hi - lo + 1
        width = k * n_channels
        if chunk_sorted and nb * 1000 <= ts.size:
            # Time-sorted and dense (CoMPASS's usual case): each second
            # is a slice, found by bisection, and counted on its own.
            bounds = np.arange(lo + 1, hi + 1, dtype=np.int64) * PS_PER_S
            edges = [0] + np.searchsorted(ts, bounds).tolist() + [ts.size]
            per_second = np.empty((nb, width), dtype=np.int64)
            for j in range(nb):
                per_second[j] = np.bincount(key[edges[j]:edges[j + 1]],
                                            minlength=width)
            hist = per_second.T.reshape(k, n_channels, nb)
        else:
            second = ts // PS_PER_S
            second -= lo
            key *= np.intp(nb)
            key += second
            hist = np.bincount(key, minlength=width * nb).reshape(
                k, n_channels, nb)
        self.pieces.append((rows, n_channels, lo, hist))
        self.cells += hist.size
        self.totals[rows, :n_channels] += hist.sum(axis=2)
        self._bound_memory()

    def _bound_memory(self):
        """Add the blocks into one when together they hold more than
        twice the cells of the stitched histogram. Time-sorted chunks
        cover disjoint seconds and never get there; an unsorted file,
        whose every chunk may span the whole run, would otherwise keep
        one full-length block per chunk."""
        span = (len(self.flags) * self.totals.shape[1]
                * (self.t_max // PS_PER_S - self.t_min // PS_PER_S + 1))
        if len(self.pieces) > 1 and self.cells > 2 * span:
            counts = self._counts()
            self.pieces = [(np.arange(len(self.flags)), self.totals.shape[1],
                            self.t_min // PS_PER_S, counts)]
            self.cells = counts.size

    def _counts(self):
        """The per-second blocks added into one array, from the earliest
        second seen to the latest; None when the span is too long."""
        if self.too_long:
            return None
        lo_all = min(lo for _r, _n, lo, _h in self.pieces)
        hi_all = max(lo + h.shape[2] - 1 for _r, _n, lo, h in self.pieces)
        counts = np.zeros((len(self.flags), self.totals.shape[1],
                           hi_all - lo_all + 1), dtype=np.int64)
        for rows, n_channels, lo, hist in self.pieces:
            start = lo - lo_all
            counts[rows, :n_channels, start:start + hist.shape[2]] += hist
        return counts

    def result(self, ids=None):
        """The RateHistogram, or None when no event was seen. `ids`
        gives the detector id of each channel index the chunks were added
        with (open_listmode numbers them in order of first sight, so a
        second board's ids, from 256 up, do not make the histogram 256
        rows long); None when the indices are the ids."""
        if self.t_min is None:
            return None
        order = np.argsort(self.flags)
        present = np.flatnonzero(self.totals.sum(axis=0))
        names = present if ids is None else np.asarray(ids)[present]
        by_id = np.argsort(names, kind="stable")
        present, names = present[by_id], names[by_id]
        totals = self.totals[order][:, present]
        counts = self._counts()
        if counts is not None:
            counts = counts[order][:, present]
        return RateHistogram(
            origin_s=int(self.t_min // PS_PER_S),
            t_first_s=self.t_min / PS_PER_S,
            t_last_s=self.t_max / PS_PER_S,
            flag_values=tuple(int(self.flags[i]) for i in order),
            channels=tuple(int(c) for c in names),
            counts=counts, totals=totals)


class RateCurves(NamedTuple):
    """What the counting-rate panel draws (rate_curves)."""
    edges_s: np.ndarray      # bin edges on the run clock, s (n_bins + 1)
    channels: tuple          # channel of each row
    counts: np.ndarray       # int64 [len(channels), n_bins]
    exposure_s: np.ndarray   # part of each bin inside [t_first, t_last], s
    rates: np.ndarray        # counts / exposure, 1/s; NaN where exposure 0


def _kept_rows(rate, exclude):
    """Which Flags rows of `rate` survive the exclusion of `exclude`."""
    exclude = {int(v) for v in exclude}
    return np.array([v not in exclude for v in rate.flag_values], dtype=bool)


def kept_counts(rate, exclude=()):
    """{channel: events} of `rate` (RateHistogram) whose Flags value is
    not in `exclude`; every channel present is a key."""
    totals = rate.totals[_kept_rows(rate, exclude)].sum(axis=0)
    return {c: int(n) for c, n in zip(rate.channels, totals)}


def rate_curves(rate, exclude=(), bin_s=10):
    """The counting rate of `rate` (RateHistogram) per channel, from the
    events whose Flags value is not in `exclude`, in bins of `bin_s`
    whole seconds starting at rate.origin_s.

    The rate in a bin is its count divided by the part of the bin that
    lies inside [t_first_s, t_last_s], not by the full width, so the
    partly covered first and last bins are not biased low. Raises
    ValueError when the per-second histogram was not kept
    (rate.counts is None)."""
    if rate.counts is None:
        raise ValueError("no per-second histogram (the timestamps span "
                         f"more than {MAX_RATE_SPAN_S // 86400} days)")
    w = int(bin_s)
    if w < 1:
        raise ValueError(f"bin width must be at least 1 s, not {bin_s}")
    per_s = rate.counts[_kept_rows(rate, exclude)].sum(axis=0)
    n_ch, n1 = per_s.shape
    n = -(-n1 // w)
    padded = np.zeros((n_ch, n * w), dtype=np.int64)
    padded[:, :n1] = per_s
    counts = padded.reshape(n_ch, n, w).sum(axis=2)
    edges = rate.origin_s + w * np.arange(n + 1, dtype=np.float64)
    exposure = np.clip(np.minimum(edges[1:], rate.t_last_s)
                       - np.maximum(edges[:-1], rate.t_first_s), 0.0, None)
    with np.errstate(divide="ignore", invalid="ignore"):
        rates = np.where(exposure > 0, counts / np.where(exposure > 0,
                                                         exposure, 1.0),
                         np.nan)
    return RateCurves(edges, tuple(rate.channels), counts, exposure, rates)


def _flag_index(values, flags):
    """Each event's position in `values` (a chunk's distinct Flags
    values, ascending), or None when there is only one value. A few
    comparisons are much cheaper than a bisection per event."""
    if values.size <= 1:
        return None
    if values.size > 8:
        return np.searchsorted(values, flags)
    index = (flags >= values[1]).astype(np.intp)
    for v in values[2:]:
        index += flags >= v
    return index


def _require_uproot(path):
    try:
        import uproot
    except ImportError as exc:  # pragma: no cover - exercised by the message
        raise ParseError(
            f"Reading list-mode ROOT files needs the 'uproot' package, "
            f"which is not installed: {path}") from exc
    return uproot


#: How much of a reading library's own message a ParseError quotes.
_DETAIL_CHARS = 100


def _short_detail(exc):
    """A reading library's exception as one short line: its type and the
    start of its message, whitespace collapsed. uproot's own messages run
    to many lines (chunk lengths, basket dumps), which the dialogs showed
    as they were (v7.0.1 audit)."""
    text = " ".join(str(exc).split())
    if len(text) > _DETAIL_CHARS:
        text = text[:_DETAIL_CHARS - 1].rstrip() + "…"
    name = type(exc).__name__
    return f"{name}: {text}" if text else name


def _open_tree(path):
    """(uproot file handle, tree name) for a validated SData file.

    The caller closes the handle. Every failure is a ParseError naming the
    file and what was wrong, so the dialog can show it as is.
    """
    uproot = _require_uproot(path)
    path = Path(path)
    if not path.is_file():
        raise ParseError(f"File not found: {path}")
    try:
        handle = uproot.open(path)
    except Exception as exc:
        raise ParseError(
            f"Not a readable ROOT file ({_short_detail(exc)}): {path}") from exc
    try:
        classes = {k.split(";")[0]: c
                   for k, c in handle.classnames(recursive=True).items()}
        trees = [k for k, c in classes.items() if c == "TTree"]
        found = [k for k in trees if k in STREAMS]
        if not found:
            if trees:
                raise ParseError(
                    f"No CoMPASS list-mode tree in {path}: it has TTree(s) "
                    f"{', '.join(sorted(trees))}, expected one named "
                    f"{', '.join(STREAMS)}")
            hists = [k for k, c in classes.items() if c.startswith("TH")]
            if hists:
                raise ParseError(
                    f"{path} holds only histograms ({len(hists)}), no "
                    f"list-mode TTree: open it as a spectrum or matrix "
                    f"instead")
            raise ParseError(
                f"No CoMPASS list-mode tree ({', '.join(STREAMS)}) in {path}")
        if len(found) > 1:
            raise ParseError(
                f"{path} holds several list-mode trees "
                f"({', '.join(sorted(found))}); expected exactly one")
        name = found[0]
        tree = handle[name]
        branches = {b.name: b for b in tree.branches}
        missing = [b for b in REQUIRED_BRANCHES if b not in branches]
        if missing:
            raise ParseError(
                f"List-mode tree '{name}' in {path} is missing branch(es) "
                f"{', '.join(missing)}")
        for bname, want in REQUIRED_BRANCHES.items():
            got = getattr(branches[bname].interpretation, "to_dtype", None)
            if got is None or np.dtype(got) != want:
                raise ParseError(
                    f"Branch '{bname}' of tree '{name}' in {path} has type "
                    f"{got if got is not None else branches[bname].interpretation}"
                    f", expected {want}")
    except BaseException:
        handle.close()
        raise
    return handle, name


def _to_chunk(arrays, path):
    ts = arrays["Timestamp"]
    if ts.size and ts.max() > _INT64_MAX:
        raise ParseError(
            f"Timestamp {int(ts.max())} ps is out of int64 range (corrupt "
            f"event?): {path}")
    channel = arrays["Channel"].astype(np.uint16, copy=False)
    board = arrays["Board"]
    if board.any():
        top_b, top_c = int(board.max()), int(channel.max())
        if top_b >= 65536 // CHANNELS_PER_BOARD or top_c >= CHANNELS_PER_BOARD:
            raise ParseError(
                f"Board {top_b}, channel {top_c} is beyond any digitizer "
                f"(corrupt event?): {path}")
        channel = board.astype(np.uint16) * np.uint16(CHANNELS_PER_BOARD) + channel
    elif channel.size and int(channel.max()) >= CHANNELS_PER_BOARD:
        raise ParseError(
            f"Channel {int(channel.max())} is beyond any digitizer (corrupt "
            f"event?): {path}")
    return EventChunk(
        channel=channel,
        timestamp=ts.astype(np.int64),
        energy=arrays["Energy"].astype(np.uint16, copy=False),
        flags=arrays["Flags"].astype(np.uint32, copy=False),
    )


def _iterate(handle, tree_name, path, step_size):
    """The events as EventChunks. A file that opens but whose event data
    cannot be read -- truncated, or damaged in a basket -- fails with a
    ParseError naming it, not with the reading library's own exception
    (a chunk-length OSError, a zlib error, an uproot DeserializationError)."""
    tree = handle[tree_name]
    if tree.num_entries == 0:
        return
    import uproot

    # Most of a pass is zlib, which lets other threads run while it works:
    # a few threads take about a quarter off it, the events are the same.
    pool = uproot.ThreadPoolExecutor(min(4, os.cpu_count() or 1))
    events = tree.iterate(_EVENT_BRANCHES, step_size=step_size, library="np",
                          decompression_executor=pool)
    try:
        while True:
            try:
                arrays = next(events)
            except StopIteration:
                return
            except (ParseError, MemoryError):
                raise
            except Exception as exc:
                raise ParseError(
                    f"{Path(path).name} could not be read: the file is damaged "
                    f"or incomplete ({_short_detail(exc)}).") from exc
            yield _to_chunk(arrays, path)
    finally:
        # Also when the caller stops early (a cancelled job): the iterator
        # first, so that nothing is submitted to a closed pool.
        events.close()
        pool.shutdown()


def iter_events(path_or_file, step_size=DEFAULT_STEP_SIZE):
    """Yield EventChunks of `step_size` entries (the last may be shorter),
    in file order, from a path or a ListModeFile.

    The file is validated first, so a bad file fails here with the same
    ParseError open_listmode would give. Order is file order, which is
    time order only when the description says is_sorted.
    """
    path = (path_or_file.path if isinstance(path_or_file, ListModeFile)
            else Path(path_or_file))
    handle, tree_name = _open_tree(path)
    with handle:
        yield from _iterate(handle, tree_name, path, step_size)


def num_entries(path):
    """The number of entries (events, all channels) in an SData file's
    list-mode tree, read from the tree header without touching the
    events. Raises ParseError for anything open_listmode would refuse."""
    handle, tree_name = _open_tree(path)
    with handle:
        return int(handle[tree_name].num_entries)


def is_listmode_file(path):
    """Whether `path` is a readable CoMPASS list-mode (SData) file: a ROOT
    file holding exactly one valid Data / Data_F / Data_R tree. Never
    raises; for the main window to decide whether a .root file is a
    list-mode run to sort rather than histograms to open."""
    try:
        handle, _tree_name = _open_tree(path)
    except Exception:  # noqa: BLE001 -- any failure means "no"
        return False
    handle.close()
    return True


def open_listmode(path, step_size=DEFAULT_STEP_SIZE,
                  granularity_sample=DEFAULT_GRANULARITY_SAMPLE):
    """Validate an SData file and describe it (see ListModeFile).

    One chunked pass over Channel/Timestamp/Energy/Flags gives exact counts
    and a sortedness check that includes the step between chunks. The
    granularity is the gcd of the first `granularity_sample` non-zero
    timestamps: CoMPASS writes coarse 10 ns ticks unless the fine timestamp
    is on, and the Δt spectrum must be binned at that tick or every other
    bin comes out empty. A sample is enough -- one off-grid value already
    lowers the gcd -- and keeps the cost bounded. The same pass counts
    the events per second, Flags value and channel (ListModeFile.rate,
    7.3.0) for step 1's counting-rate panel.
    """
    path = Path(path)
    handle, tree_name = _open_tree(path)
    channel_counts = np.zeros(0, dtype=np.int64)
    flag_counts = {}
    is_sorted = True
    last_ts = None
    gcd = 0
    sampled = 0
    rate = _RateAccumulator()
    clocks = _Clocks(max(1, granularity_sample // 4))
    stamp = file_stamp(path)
    ids = []                        # detector ids, in order of first sight
    index_of = np.zeros(65536, dtype=np.uint16)
    with handle:
        n_entries = int(handle[tree_name].num_entries)
        for chunk in _iterate(handle, tree_name, path, step_size):
            counts = np.bincount(chunk.channel)
            present = np.flatnonzero(counts).tolist()
            clocks.add(chunk, present)
            for c in present:
                if c not in ids:
                    index_of[c] = len(ids)
                    ids.append(c)
            if counts.size > channel_counts.size:
                counts[:channel_counts.size] += channel_counts
                channel_counts = counts
            else:
                channel_counts[:counts.size] += counts
            values, n = np.unique(chunk.flags, return_counts=True)
            index = _flag_index(values, chunk.flags)
            for v, k in zip(values.tolist(), n.tolist()):
                flag_counts[v] = flag_counts.get(v, 0) + k
            ts = chunk.timestamp
            chunk_sorted = False
            if is_sorted and ts.size:
                if last_ts is not None and ts[0] < last_ts:
                    is_sorted = False
                elif np.any(ts[1:] < ts[:-1]):
                    is_sorted = False
                else:
                    chunk_sorted = True
                last_ts = ts[-1]
            if ids == list(range(len(ids))):
                indexed = chunk
            else:
                indexed = chunk._replace(channel=index_of[chunk.channel])
            rate.add(indexed, values, index, len(ids), chunk_sorted)
            if sampled < granularity_sample:
                take = ts[:granularity_sample - sampled]
                sampled += take.size
                nonzero = take[take != 0]
                if nonzero.size:
                    gcd = math.gcd(gcd, int(np.gcd.reduce(nonzero)))
    events_per_channel = {c: int(k) for c, k in enumerate(channel_counts)
                          if k}
    return ListModeFile(
        path, tree_name, n_entries, events_per_channel,
        dict(sorted(flag_counts.items())), gcd or None, is_sorted,
        rate=rate.result(ids), clocks=clocks.result(), stamp=stamp)


# ------------------------------------------------------------------ run info


class ChannelInfo(NamedTuple):
    """One channel's block of <run>_info.txt. Fields CoMPASS did not write
    are None. `counts` holds every '<name> counts = N' line by name
    ('Input', 'Pile up', 'Saturation', 'Output', ...)."""
    label: str                 # e.g. 'CH0@DT5780SCP_58363'
    board: str                 # e.g. 'DT5780SCP_58363'
    c0: float | None
    c1: float | None
    c2: float | None
    unit: str | None
    real_time_s: float | None
    live_time_s: float | None
    dead_time_percent: float | None
    input_counts: int | None
    output_counts: int | None
    counts: dict


class RunInfo(NamedTuple):
    run_id: str | None
    start: str | None          # as CoMPASS wrote it, not parsed
    stop: str | None
    channels: dict             # {channel number: ChannelInfo}
    path: Path                 # the info.txt that was read


_CH_HEADER = re.compile(r"^CH(\d+)@(\S+)\s*$")
_CALIB = re.compile(
    r"C0\s*=\s*([^;]+);\s*C1\s*=\s*([^;]+);\s*C2\s*=\s*([^;]+);"
    r"\s*unit\s*=\s*(\S+)")
_COUNTS = re.compile(r"^(.+?) counts\s*=\s*(\d+)")
_HMS = re.compile(r"^(\d+):(\d+):(\d+(?:\.\d*)?)$")


def _seconds(text):
    m = _HMS.match(text.strip())
    if not m:
        return None
    h, mi, s = m.groups()
    return int(h) * 3600 + int(mi) * 60 + float(s)


def _number(text):
    try:
        return float(text.strip().rstrip("%").strip())
    except ValueError:
        return None


def _parse_info(text, path):
    head = {}
    blocks = {}
    # Several digitizers: CoMPASS lists each input as CH<n>@<board name>,
    # so CH0 comes once per board. The boards are numbered in the order
    # they are listed, like the Board branch (7.5.0); before, the second
    # board's inputs were dropped. Only the live times shown in step 1 use
    # this, never the sort.
    boards = []
    current = None
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        m = _CH_HEADER.match(raw.rstrip())
        if m and not raw[:1].isspace():
            current = {"label": line, "board": m.group(2), "counts": {}}
            if m.group(2) not in boards:
                boards.append(m.group(2))
            blocks.setdefault(detector_id(boards.index(m.group(2)),
                                          int(m.group(1))), current)
            continue
        if current is None:
            key, sep, value = line.partition("=")
            if sep:
                head[key.strip()] = value.strip()
            continue
        if line.startswith("Energy calibration"):
            cm = _CALIB.search(line)
            if cm:
                current["c0"], current["c1"], current["c2"] = (
                    _number(cm.group(i)) for i in (1, 2, 3))
                current["unit"] = cm.group(4)
            continue
        cm = _COUNTS.match(line)
        if cm:
            current["counts"][cm.group(1).strip()] = int(cm.group(2))
            continue
        key, sep, value = line.partition("=")
        if not sep:
            continue
        key = key.strip()
        if key == "Real time":
            current["real_time_s"] = _seconds(value)
        elif key == "Live time":
            current["live_time_s"] = _seconds(value)
        elif key == "Dead time":
            current["dead_time_percent"] = _number(value)
    if "Run ID" not in head and not blocks:
        return None
    channels = {}
    for ch, b in blocks.items():
        channels[ch] = ChannelInfo(
            label=b["label"], board=b["board"],
            c0=b.get("c0"), c1=b.get("c1"), c2=b.get("c2"),
            unit=b.get("unit"),
            real_time_s=b.get("real_time_s"), live_time_s=b.get("live_time_s"),
            dead_time_percent=b.get("dead_time_percent"),
            input_counts=b["counts"].get("Input"),
            output_counts=b["counts"].get("Output"),
            counts=b["counts"])
    return RunInfo(head.get("Run ID"), head.get("Start time"),
                   head.get("Stop time"), channels, Path(path))


def _run_id_from_sdata(name):
    m = re.match(r"^SData[RF]?_(.+)\.root$", name)
    return m.group(1) if m else None


#: CoMPASS's stream folders, one level below the run folder.
STREAM_FOLDERS = ("RAW", "UNFILTERED", "FILTERED")


def _find_info(path):
    """The info.txt that belongs to `path`, or None.

    CoMPASS writes <RunID>_info.txt in the run folder, one level above the
    RAW/UNFILTERED/FILTERED stream folders that hold the SData files. A
    path to the info file itself, a stream folder or the run folder is
    accepted too.

    For an SData file, the info.txt named after the run ID in its name is
    taken, then the one of the run a subrun file SData_<run>_<N>.root
    belongs to. Any other name is accepted only where it cannot be another
    run's (7.5.0): the single info.txt of the run folder above a stream
    folder, which keeps a renamed SData file working. Before, the
    alphabetically first info.txt was taken, a different run's or not.
    """
    if path.is_file() and path.name.endswith("_info.txt"):
        return path
    if path.is_dir():
        folders = [path, path.parent]
    else:
        wanted = _run_id_from_sdata(path.name)
        names = [] if wanted is None else [wanted]
        # At most three digits, no leading zero: the rate panel's rule, so
        # that a date at the end of a run ID is not taken for a subrun.
        subrun = re.match(r"^(.+)_(?:0|[1-9]\d{0,2})$", wanted or "")
        if subrun:
            names.append(subrun.group(1))
        for name in names:
            for folder in (path.parent.parent, path.parent):
                info = folder / f"{name}_info.txt"
                if info.is_file():
                    return info
        if path.parent.name.upper() in STREAM_FOLDERS:
            candidates = list(path.parent.parent.glob("*_info.txt"))
            if len(candidates) == 1:
                return candidates[0]
        return None
    for folder in folders:
        try:
            candidates = sorted(folder.glob("*_info.txt"))
        except OSError:
            continue
        if candidates:
            return candidates[0]
    return None


def read_run_info(path):
    """Parse the run's <RunID>_info.txt, or return None.

    Optional by design: CoMPASS writes it only at the end of a run, and a
    copied SData file often travels without it, so a missing, unreadable or
    unrecognisable file gives None, never an exception. The file is decoded
    as latin-1 because CoMPASS writes the '±' in its rate lines as a single
    non-UTF-8 byte (0xB1).
    """
    try:
        info_path = _find_info(Path(path))
        if info_path is None:
            return None
        text = info_path.read_bytes().decode("latin-1")
        return _parse_info(text, info_path)
    except Exception:
        return None
