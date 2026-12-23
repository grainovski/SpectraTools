"""Step 5 of Sort List-Mode gamma-gamma Data: sort the prompt and random
matrices, subtract, and write the result.

What happens on "Sort and Save", all on a worker thread
(listmode_session.progress_job), because sorting 10**7 pairs and
writing a .mtx in pure Python both take seconds to tens of seconds:

1. P and R are sorted from the pairs whose dt BIN lies in the prompt /
   random windows -- window_mask with the granularity, so the pairs
   summed are the bins window_weight counted (Task 2 review). CH1 (X) is
   gain-matched onto CH0's scale per event by GainMatch.apply; a mapped
   channel outside 0..nchan-1 is sent to -1, which sort_matrix drops and
   counts (it drops anything outside the shape rather than clipping it
   onto the edge, where it would build a false ridge). With the gain
   step skipped X is used as it is.
2. S = P - w R in float64 (listmode_sort.subtract).
3. The ticked files: .mtx from stochastic_round(S) (integer-only format;
   E[cell] = S), sparse JSON with S's exact floats, and dense
   CoMPASS-layout JSON of S compressed by f with
   json_matrix_io.compress_matrix -- the one compress function (7.0.1
   dropped listmode_sort.compress, which only its own test used).

Seeds: one base seed (matrix_symmetrize.DEFAULT_SEED) recorded in the
metadata, with distinct derived streams for the prompt's gain dither
(seed), the random's (seed + 1) and the .mtx rounding (seed + 2), so no
two random draws share a stream and the whole result is reproducible.

Several files (step 1 chose more than one): every file is sorted with
the same settings, one file at a time -- the first from the pairs the
controller already formed, each further one read, paired and sorted on
its own, so no pair ever joins two files and, apart from the first
file's pairs (session.pairs, kept for a Back to step 4), only one
further file's pairs are in memory at once -- and the prompt and
random counts are added into one P and one R; S = P - w R with the one
w (the windows are the same for every file). File i's gain dithers use seed + 3 i (prompt) and
seed + 3 i + 1 (random): file 0 keeps the one-file streams, and no
file's stream is another's or the .mtx rounding's (seed + 2). The
singles of the chosen channels are summed over all files on the way and
sent gain-matched (also what Send summed singles re-sends, 7.0.3).

Rebinning (7.0.1, the user's "rebin the lengths of x and y by user
choice"): X and Y factors, each a power of two from x1 to x64 that
divides nchan, chosen independently. The .mtx, the sparse JSON and Open
result are at that binning (S and its variance summed exactly over the
blocks, listmode_sort SparseMatrix never made dense: matrix_rebin.
rebin_sparse); the dense JSON keeps its own X and Y compression factors,
from the full-resolution S, as before. Each axis gets its own
ChannelAxis, offset (f - 1)/2 and width f, so a peak keeps its ADC
channel; the JSON metadata records compression_x and compression_y.

Variance (7.0.1): Var = P + w**2 R per cell (listmode_sort.
subtraction_variance), from the P and R summed over every file, so it
is summed over files exactly as they are. Both JSON files carry it (the
sparse one at its own cells, the dense one compressed like S); the .mtx,
which holds integers only, cannot, and Open result hands it to the
Matrix panel with the matrix.

Each file is written to "<name>.partial" and renamed into place only
when complete, so a failure (disk full, a value the format refuses)
leaves no truncated file under the real name and is never listed as
written. Orientation: the app's [y][x], rows = CH0 (Y), columns = CH1
(X); the writers turn that into each file's own layout.

Settings log (the user's "Keep a log (txt) for the sorting settings"):
every Sort and Save -- also one where a writer failed part-way --
appends a plain-text block to <folder>/<base>_sort_log.txt with the
date, the version and every setting and count of the sort
(sort_log_text, from the same _meta the JSON metadata is made of). A log
that cannot be written never fails the sort; the summary says so.
"""

import os
import re
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt

import gain_shift
import listmode_multi
from listmode_io import channel_label
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QFileDialog, QFormLayout, QGroupBox, QHBoxLayout,
    QLabel, QLineEdit, QMessageBox, QPushButton, QVBoxLayout,
)

from json_matrix_io import (
    DENSE_MAX, axis_for_compression, compress_matrix, save_json_matrix,
)
from dialog_utils import start_flow
from listmode_session import StepDialog, progress_job, step_title
from listmode_sort import (
    MatrixSort, SortError, SparseMatrix, add_matrices, add_singles,
    sort_matrix, sort_singles, stochastic_round, subtract_with_variance,
    to_dense, window_mask,
)
from matrix_rebin import (
    binning_suffix, binning_text, dividing_factors, rebin_singles, rebin_sparse,
)
from matrix_symmetrize import DEFAULT_SEED
from matrix_variance import CellVariance, estimate_bytes as variance_bytes
from mtx_io import save_mtx
import system_memory

TITLE = step_title(5, "Sort and Save")

#: Compression factors offered for the dense CoMPASS-layout JSON, and the
#: X and Y rebin factors of the other files (those dividing nchan).
CANDIDATE_FACTORS = (1, 2, 4, 8, 16, 32, 64)
#: CoMPASS's own E-E export is the 16k ADC on a x16 grid, so x16 overlays
#: it directly; used as the default whenever it is allowed.
PREFERRED_FACTOR = 16
#: Opening a dense matrix at least this big asks first (16384^2 float64
#: is 2 GiB); smaller ones open straight away.
OPEN_WARN_BYTES = 256 * 2**20
#: What a Matrix panel holds beyond the dense matrix itself. Measured
#: 2026-11-27 on NUCLINO-IV (Windows 11, process working set from the OS)
#: by opening a 16384 x 16384 float64 result through Open result: +2,090
#: MiB resident with the panel open (the matrix is 2,048 MiB), peak +2,118
#: MiB, a heatmap ~25 MiB more (peak +55), all of it released on close --
#: the same with 10**5 and 10**7 non-zero cells. 128 MiB covers it.
OPEN_OVERHEAD_BYTES = 128 * 2**20
#: File i of a several-file sort dithers its prompt with seed + 3 i and its
#: random with seed + 3 i + 1 (see the module docstring).
FILE_SEED_STRIDE = 3
#: The gain-matched singles sent to the main window (7.0.1) dither X with
#: seed + SINGLES_SEED_OFFSET: a stream of its own, apart from every
#: matrix stream (seed + 3 i, seed + 3 i + 1, seed + 2) of up to 333 files.
SINGLES_SEED_OFFSET = 1000
#: The kinds of the two automatic sends; gain_matched_tag makes the
#: replace= tag from one, so a re-send replaces the earlier spectra of the
#: same run and channels in the main window instead of adding duplicates.
GAIN_MATCHED_TAG = "gain-matched singles"
GAIN_MATCHED_SUMMED_TAG = "gain-matched summed singles"

_BAD_NAME = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_STREAM_PREFIX = re.compile(r"^SData[FR]?_", re.IGNORECASE)


# ----------------------------------------------------------------------
# Pure helpers (no widgets), shared by the dialog and the tests
# ----------------------------------------------------------------------

def dense_factors(nchan):
    """Compression factors that divide nchan and give <= DENSE_MAX bins
    per axis (compress_matrix refuses a ragged last bin, and
    save_json_matrix refuses dense output above DENSE_MAX)."""
    n = int(nchan)
    return [f for f in CANDIDATE_FACTORS if n % f == 0 and n // f <= DENSE_MAX]


def rebin_factors(nchan):
    """X / Y rebin factors offered for the .mtx, the sparse JSON and Open
    result: the CANDIDATE_FACTORS that divide nchan, so no bin is ragged."""
    return dividing_factors(nchan, CANDIDATE_FACTORS)


def factor_pair(factor):
    """(fx, fy) of a factor given as one int (both axes) or a pair."""
    if isinstance(factor, (tuple, list)):
        return int(factor[0]), int(factor[1])
    return int(factor), int(factor)


def dense_suffix(factor):
    """The dense JSON's file-name tag: '_x<f>' (also for x1, as 7.0.0
    wrote it) or '_x<fx>y<fy>' when X and Y differ."""
    fx, fy = factor_pair(factor)
    return binning_suffix(fx, fy) or "_x1"


def rebin_result(sparse, fx, fy):
    """A SparseMatrix rebinned by (fx, fy) -- exact block sums of its
    cells, never dense; the factors must divide the shape."""
    if (int(fx), int(fy)) == (1, 1):
        return sparse
    shape, idx, vals, _left = rebin_sparse(sparse.shape, sparse.index, sparse.values,
                                           fx, fy, exact=True)
    return SparseMatrix(tuple(shape), idx, vals)


def file_run_id(path, run_info):
    """A file's run id: from <run>_info.txt if it was read, else the SData
    file name without its SData/SDataF/SDataR prefix."""
    if run_info is not None and getattr(run_info, "run_id", None):
        return str(run_info.run_id)
    if path:
        return _STREAM_PREFIX.sub("", Path(path).stem) or Path(path).stem
    return "listmode"


def run_id(session):
    """The run's id -- of the first (reference) file when there are
    several."""
    return file_run_id(session.path, session.run_info)


def n_files(session):
    """How many list-mode files the sort reads (1 + the further files)."""
    return 1 + len(session.more_files)


def file_seeds(seed, index):
    """(prompt, random) gain-dither seeds of file `index` (0 = first)."""
    base = int(seed) + FILE_SEED_STRIDE * int(index)
    return base, base + 1


def default_folder(session):
    """The run folder: the parent of the stream folder (UNFILTERED/,
    FILTERED/, RAW/) the SData file is in, where CoMPASS keeps
    <run>_info.txt and settings.xml."""
    if session.path:
        return Path(session.path).resolve().parent.parent
    return Path.home()


def remembered_folder():
    """The folder step 5 last saved into when the user chose one other
    than the run folder (Settings.listmode_output_folder), as a Path --
    None when there is none or it no longer exists."""
    try:
        from settings import Settings
        folder = Settings().listmode_output_folder()
    except Exception:
        return None
    return Path(folder) if folder and _is_dir_quickly(folder) else None


#: How long step 5 waits to learn whether the remembered folder exists. A
#: folder on an unreachable network share can take Windows many seconds to
#: answer; past this it is treated as gone and the run folder is offered.
FOLDER_CHECK_SECONDS = 0.5


def _is_dir_quickly(folder, timeout=None):
    """Path(folder).is_dir(), asked on a daemon thread and given up on
    after `timeout` seconds (FOLDER_CHECK_SECONDS) -- False then, so the
    dialog never waits on a slow network share."""
    import threading

    answer = []

    def ask():
        try:
            answer.append(Path(folder).is_dir())
        except OSError:
            answer.append(False)

    thread = threading.Thread(target=ask, daemon=True)
    thread.start()
    thread.join(FOLDER_CHECK_SECONDS if timeout is None else timeout)
    return bool(answer and answer[0])


def remember_folder(session, folder):
    """After a save: remember `folder` for the next run's step 5, or
    forget the remembered one when `folder` is this run's own folder (the
    default), so the next run writes into its own folder again."""
    try:
        from settings import Settings
        same = Path(folder).resolve() == default_folder(session)
        Settings().set_listmode_output_folder("" if same else str(folder))
    except Exception:
        pass


def initial_folder(session):
    """Step 5's folder when it has no options of its own for these files:
    the remembered one if it still exists, else the run folder."""
    return remembered_folder() or default_folder(session)


def default_base_name(session):
    """<run>_gg_sub; with several files, the first file's run ID and the
    number of files: <run>_<n>files_gg_sub."""
    n = n_files(session)
    if n > 1:
        return f"{run_id(session)}_{n}files_gg_sub"
    return f"{run_id(session)}_gg_sub"


@dataclass
class OutputChoice:
    folder: Path
    base: str
    write_mtx: bool = True
    write_sparse: bool = True
    dense_factor: object = None     # int or (fx, fy), or None for no dense JSON
    rebin: tuple = (1, 1)           # (fx, fy) of the .mtx, sparse JSON, Open result
    # Several detectors (7.5.0): the (X, Y) detector pairs to write a
    # matrix of their own for, beside their sum. Empty for none.
    detector_pairs: tuple = ()

    def pair_files(self, pair):
        """files() of one detector pair: the same formats under
        <base>_<X>-<Y>."""
        return replace(self, detector_pairs=(),
                       base=f"{self.base}_{listmode_multi.pair_label(*pair)}").files()

    def all_files(self):
        """Every file the sort writes, the detector pairs' ones last."""
        return self.files() + [f for p in self.detector_pairs
                               for f in self.pair_files(p)]

    def files(self):
        """[(kind, Path)] in writing order; kind is 'mtx', 'sparse' or
        'dense'. A rebinned .mtx / sparse JSON carries its binning in the
        name (binning_suffix), the dense JSON its compression."""
        out = []
        folder = Path(self.folder)
        tag = binning_suffix(*self.rebin)
        if self.write_mtx:
            out.append(("mtx", folder / f"{self.base}{tag}.mtx"))
        if self.write_sparse:
            out.append(("sparse", folder / f"{self.base}{tag}.json"))
        if self.dense_factor is not None:
            out.append(("dense", folder / f"{self.base}{dense_suffix(self.dense_factor)}.json"))
        return out


@dataclass
class SortOutcome:
    prompt: object = None           # listmode_sort.MatrixSort
    random: object = None
    result: object = None           # SparseMatrix, float S
    variance: object = None         # SparseMatrix, Var(S) = P + w**2 R
    n_prompt_pairs: int = 0         # pairs in the prompt window
    n_random_pairs: int = 0
    w: float = 0.0
    seed: int = DEFAULT_SEED
    meta: dict = field(default_factory=dict)
    written: list = field(default_factory=list)   # [(Path, bytes)]
    error: str = None               # a writer failed after the sort
    per_file: list = field(default_factory=list)  # one dict per input file
    summed_singles: object = None   # Singles over all files (several only)
    # GainMatchedSingles of summed_singles (several files only, 7.0.1).
    summed_gain_matched: object = None
    # The (fx, fy) the matrix was written at; the summed singles follow it
    # when the two are equal (follow_rebin, 7.4.1).
    rebin: tuple = (1, 1)
    # The settings log (<base>_sort_log.txt) this sort appended to, or
    # why it could not be written (the sort itself still stands).
    log_path: object = None
    log_error: str = None
    # {(X, Y): (P MatrixSort, R MatrixSort)} when a matrix per detector
    # pair is written (7.5.0).
    pair_sorts: dict = field(default_factory=dict)

    @property
    def dropped(self):
        return int(self.prompt.dropped + self.random.dropped)


def _x_map(session, seed):
    """X energies -> CH0-scale channels, out-of-range ones as -1 (which
    sort_matrix drops and counts); None (identity) when gain matching
    was skipped."""
    if session.gain_skipped:
        return None
    if session.gain is None:
        raise SortError("Gain matching has not been done; go back to step 3, "
                        "or skip it there explicitly.")
    return gain_shift.map_with_dither(session.gain, session.nchan, seed)


def channel_name(channel):
    """'CH<n>', the name a detector channel goes by in labels and metadata
    (listmode_io.channel_label, which names the board too when it is not
    the first)."""
    return channel_label(channel)


def all_detectors_label(session):
    """'CH0, CH1, CH2' -- the detectors of a sort of several."""
    return ", ".join(channel_label(d) for d in session.detectors)


@dataclass
class GainMatchedSingles:
    """What the main window is sent when step 3 is left with Next (7.0.1),
    or after step 5 sorts several files: `spectra` [(name, counts)] --
    (name, counts, axis) when the counts were rebinned (follow_rebin) --
    Y's raw singles first, then X's on Y's scale; `below` / `above` are X
    counts the gain map sent below channel 0 / above nchan - 1 (dropped,
    as the sort drops them); `skipped` when gain matching was skipped and
    X is raw."""
    spectra: list
    below: int = 0
    above: int = 0
    skipped: bool = False
    nchan: int = 0
    x_name: str = "CH1"
    y_name: str = "CH0"
    # ChannelAxis of the rebinned spectra, None at full resolution (7.4.1).
    axis: object = None
    # (fx, fy) of the matrix the singles were asked to follow (7.4.1).
    rebin: tuple = (1, 1)
    # Several detectors (7.5.0): how many, and which stayed on their own
    # scale (names). 0 for the two-detector singles.
    n_detectors: int = 0
    skipped_names: tuple = ()

    def rebin_text(self):
        """Whether and why the singles were rebinned, for the summary."""
        fx, fy = self.rebin
        if self.axis is not None:
            return (f"The summed singles are rebinned x{fx}, like the matrix.")
        if fx != fy:
            return ("The summed singles are at full resolution: X and Y are "
                    "rebinned differently.")
        return ""

    def dropped_text(self):
        """What the gain map dropped, as a sentence."""
        if self.n_detectors:
            text = (f"The gain maps sent {self.above:,} counts above channel "
                    f"{self.nchan - 1} and {self.below:,} below channel 0; they "
                    f"were dropped." if self.above or self.below else
                    f"No count fell outside channels 0–{self.nchan - 1}.")
            if self.skipped_names:
                text = (f"On their own scale: {', '.join(self.skipped_names)}. "
                        + text)
            return text
        if self.skipped:
            return (f"Gain matching was skipped: {self.x_name} is on its own "
                    f"scale and nothing was dropped.")
        if self.above or self.below:
            return (f"The gain map sent {self.above:,} {self.x_name} counts "
                    f"above channel {self.nchan - 1} and {self.below:,} below "
                    f"channel 0; they were dropped.")
        return (f"No {self.x_name} count fell outside channels "
                f"0–{self.nchan - 1}.")

    def note(self):
        """One line for the main window's status bar."""
        if self.n_detectors:
            return (f"Singles of {self.n_detectors} detectors added, on "
                    f"{self.y_name}'s scale. {self.dropped_text()}")
        if self.skipped:
            return (f"Singles added: {self.y_name}, and {self.x_name} on its "
                    f"own scale (gain matching was skipped).")
        return (f"Singles added: {self.y_name}, and {self.x_name} gain-matched "
                f"onto {self.y_name}'s scale. {self.dropped_text()}")


def gain_matched_tag(session, kind, n_summed=None):
    """The replace= tag of an automatic singles send (`kind`:
    GAIN_MATCHED_TAG from step 3, GAIN_MATCHED_SUMMED_TAG from step 5):
    the kind, the run (its folder and ID), the X and Y channels and the
    number of files summed (0 for one file's singles) -- what the
    spectra's names say. Not the session: a second sort of the same run
    in the same app run replaces the first one's spectra rather than
    adding "(2)" copies beside them (7.0.1)."""
    s = session
    if s.multi:
        return (str(kind), str(default_folder(s)), run_id(s),
                tuple(s.detectors), int(n_summed or 0))
    return (str(kind), str(default_folder(s)), run_id(s),
            int(s.x_channel), int(s.y_channel), int(n_summed or 0))


def gain_matched_names(session, n_summed=None):
    """(Y name, X name) of the gain-matched singles gain_matched_singles
    sends -- the one place the names are made, so the sort log names
    exactly what the main window was given."""
    s = session
    x_name, y_name = channel_name(s.x_channel), channel_name(s.y_channel)
    tail = "" if not n_summed else f" ({int(n_summed)} files summed)"
    rid = run_id(s)
    if s.multi:
        # The reference, every other detector, and -- when all are on one
        # scale -- their sum (7.5.0).
        names = [f"{rid} {y_name} singles (gain reference){tail}"]
        names += [f"{rid} {channel_name(d)} singles (gain match skipped){tail}"
                  if d in s.gain_skips else
                  f"{rid} {channel_name(d)} singles gain-matched to {y_name}{tail}"
                  for d in s.detectors[1:]]
        if not s.gain_skips:
            names.append(f"{rid} all {len(s.detectors)} detectors singles "
                         f"gain-matched to {y_name}{tail}")
        return tuple(names)
    if s.gain_skipped:
        return (f"{rid} {y_name} singles (gain reference){tail}",
                f"{rid} {x_name} singles (gain match skipped){tail}")
    return (f"{rid} {y_name} singles (gain reference){tail}",
            f"{rid} {x_name} singles gain-matched to {y_name}{tail}")


def gain_matched_singles(session, singles, seed=DEFAULT_SEED, n_summed=None):
    """The Y channel's singles as they are and the X channel's mapped onto
    Y's scale count by count, with the dither the sort uses
    (GainMatch.map_histogram, seed + SINGLES_SEED_OFFSET), as a
    GainMatchedSingles. With the gain skipped X is sent raw. `n_summed`
    (several files) marks the names as summed over that many files.
    Y's is named "(gain reference)" so that it is told apart from the
    plain "<run> CH0 singles" step 2's Send to main window adds.
    Pure: no widgets, so the controller, the output step and the tests
    share it."""
    s = session
    if s.multi:
        listmode_multi.check_gains(s)
        matched, below, above = listmode_multi.matched_spectra(s, singles, int(seed))
        counts = [c for _d, c in matched]
        if not s.gain_skips:
            counts.append(np.sum(counts, axis=0))
        return GainMatchedSingles(
            list(zip(gain_matched_names(s, n_summed), counts)), below=below,
            above=above, nchan=int(s.nchan), y_name=channel_name(s.y_channel),
            n_detectors=len(s.detectors),
            skipped_names=tuple(channel_name(d) for d in s.detectors
                                if d in s.gain_skips))
    x, y = int(s.x_channel), int(s.y_channel)
    x_name, y_name = channel_name(x), channel_name(y)
    nchan = int(s.nchan)
    y_label, x_label = gain_matched_names(s, n_summed)
    raw_x = np.asarray(singles[x])
    y_counts = np.asarray(singles[y])
    if s.gain_skipped:
        return GainMatchedSingles(
            [(y_label, y_counts), (x_label, raw_x)],
            skipped=True, nchan=nchan, x_name=x_name, y_name=y_name)
    if s.gain is None:
        raise SortError("Gain matching has not been done; go back to step 3, "
                        "or skip it there explicitly.")
    mapped, below, above = s.gain.map_histogram(
        raw_x, seed=int(seed) + SINGLES_SEED_OFFSET, nchan=nchan)
    return GainMatchedSingles(
        [(y_label, y_counts), (x_label, mapped)],
        below=below, above=above, nchan=nchan, x_name=x_name, y_name=y_name)


def follow_rebin(matched, fx, fy):
    """`matched` with its spectra rebinned like the matrix (7.4.1): by the
    common factor when X and Y are rebinned equally, left at full
    resolution when they differ (one bin width would not fit both axes) or
    when there is no rebin. Rebinned spectra are (name, counts, axis); the
    dropped-counts note is unchanged. The one place the rule lives -- the
    sort and Send summed singles both call it."""
    fx, fy = int(fx), int(fy)
    out = replace(matched, rebin=(fx, fy), axis=None)
    if fx != fy or fx == 1:
        out.spectra = [tuple(sp[:2]) for sp in matched.spectra]
        return out
    axis = axis_for_compression(fx)
    out.spectra = [(sp[0], rebin_singles(sp[1], fx), axis)
                   for sp in matched.spectra]
    out.axis = axis
    return out


def _meta(session, outcome, compression, compression_y=None):
    """The metadata block of a written JSON. `compression` is X's factor
    (and Y's unless `compression_y` is given); both are recorded per axis,
    and `compression` keeps X's for 7.0.0 readers."""
    s = session
    gain = None if s.gain_skipped or s.gain is None else list(s.gain.coefficients)
    x_name, y_name = channel_name(s.x_channel), channel_name(s.y_channel)
    fy = int(compression if compression_y is None else compression_y)
    meta = {
        "compression": int(compression),
        "compression_x": int(compression),
        "compression_y": fy,
        "source_run": {"path": None if s.path is None else str(s.path),
                       "run_id": run_id(s)},
        "windows": {"unit": "ps",
                    "granularity_ps": int(s.granularity_ps),
                    "prompt": [int(v) for v in s.prompt_window],
                    "randoms": [[int(v) for v in r] for r in s.random_windows],
                    "n_prompt_bins": int(s.n_prompt_bins),
                    "n_random_bins": int(s.n_random_bins)},
        "w": float(outcome.w),
        "seed": int(outcome.seed),
        "seeds": {"gain_dither_prompt": int(outcome.seed),
                  "gain_dither_random": int(outcome.seed) + 1,
                  "mtx_stochastic_round": int(outcome.seed) + 2},
        "gain_coefficients": gain,
        "gain": "skipped" if gain is None else f"{x_name} mapped onto {y_name}",
        "axes": {"x": x_name, "y": y_name},
        "nchan": int(s.nchan),
        "subtraction": "S = P - w * R",
        "variance": "Var = P + w^2 * R per cell, in the \"variance\" member",
        "totals": {"prompt": int(outcome.prompt.matrix.total()),
                   "random": int(outcome.random.matrix.total()),
                   "net": float(outcome.result.total()),
                   "variance": float(outcome.variance.total())},
        "pairs_in_windows": {"prompt": int(outcome.n_prompt_pairs),
                             "random": int(outcome.n_random_pairs)},
        "dropped": {"prompt": int(outcome.prompt.dropped),
                    "random": int(outcome.random.dropped)},
    }
    if s.multi:
        _multi_meta(s, outcome, meta)
    anchor = None if s.multi else _anchor_meta(s, x_name, y_name)
    if anchor is not None:
        meta["gain_anchor"] = anchor
    if len(outcome.per_file) > 1:
        # Several files: the totals above are their sums; each file with
        # its own counts and dither seeds. source_run is the first file,
        # on which every setting was chosen.
        meta["n_files"] = len(outcome.per_file)
        meta["input_files"] = [dict(f) for f in outcome.per_file]
        # 7.0.2: whether each later file was put back onto the first
        # file's scales; the per-file maps are in input_files.
        meta["gain_shift_tracking"] = bool(
            s.track_gain_shift and (s.multi or not s.gain_skipped))
    return meta


def _multi_meta(session, outcome, meta):
    """The metadata of a sort of three or more detectors (7.5.0), in
    place of the X / Y entries of `meta`: every detector with its map and
    time offset, what the axes hold, and the seeds."""
    s = session
    ref = channel_name(s.y_channel)
    offsets = s.time_offsets or (0,) * len(s.detectors)
    detectors = []
    for d, o in zip(s.detectors, offsets):
        gain = None if d in s.gain_skips else s.gains.get(d)
        entry = {"name": channel_name(d), "id": int(d), "time_offset_ps": int(o),
                 "gain": ("reference" if d == s.y_channel else
                          "skipped" if gain is None else f"mapped onto {ref}"),
                 "gain_coefficients": None if gain is None else list(gain.coefficients)}
        anchor = None if gain is None else _anchor_meta(
            s, channel_name(d), ref, gain=gain)
        if anchor is not None:
            entry["gain_anchor"] = anchor
        detectors.append(entry)
    meta["detectors"] = detectors
    meta["detector_pairs"] = {
        name: {k: sum(f["detector_pairs"][name][k] for f in outcome.per_file)
               for k in ("prompt", "random")}
        for name in (outcome.per_file[0]["detector_pairs"] if outcome.per_file else ())}
    meta["gain_coefficients"] = None
    meta["gain"] = (f"each detector mapped onto {ref}" if not s.gain_skips else
                    f"skipped for {', '.join(channel_name(d) for d in s.detectors if d in s.gain_skips)}"
                    f"; the others mapped onto {ref}")
    label = f"{len(s.detectors)} detectors, every pair"
    meta["axes"] = {"x": label, "y": label,
                    "convention": "in each detector pair, x is the detector listed later"}
    meta["seeds"] = {"streams": "[seed, 1, file, window (0 prompt, 1 random), axis (0 x, 1 y), detector]",
                     "mtx_stochastic_round": int(outcome.seed) + 2}


def _anchor_meta(session, x_name, y_name, gain=None):
    """The re-anchoring of a calibration-run gain match (7.4.1) as JSON
    metadata, or None when the gain carries none (or is skipped):
    A's two coefficients, its rms, the file-1 lines it was fitted to
    (raw X centroid, Y centroid) and a one-line description. The
    "gain_coefficients" are already the map A after P."""
    s = session
    g = gain if gain is not None else None if s.gain_skipped else s.gain
    a = getattr(g, "anchor", None)
    if a is None:
        return None
    a0, a1 = (float(c) for c in a.coefficients)
    n = len(a.pairs)
    rms = float(a.rms)
    return {
        "description": (f"re-anchored to file 1: {y_name} = {a0!r} + {a1!r} * "
                        f"P({x_name}) at {n} lines"),
        "coefficients": [a0, a1],
        "rms": rms if np.isfinite(rms) else None,
        "n_lines": n,
        "lines": [[float(q.ch1), float(q.ch0)] for q in a.pairs],
    }


def anchor_sentence(meta):
    """The meta's re-anchoring as the sort log's line, or None."""
    a = meta.get("gain_anchor")
    if not isinstance(a, dict):
        return None
    rms = "" if a.get("rms") is None else f" (rms {a['rms']:.6g} channels)"
    return f"{a['description']}{rms}; the coefficients above are A after P"


def _write_atomically(path, write):
    """write(tmp_path), then rename onto `path`; the temporary file is
    removed if anything fails, so `path` is either complete or untouched."""
    path = Path(path)
    tmp = path.with_name(path.name + ".partial")
    try:
        write(tmp)
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise
    return path.stat().st_size


def _sort_further_file(session, listmode, progress, pairs=True,
                       cached_singles=None, cached_pairs=None):
    """(Singles, Pairs) of one further file with the session's step-1
    choices (the same function the controller sorts the first file
    with); with pairs=False only the singles, Pairs None. With
    `cached_singles` (step 3's session.shift_singles entry for the file,
    sorted with the same flags and channels -- invalidate_from(1) clears
    them when those change) only the pairs are made and the cached
    singles are returned as they are (7.1.0). With `cached_pairs` as well
    (session.cached_pairs, the pairs step 3 made in the same pass) the
    file is not read at all (7.3.0 audit, P5)."""
    from listmode_operation import sort_singles_and_pairs
    import listmode_io

    if not pairs:
        return sort_singles(listmode_io.iter_events(listmode),
                            channels=session.sorted_channels,
                            nchan=session.nchan,
                            exclude_flags=session.exclude_values), None
    progress = progress or (lambda d, t: None)
    if cached_singles is not None and cached_pairs is not None:
        progress(1, 1)
        return cached_singles, cached_pairs
    if cached_singles is not None:
        _none, made = sort_singles_and_pairs(session, progress, listmode=listmode,
                                             with_singles=False)
        return cached_singles, made
    return sort_singles_and_pairs(session, progress, listmode=listmode)


def singles_shift_seeds(seeds):
    """(Y seed, X seed) of a later file's singles correction
    (gain_shift.corrected_singles adds 1 for X), from its file_seeds."""
    y = int(seeds[0]) + gain_shift.SINGLES_SHIFT_SEED_OFFSET
    return y, y + 1


def _shift_maps(session, shift, seed):
    """(x_map, y_map) of a later file whose gain shift is tracked
    (7.0.2): X through P(D1) in one dithered step, Y through D0 with a
    dither of its own (gain_shift.Y_SEED_OFFSET)."""
    nchan = int(session.nchan)
    x_map = gain_shift.map_with_dither(
        gain_shift.composed_x_map(session.gain, shift.x.shift), nchan, seed)
    y_map = gain_shift.map_with_dither(
        shift.y.shift, nchan, int(seed) + gain_shift.Y_SEED_OFFSET)
    return x_map, y_map


def _sort_file_pairs(session, pairs, shape, seeds, progress, base, total,
                     shift=None):
    """P and R (MatrixSort each) of one file's pairs, and its counts for
    the summary and the metadata. `seeds` = (prompt, random) dither.
    `shift` (a gain_shift.FileShift, later files only) puts both axes
    back onto the first file's scale first (7.0.2)."""
    s = session
    g = int(s.granularity_ps)
    first = base == 0
    prompt_mask = window_mask(pairs.dt, s.prompt_window, g)
    random_mask = window_mask(pairs.dt, s.random_windows, g)

    def maps(seed):
        if shift is None:
            return _x_map(s, seed), None
        return _shift_maps(s, shift, seed)
    xp, yp = maps(seeds[0])
    P = sort_matrix(pairs.ex, pairs.ey, mask=prompt_mask, shape=shape,
                    x_map=xp, y_map=yp)
    progress(base + (40 if first else 90), total)
    xr, yr = maps(seeds[1])
    R = sort_matrix(pairs.ex, pairs.ey, mask=random_mask, shape=shape,
                    x_map=xr, y_map=yr)
    progress(base + (80 if first else 100), total)
    counts = {
        "pairs_in_windows": {"prompt": int(prompt_mask.sum()),
                             "random": int(random_mask.sum())},
        "totals": {"prompt": int(P.matrix.total()),
                   "random": int(R.matrix.total())},
        "dropped": {"prompt": int(P.dropped), "random": int(R.dropped)},
        "seeds": {"gain_dither_prompt": int(seeds[0]),
                  "gain_dither_random": int(seeds[1])},
    }
    if shift is not None:
        counts["seeds"]["shift_dither_y_prompt"] = int(seeds[0]) + gain_shift.Y_SEED_OFFSET
        counts["seeds"]["shift_dither_y_random"] = int(seeds[1]) + gain_shift.Y_SEED_OFFSET
        # 7.1.0: the singles correction's dither too, so the log and the
        # metadata hold every seed the sort used.
        y_seed, x_seed = singles_shift_seeds(seeds)
        counts["seeds"]["shift_singles_y"] = y_seed
        counts["seeds"]["shift_singles_x"] = x_seed
    return P, R, counts


def sort_and_write(session, choice, progress=lambda d, t: None, seed=DEFAULT_SEED):
    """Sort P and R, subtract, and write `choice`'s files. Runs on the
    worker thread; returns a SortOutcome. A sorting problem raises; a
    writer problem is returned in outcome.error with the files finished
    before it in outcome.written."""
    s = session
    if s.pairs is None:
        raise SortError("There are no pairs; go back to the input step.")
    if s.prompt_window is None or not s.random_windows or s.weight is None:
        raise SortError("The time windows are not set; go back to step 4.")
    nchan = int(s.nchan)
    shape = (nchan, nchan)
    files = choice.files()
    count = n_files(s)
    # Every later file's gain shift is checked before anything is sorted
    # (7.0.2): a missing measurement found after an hour of sorting
    # would waste the hour.
    if s.multi:
        listmode_multi.check_gains(s)
    tracked = ((lambda path: listmode_multi.tracked_shifts(s, path)) if s.multi
               else s.tracked_shift)
    for extra in s.more_files:
        tracked(extra.path)
    sort_units = 100 * count
    total = sort_units + sum(800 if k == "mtx" else 50 for k, _ in choice.all_files())
    progress(0, total)

    outcome = SortOutcome(w=float(s.weight), seed=int(seed))
    prompt = random = None
    for index in range(count):
        base = 100 * index
        if index == 0:
            pairs, singles = s.pairs, None
            path, info, entries = s.path, s.run_info, getattr(
                s.listmode, "n_entries", None)
        else:
            extra = s.more_files[index - 1]
            path, info = extra.path, extra.run_info
            entries = int(extra.listmode.n_entries)
            # Step 3 sorted this file's singles to measure its shift
            # (7.1.0): reuse them and only pair -- or not even that, when
            # step 3 kept the pairs too (P5).
            cached = s.shift_singles.get(extra.path)
            singles, pairs = _sort_further_file(
                s, extra.listmode,
                lambda d, t, base=base: progress(
                    base + (80 * d // max(t, 1)), total),
                cached_singles=cached,
                cached_pairs=None if cached is None else s.cached_pairs(extra.path))
        shift = None if index == 0 else tracked(path)
        seeds = file_seeds(seed, index)
        if s.multi:
            start = base + (0 if index == 0 else 80)
            P, R, counts, parts = listmode_multi.sort_file_pairs(
                s, pairs, int(seed), index, shift, bool(choice.detector_pairs),
                lambda f, start=start, end=base + 100: progress(
                    int(start + f * (end - start)), total))
            for pair, (p, r) in parts.items():
                old = outcome.pair_sorts.get(pair)
                outcome.pair_sorts[pair] = (p, r) if old is None else (
                    listmode_multi.add_sorts(old[0], p),
                    listmode_multi.add_sorts(old[1], r))
            del parts
        else:
            P, R, counts = _sort_file_pairs(s, pairs, shape, seeds,
                                            progress, base, total, shift=shift)
        del pairs                    # one file's pairs in memory at a time
        if s.multi and shift is not None and singles is not None:
            singles = listmode_multi.corrected_singles(s, singles, shift,
                                                       int(seed), index)
        elif shift is not None and singles is not None:
            singles = gain_shift.corrected_singles(
                singles, shift, s.x_channel, s.y_channel, nchan,
                singles_shift_seeds(seeds)[0])
        counts = dict({"path": None if path is None else str(path),
                       "run_id": file_run_id(path, info),
                       "entries": None if entries is None else int(entries)},
                      **counts)
        if s.multi and shift is not None:
            counts["gain_shift"] = {
                channel_name(d): None if shift.axis(d) is None
                else list(shift.axis(d).coefficients) for d in s.detectors}
        elif index > 0 and s.track_gain_shift and not s.gain_skipped:
            counts["gain_shift"] = gain_shift.to_meta(
                s.gain_shifts.get(str(path)))
        outcome.per_file.append(counts)
        outcome.n_prompt_pairs += counts["pairs_in_windows"]["prompt"]
        outcome.n_random_pairs += counts["pairs_in_windows"]["random"]
        if prompt is None:
            prompt, random = P, R
        else:
            prompt = MatrixSort(add_matrices(prompt.matrix, P.matrix),
                                prompt.dropped + P.dropped)
            random = MatrixSort(add_matrices(random.matrix, R.matrix),
                                random.dropped + R.dropped)
        if count > 1:
            if singles is None:
                singles = s.singles if s.singles is not None else \
                    _sort_further_file(s, s.listmode, None, pairs=False)[0]
            outcome.summed_singles = (singles if outcome.summed_singles is None
                                      else add_singles(outcome.summed_singles,
                                                       singles))
        del singles
    outcome.prompt, outcome.random = prompt, random
    if outcome.summed_singles is not None:
        outcome.summed_gain_matched = follow_rebin(
            gain_matched_singles(
                s, outcome.summed_singles, seed=seed, n_summed=count),
            *(int(v) for v in choice.rebin))
    outcome.rebin = tuple(int(v) for v in choice.rebin)
    # One np.unique of the union of P's and R's cells serves both.
    outcome.result, outcome.variance = subtract_with_variance(
        outcome.prompt.matrix, outcome.random.matrix, outcome.w)
    outcome.meta = _meta(s, outcome, 1)
    progress(sort_units, total)

    done = _write_files(s, choice, outcome, files, outcome.meta, outcome.result,
                        outcome.variance, seed, progress, sort_units, total)
    # Several detectors: each pair's own matrix, subtracted with the same w
    # and written like the sum (7.5.0).
    for pair, (p, r) in outcome.pair_sorts.items():
        if outcome.error:
            break
        result, variance = subtract_with_variance(p.matrix, r.matrix, outcome.w)
        meta = _pair_meta(outcome.meta, pair, p, r, result, variance)
        done = _write_files(s, choice, outcome, choice.pair_files(pair), meta,
                            result, variance, seed, progress, done, total)
    outcome.pair_sorts = {}
    append_sort_log(s, outcome, choice)
    return outcome


def _pair_meta(meta, pair, prompt, random, result, variance):
    """The metadata of one detector pair's own matrix: the sum's, with the
    pair's axes and counts."""
    x, y = (channel_name(d) for d in pair)
    counts = meta["detector_pairs"][listmode_multi.pair_label(*pair)]
    out = {k: v for k, v in meta.items() if k not in ("detector_pairs", "input_files")}
    out.update(axes={"x": x, "y": y}, pairs_in_windows=dict(counts),
               totals={"prompt": int(prompt.matrix.total()),
                       "random": int(random.matrix.total()),
                       "net": float(result.total()),
                       "variance": float(variance.total())},
               dropped={"prompt": int(prompt.dropped), "random": int(random.dropped)})
    return out


def _write_files(session, choice, outcome, files, meta, result, variance, seed,
                 progress, done, total):
    """Write `files` ([(kind, path)]) of the matrix `result` with its
    `variance`; each one finished is added to outcome.written, and the
    first failure is put in outcome.error and ends it. `meta` is the
    full-resolution metadata. Returns the progress reached."""
    fx, fy = (int(v) for v in choice.rebin)
    # The .mtx and the sparse JSON at the chosen binning: block sums of
    # the sparse S and Var, exact, never dense.
    S = rebin_result(result, fx, fy)
    V = rebin_result(variance, fx, fy)

    def binned(x, y):
        return dict(meta, compression=x, compression_x=x, compression_y=y)
    for kind, path in files:
        try:
            if kind == "mtx":
                rounded = stochastic_round(S, seed=seed + 2)
                base = done

                def mtx_progress(rows, nrows, base=base):
                    progress(base + (800 * rows // max(nrows, 1)), total)
                size = _write_atomically(path, lambda p: save_mtx(
                    p, (S.shape, rounded.index, rounded.values), progress=mtx_progress))
                done += 800
            elif kind == "sparse":
                size = _write_atomically(path, lambda p: save_json_matrix(
                    p, (S.shape, S.index, S.values), binned(fx, fy), layout="sparse",
                    variance=(V.shape, V.index, V.values)))
                done += 50
            else:
                dfx, dfy = factor_pair(choice.dense_factor)
                dense = compress_matrix((result.shape, result.index, result.values),
                                        dfx, dfy)
                # Var is float64 already, and so is its compression: no copies.
                dense_var = compress_matrix(
                    (variance.shape, variance.index,
                     variance.values.astype(np.float64, copy=False)),
                    dfx, dfy).astype(np.float64, copy=False)
                size = _write_atomically(path, lambda p: save_json_matrix(
                    p, dense, binned(dfx, dfy), layout="dense", variance=dense_var))
                done += 50
        except Exception as exc:
            outcome.error = f"Writing {path.name} failed: {exc}"
            break
        outcome.written.append((Path(path), int(size)))
        progress(done, total)
    return done


def _size(n):
    for unit in ("bytes", "KiB", "MiB", "GiB"):
        if n < 1024 or unit == "GiB":
            return f"{n:,} {unit}" if unit == "bytes" else f"{n:,.1f} {unit}"
        n /= 1024.0


# ----------------------------------------------------------------------
# The settings log (<base>_sort_log.txt)
# ----------------------------------------------------------------------

#: The line every block of the settings log starts with.
SORT_LOG_SEPARATOR = "=" * 78


def sort_log_path(choice):
    """<folder>/<base>_sort_log.txt: one log per base name, next to the
    files it describes."""
    return Path(choice.folder) / f"{choice.base}_sort_log.txt"


def app_version():
    """The program's version as the About page shows it (build_info.py,
    written by the packaging build); from source, installer.iss's
    AppVersion marked "(running from source)", else "dev"."""
    try:
        import build_info
        return str(build_info.VERSION)
    except (ImportError, AttributeError, SyntaxError):
        pass
    try:
        iss = Path(__file__).resolve().parent / "packaging" / "windows" / "installer.iss"
        found = re.search(r'#define\s+AppVersion\s+"([^"]+)"',
                          iss.read_text(encoding="utf-8", errors="replace"))
        if found:
            return f"{found.group(1)} (running from source)"
    except OSError:
        pass
    return "dev (running from source)"


def _num(v):
    """A float as the JSON metadata holds it (repr: shortest exact)."""
    return repr(float(v))


def sort_log_text(session, outcome, choice, when=None):
    """One block of the settings log: every setting and count of this
    sort, one per line. The numbers come from outcome.meta (_meta, the
    JSON metadata) and outcome.per_file, so the log cannot disagree with
    the written files."""
    import datetime
    s, o = session, outcome
    m = o.meta or _meta(s, o, 1)
    when = when or datetime.datetime.now().astimezone()
    x_name, y_name = m["axes"]["x"], m["axes"]["y"]
    several = len(o.per_file) > 1
    out = [SORT_LOG_SEPARATOR,
           f"Sort and Save, {when:%Y-%m-%d %H:%M:%S} local time "
           f"(UTC{when:%z}), SpectraTools {app_version()}",
           ""]
    add = out.append

    add(f"Input files ({len(o.per_file)}, sorted one at a time; the first "
        f"is the reference every setting was chosen on):")
    for i, f in enumerate(o.per_file, 1):
        entries = "unknown" if f.get("entries") is None else f"{f['entries']}"
        ref = "  [reference: gain match and time windows]" if i == 1 else ""
        add(f"  {i}. {f.get('path')}{ref}")
        add(f"     run id: {f['run_id']}; entries: {entries}")

    add("Detectors and pairing:")
    if s.multi:
        add(f"  {len(s.detectors)} detectors found in the data and sorted, every one "
            f"with every other: {all_detectors_label(s)}")
        add(f"  gain reference: {channel_name(s.y_channel)}; in each detector pair "
            f"X is the detector listed later")
    else:
        add(f"  X axis: {x_name} (mapped onto {y_name}'s scale); "
            f"Y axis: {y_name} (gain reference)")
    add(f"  channels per axis (nchan): {m['nchan']}")
    flags = ", ".join(f"0x{v:X}" for v in sorted(s.exclude_values)) or "none"
    add(f"  excluded flag values: {flags}")
    add(f"  pairing: coincidence max |dt| = {int(s.max_dt_ps)} ps")

    if s.multi:
        add("Time offsets taken off before pairing (ps): " + ", ".join(
            f"{d['name']} {d['time_offset_ps']}" for d in m["detectors"]))
        alignment = getattr(s.pairs, "alignment", None)
        add("  " + (alignment.text() if alignment is not None
                    else "alignment not asked for (step 1)"))

    add("Gain matching:")
    if s.multi:
        for d in s.detectors[1:]:
            name, g = channel_name(d), s.gains.get(d)
            if d in s.gain_skips or g is None:
                add(f"  {name}: skipped, sorted on its own scale (identity)")
                continue
            add(f"  {name} -> {channel_name(s.y_channel)}: order {g.order}, "
                + ", ".join(f"c{k} = {_num(c)}" for k, c in enumerate(g.coefficients))
                + (f"; rms residual {g.rms:.6g} channels" if g.rms == g.rms else "")
                + f"; {sum(p.included for p in g.pairs)} of {len(g.pairs)} pairs used"
                + (f"; source: {g.source}" if g.source else ""))
            for p in g.pairs:
                energy = "" if p.energy is None else f", E = {float(p.energy):g} keV"
                add(f"    {'included' if p.included else 'excluded'}: "
                    f"{p.ch1:.4f} +/- {p.ch1_err:.4f} -> "
                    f"{p.ch0:.4f} +/- {p.ch0_err:.4f}{energy}")
    elif m["gain_coefficients"] is None:
        add(f"  skipped: {x_name} sorted on its own scale (identity)")
    else:
        g = s.gain
        add(f"  {m['gain']}: {y_name} channel = P({x_name} channel), "
            f"polynomial order {len(m['gain_coefficients']) - 1}")
        errors = list(getattr(g, "errors", []) or [])
        cov = getattr(g, "covariance", None)
        # A gain with an all-zero covariance (typed in, or loaded without
        # one) has no error to print: "+/- 0" would claim an exact one.
        no_error = cov is None or not np.any(np.asarray(cov, dtype=float))
        for k, c in enumerate(m["gain_coefficients"]):
            if no_error:
                err = "  (no error)"
            else:
                err = f"  (+/- {errors[k]:.6g})" if k < len(errors) else ""
            add(f"  c{k} = {_num(c)}{err}")
        rms = getattr(g, "rms", float("nan"))
        if rms == rms:
            add(f"  rms residual: {rms:.6g} channels")
        if getattr(g, "reduced_chi2", None) is not None:
            add(f"  reduced chi2: {g.reduced_chi2:.6g}")
        if getattr(g, "source", None):
            add(f"  source: {g.source}")
        anchored = anchor_sentence(m)
        if anchored:
            add(f"  {anchored}")
            for ch1, ch0 in m["gain_anchor"]["lines"]:
                add(f"    file 1 line: {x_name} {ch1:.4f} -> {y_name} {ch0:.4f}")
        pairs = list(getattr(g, "pairs", []) or [])
        n_in = sum(1 for p in pairs if p.included)
        add(f"  peak pairs: {len(pairs)} ({n_in} included in the fit); "
            f"centroids in channels")
        for p in pairs:
            energy = "" if p.energy is None else f", E = {float(p.energy):g} keV"
            add(f"    {'included' if p.included else 'excluded'}: "
                f"{x_name} {p.ch1:.4f} +/- {p.ch1_err:.4f} -> "
                f"{y_name} {p.ch0:.4f} +/- {p.ch0_err:.4f}{energy}")

    add("Gain-shift tracking (later files onto the first file's scales):")
    if not several:
        add("  not applicable: one file")
    elif not m.get("gain_shift_tracking"):
        add("  off" + (" (gain matching skipped)" if s.gain_skipped
                       and s.track_gain_shift else ""))
    elif s.multi:
        add("  on, every detector against itself in file 1")
        for i, f in enumerate(o.per_file[1:], 2):
            add(f"  {i}. {Path(f['path']).name}: " + "; ".join(
                f"{name} " + ("not corrected" if c is None else
                              "coefficients " + ", ".join(_num(v) for v in c))
                for name, c in f["gain_shift"].items()))
    else:
        add("  on")
        for i, f in enumerate(o.per_file[1:], 2):
            shift = s.gain_shifts.get(str(f.get("path")))
            name = Path(f["path"]).name if f.get("path") else f"file {i}"
            if shift is None:
                add(f"  {i}. {name}: not measured; used: no")
                continue
            add(f"  {i}. {name}: {shift.status(x_name, y_name)}; "
                f"used: {'yes' if shift.applied else 'no'}")
            add(f"     measured: {gain_shift.describe(shift, x_name, y_name)}")
            meta = f.get("gain_shift")
            if isinstance(meta, dict) and meta.get("applied"):
                add(f"     {y_name} coefficients: "
                    + ", ".join(_num(c) for c in meta["y_coefficients"]))
                add(f"     {x_name} coefficients: "
                    + ", ".join(_num(c) for c in meta["x_coefficients"]))

    win = m["windows"]
    add("Time windows (dt in ps, inclusive):")
    add(f"  granularity: {win['granularity_ps']} ps")
    add(f"  prompt: {win['prompt'][0]} .. {win['prompt'][1]} ps "
        f"({win['n_prompt_bins']} bins)")
    for k, r in enumerate(win["randoms"], 1):
        add(f"  random {k}: {r[0]} .. {r[1]} ps")
    add(f"  random bins in total: {win['n_random_bins']}")
    add(f"  weight w = {_num(m['w'])} (S = P - w R)")

    fx, fy = (int(v) for v in choice.rebin)
    add("Output:")
    add(f"  folder: {Path(choice.folder)}")
    add(f"  base name: {choice.base}")
    add(f"  rebin of the .mtx and the sparse JSON: X x{fx}, Y x{fy}")
    if choice.dense_factor is None:
        add("  dense JSON: not written")
    else:
        dfx, dfy = factor_pair(choice.dense_factor)
        add(f"  dense JSON compression: X x{dfx}, Y x{dfy}")
    add("  written:")
    if not o.written:
        add("    nothing")
    for path, size in o.written:
        human = "" if int(size) < 1024 else f", {_size(int(size))}"
        add(f"    {path}  ({int(size)} bytes{human})")
    written = {Path(p) for p, _n in o.written}
    missing = [p for _k, p in choice.all_files() if Path(p) not in written]
    if missing:
        add("  NOT written:")
        for p in missing:
            add(f"    {p}")
    if o.error:
        add(f"  error: {o.error}")

    add("Pairs:")
    for i, f in enumerate(o.per_file, 1):
        name = Path(f["path"]).name if f.get("path") else f"file {i}"
        add(f"  {i}. {name}: prompt {f['pairs_in_windows']['prompt']} in the "
            f"window, {f['totals']['prompt']} sorted, {f['dropped']['prompt']} "
            f"dropped; random {f['pairs_in_windows']['random']} in the windows, "
            f"{f['totals']['random']} sorted, {f['dropped']['random']} dropped")
    piw, tot, drop = m["pairs_in_windows"], m["totals"], m["dropped"]
    add(f"  total: prompt {piw['prompt']} in the window, {tot['prompt']} sorted, "
        f"{drop['prompt']} dropped; random {piw['random']} in the windows, "
        f"{tot['random']} sorted, {drop['random']} dropped")
    if s.multi:
        add("  by detector pair, in the windows (X-Y: prompt, random):")
        for name, c in m["detector_pairs"].items():
            add(f"    {name}: {c['prompt']}, {c['random']}")

    add("Subtraction:")
    add(f"  {m['subtraction']}: P = {tot['prompt']}, R = {tot['random']}, "
        f"net = {_num(tot['net'])}")
    add(f"  variance (P + w^2 R summed over the cells): {_num(tot['variance'])}")

    add("Seeds:")
    add(f"  base seed: {m['seed']}; .mtx stochastic rounding: "
        f"{m['seeds']['mtx_stochastic_round']}; gain-matched singles: "
        + (f"[{m['seed']}, 3, detector]" if s.multi
           else f"{int(m['seed']) + SINGLES_SEED_OFFSET}"))
    if s.multi:
        add(f"  gain dithers: {m['seeds']['streams']}")
    for i, f in enumerate(o.per_file, 1):
        add(f"  file {i}: " + ", ".join(f"{k} {v}" for k, v in f["seeds"].items()))

    add("Singles sent to the main window:")
    if o.summed_gain_matched is not None:
        for sp in o.summed_gain_matched.spectra:
            add(f"  {sp[0]}  (by this sort)")
        if o.summed_gain_matched.rebin_text():
            add("  " + o.summed_gain_matched.rebin_text())
    elif getattr(s, "gain_matched_sent_for", None) is not None:
        for name in gain_matched_names(s):
            add(f"  {name}  (by step 3)")
    else:
        add("  none")
    add("")
    return "\n".join(out) + "\n"


def append_sort_log(session, outcome, choice, when=None):
    """Append this sort's block to <base>_sort_log.txt (created if
    absent, UTF-8), keeping every earlier sort of the base. Never raises:
    a log that cannot be written is recorded in outcome.log_error, and
    the sort and its files stand. Returns True when written."""
    path = sort_log_path(choice)
    try:
        # The whole block is built first and written in one call; if the
        # write fails part-way (a full disk) the file is cut back to its
        # size before this append, so no half block is left (7.1.0).
        # os.linesep: the line endings text-mode appends always gave.
        data = sort_log_text(session, outcome, choice, when).replace(
            "\n", os.linesep).encode("utf-8")
        with open(path, "ab", buffering=0) as handle:
            start = handle.tell()
            try:
                view = memoryview(data)
                while view:
                    view = view[handle.write(view):]
            except BaseException:
                try:
                    handle.truncate(start)
                except OSError:
                    pass
                raise
    except Exception as exc:
        outcome.log_error = (f"The settings log {path} could not be written: "
                             f"{type(exc).__name__}: {exc}")
        return False
    outcome.log_path = path
    return True


# ----------------------------------------------------------------------
# The dialog
# ----------------------------------------------------------------------

class ListModeOutputDialog(StepDialog):
    """Step 5. Next reads "Sort and Save" until the files are written,
    then "Finish"; changing an option after a save turns it back into
    "Sort and Save" for another write.

    Public for the controller and tests: ``choice()`` (the OutputChoice
    the widgets describe), ``sort_and_save()``, ``open_result()``,
    ``outcome`` (the last SortOutcome) and the widgets themselves.
    """

    def __init__(self, session, parent=None):
        super().__init__(session, TITLE, parent)
        self._theme = getattr(parent, "_theme", "light")
        self.outcome = None
        self._done = False
        self._loading = False              # restoring options: do not store them back
        self._run = progress_job           # a seam for the tests
        self._build()
        self.load_from_session()

    # ------------------------------------------------------------ building
    def _build(self):
        nchan = int(self.session.nchan)
        x_name = channel_name(self.session.x_channel)
        y_name = channel_name(self.session.y_channel)
        multi = self.session.multi
        what = (f"every pair of {len(self.session.detectors)} detectors" if multi
                else f"X = {x_name}, Y = {y_name}")
        formats = QGroupBox(f"Files (asymmetric matrix, {what}, "
                            f"{nchan} × {nchan} channels)")
        fl = QVBoxLayout(formats)
        # Rebinning, X and Y independently (7.0.1): the .mtx, the sparse
        # JSON and Open result are written / opened at this binning.
        rebin_row = QHBoxLayout()
        rebin_row.addWidget(QLabel("Rebin X by"))
        self.x_rebin_combo = QComboBox()
        rebin_row.addWidget(self.x_rebin_combo)
        rebin_row.addWidget(QLabel("and Y by"))
        self.y_rebin_combo = QComboBox()
        rebin_row.addWidget(self.y_rebin_combo)
        for f in rebin_factors(nchan):
            self.x_rebin_combo.addItem(f"×{f}", f)
            self.y_rebin_combo.addItem(f"×{f}", f)
        tip = ("Sum this many ADC channels into one bin on each axis, for the "
               ".mtx, the sparse JSON and Open result. Counts and their "
               "variance are summed exactly; a bin of f channels sits at their "
               "mean channel, so peaks keep their ADC channel.")
        self.x_rebin_combo.setToolTip(tip)
        self.y_rebin_combo.setToolTip(tip)
        self.rebin_label = QLabel()
        rebin_row.addWidget(self.rebin_label)
        rebin_row.addStretch(1)
        fl.addLayout(rebin_row)
        self.mtx_check = QCheckBox(
            ".mtx – at that binning; integer cells, so each value is "
            "stochastically rounded (seeded; every cell keeps its expected "
            "value); no room for the variance")
        self.sparse_check = QCheckBox(
            "Sparse JSON – at that binning, exact values and their variance "
            "(read by SpectraTools)")
        self.mtx_check.setChecked(True)
        self.sparse_check.setChecked(True)
        fl.addWidget(self.mtx_check)
        fl.addWidget(self.sparse_check)
        dense_row = QHBoxLayout()
        self.dense_check = QCheckBox("Dense CoMPASS-style JSON, compressed by")
        self.factor_combo = QComboBox()
        # Y's own compression (7.0.1); "same as X" keeps 7.0.0's one factor.
        self.dense_y_combo = QComboBox()
        self.dense_y_combo.addItem("same on Y", None)
        factors = dense_factors(nchan)
        for f in factors:
            self.factor_combo.addItem(f"×{f}  ({nchan // f} × {nchan // f})", f)
            self.dense_y_combo.addItem(f"×{f} on Y ({nchan // f})", f)
        if PREFERRED_FACTOR in factors:
            self.factor_combo.setCurrentIndex(factors.index(PREFERRED_FACTOR))
        if not factors:
            self.dense_check.setEnabled(False)
            self.factor_combo.setEnabled(False)
            self.dense_y_combo.setEnabled(False)
            self.dense_check.setToolTip(
                f"No factor divides {nchan} into at most {DENSE_MAX} bins per axis.")
        self.dense_y_combo.setToolTip(
            "Y's compression factor, when it should differ from X's.")
        dense_row.addWidget(self.dense_check)
        dense_row.addWidget(self.factor_combo)
        dense_row.addWidget(self.dense_y_combo)
        dense_row.addStretch(1)
        fl.addLayout(dense_row)
        # Several detectors (7.5.0): the matrix is the sum of all detector
        # pairs; each can have a matrix of its own as well.
        n_pairs = len(listmode_multi.detector_pairs(self.session.detectors))
        self.pairs_check = QCheckBox(
            f"Also a matrix for each of the {n_pairs} detector pairs, in the "
            f"formats ticked above")
        self.pairs_check.setVisible(multi)
        fl.addWidget(self.pairs_check)
        self.body.addWidget(formats)

        where = QGroupBox("Where")
        form = QFormLayout(where)
        folder_row = QHBoxLayout()
        self.folder_edit = QLineEdit()
        self.browse_button = QPushButton("Browse…")
        self.browse_button.clicked.connect(self._browse)
        folder_row.addWidget(self.folder_edit, 1)
        folder_row.addWidget(self.browse_button)
        form.addRow("Folder:", folder_row)
        self.base_edit = QLineEdit()
        form.addRow("Base name:", self.base_edit)
        self.planned_label = QLabel()
        self.planned_label.setWordWrap(True)
        self.planned_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse)
        form.addRow("Will write:", self.planned_label)
        self.body.addWidget(where)

        self.summary_label = QLabel(
            "Nothing is sorted or written until you press Sort and Save.")
        self.summary_label.setWordWrap(True)
        self.summary_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse)
        self.body.addWidget(self.summary_label, 1)

        open_row = QHBoxLayout()
        self.open_button = QPushButton("Open result")
        self.open_button.setEnabled(False)
        self.open_button.clicked.connect(self.open_result)
        open_row.addWidget(self.open_button)
        # Several files: steps 2-4 showed the first file's singles; the
        # sum over all files exists only once they are all sorted.
        self.send_singles_button = QPushButton("Send summed singles")
        self.send_singles_button.setToolTip(
            "Add the singles of both detectors, summed over all files and "
            "gain-matched (the mapped detector on the reference's scale), to "
            "the main window again, "
            "replacing the ones the sort added.")
        self.send_singles_button.setEnabled(False)
        self.send_singles_button.setVisible(n_files(self.session) > 1)
        self.send_singles_button.clicked.connect(self.send_summed_singles)
        open_row.addWidget(self.send_singles_button)
        self.sent_label = QLabel()
        open_row.addWidget(self.sent_label)
        open_row.addStretch(1)
        self.body.addLayout(open_row)
        # Several files (7.0.1): the summed singles, Y raw and X
        # gain-matched, go to the main window by themselves after the sort;
        # this says what was sent and what the gain map dropped.
        self.gain_matched_label = QLabel()
        self.gain_matched_label.setWordWrap(True)
        self.gain_matched_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse)
        self.body.addWidget(self.gain_matched_label)

        for check in (self.mtx_check, self.sparse_check, self.dense_check,
                      self.pairs_check):
            check.toggled.connect(self._options_changed)
        self.factor_combo.currentIndexChanged.connect(self._options_changed)
        self.dense_y_combo.currentIndexChanged.connect(self._options_changed)
        self.x_rebin_combo.currentIndexChanged.connect(self._options_changed)
        self.y_rebin_combo.currentIndexChanged.connect(self._options_changed)
        self.folder_edit.textChanged.connect(self._options_changed)
        self.base_edit.textChanged.connect(self._options_changed)
        self.next_button.setText("Sort and Save")

    def _browse(self):
        folder = QFileDialog.getExistingDirectory(
            self, "Output folder", self.folder_edit.text())
        if folder:
            self.folder_edit.setText(folder)

    # ------------------------------------------------------------ options
    def rebin(self):
        """(fx, fy) chosen for the .mtx, the sparse JSON and Open result."""
        fx = self.x_rebin_combo.currentData()
        fy = self.y_rebin_combo.currentData()
        return (1 if fx is None else int(fx)), (1 if fy is None else int(fy))

    def dense_choice(self):
        """The dense JSON's factor: an int for one factor on both axes (as
        in 7.0.0), (fx, fy) when Y's differs; None when not ticked."""
        if not (self.dense_check.isChecked() and self.factor_combo.count()):
            return None
        fx = int(self.factor_combo.currentData())
        fy = self.dense_y_combo.currentData()
        if fy is None or int(fy) == fx:
            return fx
        return fx, int(fy)

    def choice(self):
        return OutputChoice(Path(self.folder_edit.text().strip()),
                            self.base_edit.text().strip(),
                            self.mtx_check.isChecked(), self.sparse_check.isChecked(),
                            self.dense_choice(), self.rebin(),
                            tuple(listmode_multi.detector_pairs(self.session.detectors))
                            if self.session.multi and self.pairs_check.isChecked()
                            else ())

    def _options_changed(self, *_):
        self.factor_combo.setEnabled(self.dense_check.isChecked())
        self.dense_y_combo.setEnabled(self.dense_check.isChecked())
        n = int(self.session.nchan)
        fx, fy = self.rebin()
        self.rebin_label.setText(f"→ {n // fx:,} × {n // fy:,} bins (X × Y)")
        choice = self.choice()
        files = choice.files()
        text = "\n".join(str(p) for _k, p in files) if files else "(nothing ticked)"
        if files and choice.detector_pairs:
            names = [p.name for _k, p in choice.pair_files(choice.detector_pairs[0])]
            text += (f"\nand {len(files) * len(choice.detector_pairs)} files of single "
                     f"detector pairs ({', '.join(names)}, …)")
        self.planned_label.setText(text)
        if not self._loading:
            self._store_options()
        if self._done:
            self._done = False
            self.next_button.setText("Sort and Save")

    def _store_options(self):
        """Keep the options on the session as they are edited, so Back
        and a later visit restore them (Back never calls
        apply_to_session)."""
        self.session.output_options = {
            "source_path": self.session.path,
            "source_paths": list(self.session.paths),
            "folder": self.folder_edit.text(),
            "base": self.base_edit.text(),
            "mtx": self.mtx_check.isChecked(),
            "sparse": self.sparse_check.isChecked(),
            "dense": self.dense_check.isChecked(),
            "factor": (int(self.factor_combo.currentData())
                       if self.factor_combo.count() else None),
            "dense_y": self.dense_y_combo.currentData(),
            "rebin": list(self.rebin()),
            "detector_pairs": self.pairs_check.isChecked(),
        }

    def _restore_options(self, options):
        self.folder_edit.setText(str(options.get("folder", "")))
        self.base_edit.setText(str(options.get("base", "")))
        self.mtx_check.setChecked(bool(options.get("mtx", True)))
        self.sparse_check.setChecked(bool(options.get("sparse", True)))
        self.dense_check.setChecked(bool(options.get("dense", False))
                                    and self.dense_check.isEnabled())
        self.pairs_check.setChecked(bool(options.get("detector_pairs", False)))
        index = self.factor_combo.findData(options.get("factor"))
        if index >= 0:
            self.factor_combo.setCurrentIndex(index)
        index = self.dense_y_combo.findData(options.get("dense_y"))
        if index >= 0:
            self.dense_y_combo.setCurrentIndex(index)
        fx, fy = options.get("rebin", (1, 1))
        for combo, f in ((self.x_rebin_combo, fx), (self.y_rebin_combo, fy)):
            index = combo.findData(int(f))
            if index >= 0:
                combo.setCurrentIndex(index)

    def _problem(self, choice):
        if not choice.files():
            return "Tick at least one file to write."
        if not choice.base:
            return "Give a base name for the files."
        if _BAD_NAME.search(choice.base):
            return ("The base name may not contain any of < > : \" / \\ | ? * "
                    "(it names files in the folder above).")
        if not str(choice.folder) or not Path(choice.folder).is_dir():
            return f"The folder {choice.folder} does not exist."
        names = [p.name for _k, p in choice.files()]
        if len(set(names)) != len(names):
            return ("The sparse and the dense JSON would both be called "
                    f"{max(set(names), key=names.count)}: they are at the same "
                    "binning. Untick one, or choose another factor for one of them.")
        return None

    # ------------------------------------------------------------ sorting
    def next_pressed(self):
        """The first press sorts and saves and stays on this step; only
        after a successful save does Next ("Finish") end the operation.
        The sort is a job: its continuation (7.1.1) records the result and
        turns Next into Finish once this press has returned."""
        if self._done:
            return True
        self.sort_and_save()
        return False

    def sort_and_save(self):
        """Sort, subtract and write. Returns a dialog_utils.Flow whose
        value is True when every ticked file was written; the sort runs on
        a worker, and what follows it runs from its finished (7.1.1),
        after this returns."""
        return start_flow(self._sort_and_save_flow(), error_parent=self,
                          error_title=self.windowTitle())

    def _sort_and_save_flow(self):
        choice = self.choice()
        problem = self._problem(choice)
        if problem:
            QMessageBox.warning(self, self.windowTitle(), problem)
            return False
        existing = [p for _k, p in choice.all_files() if p.exists()]
        if existing:
            answer = QMessageBox.question(
                self, self.windowTitle(),
                "These files already exist and will be replaced:\n\n"
                + "\n".join(str(p) for p in existing[:20])
                + (f"\nand {len(existing) - 20} more" if len(existing) > 20 else "")
                + "\n\nReplace them?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No)
            if answer != QMessageBox.StandardButton.Yes:
                return False
        outcome, error = yield from self._run(
            self, self.windowTitle(), "Sorting and writing the matrices…",
            lambda progress: sort_and_write(self.session, choice, progress))
        if error is not None:
            self.summary_label.setText(f"Nothing was written: {error}")
            QMessageBox.warning(self, self.windowTitle(), error)
            return False
        self._record(outcome)
        if outcome.error:
            QMessageBox.warning(self, self.windowTitle(), outcome.error)
            return False
        remember_folder(self.session, choice.folder)
        self._done = True
        self.next_button.setText("Finish")
        return True

    def _record(self, outcome):
        s = self.session
        self.outcome = outcome
        s.prompt_matrix = outcome.prompt.matrix
        s.result_matrix = outcome.result
        s.result_variance = outcome.variance
        s.dropped = outcome.dropped
        s.summed_singles = outcome.summed_singles
        for path, _size_ in outcome.written:
            if str(path) not in s.written:
                s.written.append(str(path))
        self.open_button.setEnabled(True)
        self._update_send_singles()
        self.summary_label.setText(self.summary_text(outcome))
        self.send_gain_matched_summed(outcome)

    def send_gain_matched_summed(self, outcome):
        """Several files (7.0.1): the singles summed over every file -- Y
        raw, X gain-matched -- go to the main window as soon as the sort
        is done, replacing the ones an earlier sort of the same files
        sent, in this session or an earlier one (gain_matched_tag).
        Returns True when sent."""
        s = self.session
        matched = getattr(outcome, "summed_gain_matched", None)
        if matched is None or s.send_spectra is None:
            return False
        try:
            s.send_spectra(matched.spectra,
                           replace=gain_matched_tag(s, GAIN_MATCHED_SUMMED_TAG,
                                                    n_files(s)),
                           note=matched.note())
        except Exception as exc:  # a slot must never swallow it
            QMessageBox.warning(self, self.windowTitle(),
                                f"Could not add the gain-matched summed singles:"
                                f"\n\n{type(exc).__name__}: {exc}")
            return False
        s.summed_gain_matched_dropped = (matched.below, matched.above)
        self.gain_matched_label.setText(
            "Added to the main window: "
            + ", ".join(sp[0] for sp in matched.spectra) + ". "
            + matched.dropped_text()
            + (" " + matched.rebin_text() if matched.rebin_text() else ""))
        return True

    # ------------------------------------------------------- summed singles
    def _update_send_singles(self):
        s = self.session
        self.send_singles_button.setEnabled(
            s.summed_singles is not None and s.send_spectra is not None)

    def summed_gain_matched(self):
        """The GainMatchedSingles of the singles summed over all files:
        Y as the gain reference, X mapped onto Y's scale (raw only when
        step 3 skipped the gain match) -- the same spectra, names and
        dither the sort sent by itself. Until 7.0.3 this button sent both
        channels raw, so CH1 sat on its own gain beside CH0.

        The sort's own outcome.summed_gain_matched when it was made from
        these very singles (7.3.0 audit, C8): mapping them again gives
        the same counts, at the cost of another dithered pass."""
        s = self.session
        o = self.outcome
        if (o is not None and o.summed_gain_matched is not None
                and o.summed_singles is s.summed_singles):
            return o.summed_gain_matched
        seed = self.outcome.seed if self.outcome is not None else DEFAULT_SEED
        rebin = self.outcome.rebin if self.outcome is not None else (1, 1)
        return follow_rebin(
            gain_matched_singles(s, s.summed_singles, seed=seed,
                                 n_summed=n_files(s)), *rebin)

    def send_summed_singles(self):
        """Send summed singles: the singles summed over every file, gain
        matched (summed_gain_matched), to the main window. They replace
        the pair the sort sent (same replace tag), so pressing it after a
        spectrum was closed brings it back without duplicating the other.
        Returns True when sent."""
        s = self.session
        if s.summed_singles is None or s.send_spectra is None:
            return False
        try:
            matched = self.summed_gain_matched()
            spectra = matched.spectra
            s.send_spectra(spectra,
                           replace=gain_matched_tag(s, GAIN_MATCHED_SUMMED_TAG,
                                                    n_files(s)),
                           note=matched.note())
        except Exception as exc:  # a slot must never swallow it
            QMessageBox.warning(self, self.windowTitle(),
                                f"Could not add the spectra:\n\n"
                                f"{type(exc).__name__}: {exc}")
            return False
        # What the map dropped, as send_gain_matched_summed records it:
        # left stale before 7.3.0's audit (C8).
        s.summed_gain_matched_dropped = (matched.below, matched.above)
        self.sent_label.setText(
            "Sent: " + ", ".join(sp[0] for sp in spectra)
            + (" " + matched.rebin_text() if matched.rebin_text() else ""))
        return True

    @staticmethod
    def summary_text(o):
        p_total = int(o.prompt.matrix.total())
        r_total = int(o.random.matrix.total())
        lines = []
        if len(o.per_file) > 1:
            lines.append(f"{len(o.per_file)} files, each sorted on its own "
                         f"(no pair joins two files):")
            for i, f in enumerate(o.per_file, 1):
                name = Path(f["path"]).name if f.get("path") else f"file {i}"
                ref = " (reference)" if i == 1 else ""
                lines.append(
                    f"    {i}. {name}{ref}: prompt {f['pairs_in_windows']['prompt']:,} "
                    f"pairs, {f['totals']['prompt']:,} sorted; random "
                    f"{f['pairs_in_windows']['random']:,} pairs, "
                    f"{f['totals']['random']:,} sorted; dropped "
                    f"{f['dropped']['prompt'] + f['dropped']['random']:,}.")
            lines.append("Summed over all files:")
        lines += [
            f"Prompt: {o.n_prompt_pairs:,} pairs in the window, {p_total:,} sorted "
            f"({o.prompt.dropped:,} dropped off the matrix edge).",
            f"Random: {o.n_random_pairs:,} pairs in the windows, {r_total:,} sorted "
            f"({o.random.dropped:,} dropped off the matrix edge).",
            f"w = {o.w:.6g}.   Net = P − w R = {p_total:,} − {o.w:.6g} "
            f"× {r_total:,} = {float(o.result.total()):,.2f}.",
            f"Dropped off the edge in total: {o.dropped:,}.   Seed: {o.seed}.",
        ]
        if o.variance is not None:
            lines.append(
                f"Variance of the net, P + w² R summed over the cells: "
                f"{float(o.variance.total()):,.2f} (σ = "
                f"{float(o.variance.total()) ** 0.5:,.2f}); stored in each JSON, "
                f"not in the .mtx.")
        matched = getattr(o, "summed_gain_matched", None)
        if matched is not None and matched.rebin_text():
            lines.append(matched.rebin_text())
        if o.written:
            lines.append("Written:")
            lines += [f"    {p}  ({_size(n)})" for p, n in o.written]
        if o.error:
            lines.append(o.error)
        if getattr(o, "log_path", None) is not None:
            lines.append(f"Settings log (appended): {o.log_path}")
        if getattr(o, "log_error", None):
            lines.append(o.log_error)
        return "\n".join(lines)

    # ------------------------------------------------------------ opening
    def _compression_offer(self):
        """The dense JSON's factor (int, or (fx, fy)) to offer as the
        smaller alternative in Open result, or None: not ticked, x1, or
        the same binning as the rebinned result itself."""
        choice = self.choice()
        dense = choice.dense_factor
        if dense is None or factor_pair(dense) in ((1, 1), tuple(choice.rebin)):
            return None
        return dense

    def _ask_open(self, full_bytes, factor):
        """'full' (the result at the chosen binning), 'compressed' (the
        dense JSON's) or None (cancel)."""
        box = QMessageBox(self)
        box.setWindowTitle("Open result")
        box.setIcon(QMessageBox.Icon.Warning)
        n = int(self.session.nchan)
        rx, ry = self.rebin()
        if (rx, ry) == (1, 1):
            text = (f"The full-resolution result is {n:,} × {n:,} cells; as a "
                    f"dense float64 matrix it needs {_size(full_bytes)} of memory.")
            full_label = "Open full resolution"
        else:
            text = (f"The result rebinned {binning_text(rx, ry)} is "
                    f"{n // rx:,} × {n // ry:,} cells; as a dense float64 matrix "
                    f"it needs {_size(full_bytes)} of memory.")
            full_label = f"Open rebinned {binning_text(rx, ry)}"
        if self.session.result_variance is not None:
            text += (" Its variance (P + w² R per cell) is held beside it, "
                     "sparse where it is sparse.")
        compressed = None
        if factor:
            fx, fy = factor_pair(factor)
            text += (f"\n\nThe {binning_text(fx, fy)} compressed version "
                     f"({n // fx:,} × {n // fy:,}) needs {_size((n // fx) * (n // fy) * 8)}.")
            compressed = box.addButton(f"Open {binning_text(fx, fy)} compressed",
                                       QMessageBox.ButtonRole.AcceptRole)
        full = box.addButton(full_label, QMessageBox.ButtonRole.AcceptRole)
        box.addButton(QMessageBox.StandardButton.Cancel)
        box.setDefaultButton(compressed or full)
        box.setText(text)
        box.exec()
        clicked = box.clickedButton()
        if clicked is full:
            return "full"
        if compressed is not None and clicked is compressed:
            return "compressed"
        return None

    def saved_file(self, how, fx, fy):
        """The written JSON file that holds exactly what Open result opens
        as `how` ('full' / 'compressed') at (fx, fy), or None. The sparse
        JSON at the rebin choice, or the dense JSON at its compression,
        each in the folder and under the base name now chosen; only these
        hold S's exact values (the .mtx holds them stochastically rounded).
        Every file in session.written is of the current result: changing
        any earlier step clears the list (invalidate_from)."""
        choice = self.choice()
        kind = "dense" if how == "compressed" else "sparse"
        written = {str(p) for p in self.session.written}
        for k, path in choice.files():
            if k != kind:
                continue
            binning = (factor_pair(choice.dense_factor) if k == "dense"
                       else tuple(choice.rebin))
            if binning == (fx, fy) and str(path) in written:
                return path
        return None

    def open_label(self, how, fx, fy):
        """The name Open result gives the Matrix panel (the main window
        makes it a path in the run's folder): the base name and the
        binning, as the JSON file at that binning is named, and, when no
        such file was written -- the factors changed after the save, say
        -- " (not saved)", so the panel never passes for a file that does
        not exist."""
        name = self.choice().base or default_base_name(self.session)
        if how == "compressed" and fx == fy:
            label = f"{name} (×{fx})"
        else:
            label = f"{name}{binning_suffix(fx, fy)}"
        if self.saved_file(how, fx, fy) is None:
            label += " (not saved)"
        return label

    def open_result(self):
        """Hand S to the main window as a dense float64 [y][x] matrix,
        asking first when it is big, at the binning chosen now (whether or
        not it was saved; see open_label for the name). Returns what was
        opened ('full' / 'compressed') or None."""
        s = self.session
        S = s.result_matrix
        if S is None:
            return None
        if s.open_matrix is None:
            QMessageBox.warning(self, "Open result",
                                "No main window to open the matrix in.")
            return None
        V = s.result_variance
        rx, ry = self.rebin()
        ny, nx = int(S.shape[0]), int(S.shape[1])
        full_bytes = (ny // ry) * (nx // rx) * 8
        factor = self._compression_offer()
        how = "full"
        if full_bytes >= OPEN_WARN_BYTES:
            how = self._ask_open(full_bytes, factor)
            if how is None:
                return None
        fx, fy = factor_pair(factor) if how == "compressed" else (rx, ry)
        shape = (ny // fy, nx // fx)
        needed = shape[0] * shape[1] * 8 + OPEN_OVERHEAD_BYTES
        if V is not None:
            # The variance doubles a dense panel's memory; a sparse one
            # costs per stored cell (matrix_variance). P + w² R has at most
            # as many cells as at full resolution.
            needed += variance_bytes(shape, min(len(V.index), shape[0] * shape[1]))
        problem = system_memory.shortfall_message(
            "Opening the result in a Matrix panel", needed)
        if problem:
            QMessageBox.warning(self, "Open result", problem)
            return None
        label = self.open_label(how, fx, fy)
        try:
            if (fx, fy) == (1, 1):
                matrix = to_dense(S, dtype=np.float64)
            else:
                matrix = compress_matrix((S.shape, S.index, S.values), fx, fy)
                matrix = matrix.astype(np.float64, copy=False)
            axes = (axis_for_compression(fx), axis_for_compression(fy))
            if V is None:
                s.open_matrix(label, matrix, axes)
            else:
                binned = rebin_result(V, fx, fy)
                variance = CellVariance.from_sparse(binned.shape, binned.index,
                                                    binned.values)
                del binned
                s.open_matrix(label, matrix, axes, variance=variance)
        except MemoryError:
            QMessageBox.warning(self, "Open result",
                                "Not enough memory to open the matrix.")
            return None
        return how

    # ------------------------------------------------------------ session
    def load_from_session(self):
        s = self.session
        options = s.output_options
        self._loading = True
        try:
            # Made for these very files (a base name carries the first
            # run's ID and, with several, their number).
            if options is not None and options.get("source_path") == s.path \
                    and options.get("source_paths", [s.path]) == s.paths:
                self._restore_options(options)
            else:
                self.folder_edit.setText(str(initial_folder(s)))
                self.base_edit.setText(default_base_name(s))
        finally:
            self._loading = False
        self._options_changed()
        self.open_button.setEnabled(s.result_matrix is not None)
        self._update_send_singles()
        if s.result_matrix is not None and s.written:
            self.summary_label.setText(
                "Already written:\n" + "\n".join(f"    {p}" for p in s.written))

    def apply_to_session(self):
        # Reached only after a successful save (see next_pressed); the
        # session was filled by _record.
        if not self._done:
            return "Sort and save first."
        return None
