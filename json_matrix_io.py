"""Gamma-gamma matrices as JSON: CAEN CoMPASS's export, and the files
SpectraTools itself writes since 7.0.0.

**CoMPASS files.** The file is one JSON object. Only its ``data`` member
is read: a rectangular 2-D array of counts.

**Orientation.** CoMPASS writes ``data[x][y]`` -- each row of the array is
one X bin. This app indexes matrices ``[y][x]`` (rows are Y; see
root_io._extract, which faces the same choice for uproot), so the array is
transposed on the way in. That was established by comparing a JSON export
cell for cell with the ROOT file CoMPASS wrote for the same run, whose axes
are labelled: read as [x][y] all 1,048,576 cells agree, read the other way
228,998 counts move. A swap raises no error on a square matrix -- every cut
would simply land on the other detector -- so the comparison is a test
(tests/test_json_matrix_io.py), not just this note.

**What is deliberately ignored.** The file also carries ``calibration``,
``UoM`` and per-axis ``limits``. They do not describe the bins: with them
the Co-60 pair lands near 388 and 445 keV instead of 1173 and 1332, the
``limits`` imply 5.5 ADC channels per bin where the ROOT file of the same
run has 16, and one calibration cannot serve two detectors with different
gains anyway. So, exactly as for ROOT matrices, the panel works in channels
and projections are calibrated in the app.

The JSON's array is one bin longer per axis than the ROOT histogram's
in-range bins; that last row and column correspond to ROOT's overflow bin.
They are kept rather than trimmed, so no count in the file is dropped.

**SpectraTools files (7.0.0).** A random-subtracted matrix holds negative
and fractional counts, which a CoMPASS file never does, and at the
digitizer's full 16384 x 16384 a dense array would be gigabytes of text.
So save_json_matrix writes one of two layouts (the plan's option (c)):

* **sparse**, any size, read by SpectraTools only::

      {"format": "sparse", "shape": [ny, nx], "spectratools": {...},
       "x": [...], "y": [...], "v": [...]}

  one (x, y, v) triple per non-zero cell, ``v`` the exact value;
* **dense CoMPASS layout** -- ``data[x][y]`` plus CoMPASS's ``title``,
  ``xaxis`` and ``yaxis`` -- only up to 4096 bins per axis, i.e. for a
  matrix compressed by a factor of 4 or more from 16384.

Both carry a ``spectratools`` metadata block. Its presence is what tells
the reader the file is ours: only then are negative and fractional values
accepted. A CoMPASS file (no block) keeps the strict whole-non-negative
check unchanged. The block's ``compression`` factor gives the panel the
right ChannelAxis (axis_for_compression), so a peak in a compressed matrix
reads at the same ADC channel as in the 16k singles
([[feedback_hdtv_axis_convention_for_2d]]).

**7.0.1 additions** (new keys only; a 7.0.0 file reads exactly as before):

* ``compression_x`` / ``compression_y`` in the metadata block: X and Y
  may be rebinned by different factors. When present they give each
  axis its own ChannelAxis; ``compression`` is still written (the X
  factor) because 7.0.0 requires it, and a file without the two keys
  uses ``compression`` for both axes, as 7.0.0 did.
* a ``variance`` member: the per-cell variance Var = P + w² R of a
  random-subtracted matrix (matrix_variance). In the sparse layout it is
  ``{"x": [...], "y": [...], "v": [...]}`` -- its own cells, because a
  cell where S = P - w R cancels to zero still has a variance -- and in
  the dense layout a ``data``-shaped array, ``variance[x][y]`` like
  ``data``. Only a SpectraTools file's variance is read; it must be
  finite and non-negative. A .mtx has no room for it.
"""

import json
import math
import os
import re

import numpy as np

from channel_axis import ChannelAxis
from histogram_io import ParseError
from int64_cast import checked_round_to_int64
from matrix_rebin import rebin_dense
from mtx_io import coalesce_sparse

META_KEY = "spectratools"

# What every SpectraTools matrix file records about how it was made, so a
# result can be traced back and reproduced. `axes` is filled in if the
# caller leaves it out; the rest must be supplied.
REQUIRED_META_KEYS = ("compression", "source_run", "windows", "w", "seed",
                      "gain_coefficients")
DEFAULT_AXES = {"x": "CH1", "y": "CH0"}

# The largest dense CoMPASS-layout matrix this writes: 4096 x 4096 is the
# 16384-channel digitizer compressed by 4, already ~100 MB of JSON text.
DENSE_MAX = 4096

# Values per json.dumps call while streaming the big arrays, so a file of
# 10**7 cells is written without first holding 10**7 Python objects.
_CHUNK = 65536


def axis_for_compression(factor):
    """The ChannelAxis of a matrix compressed by `factor`, or None for 1
    (one bin per ADC channel, the identity axis).

    Compression sums factor x factor cells, so bin b holds the integer ADC
    channels f*b .. f*b + f - 1 and its channel is their mean,
    f*b + (f - 1)/2 -- channel_axis.from_bin_edges's integer-mean rule for
    the edges [f*b, f*b + f), which is what makes a peak land on the same
    channel as in the full-resolution singles."""
    f = _check_factor(factor)
    if f == 1:
        return None
    return ChannelAxis(offset=(f - 1) / 2.0, width=float(f))


def _check_factor(factor):
    if isinstance(factor, bool) or not isinstance(factor, (int, np.integer)) or factor < 1:
        raise ValueError(f"compression factor must be a positive integer, got {factor!r}")
    return int(factor)


def compress_matrix(matrix, factor, factor_y=None):
    """Sums `factor` x `factor` blocks of a [y][x] matrix (dense 2-D array,
    or the (shape, flat_indices, values) sparse triple of
    mtx_io.coalesce_sparse) into a dense array of shape (ny/f, nx/f).

    `factor_y` (7.0.1), when given, is Y's own factor and `factor` X's:
    blocks of factor_y rows x factor columns, shape (ny/fy, nx/fx).

    The factor must divide both dimensions: a ragged last bin would hold
    fewer channels and sit off the axis axis_for_compression describes.
    Integer input stays int64, anything else becomes float64. The sparse
    form never builds the full-resolution matrix."""
    f = _check_factor(factor)
    fy = f if factor_y is None else _check_factor(factor_y)
    if isinstance(matrix, tuple):
        if len(matrix) != 3:
            raise ValueError("a sparse matrix must be given as (shape, flat_indices, values)")
        ny, nx, idx, vals = coalesce_sparse(*matrix)
    else:
        dense = np.asarray(matrix)
        if dense.ndim != 2:
            raise ValueError(f"a matrix must be 2-D (got {dense.ndim}-D)")
        ny, nx = dense.shape
    if ny % fy or nx % f:
        if fy == f:
            raise ValueError(
                f"compression factor {f} does not divide the {ny} x {nx} matrix"
            )
        raise ValueError(
            f"compression factors {f} (X) and {fy} (Y) do not divide the "
            f"{ny} x {nx} matrix"
        )
    cy, cx = ny // fy, nx // f
    if not isinstance(matrix, tuple):
        # The same block sum as the panel's Rebin..., a band of rows at a
        # time with no whole-matrix dtype copy; with the factors dividing
        # the shape it leaves nothing out.
        return rebin_dense(dense, f, fy)[0]
    # The sparse block sum stays here rather than going through
    # matrix_rebin.rebin_sparse: that one returns sparse cells, sorted by
    # an np.unique, and gives the same dense array 2-4x slower.
    integer = vals.dtype.kind in "iu"
    target = (idx // nx // fy) * cx + (idx % nx) // f
    out = np.zeros(cy * cx, dtype=np.int64 if integer else np.float64)
    np.add.at(out, target, vals.astype(out.dtype, copy=False))
    return out.reshape(cy, cx)


# --- writing --------------------------------------------------------------


def meta_factors(meta):
    """(fx, fy), the X and Y compression factors a metadata block gives:
    compression_x / compression_y when present (7.0.1), else the one
    ``compression`` for both axes (7.0.0). (1, 1) for no block."""
    if not meta:
        return 1, 1
    both = meta.get("compression", 1)
    return (_check_factor(meta.get("compression_x", both)),
            _check_factor(meta.get("compression_y", both)))


def axes_for_meta(meta):
    """(x_axis, y_axis) as MatrixPanel takes them, from a metadata block."""
    fx, fy = meta_factors(meta)
    return axis_for_compression(fx), axis_for_compression(fy)


def _check_meta(meta):
    if not isinstance(meta, dict):
        raise ValueError("matrix metadata must be a dict")
    missing = [k for k in REQUIRED_META_KEYS if k not in meta]
    if missing:
        raise ValueError(
            "matrix metadata is missing " + ", ".join(missing)
            + f" (required: {', '.join(REQUIRED_META_KEYS)})"
        )
    out = dict(meta)
    out["compression"] = _check_factor(out["compression"])
    for key in ("compression_x", "compression_y"):
        if key in out:
            out[key] = _check_factor(out[key])
    out.setdefault("axes", dict(DEFAULT_AXES))
    try:
        json.dumps(out, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"matrix metadata cannot be stored as JSON: {exc}") from exc
    return out


def _value_kind(values):
    """'int' if every value can be written as a JSON integer without loss,
    else 'float'. Refuses booleans, non-numbers and non-finite values."""
    if values.dtype.kind in "iu":
        return "int"
    if values.dtype.kind != "f":
        raise ValueError(
            f"matrix values must be numbers (got {values.dtype}); "
            "booleans and other types are not counts"
        )
    if values.size and not np.all(np.isfinite(values)):
        raise ValueError("matrix values must be finite (no NaN or infinity)")
    if values.size == 0:
        return "int"
    whole = np.all(values == np.rint(values)) and np.max(np.abs(values)) < 2.0**53
    return "int" if whole else "float"


def _json_numbers(values, kind):
    """Comma-separated JSON numbers for a 1-D array, exact: integers as
    integers, floats via Python's shortest round-trip repr (json's own)."""
    if kind == "int":
        values = values.astype(np.int64, copy=False)
    else:
        values = values.astype(np.float64, copy=False)
    return json.dumps(values.tolist(), separators=(",", ":"), allow_nan=False)[1:-1]


def _write_array(fh, values, kind):
    fh.write("[")
    for start in range(0, values.size, _CHUNK):
        if start:
            fh.write(",")
        fh.write(_json_numbers(values[start:start + _CHUNK], kind))
    fh.write("]")


def _checked_variance(variance, ny, nx):
    """The variance to write, checked: None, (flat indices, values) for a
    sparse triple, or a matrix_variance.CellVariance -- left as it is, so
    that a dense variance written in the dense layout stays dense rather
    than going dense -> sparse triple -> dense (an argsort and two more
    arrays of the matrix's size)."""
    if variance is None:
        return None
    from matrix_variance import as_cell_variance, variance_problem

    if isinstance(variance, tuple):
        if len(variance) != 3:
            raise ValueError("a sparse variance must be given as (shape, flat_indices, values)")
        vy, vx, idx, vals = coalesce_sparse(*variance)
        cv_shape = (vy, vx)
        vals = np.asarray(vals, dtype=np.float64)
        if variance_problem(vals):
            raise ValueError("variance values must be finite and not negative")
        out = idx, vals
    else:
        out = as_cell_variance(variance)
        cv_shape = out.shape
    if tuple(cv_shape) != (ny, nx):
        raise ValueError(
            f"the variance is {cv_shape[1]} x {cv_shape[0]} but the matrix is "
            f"{nx} x {ny} (X x Y)")
    return out


#: Columns of the [y][x] array transposed per step while the dense layout
#: is written: CoMPASS's rows are X, and transposing the whole array would
#: copy it (128 MiB at 4096 x 4096 in float64, for the data and again for
#: a variance).
_DENSE_COLUMNS = 256


def _write_dense_rows(fh, array, kind=None):
    """Writes [array.T[0], array.T[1], ...] -- the CoMPASS layout's
    data[x][y] of a [y][x] array -- transposing _DENSE_COLUMNS columns at
    a time. `kind` is _value_kind's for every row, or None to take each
    row's own (the variance's rule). Adding 0.0 turns a -0.0 into 0.0 and
    leaves every other value as it is; a sparse variance never held -0.0
    (its zeros are not stored), so neither may a dense one here."""
    nx = array.shape[1]
    fh.write("[")
    for x0 in range(0, nx, _DENSE_COLUMNS):
        block = np.ascontiguousarray(array[:, x0:x0 + _DENSE_COLUMNS].T)
        if kind is None:
            block += 0.0
        for k in range(block.shape[0]):
            if x0 + k:
                fh.write(",")
            row = block[k]
            fh.write("[" + _json_numbers(row, _value_kind(row) if kind is None else kind) + "]")
    fh.write("]")


def save_json_matrix(path, matrix, meta, layout="sparse", variance=None):
    """Writes a [y][x] matrix (dense 2-D array, integer or float, or the
    sparse triple (shape, flat_indices, values) of mtx_io.coalesce_sparse)
    as JSON, with `meta` stored as the ``spectratools`` block.

    layout="sparse" (default): the sparse layout, any size, streamed
    from the non-zero cells only -- a 16384 x 16384 sparse input is never
    made dense. x is the column
    (CH1), y the row (CH0), v the exact value.

    layout="dense": the CoMPASS layout, data[x][y] (the app's [y][x]
    transposed back, the exact inverse of load_json_matrix), refused above
    DENSE_MAX bins per axis with a message pointing at the sparse layout.

    `meta` must hold REQUIRED_META_KEYS; `compression` is the factor the
    matrix was compressed by (1 = full resolution), from which the reader
    rebuilds the channel axes -- or, when X and Y differ, compression_x
    and compression_y. `variance` (optional; a dense array, a sparse
    triple or a matrix_variance.CellVariance of the matrix's shape) is
    written as the ``variance`` member described in the module docstring.
    Raises ValueError for bad input."""
    meta = _check_meta(meta)
    if layout not in ("sparse", "dense"):
        raise ValueError(f'layout must be "sparse" or "dense", got {layout!r}')

    if isinstance(matrix, tuple):
        if len(matrix) != 3:
            raise ValueError("a sparse matrix must be given as (shape, flat_indices, values)")
        ny, nx, idx, vals = coalesce_sparse(*matrix)
        dense = None
    else:
        dense = np.asarray(matrix)
        if dense.ndim != 2 or dense.size == 0:
            raise ValueError(f"a matrix must be a non-empty 2-D array (got shape {dense.shape})")
        ny, nx = dense.shape
    var = _checked_variance(variance, ny, nx)

    if layout == "dense":
        if ny > DENSE_MAX or nx > DENSE_MAX:
            raise ValueError(
                f"A {ny} x {nx} matrix is too large for the dense CoMPASS JSON "
                f"layout (at most {DENSE_MAX} bins per axis). Compress it by a "
                f"factor of {math.ceil(max(ny, nx) / DENSE_MAX)} or more, or "
                'save it with layout="sparse", which has no size limit.'
            )
        if dense is None:
            dense = np.zeros(ny * nx, dtype=vals.dtype)
            dense[idx] = vals
            dense = dense.reshape(ny, nx)
        kind = _value_kind(dense)
        fx, fy = meta_factors(meta)
        document_head = {
            "title": meta.get("title", "SpectraTools gamma-gamma matrix"),
            "xaxis": {"label": "ADC channel " + str(meta["axes"].get("x", "")).strip(),
                      "limits": [0, nx * fx], "nBins": nx},
            "yaxis": {"label": "ADC channel " + str(meta["axes"].get("y", "")).strip(),
                      "limits": [0, ny * fy], "nBins": ny},
            META_KEY: meta,
        }
        if var is None:
            vdense = None
        elif isinstance(var, tuple):
            vdense = np.zeros(ny * nx, dtype=np.float64)
            vdense[var[0]] = var[1]
            vdense = vdense.reshape(ny, nx)
        else:
            vdense = var.dense_array()
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(document_head)[:-1])
            fh.write(', "data": ')
            _write_dense_rows(fh, dense, kind)      # CoMPASS rows are X
            if vdense is not None:
                fh.write(', "variance": ')
                _write_dense_rows(fh, vdense)
            fh.write("}")
        return

    if dense is not None:
        idx = np.flatnonzero(dense)
        vals = dense.ravel()[idx]
    kind = _value_kind(vals)
    head = {"format": "sparse", "shape": [ny, nx], META_KEY: meta}
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(head)[:-1])
        fh.write(', "x": ')
        _write_array(fh, idx % nx, "int")
        fh.write(', "y": ')
        _write_array(fh, idx // nx, "int")
        fh.write(', "v": ')
        _write_array(fh, vals, kind)
        if var is not None:
            if isinstance(var, tuple):
                vidx, vvals = var
            else:
                _shape, vidx, vvals = var.to_sparse_triple()
            fh.write(', "variance": {"x": ')
            _write_array(fh, vidx % nx, "int")
            fh.write(', "y": ')
            _write_array(fh, vidx // nx, "int")
            fh.write(', "v": ')
            _write_array(fh, vvals, _value_kind(vvals))
            fh.write("}")
        fh.write("}")


# --- reading --------------------------------------------------------------


#: Characters of a big array parsed per json.loads call. The parser holds
#: the interpreter lock for the whole of each call, and the window cannot
#: repaint meanwhile, so this is what bounds its longest pause (measured
#: 0.05-0.1 s; one json.load of a 100 MB file held it for 4-6 s). It also
#: keeps the number of Python objects alive at once small.
_PARSE_CHUNK = 1 << 20
#: The members that can be big. ``variance`` is an array or an object with
#: arrays x, y and v of its own.
_BIG_MEMBERS = frozenset(("data", "variance", "x", "y", "v"))
_JSON_SPACE = re.compile(r"[ \t\n\r]*")
_ROWS_END = re.compile(r"\][ \t\n\r]*\]")


class _Unusual(Exception):
    """The text is not laid out the way the piecewise reader expects."""


def _read_document(text):
    """json.loads(text), except that the big arrays of plain numbers come
    back as numpy arrays (int64 or float64) and are parsed in pieces.
    Anything out of the ordinary -- other nesting, rows of different
    lengths, a true or a null among the numbers, a syntax error -- is left
    to json.loads itself, so it is reported exactly as it always was."""
    try:
        document, at = _read_object(text, _skip_space(text, 0), json.JSONDecoder())
        if _skip_space(text, at) == len(text):
            return document
    except (_Unusual, ValueError, OverflowError):
        pass
    document = None             # let go of the partial arrays first
    return json.loads(text)


def _skip_space(text, at):
    return _JSON_SPACE.match(text, at).end()


def _read_object(text, at, decoder):
    """(dict, position after it) of the object that starts at `at`. A
    repeated key keeps its last value, as in json.loads."""
    if text[at:at + 1] != "{":
        raise _Unusual
    out = {}
    at = _skip_space(text, at + 1)
    if text[at:at + 1] == "}":
        return out, at + 1
    while True:
        if text[at:at + 1] != '"':
            raise _Unusual
        key, at = decoder.raw_decode(text, at)
        at = _skip_space(text, at)
        if text[at:at + 1] != ":":
            raise _Unusual
        at = _skip_space(text, at + 1)
        opening = text[at:at + 1]
        if key in _BIG_MEMBERS and opening == "[":
            out[key], at = _read_numbers(text, at)
        elif key == "variance" and opening == "{":
            out[key], at = _read_object(text, at, decoder)
        else:
            out[key], at = decoder.raw_decode(text, at)
        at = _skip_space(text, at)
        after = text[at:at + 1]
        if after == "}":
            return out, at + 1
        if after != ",":
            raise _Unusual
        at = _skip_space(text, at + 1)


def _number_piece(piece, ndim):
    # A letter t or f only occurs in true, false and Infinity: numpy would
    # take a true among numbers for a 1 (it is refused later, from the
    # parsed values, which are gone here).
    if "t" in piece or "f" in piece:
        raise _Unusual
    values = np.asarray(json.loads(piece))
    if values.ndim != ndim or not values.size or values.dtype not in (np.int64, np.float64):
        raise _Unusual
    return values


def _read_numbers(text, at):
    """(array, position after it) of the flat or 2-D array of numbers that
    starts at `at`."""
    start = _skip_space(text, at + 1)
    pieces = []
    if text[start:start + 1] == "[":
        while True:
            cut = text.find("]", start + _PARSE_CHUNK)
            end = _ROWS_END.search(text, start, len(text) if cut < 0 else cut + 1)
            if end is not None:
                pieces.append(_number_piece("[" + text[start:end.start() + 1] + "]", 2))
                at = end.end()
                break
            if cut < 0:
                raise _Unusual
            pieces.append(_number_piece("[" + text[start:cut + 1] + "]", 2))
            start = _skip_space(text, cut + 1)
            if text[start:start + 1] == "]":
                at = start + 1
                break
            if text[start:start + 1] != ",":
                raise _Unusual
            start += 1
        if len({piece.shape[1] for piece in pieces}) != 1:
            raise _Unusual
    else:
        end = text.find("]", start)
        if end < 0:
            raise _Unusual
        while True:
            cut = text.find(",", start + _PARSE_CHUNK, end)
            stop = end if cut < 0 else cut
            pieces.append(_number_piece("[" + text[start:stop] + "]", 1))
            if cut < 0:
                break
            start = cut + 1
        at = end + 1
    return (pieces[0] if len(pieces) == 1 else np.concatenate(pieces)), at


def _has_bool(values):
    """Whether a parsed list holds true or false. An array comes from
    _read_numbers, which has already refused them."""
    return not isinstance(values, np.ndarray) and bool in set(map(type, values))


def load_json_matrix(path):
    """Read a JSON matrix as an array indexed [y][x].

    A CoMPASS file (no ``spectratools`` block) gives int64 and raises
    ParseError, naming the file, for anything that is not a rectangular
    2-D array of finite, non-negative whole-number counts. A SpectraTools
    file may hold negative and fractional values; see
    load_json_matrix_with_meta for its dtype and for the channel axes.
    """
    matrix, _meta, _axes = load_json_matrix_with_meta(path)
    return matrix


def load_json_matrix_with_meta(path):
    """(matrix, meta, axes) of load_json_matrix_full, without the
    variance -- the 7.0.0 interface, unchanged."""
    matrix, meta, axes, _variance = load_json_matrix_full(path)
    return matrix, meta, axes


def load_json_matrix_full(path):
    """Read a JSON matrix of either layout. Returns (matrix, meta, axes,
    variance):

    * matrix -- indexed [y][x], C-contiguous. int64 when every value is a
      whole number; float64 when a SpectraTools file holds fractional
      values (a random-subtracted matrix);
    * meta -- the ``spectratools`` block as a dict, or None for a CoMPASS
      file;
    * axes -- (x_axis, y_axis) as MatrixPanel takes them: the ChannelAxis
      for the file's compression factor, or (None, None) at full
      resolution and for every CoMPASS file (whose own limits are ignored,
      see the module docstring); X and Y may differ (compression_x/_y);
    * variance -- a matrix_variance.CellVariance of the file's
      ``variance`` member (sparse where the file is sparse), or None when
      the file has none: every CoMPASS file and every 7.0.0 file.
    """
    try:
        with open(path, "r", encoding="utf-8") as fh:
            document = _read_document(fh.read())
    except OSError as exc:
        raise ParseError(f"Could not read {path}: {exc}") from exc
    except (ValueError, UnicodeDecodeError) as exc:
        # json.JSONDecodeError is a ValueError.
        raise ParseError(f"File is not valid JSON ({exc}): {path}") from exc

    meta = document.get(META_KEY) if isinstance(document, dict) else None
    if meta is not None and not isinstance(meta, dict):
        raise ParseError(f'JSON matrix\'s "{META_KEY}" block is not an object: {path}')
    axes = (None, None)
    if meta is not None:
        try:
            axes = axes_for_meta(meta)
        except ValueError as exc:
            raise ParseError(f"JSON matrix metadata: {exc}: {path}") from exc

    if isinstance(document, dict) and document.get("format") == "sparse":
        shape, idx, vals = _sparse_from_document(document, path)
        variance = None
        if meta is not None and "variance" in document:
            variance = _sparse_variance(document["variance"], shape, path)
        # The parsed lists are the biggest thing held while the matrix is
        # built; let them go first (a full-resolution file holds 10**7
        # Python numbers per array).
        del document
        return _densify(shape, idx, vals, meta, path), meta, axes, variance

    values = _dense_from_document(document, path)
    if meta is None:
        return _strict_counts(values, path), None, axes, None
    variance = None
    if "variance" in document:
        variance = _dense_variance(document["variance"], values.shape, path)
    return _signed_values(values, path), meta, axes, variance


def _variance_error(path, what):
    return ParseError(f"JSON matrix's variance {what}: {path}")


def _sparse_variance(block, shape, path):
    """The sparse layout's ``variance`` member as a CellVariance."""
    from matrix_variance import CellVariance

    if not isinstance(block, dict) or not all(k in block for k in ("x", "y", "v")):
        raise _variance_error(path, 'must be an object with "x", "y" and "v"')
    _shape, idx, vals = _sparse_from_document(
        {"shape": list(shape), "x": block["x"], "y": block["y"], "v": block["v"]}, path)
    _check_variance_values(vals, path)
    return CellVariance.from_sparse(shape, idx, vals)


def _dense_variance(data, shape, path):
    """The dense layout's ``variance`` (variance[x][y], like data) as a
    CellVariance of the matrix's [y][x] shape."""
    from matrix_variance import CellVariance

    values = _dense_from_document({"data": data}, path)
    if values.shape != tuple(shape):
        raise _variance_error(
            path, f"is {values.shape[1]} x {values.shape[0]} but the matrix is "
                  f"{shape[1]} x {shape[0]} (X x Y)")
    _check_variance_values(values, path)
    return CellVariance.from_dense(values)


def _check_variance_values(values, path):
    from matrix_variance import variance_problem

    problem = variance_problem(values)
    if problem == "not finite":
        raise _variance_error(path, "holds values that are not finite")
    if problem == "negative":
        raise _variance_error(path, "holds negative values")


def _densify(shape, idx, vals, meta, path):
    """The sparse layout's coalesced cells as a dense [y][x] array, built
    ONCE in its final dtype. The values are checked on the sparse cells,
    before the dense array exists: at 16384 x 16384 the dense array is
    2 GiB, and checking it after the fact (rint, compare, cast) used to
    need two or three more arrays of that size."""
    ny, nx = shape
    if meta is None:
        vals = _strict_counts(vals, path)
    else:
        vals = _signed_values(vals, path)
    out = np.zeros(ny * nx, dtype=vals.dtype)
    out[idx] = vals
    # Already [y][x]: the sparse layout names its axes, no transpose.
    return out.reshape(ny, nx)


def _sparse_from_document(document, path):
    """The sparse layout as ((ny, nx), flat indices, values), duplicates
    summed (mtx_io.coalesce_sparse), values as float64 and not yet
    checked -- like the dense layout's, the checks follow per file kind."""
    try:
        ny, nx = (int(n) for n in document["shape"])
        xs = np.asarray(document["x"])
        ys = np.asarray(document["y"])
        vs = np.asarray(document["v"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ParseError(
            f'Sparse JSON matrix needs "shape" [ny, nx] and "x", "y", "v" '
            f"arrays: {path}"
        ) from exc
    if ny < 1 or nx < 1:
        raise ParseError(f"Sparse JSON matrix has an empty shape {ny} x {nx}: {path}")
    if not (xs.ndim == ys.ndim == vs.ndim == 1 and xs.size == ys.size == vs.size):
        raise ParseError(
            f'Sparse JSON matrix\'s "x", "y" and "v" must be flat arrays of '
            f"the same length: {path}"
        )
    if xs.size and (xs.dtype.kind not in "iu" or ys.dtype.kind not in "iu"):
        raise ParseError(f"Sparse JSON matrix holds non-integer coordinates: {path}")
    if xs.size and (xs.min() < 0 or xs.max() >= nx or ys.min() < 0 or ys.max() >= ny):
        raise ParseError(
            f"Sparse JSON matrix holds a coordinate outside its {ny} x {nx} shape: {path}"
        )
    # bool among the element types: the dtype check misses true/false
    # mixed with numbers (numpy promotes them to 1/0). Same answer as
    # any(v is True or v is False ...) -- bool cannot be subclassed -- at
    # about a third of the cost (0.09 vs 0.24 s for 3*10**6 values).
    # Not `True in v`: 1 == True, so that would refuse every count of 1.
    if vs.size and vs.dtype.kind not in "iuf" or _has_bool(document["v"]):
        raise ParseError(f"JSON matrix holds entries that are not plain numbers: {path}")
    flat = ys.astype(np.int64) * nx + xs.astype(np.int64)
    _ny, _nx, idx, vals = coalesce_sparse((ny, nx), flat, vs.astype(np.float64))
    return (ny, nx), idx, vals


# --- memory needed to open ----------------------------------------------------

# The head of a sparse file is json.dumps({"format": "sparse", "shape":
# [ny, nx], "spectratools": {...}}) with the arrays after it, so the shape
# is within the first few hundred bytes; 64 KiB leaves room for any
# metadata block.
_HEAD_BYTES = 65536
_SPARSE_RE = re.compile(r'"format"\s*:\s*"sparse"')
_SHAPE_RE = re.compile(r'"shape"\s*:\s*\[\s*(\d+)\s*,\s*(\d+)\s*\]')

#: Peak bytes of memory per byte of file while a sparse file is parsed
#: (json.load's Python lists plus the numpy arrays made from them).
#: Measured 2026-11-27 on NUCLINO-IV (Windows 11, Python 3.13, process
#: peak working set from the OS): json.load alone took 6.4-6.5 bytes per
#: byte of a 44 MiB (2 * 10**6 cells) and a 221 MiB (10**7 cells) 16384 x
#: 16384 file, and 8.7 with the arrays, 1.9 GiB for the larger file. The
#: lists are released before the dense matrix is built, so the two phases
#: do not add up. Rounded up so the estimate errs on the safe side.
PARSE_BYTES_PER_FILE_BYTE = 10
#: The coalesced (index, value) arrays still held while the dense matrix
#: is filled: 16 bytes per cell against ~22 bytes of text per cell.
CELLS_BYTES_PER_FILE_BYTE = 1


def sparse_shape(path):
    """(ny, nx) of a SpectraTools sparse JSON matrix, read from the head
    of the file without parsing it, or None if `path` is not one (a
    CoMPASS file, a dense SpectraTools file, unreadable)."""
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            head = fh.read(_HEAD_BYTES)
    except OSError:
        return None
    if not _SPARSE_RE.search(head):
        return None
    m = _SHAPE_RE.search(head)
    if m is None:
        return None
    return int(m.group(1)), int(m.group(2))


def memory_needed_to_open(path):
    """Bytes of memory load_json_matrix_with_meta needs for `path` at its
    peak, or None when that is not worth estimating (a dense-layout file:
    CoMPASS's and SpectraTools' compressed ones are at most 4096 x 4096).

    For the sparse layout the larger of the two phases: the parse
    (PARSE_BYTES_PER_FILE_BYTE per byte of file) and the dense [y][x]
    result -- 8 bytes per cell, float64 or int64 -- with the cell arrays
    still held beside it. A 7.0.1 file's variance member is in the file
    size, so both terms already cover it: its parse with the rest, and its
    sparse CSR form (12-16 bytes per cell, against ~22 bytes of text per
    cell) within CELLS_BYTES_PER_FILE_BYTE. A full-resolution 16384 x 16384 file needs at
    least 2 GiB; measured: the peak rose 2.15 GiB loading a 221 MiB file
    of 10**7 cells, estimated here as 2.22 GiB."""
    shape = sparse_shape(path)
    if shape is None:
        return None
    try:
        size = os.path.getsize(path)
    except OSError:
        size = 0
    return max(PARSE_BYTES_PER_FILE_BYTE * size,
               8 * shape[0] * shape[1] + CELLS_BYTES_PER_FILE_BYTE * size)


def _dense_from_document(document, path):
    """The CoMPASS layout's data[x][y] as a float64 array, still [x][y].
    Shape and type checks only; the value checks follow per file kind."""
    if not isinstance(document, dict) or "data" not in document:
        raise ParseError(
            f'JSON file has no "data" array, so it is not a CoMPASS matrix: {path}'
        )

    try:
        values = np.asarray(document["data"])
    except ValueError as exc:
        # numpy refuses a ragged nested list outright.
        raise ParseError(
            f"JSON matrix has rows of different lengths, so it is not a "
            f"rectangular matrix: {path}"
        ) from exc

    if values.dtype == object:
        # Also how numpy reports a ragged list on versions that build an
        # object array instead of raising -- tell the two apart.
        if any(isinstance(row, list) for row in document["data"]):
            lengths = {len(r) for r in document["data"] if isinstance(r, list)}
            if len(lengths) > 1:
                raise ParseError(
                    f"JSON matrix has rows of different lengths, so it is not "
                    f"a rectangular matrix: {path}"
                )
        raise ParseError(
            f"JSON matrix holds entries that are not plain numbers: {path}"
        )
    if values.ndim != 2:
        if values.ndim == 1 and values.size:
            raise ParseError(
                f"JSON data is 1-D -- a spectrum, not a matrix. Open it as a "
                f"spectrum instead: {path}"
            )
        if values.size == 0:
            raise ParseError(f"JSON matrix is empty: {path}")
        raise ParseError(
            f"JSON data is {values.ndim}-D; a matrix must be 2-D: {path}"
        )
    if values.size == 0:
        raise ParseError(f"JSON matrix is empty: {path}")
    # 'b' (bool) is excluded on purpose: true/false are not counts, and
    # numpy would otherwise happily read them as 1 and 0. Strings and nulls
    # never reach here as numbers -- they make a 'U' or object array.
    if values.dtype.kind not in "iuf":
        raise ParseError(
            f"JSON matrix holds entries that are not plain numbers: {path}"
        )
    # The dtype check above misses a MIX of booleans and numbers: numpy
    # quietly promotes true/false to 1/0 alongside the integers. Only the
    # parsed values can tell, so scan them -- about 45 ms for a 1024x1024
    # matrix, and the load runs off the GUI thread.
    # bool among the element types: same answer as the old per-value
    # `v is True or v is False` scan (bool cannot be subclassed), cheaper.
    if not isinstance(document["data"], np.ndarray) and any(
            _has_bool(row) for row in document["data"]):
        raise ParseError(
            f"JSON matrix holds entries that are not plain numbers: {path}"
        )

    values = values.astype(np.float64, copy=False)
    # Transposed: CoMPASS's rows are X, the app's rows are Y. Contiguous
    # because the cut code slices rows, and a bare .T is a column-major view.
    return np.ascontiguousarray(values.T)


def _strict_counts(values, path):
    """CoMPASS files: finite, non-negative whole numbers only (unchanged
    from before 7.0.0)."""
    if not np.all(np.isfinite(values)):
        raise ParseError(f"JSON matrix holds counts that are not finite: {path}")
    if np.any(values < 0):
        raise ParseError(f"JSON matrix holds negative counts: {path}")
    rounded = np.rint(values)
    if not np.allclose(values, rounded, rtol=0.0, atol=1e-9):
        raise ParseError(
            f"JSON matrix holds fractional (weighted or scaled) contents, "
            f"which this app cannot use as counts: {path}"
        )
    return checked_round_to_int64(
        rounded,
        lambda: ParseError(
            f"JSON matrix holds a count outside the representable integer "
            f"range: {path}"
        ),
    )


def _signed_values(values, path):
    """SpectraTools files: any finite value. int64 when all are whole
    numbers that fit, otherwise the exact float64 values."""
    if not np.all(np.isfinite(values)):
        raise ParseError(f"JSON matrix holds counts that are not finite: {path}")
    if values.size == 0:        # a sparse file with no non-zero cell
        return values.astype(np.int64)
    if np.all(values == np.rint(values)) and np.max(np.abs(values)) < 2.0**53:
        return values.astype(np.int64)
    return values
