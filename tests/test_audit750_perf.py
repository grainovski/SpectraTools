"""The faster readers of 7.5.0 give what the slow ones gave: decode_rows
against decode_row, the piecewise JSON reader against json.loads, and a
list-mode pass with a decompression pool against one without."""

import json
import threading
import time

import numpy as np
import pytest

import json_matrix_io
import lc_codec
import listmode_io
import mtx_io
from histogram_io import ParseError
from lc_codec import decode_row, decode_rows, encode_row
from tests.synthetic_sdata import several_detectors, write_sdata


# ---------------------------------------------------------------- .mtx rows

def _random_row(rng, columns):
    kind = rng.integers(6)
    if kind == 0:
        row = rng.poisson(rng.uniform(0.01, 3), columns)
    elif kind == 1:
        row = rng.integers(-40, 40, columns)
    elif kind == 2:         # nearly every value needs extension bytes
        row = rng.integers(-2**30, 2**30, columns)
    elif kind == 3:         # long runs
        row = np.repeat(rng.integers(-300, 300, columns // 50 + 1), 50)[:columns]
    elif kind == 4:
        row = np.zeros(columns, dtype=np.int64)
        row[rng.integers(columns, size=5)] = rng.integers(1, 10**6, 5)
    else:
        row = rng.poisson(10 ** rng.uniform(0, 5), columns)
    return row.astype(np.int64)


def test_decode_rows_equals_decode_row():
    rng = np.random.default_rng(1)
    for _ in range(150):
        columns = int(rng.integers(1, 400))
        packed = [bytes(encode_row(_random_row(rng, columns).tolist()))
                  for _ in range(int(rng.integers(1, 9)))]
        expected = np.array([decode_row(p, columns, "t", kind="t") for p in packed])
        got = decode_rows(packed, columns)
        assert got is not None and got.dtype == np.int64
        assert np.array_equal(got, expected)


def test_decode_rows_never_accepts_what_decode_row_refuses():
    rng = np.random.default_rng(2)
    accepted = refused = 0
    for _ in range(6000):
        columns = int(rng.integers(1, 12))
        rows = [rng.integers(0, 256, int(rng.integers(1, 6)), dtype=np.uint8).tobytes()
                for _ in range(2)]
        got = decode_rows(rows, columns)
        if got is None:
            refused += 1
            continue
        accepted += 1
        assert got.tolist() == [decode_row(r, columns, "t", kind="t") for r in rows]
    assert accepted > 5 and refused > 1000


def test_an_extension_may_not_borrow_from_the_next_row():
    whole = bytes(encode_row([5000]))
    assert decode_rows([whole, whole], 1).tolist() == [[5000], [5000]]
    assert decode_rows([whole[:1], whole], 1) is None


def test_a_matrix_loads_the_same_either_way(tmp_path, monkeypatch):
    rng = np.random.default_rng(3)
    matrix = np.array([_random_row(rng, 256) for _ in range(150)])
    matrix[7] = matrix[64:70] = 0
    matrix[9, :2] = (2**31 - 1, -2**31)         # stored as a wrapped delta
    path = str(tmp_path / "m.mtx")
    mtx_io.save_mtx(path, matrix)
    ticks = []
    fast = mtx_io.load_mtx(path, progress=lambda *t: ticks.append(t))
    assert np.array_equal(fast, matrix) and ticks == [(0, 150), (150, 150)]
    monkeypatch.setattr(mtx_io, "decode_rows", lambda rows, columns: None)
    assert np.array_equal(mtx_io.load_mtx(path), matrix)


def test_encode_tables_are_the_decoders_own():
    # Every single-byte tag, decoded alone.
    for tag in range(256):
        if (tag & 0xBF) >= 0xBC:
            continue
        count = int(lc_codec._TAG_COUNT[tag])
        assert decode_rows([bytes([tag])], count).tolist() == [
            decode_row(bytes([tag]), count, "t", kind="t")]


# ---------------------------------------------------------------- JSON

BIG = {
    "data": [[3, 0, 12], [4, 5, 6], [7, 8, 1000000]], "title": "a ] b ]] c",
    "xaxis": {"data": [1, 2], "x": [[1], [2]]},
}


@pytest.mark.parametrize("chunk", [1, 5, 1 << 20])
@pytest.mark.parametrize("text", [
    json.dumps(BIG), json.dumps(BIG, indent=2), " \n" + json.dumps(BIG) + "\n ",
    json.dumps({"x": [1, 2, 3], "y": [], "v": [0.5, 2, -3e-7]}),
    json.dumps({"variance": {"x": [1], "y": [2], "v": [2.5]}, "data": [[1.5]]}),
    json.dumps({"data": [[1, 2], [3]]}), json.dumps({"data": [[True, 1], [2, 3]]}),
    json.dumps({"v": [1, None]}), json.dumps({"v": ["1", "2"]}), json.dumps({"data": None}),
    json.dumps({"data": [[[1, 2]], [[3, 4]]]}), json.dumps({"data": [[], []]}),
    json.dumps({"v": [2**63, 1]}), json.dumps({"v": [2**53 + 1, 0.5]}),
    '{"v": [1, 2], "v": [3]}', "{}", "[1, 2]", "5", '{"v": [NaN, Infinity]}',
])
def test_the_piecewise_reader_agrees_with_json(monkeypatch, text, chunk):
    monkeypatch.setattr(json_matrix_io, "_PARSE_CHUNK", chunk)
    got, expected = json_matrix_io._read_document(text), json.loads(text)

    def same(a, b):
        if isinstance(a, np.ndarray):
            whole = np.asarray(b)
            return a.dtype == whole.dtype and np.array_equal(a, whole, equal_nan=True)
        if isinstance(a, dict):
            return list(a) == list(b) and all(same(a[k], b[k]) for k in a)
        return repr(a) == repr(b)

    assert same(got, expected)


@pytest.mark.parametrize("text", [
    '{"v": [1, 2}', '{"v": [1, 2]} x', '{"v": [1,, 2]}', '{"v": [1, 2,]}', '{"data": [[1],]}',
    '{"data": [[1, 2]', "", "{", '{"v" [1]}', '\ufeff{"v": [1]}',
])
def test_a_syntax_error_is_reported_as_before(text):
    with pytest.raises(ValueError) as expected:
        json.loads(text)
    with pytest.raises(ValueError) as got:
        json_matrix_io._read_document(text)
    assert str(got.value) == str(expected.value)


def test_big_arrays_really_come_back_as_arrays():
    document = json_matrix_io._read_document(json.dumps(BIG))
    assert isinstance(document["data"], np.ndarray)
    assert isinstance(document["xaxis"]["data"], list)


def test_reading_a_big_matrix_lets_other_threads_run(tmp_path):
    rng = np.random.default_rng(4)
    text = json.dumps({"data": rng.poisson(300, (1500, 1500)).tolist()})

    def longest_pause(read):
        worst, done = 0.0, threading.Event()

        def ticker():
            nonlocal worst
            last = time.perf_counter()
            while not done.is_set():
                time.sleep(0.002)
                now = time.perf_counter()
                worst = max(worst, now - last)
                last = now
        thread = threading.Thread(target=ticker)
        thread.start()
        read(text)
        done.set()
        thread.join()
        return worst

    pieces = min(longest_pause(json_matrix_io._read_document) for _ in range(3))
    whole = min(longest_pause(json.loads) for _ in range(3))
    assert pieces < 0.6 * whole, (pieces, whole)


# ---------------------------------------------------------------- list mode

def test_a_pass_with_the_pool_gives_the_same_events(tmp_path, monkeypatch):
    path = write_sdata(tmp_path / "SData_run.root", **several_detectors()[0])
    pooled = list(listmode_io.iter_events(path, step_size=1000))

    import uproot
    made = []
    real = uproot.ThreadPoolExecutor

    class Single(real):
        def __init__(self, workers):
            made.append(workers)
            super().__init__(1)

    monkeypatch.setattr(uproot, "ThreadPoolExecutor", Single)
    single = list(listmode_io.iter_events(path, step_size=1000))
    assert made and len(single) == len(pooled) > 1
    for a, b in zip(pooled, single):
        for left, right in zip(a, b):
            assert left.dtype == right.dtype and np.array_equal(left, right)


def test_stopping_early_leaves_no_threads(tmp_path):
    path = write_sdata(tmp_path / "SData_run.root", **several_detectors()[0])
    before = threading.active_count()
    events = listmode_io.iter_events(path, step_size=500)
    next(events)
    events.close()
    assert threading.active_count() <= before


def test_a_bad_row_is_still_named(tmp_path):
    path = tmp_path / "m.mtx"
    mtx_io.save_mtx(str(path), np.arange(80 * 40).reshape(80, 40) ** 2)
    blob = path.read_bytes()
    path.write_bytes(blob[:-20])
    with pytest.raises(ParseError, match="row 79 data is truncated|row table"):
        mtx_io.load_mtx(str(path))
