"""7.1.0: Add/Subtract/Multiply results are float64 (no per-channel
rounding), so Save Spectrum must handle float spectra in every format.

  .spe  holds float32 -- the values are written as they are.
  .spk  holds integers -- rounded to nearest at write time (spk_io).
  .txt  holds integers -- rounded to nearest at write time (histogram_io);
        load_histogram refuses a non-integer line (it silently SKIPPED
        one before 7.4.3, dropping the channel and shifting the rest).

Before 7.1.0 the .spk and .txt writers used a bare int(v), which truncated
toward zero -- already wrong for matrix cuts, which were always float.
"""

import numpy as np
import pytest

from histogram_io import load_histogram, save_histogram
from main_window import MainWindow
from spe_io import load_spe, save_spe
from spectrum import LoadedSpectrum
from spk_io import load_spk, save_spk

FLOATS = np.array([2.7, -0.6, 0.4, 10.5, 11.5, 3.0, -2.5])
NEAREST = np.round(FLOATS)  # half to even: [3, -1, 0, 10, 12, 3, -2]
TRUNCATED = FLOATS.astype(np.int64)  # what the old int(v) wrote


def test_spk_rounds_a_float_spectrum_to_nearest(tmp_path):
    path = tmp_path / "f.spk"
    save_spk(str(path), FLOATS)
    loaded = load_spk(str(path))[: len(FLOATS)]
    assert list(loaded) == list(NEAREST)
    assert list(loaded) != list(TRUNCATED)  # control: the old truncation differs


def test_text_rounds_a_float_spectrum_to_nearest_and_keeps_every_channel(tmp_path):
    path = tmp_path / "f.txt"
    save_histogram(str(path), FLOATS)
    loaded = load_histogram(str(path))[: len(FLOATS)]
    assert list(loaded) == list(NEAREST)
    assert list(loaded) != list(TRUNCATED)
    assert len(path.read_text().split()) == len(FLOATS)


def test_spe_keeps_float_values(tmp_path):
    import struct
    path = tmp_path / "f.spe"
    save_spe(str(path), FLOATS)
    raw = path.read_bytes()
    stored = struct.unpack_from(f"<{len(FLOATS)}f", raw, 4 + 24 + 4 + 4)
    assert np.allclose(stored, FLOATS, atol=1e-6)
    # load_spe itself rounds on read (it always has; unchanged).
    assert list(load_spe(str(path))[: len(FLOATS)]) == list(NEAREST)


def test_integer_spectra_are_written_unchanged(tmp_path):
    big = np.array([0, 1, 2**30 + 1, 7], dtype=np.int64)
    save_spk(str(tmp_path / "i.spk"), big)
    save_histogram(str(tmp_path / "i.txt"), big)
    assert list(load_spk(str(tmp_path / "i.spk"))[:4]) == list(big)
    assert list(load_histogram(str(tmp_path / "i.txt"))[:4]) == list(big)


@pytest.mark.parametrize("writer,name", [(save_spk, "x.spk"), (save_histogram, "x.txt"),
                                         (save_spe, "x.spe")])
def test_an_out_of_range_float_is_a_value_error_not_a_crash(tmp_path, writer, name):
    with pytest.raises(ValueError):
        writer(str(tmp_path / name), np.array([1.0, 1e300]))


@pytest.mark.parametrize("extension", [".spe", ".spk", ".txt"])
def test_subtract_then_save_through_the_window_round_trips(qapp, tmp_path, monkeypatch, extension):
    # The real route: Subtract Spectra in the main window, then its own
    # _write_spectrum, then reading the file back.
    monkeypatch.setattr("main_window.QMessageBox.warning", lambda *a, **k: None)
    monkeypatch.setattr("main_window.QMessageBox.information", lambda *a, **k: None)
    main_window = MainWindow()
    a = LoadedSpectrum(str(tmp_path / "a.txt"), np.array([3, 1, 0, 5, 2], dtype=np.int64), "#ff0000")
    b = LoadedSpectrum(str(tmp_path / "b.txt"), np.array([1, 1, 1, 1, 1], dtype=np.int64), "#0000ff")
    main_window.spectra.extend([a, b])
    main_window._apply_subtract(a, b, 0.4)
    result = main_window.spectra[-1]
    assert result.data.dtype == np.float64
    assert np.allclose(result.data, [2.6, 0.6, -0.4, 4.6, 1.6])
    assert np.allclose(result.variance, [3.16, 1.16, 0.16, 5.16, 2.16])

    path = tmp_path / f"out{extension}"
    main_window._write_spectrum(result, str(path), "")
    loader = {".spe": load_spe, ".spk": load_spk, ".txt": load_histogram}[extension]
    # Every loader rounds to integers on read; the file must hold the
    # nearest integers, not the truncated ones ([2, 0, 0, 4, 1]).
    assert list(loader(str(path))[:5]) == [3, 1, 0, 5, 2]
