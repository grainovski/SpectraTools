"""7.4.2 Help audit, code follow-ups H5 and H12.

H5: Rebin used to rescale the ONE calibration every loaded spectrum
shares, so the keV axis of every other spectrum went wrong (a status
message said so). Now the rebinned spectrum gets a channel axis
(channel_axis.rebinned), as a rebinned cut or ROOT spectrum always did,
and the calibration is never touched.

H12: the .txt reader skipped every line that was not an integer without a
word, so a decimal or two-column file loaded shifted or empty. Now a line
that is a number but not a whole count, or holds several numbers, is
refused with its line number; any other non-blank line (a header) is
still skipped, but counted and reported.
"""

import glob
import os
from pathlib import Path

import numpy as np
import pytest

from calibration import Calibration
from channel_axis import ChannelAxis
import histogram_io
from histogram_io import ParseError, load_histogram
from main_window import MainWindow
from spectrum import LoadedSpectrum
import spectrum_files

REPO = Path(__file__).resolve().parent.parent


# ----------------------------------------------------------------------
# H5: Rebin keeps the shared calibration
# ----------------------------------------------------------------------

def _peak_spectrum(path, centre=2000.0, sigma=10.0, n=4096):
    x = np.arange(n, dtype=float)
    y = 50.0 + 1.0e5 * np.exp(-0.5 * ((x - centre) / sigma) ** 2)
    return LoadedSpectrum(path, y, "#1f77b4")


def test_rebin_keeps_shared_calibration(qapp, tmp_path):
    window = MainWindow()
    a = _peak_spectrum(str(tmp_path / "a.txt"))
    b = _peak_spectrum(str(tmp_path / "b.txt"))
    a.active = True
    window.spectra.extend([a, b])
    cal = Calibration(kind="linear", a=1.0, b=0.5)
    window._apply_calibration_change(cal, True)
    before = (window._calibration.kind, window._calibration.a,
              window._calibration.b, window._calibration.c)

    window._apply_rebin(a, 4)

    after = (window._calibration.kind, window._calibration.a,
             window._calibration.b, window._calibration.c)
    assert after == before
    assert a.axis == ChannelAxis(1.5, 4.0)
    assert b.axis is None
    # The peak at channel 2000 reads the same keV in the rebinned spectrum
    # (bin centroid, in groups of 4 summed counts minus 4 x 50 background)
    k = np.arange(480, 520, dtype=float)
    w = np.asarray(a.data[480:520], dtype=float) - 200.0
    centroid = float(np.sum(k * w) / np.sum(w))
    expected = cal.apply(2000.0)
    assert float(window.spectrum_to_display(a, centroid)) == pytest.approx(expected, abs=0.005)
    # ... and the other spectrum's keV axis has not moved.
    assert float(window.spectrum_to_display(b, 2000.0)) == pytest.approx(expected, abs=1e-9)
    assert "other loaded spectra" not in window.statusBar().currentMessage().lower()
    # The fit's variance floor is a count property; Rebin leaves it alone.
    assert a.variance_floor == 1.0
    window.close()


def test_rebin_without_a_calibration_still_gives_the_axis(qapp, tmp_path):
    window = MainWindow()
    a = _peak_spectrum(str(tmp_path / "a.txt"))
    a.active = True
    window.spectra.append(a)
    window._apply_rebin(a, 2)
    window._apply_rebin(a, 3)
    assert window._calibration is None
    # Factor 2 then 3: bins of 6 channels, bin 0 centred on old channel 2.5.
    assert a.axis.width == pytest.approx(6.0)
    assert a.axis.offset == pytest.approx(2.5)
    window.close()


def test_reload_after_rebin_restores_the_files_axis(qapp, tmp_path, monkeypatch):
    from histogram_io import save_histogram

    path = tmp_path / "r.txt"
    save_histogram(str(path), np.arange(4096) % 7)
    window = MainWindow()
    window._load_files([str(path)])
    spectrum = window.spectra[0]
    window._apply_rebin(spectrum, 4)
    assert spectrum.axis is not None
    window._reload_active_spectrum()
    assert len(spectrum.data) == 4096
    assert spectrum.axis is None
    window.close()


# ----------------------------------------------------------------------
# H12: the .txt reader
# ----------------------------------------------------------------------

def test_txt_header_skipped_and_reported(tmp_path):
    path = tmp_path / "h.txt"
    # Two title lines are counted; the "#" comment is not.
    path.write_text("Channel counts\n# from the MCA\nLive time 300 s\n\n4\n0\n7\n")
    data, skipped = histogram_io.load_histogram_with_notes(str(path))
    assert skipped == 2
    assert list(data[:3]) == [4, 0, 7]
    assert len(data) == 4096
    np.testing.assert_array_equal(load_histogram(str(path)), data)

    counts, calibration, notes = spectrum_files.load_spectrum_file_with_notes(str(path))
    np.testing.assert_array_equal(counts, data)
    assert calibration is None
    assert notes == ["h.txt: 2 text lines skipped"]


def test_one_skipped_line_is_singular(tmp_path):
    path = tmp_path / "one.txt"
    path.write_text("Counts\n1\n2\n")
    assert spectrum_files.load_spectrum_file_with_notes(str(path))[2] == [
        "one.txt: 1 text line skipped"]


def test_a_comment_line_is_not_counted(tmp_path):
    """TV's own header, "#:MatrixFormat:4k.txt:1", and any line whose
    first non-blank character is "#" is a comment: skipped and not
    noted, or every TV file would carry a note on every open."""
    path = tmp_path / "tv.txt"
    path.write_text("#:MatrixFormat:4k.txt:1\n  # indented comment\n3\n4\n")
    data, skipped = histogram_io.load_histogram_with_notes(str(path))
    assert skipped == 0
    assert list(data[:3]) == [3, 4, 0]
    assert spectrum_files.load_spectrum_file_with_notes(str(path))[2] == []


def test_a_trailing_separator_is_read_as_the_count(tmp_path):
    """"12," is one whole count with a separator after it (a spreadsheet
    export), so it reads as 12 -- refusing it as "not a whole count" gave
    the wrong reason."""
    path = tmp_path / "csv.txt"
    path.write_text("12,\n7;\n 5 , \n")
    data, skipped = histogram_io.load_histogram_with_notes(str(path))
    assert list(data[:4]) == [12, 7, 5, 0]
    assert skipped == 0


def test_a_decimal_comma_is_still_refused(tmp_path):
    path = tmp_path / "dc.txt"
    path.write_text("12,5\n")
    with pytest.raises(ParseError) as info:
        load_histogram(str(path))
    assert str(info.value) == f"line 1 of {path} is not a whole count: '12,5'"


def test_txt_decimal_refused_with_line_number(tmp_path):
    path = tmp_path / "d.txt"
    path.write_text("#hdr\n4\n\n2.5\n7\n")
    with pytest.raises(ParseError) as info:
        load_histogram(str(path))
    assert str(info.value) == f"line 4 of {path} is not a whole count: '2.5'"


def test_txt_two_columns_refused(tmp_path):
    path = tmp_path / "two.txt"
    path.write_text("0 12\n1 15\n")
    with pytest.raises(ParseError) as info:
        histogram_io.load_histogram_with_notes(str(path))
    assert str(info.value) == f"line 1 of {path} is not a whole count: '0 12'"


def test_no_skipped_lines_means_no_notes(tmp_path):
    path = tmp_path / "plain.txt"
    path.write_text("1\n2\n3\n")
    assert spectrum_files.load_spectrum_file_with_notes(str(path))[2] == []


def test_load_spectrum_file_is_the_wrapper(tmp_path):
    path = tmp_path / "w.txt"
    path.write_text("Counts\n1\n2\n")
    data, calibration = spectrum_files.load_spectrum_file(str(path))
    np.testing.assert_array_equal(data, load_histogram(str(path)))
    assert calibration is None


def _old_load_histogram(path):
    """The 7.4.2 reader, verbatim in behaviour: int() per stripped line,
    blank and non-int lines skipped, padded to 4096 * 2**k."""
    values = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            try:
                values.append(int(s))
            except ValueError:
                continue
    if not values:
        raise ParseError("no data")
    size = 4096
    while size < len(values):
        size *= 2
    data = np.zeros(size, dtype=np.int64)
    data[: len(values)] = values
    return data


def _real_txt_files():
    found = set(glob.glob(str(REPO / "*.txt")))
    for sub in ("RAW", "UNFILTERED", "FILTERED"):
        found.update(glob.glob(str(REPO / "*" / sub / "*.txt")))
    return sorted(p for p in found if not os.path.basename(p).startswith("requirements"))


def test_real_txt_files_unchanged():
    files = _real_txt_files()
    compass = [p for p in files if os.sep + "Ani_Stefan_" in p
               and (os.sep + "RAW" + os.sep in p or os.sep + "UNFILTERED" + os.sep in p)]
    if not compass or not (REPO / "demo.txt").exists():
        pytest.skip("the real .txt spectra are not in this checkout")
    checked = 0
    for path in files:
        try:
            old = _old_load_histogram(path)
        except (ParseError, UnicodeDecodeError):
            continue    # not a spectrum today either (a fit table, a log)
        new, skipped = histogram_io.load_histogram_with_notes(path)   # never refused
        np.testing.assert_array_equal(new, old, err_msg=path)
        checked += 1
        # demo.txt, test.txt and test1.txt open with TV's own header,
        # "#:MatrixFormat:4k.txt:1": a comment, so no note either.
        assert skipped == 0, path
        assert spectrum_files.load_spectrum_file_with_notes(path)[2] == [], path
    assert histogram_io.load_histogram_with_notes(str(REPO / "demo.txt"))[1] == 0
    assert checked >= len(compass) + 1


# ----------------------------------------------------------------------
# Every route that reads a spectrum file shows the notes
# ----------------------------------------------------------------------

def _header_file(tmp_path, name="hdr.txt"):
    path = tmp_path / name
    path.write_text("Channel counts\nDetector 1\n# MCA\n" + "\n".join(str(v % 9) for v in range(4096)) + "\n")
    return path


def test_open_shows_the_note_in_the_status_bar(qapp, tmp_path):
    path = _header_file(tmp_path)
    window = MainWindow()
    window._load_files([str(path)])
    assert len(window.spectra) == 1
    assert "hdr.txt: 2 text lines skipped" in window.statusBar().currentMessage()
    window.close()


def test_open_reports_a_refused_file(qapp, tmp_path, monkeypatch):
    path = tmp_path / "dec.txt"
    path.write_text("1.5\n2.5\n")
    shown = []
    monkeypatch.setattr("main_window.QMessageBox.warning",
                        lambda parent, title, text, *a, **k: shown.append(text))
    window = MainWindow()
    window._load_files([str(path)])
    assert window.spectra == []
    assert shown and "line 1 of" in shown[0] and "is not a whole count" in shown[0]
    window.close()


def test_reload_shows_the_note(qapp, tmp_path):
    path = _header_file(tmp_path)
    window = MainWindow()
    window._load_files([str(path)])
    window.statusBar().clearMessage()
    window._reload_active_spectrum()
    assert "hdr.txt: 2 text lines skipped" in window.statusBar().currentMessage()
    window.close()


def test_gain_match_calibration_spectra_show_the_note(qapp, tmp_path):
    import gain_match_dialog as D
    from listmode_session import ListModeSession

    p1 = _header_file(tmp_path, "cal_ch1.txt")
    p0 = _header_file(tmp_path, "cal_ch0.txt")
    dlg = D.GainMatchDialog(ListModeSession())
    assert dlg.load_calibration_spectra(str(p1), str(p0))
    text = dlg.status.text()
    assert "cal_ch1.txt: 2 text lines skipped" in text
    assert "cal_ch0.txt: 2 text lines skipped" in text
    dlg.close()


def test_reload_says_when_only_the_channel_axis_changed(qapp, tmp_path):
    path = tmp_path / "ax.txt"
    path.write_text("\n".join(str(v % 5) for v in range(4096)) + "\n")
    window = MainWindow()
    window._load_files([str(path)])
    spectrum = window.spectra[0]
    spectrum.axis = ChannelAxis(0.5, 2.0)      # same length, other axis
    window._reload_active_spectrum()
    message = window.statusBar().currentMessage()
    assert spectrum.axis is None
    assert "the channel axis changed" in message
    assert "4096 -> 4096" not in message and "channel count" not in message
    window.close()
