"""Reading a 1-D spectrum file of any format the app opens, by extension.

One dispatch for every place that reads a spectrum from disk: File > Open
(MainWindow._try_load_spectrum, which Reload uses too) and the
gain-matching step's calibration spectra (gain_match_dialog). Both show
the notes load_spectrum_file_with_notes returns. The gain dialog used to
carry its own copy of this dispatch, which would have drifted the first
time a format was added to one and not the other.
"""

import os

from histogram_io import load_histogram_with_notes
from lzs_io import load_lzs
from n42_io import load_n42
from spe_io import load_spe
from spk_io import load_spk

#: The file-dialog filter for the formats load_spectrum_file reads.
SPECTRUM_FILTER = ("Spectrum files (*.txt *.spe *.spk *.n42 *.lzs);;"
                   "Text files (*.txt);;SPE files (*.spe);;SPK files (*.spk);;"
                   "N42 files (*.n42);;LZS files (*.lzs);;All files (*)")


def load_spectrum_file_with_notes(path):
    """(counts, calibration, notes) of the 1-D spectrum in `path`.

    The format is chosen by extension, case-insensitively: .spe, .spk,
    .n42, .lzs, and anything else as a plain-text histogram. `calibration`
    is the energy calibration the file carries (.n42 and .lzs can), else
    None. `notes` are things the user should be told about the read, each
    naming the file -- today only a text file's skipped lines, e.g.
    "a.txt: 2 text lines skipped" (comment lines starting with "#" are
    not counted); empty when there is nothing to say.
    Raises ParseError for a file that is not a spectrum and OSError when
    it cannot be read.
    """
    ext = os.path.splitext(str(path))[1].lower()
    if ext == ".spe":
        return load_spe(path), None, []
    if ext == ".spk":
        return load_spk(path), None, []
    if ext == ".n42":
        notes = []
        data, calibration = load_n42(path, notes)
        return data, calibration, [f"{os.path.basename(str(path))}: {n}" for n in notes]
    if ext == ".lzs":
        return (*load_lzs(path), [])
    data, skipped = load_histogram_with_notes(path)
    notes = []
    if skipped:
        lines = "line" if skipped == 1 else "lines"
        notes.append(f"{os.path.basename(str(path))}: {skipped} text {lines} skipped")
    return data, None, notes


def load_spectrum_file(path):
    """(counts, calibration) of the 1-D spectrum in `path`: what
    load_spectrum_file_with_notes reads, without the notes."""
    data, calibration, _notes = load_spectrum_file_with_notes(path)
    return data, calibration
