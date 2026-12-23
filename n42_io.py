import xml.etree.ElementTree as ET

import numpy as np

from calibration import Calibration, CalibrationError
from histogram_io import ParseError

_NS = "{http://physics.nist.gov/N42/2011/N42}"

_MAX_RUN_LENGTH = 1 << 16  # a CountedZeroes run can never legitimately exceed a spectrum's own channel count, which this app bounds to the same 65536 everywhere else (lc_codec.DIM_MAX, aliased as spk_io.MAT_COLMAX and mtx_io.DIM_MAX)


def _decode_counted_zeroes(tokens, path):
    """Expands N42's CountedZeroes run-length encoding: a "0" token is
    immediately followed by the total number of consecutive zero
    channels starting at that first zero (e.g. "0 3" -> three zeros)."""
    values = []
    i = 0
    while i < len(tokens):
        value = tokens[i]
        if value == 0:
            if i + 1 >= len(tokens):
                raise ParseError(f"N42 CountedZeroes data ends mid run-length pair: {path}")
            run_length = tokens[i + 1]
            if not (0 <= run_length <= _MAX_RUN_LENGTH):
                raise ParseError(
                    f"N42 CountedZeroes run-length {run_length} is out of range "
                    f"(must be 0-{_MAX_RUN_LENGTH}): {path}"
                )
            values.extend([0] * run_length)
            i += 2
        else:
            values.append(value)
            i += 1
    return values


def _parse_channel_data(spectrum_el, path):
    channel_data_el = spectrum_el.find(f"{_NS}ChannelData")
    if channel_data_el is None or channel_data_el.text is None or not channel_data_el.text.strip():
        raise ParseError(f"N42 file's ChannelData is missing or empty: {path}")

    try:
        tokens = [int(tok) for tok in channel_data_el.text.split()]
    except ValueError as exc:
        raise ParseError(f"N42 ChannelData contains non-integer values: {path}") from exc

    compression = channel_data_el.get("compressionCode", "None")
    if compression == "None":
        values = tokens
    elif compression == "CountedZeroes":
        values = _decode_counted_zeroes(tokens, path)
    else:
        raise ParseError(f"Unsupported N42 ChannelData compressionCode {compression!r}: {path}")

    try:
        return np.array(values, dtype=np.int64)
    except OverflowError as exc:
        raise ParseError(f"N42 ChannelData contains an out-of-range channel value: {path}") from exc


def _parse_calibration(root, spectrum_el, notes=None):
    ref = spectrum_el.get("energyCalibrationReference")
    if ref is None:
        return None
    # Matched in Python, NOT by interpolating `ref` into an XPath
    # predicate: XML attributes may legally contain apostrophes and
    # brackets, and f".//...[@id='{ref}']" made ElementTree raise
    # SyntaxError on such a file -- which escaped the loader's
    # ParseError/OSError handling and crashed the app on well-formed
    # input.
    cal_el = next(
        (el for el in root.iter(f"{_NS}EnergyCalibration") if el.get("id") == ref),
        None,
    )
    if cal_el is None:
        return None
    values_el = cal_el.find(f"{_NS}CoefficientValues")
    if values_el is None or values_el.text is None:
        return None
    try:
        coefficients = [float(tok) for tok in values_el.text.split()]
    except ValueError:
        return None
    # Zero terms beyond a quadratic change nothing (7.5.0: such a file lost
    # its calibration).
    while len(coefficients) > 3 and coefficients[-1] == 0.0:
        coefficients.pop()
    if len(coefficients) > 3 and notes is not None:
        notes.append(f"its energy calibration, of order {len(coefficients) - 1}, "
                     f"was not used (only linear and quadratic ones are)")
    try:
        if len(coefficients) == 2:
            a, b = coefficients
            return Calibration(kind="linear", a=a, b=b)
        if len(coefficients) == 3:
            a, b, c = coefficients
            return Calibration(kind="quadratic", a=a, b=b, c=c)
    except CalibrationError:
        # e.g. b == 0.0 -- a degenerate/placeholder calibration some
        # devices write before the detector has actually been
        # calibrated. Same "unusable calibration" outcome as a
        # non-numeric or wrong-arity CoefficientValues list above:
        # treated as no calibration rather than a load failure.
        return None
    return None  # a polynomial order this app's Calibration model can't represent


def load_n42(path, notes=None):
    """Reads an N42 (ANSI/IEEE N42.42-2011) file, returning
    (data, calibration) -- calibration is None when the file has none.
    Only the raw histogram and energy calibration are extracted;
    everything else in the file (instrument settings, ROIs, timestamps,
    detector metadata) is ignored. Files with anything other than
    exactly one Spectrum element are rejected rather than guessed at.
    `notes`, a list, gets what the user should be told about the read."""
    try:
        tree = ET.parse(path)
    except (ET.ParseError, LookupError, ValueError) as exc:
        # The last two: an encoding Python or expat does not know (7.5.0).
        raise ParseError(f"Not a valid XML file: {path} ({exc})") from exc
    root = tree.getroot()

    spectra = root.findall(f".//{_NS}Spectrum")
    if len(spectra) != 1:
        raise ParseError(
            f"N42 file has {len(spectra)} Spectrum elements; only single-spectrum "
            f"files are supported: {path}"
        )
    spectrum_el = spectra[0]

    data = _parse_channel_data(spectrum_el, path)
    calibration = _parse_calibration(root, spectrum_el, notes)
    return data, calibration
