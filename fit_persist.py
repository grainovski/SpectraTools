"""Save fits to a file and read them back.

Until this existed, closing the app threw away every fit -- the analysis
had to be redone from scratch next session, which is the difference
between a viewer and a tool you can come back to.

Modelled on HDTV's fitxml.py, and specifically on the part of it that is
easy to skip: it stamps a schema VERSION into every file and keeps a
dedicated reader for each historical version (RestoreFromXml_v1_3 back
through _v0), so a file written years ago still opens. That discipline
starts here at version 1 rather than being retrofitted after the first
schema change breaks somebody's saved work.

Two ways to bring a fit back, as HDTV also offers:
  * RESTORE the stored values, which reproduces exactly what was reported
    when the file was written.
  * REFIT from the stored marks, which re-runs the fit with today's code.
    These differ whenever the fitting has changed -- and across v4.0.0 it
    changed a great deal -- so which one is wanted is the user's call, not
    a default to guess at.
"""

import json

from peak_fit import FitResult, PeakResult, fit_peaks

SCHEMA_VERSION = 1


class FitFileError(Exception):
    """Raised when a fit file cannot be read or is not one."""


_PEAK_FIELDS = (
    "position", "position_err", "fwhm", "fwhm_err", "area", "area_err",
    "amplitude", "amplitude_err", "sigma", "sigma_err",
    "full_area", "full_area_err",
)

_RESULT_FIELDS = (
    "left_bg_region", "right_bg_region", "fit_region",
    "background_slope", "background_intercept", "link_widths",
    "tail_fraction", "tail_fraction_err", "tail_beta", "tail_beta_err",
    "step_fraction", "step_fraction_err",
    "fixed_params", "visible", "timestamp",
    "gross_area", "gross_area_err", "net_area", "net_area_err",
    "reduced_chi2", "fit_background",
    # 7.1.0, added without a schema change: a file without them was fitted
    # without Model weights (the default below), but whether its channels
    # were weighted by their counts or by a propagated variance (a cut, an
    # Add/Subtract result) was not recorded, so weighting reads
    # "unrecorded" rather than claiming one. An older build reading a newer
    # file simply ignores both.
    "model_weights", "weighting",
    # Audit 7.3.0 (S2), also without a schema change: the solver restarted
    # once at its iteration cap, and still stopped short after the restart.
    # A file without them was fitted before the restart existed; both read
    # False, which is what such a fit's result said (nothing).
    "iteration_restarted", "stopped_at_iteration_limit",
)


def _clean(value):
    """NaN and infinity are not JSON. An undetermined uncertainty is
    stored as null and read back as NaN, which is the same convention
    fit_export._json_safe already uses for the auto-log -- so a file
    stays valid JSON that any other tool can parse."""
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            return None
    return value


def _restore_float(value):
    return float("nan") if value is None else value


def to_record(result):
    """One fit as a plain JSON-safe dict."""
    record = {name: _clean(getattr(result, name, None)) for name in _RESULT_FIELDS}
    for name in ("left_bg_region", "right_bg_region", "fit_region"):
        if record[name] is not None:
            record[name] = list(record[name])
    record["peaks"] = [
        {field: _clean(getattr(peak, field, None)) for field in _PEAK_FIELDS}
        for peak in result.peaks
    ]
    # Context peaks (7.4.6) carry the flag, written only when True and added
    # without a schema change: a file without it has no context peaks, and an
    # older build reading a newer file ignores the key.
    for entry, peak in zip(record["peaks"], result.peaks):
        if getattr(peak, "context", False):
            entry["context"] = True
    # Width ties (7.4.6, also without a schema change), written only when
    # the fit has any: {"i": [j, ratio]}, JSON keys being strings. A file
    # without the key was fitted with no tied width.
    ties = getattr(result, "width_ties", None)
    if ties:
        record["width_ties"] = {str(i): [int(j), float(ratio)]
                                for i, (j, ratio) in ties.items()}
    # The background error model travels too, so a restored fit can redraw
    # its uncertainty band without the spectrum it came from.
    record["background_anchors"] = [
        [_clean(v) for v in anchor] for anchor in (result.background_anchors or ())
    ]
    record["background_covariance"] = [
        _clean(v) for v in (result.background_covariance or ())
    ]
    return record


def savable(results):
    """Just the fits out of a spectrum's result list.

    A spectrum's results hold integrations alongside fits, and an
    IntegrationResult has no peaks at all -- it reports a region's
    gross/background/net totals rather than fitted peak parameters, so it
    does not fit this schema. Filtered here rather than at the call site so
    every caller agrees on what a fit file contains.
    """
    return [result for result in results if getattr(result, "peaks", None) is not None]


def save(path, results, spectrum_path, axis=None):
    """Writes the fits among `results` to `path`. Integration results are
    skipped -- see savable().

    `axis` is the spectrum's channel_axis.ChannelAxis, or None for one bin
    per channel. The fits are stored in BINS, as the fit engine holds them,
    so the axis is what says which detector channels those bins are -- a
    fit saved on a 1k matrix cut must not land on bin numbers of a 16k
    spectrum. An optional key, added in 6.3.1 without a schema change:
    a file without it means one bin per channel, which every older file
    is, and an older build reading a newer file simply ignores it.
    """
    document = {
        "format": "spectratools-fits",
        "schema_version": SCHEMA_VERSION,
        "spectrum": str(spectrum_path),
        "channel_axis": (
            None if axis is None else {"offset": axis.offset, "width": axis.width}
        ),
        "fits": [to_record(result) for result in savable(results)],
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(document, f, indent=2)
        f.write("\n")


def _from_record_v1(record):
    peaks = [
        PeakResult(context=bool(peak.get("context", False)), **{
            field: _restore_float(peak.get(field, 0.0)) for field in _PEAK_FIELDS
        })
        for peak in record.get("peaks", [])
    ]
    values = {}
    for name in _RESULT_FIELDS:
        value = record.get(name)
        if name in ("left_bg_region", "right_bg_region", "fit_region"):
            values[name] = tuple(value) if value is not None else (0.0, 0.0)
        elif name in ("tail_fraction", "tail_fraction_err", "tail_beta", "tail_beta_err",
                      "step_fraction", "step_fraction_err"):
            # These are None when the fit had no tail or no step at all,
            # which is different from an undetermined uncertainty -- so
            # None here must stay None rather than becoming NaN. A file
            # written before the step existed simply has no key, and
            # record.get returns None, which is the right answer.
            values[name] = value
        elif name == "fixed_params":
            values[name] = dict(value or {})
        elif name in ("link_widths", "visible", "fit_background", "model_weights",
                      "iteration_restarted", "stopped_at_iteration_limit"):
            values[name] = (bool(value) if value is not None
                            else name in ("link_widths", "visible"))
        elif name == "weighting":
            values[name] = (value if value in ("counts", "model", "variance")
                            else "unrecorded")
        elif name == "timestamp":
            values[name] = value
        elif name == "reduced_chi2":
            values[name] = value
        else:
            values[name] = _restore_float(value)

    # With a tail (or a step), a null error is an undetermined one (7.5.0:
    # it came back as None, which nothing that prints an error can take).
    for value, errors in (("tail_fraction", ("tail_fraction_err", "tail_beta_err")),
                          ("step_fraction", ("step_fraction_err",))):
        if values[value] is not None:
            for name in errors:
                values[name] = _restore_float(values[name])

    result = FitResult(peaks=peaks, **values)
    result.background_anchors = tuple(
        tuple(anchor) for anchor in record.get("background_anchors") or ()
    )
    result.background_covariance = tuple(record.get("background_covariance") or ())
    result.width_ties = {int(i): (int(j), float(ratio))
                         for i, (j, ratio) in (record.get("width_ties") or {}).items()}
    return result


#: One reader per schema version, kept forever. When the schema changes,
#: add a new entry -- never edit an old one, or files written by an older
#: build stop opening.
_READERS = {1: _from_record_v1}


def load(path, with_axis=False):
    """Reads a fit file, returning (results, spectrum_path) -- or, with
    `with_axis`, (results, spectrum_path, axis) where axis is the
    ChannelAxis the fits were saved on, None for one bin per channel."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            document = json.load(f)
    except json.JSONDecodeError as exc:
        raise FitFileError(f"Not a valid fit file: {path} ({exc})") from exc
    except UnicodeDecodeError as exc:
        # A binary file (an installer, a .mtx, a .root) picked in the Load
        # Fits dialog fails DECODING before json ever sees it -- and the
        # dialog catches only FitFileError, so this used to crash the app.
        # Same guard calibration.read_coefficients_file already carries.
        raise FitFileError(f"Not a valid fit file (not UTF-8 text): {path}") from exc
    except OSError as exc:
        raise FitFileError(f"Could not read {path}: {exc}") from exc

    if not isinstance(document, dict) or document.get("format") != "spectratools-fits":
        raise FitFileError(f"Not a SpectraTools fit file: {path}")

    version = document.get("schema_version")
    reader = _READERS.get(version)
    if reader is None:
        raise FitFileError(
            f"Fit file uses schema version {version!r}, which this build does not "
            f"understand (it knows {sorted(_READERS)}): {path}"
        )
    try:
        results = [reader(record) for record in document.get("fits", [])]
    except (TypeError, ValueError, KeyError) as exc:
        raise FitFileError(f"Fit file is malformed: {path} ({exc})") from exc
    if not with_axis:
        return results, document.get("spectrum")
    stored = document.get("channel_axis")
    axis = None
    if stored is not None:
        from channel_axis import ChannelAxis
        try:
            axis = ChannelAxis(float(stored["offset"]), float(stored["width"]))
        except (TypeError, ValueError, KeyError) as exc:
            raise FitFileError(f"Fit file has an unusable channel axis: {path} ({exc})") from exc
    return results, document.get("spectrum"), axis


def refit(result, x, y, variance=None, variance_floor=1.0):
    """Re-runs `result`'s fit against `x`/`y` using its stored MARKS, and
    returns the new FitResult.

    The point of offering this alongside a plain restore: the marks are
    what the user chose, while the numbers are what a particular build
    computed from them. Re-running picks up every later improvement to the
    fitting -- and across v4.0.0 the peak area, its uncertainty, the
    background's uncertainty and the width seeding all changed -- so a fit
    saved before them can be brought up to date without re-marking it by
    hand.

    `variance_floor` is the spectrum's own (spectrum.variance_floor), as
    every fit path passes it.

    The width ties go back in as they were, and each peak keeps its
    `context` flag (by index: the re-run fits the same peaks in the same
    order), so a refit's fit re-runs as the same fit -- without them the
    areas of an automatic refit moved by up to 5% and its context peaks
    came back as ordinary ones.
    """
    again = fit_peaks(
        x, y,
        result.left_bg_region, result.right_bg_region, result.fit_region,
        [peak.position for peak in result.peaks],
        link_widths=result.link_widths,
        enable_left_tail=result.tail_fraction is not None,
        fixed_params=dict(result.fixed_params or {}),
        variance=variance,
        variance_floor=variance_floor,
        fit_background=result.fit_background,
        enable_step=result.step_fraction is not None,
        model_weights=bool(getattr(result, "model_weights", False)),
        width_ties=dict(getattr(result, "width_ties", None) or {}) or None,
    )
    for peak, saved in zip(again.peaks, result.peaks):
        peak.context = bool(getattr(saved, "context", False))
    return again
