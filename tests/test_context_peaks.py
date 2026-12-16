"""Context peaks: a neighbour fitted so the line beside it is not biased.
It is saved with the fit but never becomes an efficiency point."""

import json

import numpy as np
import pytest

import fit_persist
from caleneff_export import committed_peaks, share_blended_areas
from peak_fit import FitResult, PeakResult
from sou_io import SourceLine


def _peak(position, area=1000.0, context=False):
    return PeakResult(position=position, position_err=0.05, fwhm=3.0, fwhm_err=0.1,
                      area=area, area_err=40.0, amplitude=100.0, sigma=1.27,
                      context=context)


def _fit(peaks):
    return FitResult(left_bg_region=(80.0, 90.0), right_bg_region=(110.0, 120.0),
                     fit_region=(80.0, 120.0), background_slope=0.0,
                     background_intercept=5.0, peaks=peaks, reduced_chi2=1.1)


def test_committed_peaks_leaves_context_peaks_out():
    target, ctx, beside = _peak(100.0), _peak(104.0, context=True), _peak(96.0, context=False)
    peaks, energies = committed_peaks([_fit([target, ctx, beside])],
                                      {id(target): 344.276, id(ctx): 350.0})
    assert [p[0] for p in peaks] == [100.0, 96.0]
    assert energies == [344.276, None]


def test_share_blended_areas_unchanged_by_context_peaks():
    lines = [SourceLine(344.276, 0.004, 10000.0, 80.0)]
    calibration = lambda channel: 3.44276 * channel  # noqa: E731

    def points(with_context):
        named = _peak(100.0)
        others = [_peak(120.0)]
        if with_context:
            others.append(_peak(100.0, context=True))  # a copy of the named peak
        p, e = committed_peaks([_fit([named] + others)], {id(named): 344.276})
        return share_blended_areas(p, e, lines, calibration)

    assert points(True) == points(False)


def test_context_flag_survives_save_and_load(tmp_path):
    path = tmp_path / "fits.json"
    fit_persist.save(path, [_fit([_peak(100.0), _peak(104.0, context=True)])], "spec.spe")
    document = json.loads(path.read_text(encoding="utf-8"))
    assert "context" not in document["fits"][0]["peaks"][0]
    assert document["fits"][0]["peaks"][1]["context"] is True
    results, _ = fit_persist.load(path)
    assert results[0].peaks[0].context is False
    assert results[0].peaks[1].context is True


def test_old_records_load_without_context(tmp_path):
    path = tmp_path / "fits.json"
    fit_persist.save(path, [_fit([_peak(100.0), _peak(104.0)])], "spec.spe")
    document = json.loads(path.read_text(encoding="utf-8"))
    assert all("context" not in p for p in document["fits"][0]["peaks"])
    results, _ = fit_persist.load(path)
    assert [p.context for p in results[0].peaks] == [False, False]
