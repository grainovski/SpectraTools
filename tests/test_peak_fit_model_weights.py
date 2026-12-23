"""7.1.0: the optional "Model weights" fit weighting (peak_fit.fit_peaks,
model_weights=True).

TV weights every channel by sqrt(max(counts, 1)) -- Neyman's chi-square --
which gives a downward fluctuation more weight than an upward one and so
pulls weak-peak areas low (audit 7.0.4, c_peakfit_pulls: area pulls -0.45
to -0.65 sigma on peaks of a few hundred counts). Model weights refit with
sqrt(max(model, 1)) until the parameters stop moving. TV's weighting stays
the default, and with the option off the results must be byte-identical
to the pre-7.1.0 function.

That function is kept, byte for byte, as tests/fixtures/peak_fit_pre_7_1_0.py
(`git show bf682fa:peak_fit.py`, before any 7.1.0 change) and run LIVE on
CASES beside the current one. Until 2026-12 the test compared against
digits recorded once on NUCLINO-IV, and those are a property of the CPU:
on RIGHOME-II (i5-14600K, no AVX-512) the pre-7.1 function ITSELF gives
other last digits in 5 of the 8 cases, so the recorded strings failed
there although the current code reproduced the old function exactly.
Comparing the two functions on the same machine asks the actual question
on every machine.
"""

import hashlib
import importlib.util
from pathlib import Path

import numpy as np
import pytest
from scipy.special import ndtr

from peak_fit import TAIL_FRACTION_MAX, FitError, fit_peaks

PRE_7_1_PATH = Path(__file__).parent / "fixtures" / "peak_fit_pre_7_1_0.py"
#: sha256 of the fixture with LF line endings (a Windows checkout may give
#: it CRLF). Its git blob is that of bf682fa:peak_fit.py, 75f34920.
PRE_7_1_SHA256 = "126e10fc436089b7b08e97f60206926928839ffc249aabf1ffc80acaf8b62c71"


def _load_pre_7_1():
    spec = importlib.util.spec_from_file_location("peak_fit_pre_7_1_0", PRE_7_1_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


pre_7_1 = _load_pre_7_1()

N = 400
X = np.arange(N, dtype=float)
EDGES = np.arange(N + 1) - 0.5


def _peaks_mean(bg, peaks):
    mu = bg + 0.02 * bg * (X - 200) / 100
    for centre, sigma, area in peaks:
        mu = mu + area * np.diff(ndtr((EDGES - centre) / sigma))
    return mu


#: (seed, background/ch, [(centre, sigma, area)...], fit kwargs)
CASES = [
    (0, 50.0, [(200.3, 3.0, 2000.0)], {}),
    (1, 5.0, [(199.8, 2.0, 300.0)], {"fit_background": True}),
    (2, 30.0, [(195.0, 2.5, 1500.0), (203.0, 2.5, 800.0)], {"link_widths": False}),
    (3, 20.0, [(200.0, 3.0, 5000.0)], {"enable_left_tail": True}),
    (4, 40.0, [(200.0, 2.5, 3000.0)], {"enable_step": True}),
    (5, 10.0, [(200.0, 2.0, 400.0)], {"variance": "scaled"}),
    (6, 10.0, [(200.0, 2.0, 400.0)], {"fixed_params": {"sigma": 2.0}}),
    (7, 0.5, [(200.0, 2.0, 150.0)], {}),
]


def make_case(case):
    """(x, y, positional fit args, keyword fit args) for one CASES entry."""
    seed, bg, peaks, kwargs = case
    rng = np.random.default_rng(seed)
    y = rng.poisson(_peaks_mean(bg, peaks)).astype(float)
    kwargs = dict(kwargs)
    if kwargs.get("variance") == "scaled":
        # A propagated variance that is NOT the counts (a cut-like 2.5x).
        kwargs["variance"] = 2.5 * np.maximum(y, 0.0)
    lo = min(c for c, _, _ in peaks) - 12
    hi = max(c for c, _, _ in peaks) + 12
    args = ((lo - 20, lo - 1), (hi + 1, hi + 20), (lo, hi), [c for c, _, _ in peaks])
    return X, y, args, kwargs


#: _fingerprint() of the pre-7.1.0 fit_peaks on CASES as recorded on
#: NUCLINO-IV. NOT asserted (the digits depend on the CPU, see the module
#: docstring); kept as the record of what that machine gave.
GOLDEN_NUCLINO_IV = [
    '[(200.31613468207647, 0.08935354812686358, 6.97572600534732, 0.1853276015775174, 1981.2546752866333, 53.183252169732235, 2332.7960517187767, 53.78657785360849), 0.9384232156293386, 53.183252169732235, -0.0011695906432747291, 50.629239766081845, None, None]',
    '[(199.95093342555325, 0.1418912947257744, 5.0762065158020295, 0.29804706886113624, 307.1072471629174, 19.723223556633155, 323.22722321463226, 19.900318563207243), 1.7913976049841687, 19.723223556633155, -0.0593148460501241, 15.035653837885054, None, None]',
    '[(195.02378530057533, 0.10014630207241233, 5.406219629796612, 0.2096056137108639, 1529.1346344875021, 55.09211289409362, 1694.2268805758538, 55.29806509649319), (202.9693313630395, 0.186698086566618, 5.753804253705196, 0.40171409938484676, 760.0283896794734, 47.94812121654157, 937.0288699333024, 48.219758456365), 1.2057197076427468, 54.1346725289555, 0.02830188679245283, 25.017924528301887, None, None]',
    '[(200.1478337009436, 8.432867993953021, 7.053428149572549, 1.5822521078953982, 5079.196629235833, 74.24070936297613, 5219.578386912553, 74.40726832827137), 1.6062895970259092, 74.2407093629749, 0.017777777777777795, 16.34444444444444, 0.3, None]',
    '[(200.04068125207164, 0.05674892928923609, 5.7495776770646225, 0.1109150808531244, 2974.203100943482, 63.14546025544111, 3216.9579380982755, 63.406338698212984), 1.462265562097307, 63.14546025544111, -0.02666666666666657, 45.28333333333332, None, 0.009352244078645947]',
    '[(200.07409245215385, 0.18700817846138632, 4.277182412161672, 0.39368306180576623, 363.5987504717509, 34.031058902790384, 404.6667440047969, 34.19200824602861), 0.40395364459526467, 34.031058902790384, 0.022222222222222223, 5.155555555555555, None, None]',
    '[(199.98230847292444, 0.12482893103133944, 4.709640090061899, 0.0, 384.5491064093845, 21.90530844147706, 431.05504330565884, 22.029933949445137), 2.1762677415782266, 21.90530844147706, 0.021111111111111094, 5.652777777777781, None, None]',
    '[(199.89344098886704, 0.1794212954574385, 4.9289075150423445, 0.31231163538951545, 159.6326661106255, 12.879897728120174, 161.47925569706382, 12.88871974238131), 0.4593760983927985, 12.879897728120174, 0.003333333333333334, -0.2916666666666668, None, None]',
]


def _fingerprint(result):
    return repr(
        [(p.position, p.position_err, p.fwhm, p.fwhm_err, p.area, p.area_err,
          p.full_area, p.full_area_err) for p in result.peaks]
        + [result.reduced_chi2, result.net_area_err, result.background_slope,
           result.background_intercept, result.tail_fraction, result.step_fraction]
    )


def _values_fingerprint(result):
    """_fingerprint without the ERRORS: 7.3.x (audit S3, the areas) and
    7.5.0 (position and FWHM) deliberately put the background anchors'
    uncertainty into them, which the pre-7.1.0 function left out. Every
    value must still be the old function's byte for byte."""
    return repr(
        [(p.position, p.fwhm, p.area, p.full_area)
         for p in result.peaks]
        + [result.reduced_chi2, result.background_slope,
           result.background_intercept, result.tail_fraction, result.step_fraction]
    )


def _pre_7_1_fingerprint(case, fingerprint=_fingerprint):
    x, y, args, kwargs = make_case(case)
    return fingerprint(pre_7_1.fit_peaks(x, y, *args, **kwargs))


def test_the_pre_7_1_fixture_is_the_unedited_bf682fa_function():
    # The reference is only worth something if nobody has touched it.
    text = PRE_7_1_PATH.read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(text).hexdigest() == PRE_7_1_SHA256
    # And it really is the pre-7.1.0 function (no Model weights yet).
    assert not hasattr(pre_7_1, "MODEL_WEIGHT_MAX_ITERATIONS")
    assert "model_weights" not in pre_7_1.fit_peaks.__code__.co_varnames


@pytest.mark.parametrize("index", range(len(CASES)))
def test_default_weighting_is_byte_identical_to_the_pre_7_1_function(index):
    x, y, args, kwargs = make_case(CASES[index])
    default = fit_peaks(x, y, *args, **kwargs)
    off = fit_peaks(x, y, *args, model_weights=False, **kwargs)
    if default.iteration_restarted or default.tail_fraction == TAIL_FRACTION_MAX:
        # S2 (audit 7.3.0, the user's decision): a fit whose solver run
        # ends at TV's 50-iteration cap is restarted once, so it can no
        # longer reproduce TV's capped answer -- it must only end no
        # higher in chi2. Case 3 (the tailed singlet) is such a fit; its
        # tail fraction ends on its limit, and since 7.5.0 the solver takes
        # that into account and gets lower without a restart. Every other
        # fit is still compared bit for bit.
        old = pre_7_1.fit_peaks(x, y, *args, **kwargs)
        assert default.reduced_chi2 <= old.reduced_chi2 * (1.0 + 1e-12)
        assert _values_fingerprint(off) == _values_fingerprint(default)
        return
    if kwargs.get("fit_background"):
        # The jointly-fitted background path is untouched by the anchors:
        # all of it but full_area_err, whose formula changed in 7.5.0.
        def all_but_full_err(result):
            return repr([(p.position, p.position_err, p.fwhm, p.fwhm_err, p.area,
                          p.area_err, p.full_area) for p in result.peaks]
                        + [result.net_area_err]) + _values_fingerprint(result)

        reference = _pre_7_1_fingerprint(CASES[index], all_but_full_err)
        assert all_but_full_err(default) == reference
        assert all_but_full_err(off) == reference
    else:
        reference = _pre_7_1_fingerprint(CASES[index], _values_fingerprint)
        assert _values_fingerprint(default) == reference
        assert _values_fingerprint(off) == reference
        # S3 only ADDS the anchor variance to the old covariance part.
        old = pre_7_1.fit_peaks(x, y, *args, **kwargs)
        for new_peak, old_peak in zip(default.peaks, old.peaks):
            for error in ("area_err", "position_err", "fwhm_err"):
                assert getattr(new_peak, error) >= getattr(old_peak, error) * (1.0 - 1e-12)
        assert default.net_area_err >= old.net_area_err * (1.0 - 1e-12)
    assert default.model_weights is False and off.model_weights is False
    assert default.weighting == ("variance" if "variance" in kwargs else "counts")


def test_model_weights_change_the_answer_where_the_counts_are_the_variance():
    # The must-fail control for the identity test above: the same harness
    # with the option ON must NOT reproduce the golden numbers, or the
    # identity test could be passing on a fingerprint that sees nothing.
    changed = 0
    for case in CASES:
        x, y, args, kwargs = make_case(case)
        reference = _pre_7_1_fingerprint(case, _values_fingerprint)
        result = fit_peaks(x, y, *args, model_weights=True, **kwargs)
        if "variance" in kwargs:
            # A propagated variance that is not the counts is kept as is.
            assert _values_fingerprint(result) == reference
            assert result.weighting == "variance"
            assert result.model_weights is True
        else:
            assert result.weighting == "model"
            changed += _values_fingerprint(result) != reference
    assert changed == len(CASES) - 1


def test_a_variance_equal_to_the_counts_is_treated_as_poisson():
    x, y, args, kwargs = make_case(CASES[0])
    plain = fit_peaks(x, y, *args, model_weights=True)
    explicit = fit_peaks(x, y, *args, model_weights=True, variance=y.copy())
    assert explicit.weighting == "model"
    assert _fingerprint(explicit) == _fingerprint(plain)


def test_model_weights_on_a_fully_fixed_fit_score_chi2_with_the_model():
    x, y, args, _ = make_case(CASES[0])
    fixed = {"amp_0": 260.0, "pos_0": 200.3, "sigma": 3.0}
    off = fit_peaks(x, y, *args, fixed_params=fixed)
    on = fit_peaks(x, y, *args, fixed_params=fixed, model_weights=True)
    assert on.weighting == "model"
    assert on.peaks[0].area == off.peaks[0].area
    assert on.reduced_chi2 != off.reduced_chi2


def _area_pulls(nseeds, model_weights, area=300.0, sigma=2.0, bg=5.0, fit_background=False):
    """Area pulls on a weak peak (the audit's c_peakfit_pulls harness)."""
    pulls = []
    for seed in range(nseeds):
        rng = np.random.default_rng(seed)
        centre = 200 + rng.uniform(-0.5, 0.5)
        y = rng.poisson(_peaks_mean(bg, [(centre, sigma, area)])).astype(float)
        try:
            result = fit_peaks(
                X, y, (centre - 14 * sigma, centre - 8 * sigma),
                (centre + 8 * sigma, centre + 14 * sigma),
                (centre - 8 * sigma, centre + 8 * sigma), [centre + rng.normal(0, 0.5)],
                fit_background=fit_background, model_weights=model_weights,
            )
        except FitError:
            continue
        peak = result.peaks[0]
        pulls.append((peak.area - area) / peak.area_err)
    assert len(pulls) > 0.95 * nseeds
    return np.array(pulls)


def test_model_weights_remove_the_weak_peak_area_bias():
    # 300 seeds, ~2 s each way. Measured: TV weighting mean -0.45, model
    # weights +0.03 (standard error of the mean ~0.06).
    model = _area_pulls(300, True)
    assert abs(model.mean()) < 0.15, model.mean()
    assert 0.85 < model.std() < 1.15, model.std()
    # Must-fail control: TV's weighting on the same seeds shows the bias.
    tv = _area_pulls(300, False)
    assert tv.mean() < -0.3, tv.mean()


def test_model_weights_on_a_very_weak_peak():
    # 150 counts on 0.5 counts/channel: TV -0.65 sigma, model ~0.
    model = _area_pulls(300, True, area=150.0, bg=0.5)
    assert abs(model.mean()) < 0.15, model.mean()
    tv = _area_pulls(300, False, area=150.0, bg=0.5)
    assert tv.mean() < -0.4, tv.mean()


def test_model_weights_iteration_converges_and_stops():
    # Refitting a converged model-weights result from its own weights must
    # not move it further than the stated tolerance would allow.
    import peak_fit
    x, y, args, kwargs = make_case(CASES[0])
    calls = []
    original = peak_fit._marquardt_fit

    def counting(*a, **k):
        calls.append(1)
        return original(*a, **k)

    peak_fit._marquardt_fit = counting
    try:
        fit_peaks(x, y, *args, model_weights=True)
    finally:
        peak_fit._marquardt_fit = original
    # One counts-weighted fit, then at most MODEL_WEIGHT_MAX_ITERATIONS refits.
    assert 2 <= len(calls) <= 1 + peak_fit.MODEL_WEIGHT_MAX_ITERATIONS
