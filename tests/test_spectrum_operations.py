import numpy as np
import pytest

from spectrum_operations import add, multiply, normalize_factors, rebin, reference_value, subtract


def test_multiply_scales_and_keeps_float64():
    # 7.1.0: Multiply/Add/Subtract no longer round to integers -- rounding
    # per channel biased scaled operations at low counts (A - 0.4*B at one
    # count per channel left 29% of f*B unsubtracted) and TV's own
    # SpcAdd/SpcSub never rounded. This used to pin the rounding.
    data = np.array([10, 20, 30], dtype=np.int64)
    result = multiply(data, 2.0)
    assert list(result) == [20, 40, 60]
    assert result.dtype == np.float64


def test_multiply_keeps_fractional_results():
    # 7.1.0: Multiply/Add/Subtract no longer round to integers -- rounding
    # per channel biased scaled operations at low counts (A - 0.4*B at one
    # count per channel left 29% of f*B unsubtracted) and TV's own
    # SpcAdd/SpcSub never rounded. This used to pin the rounding.
    data = np.array([10, 14, 1], dtype=np.int64)
    result = multiply(data, 0.4)
    assert np.allclose(result, [4.0, 5.6, 0.4], rtol=0, atol=1e-12)


def test_multiply_does_not_round_an_exact_half():
    # 7.1.0: Multiply/Add/Subtract no longer round to integers -- rounding
    # per channel biased scaled operations at low counts (A - 0.4*B at one
    # count per channel left 29% of f*B unsubtracted) and TV's own
    # SpcAdd/SpcSub never rounded. This used to pin the rounding.
    data = np.array([11], dtype=np.int64)
    result = multiply(data, 1.5)
    assert list(result) == [16.5]


def test_multiply_by_one_is_a_no_op():
    data = np.array([1, 2, 3], dtype=np.int64)
    result = multiply(data, 1.0)
    assert list(result) == [1, 2, 3]


def test_multiply_raises_instead_of_returning_infinity_on_overflow():
    # float64 has no int64 wrap-around, so the old int64 overflow case
    # (factor 1e20 on real counts) is now simply a large finite result;
    # what remains impossible to represent is a channel past float64's
    # range, which would come back as inf and poison every later sum.
    data = np.array([100, 200, 300], dtype=np.int64)
    assert np.all(np.isfinite(multiply(data, 1e20)))
    with pytest.raises(ValueError):
        multiply(data, 1e307)


def test_multiply_is_no_longer_capped_at_int64():
    # 2**63 used to be the boundary a naive int64 guard got wrong; with a
    # float64 result it is an ordinary, exactly representable value.
    data = np.array([2], dtype=np.int64)
    assert list(multiply(data, 2.0**62)) == [2.0**63]


def test_rebin_sums_evenly_divisible_groups():
    data = np.array([1, 2, 3, 4, 5, 6], dtype=np.int64)
    result = rebin(data, 2)
    assert list(result) == [3, 7, 11]


def test_rebin_zero_pads_the_final_group_when_not_evenly_divisible():
    data = np.array([1, 2, 3, 4, 5], dtype=np.int64)
    result = rebin(data, 2)
    assert list(result) == [3, 7, 5]


def test_rebin_channel_count_is_ceiling_division():
    data = np.array([1, 2, 3, 4, 5], dtype=np.int64)
    result = rebin(data, 3)
    assert len(result) == 2
    assert list(result) == [6, 9]


def test_rebin_by_factor_larger_than_length_is_a_single_bin():
    data = np.array([1, 2, 3], dtype=np.int64)
    result = rebin(data, 10)
    assert list(result) == [6]


def test_rebin_preserves_int64_dtype():
    data = np.array([1, 2, 3, 4, 5], dtype=np.int64)
    result = rebin(data, 2)
    assert result.dtype == np.int64


def test_reference_value_single_channel():
    data = np.array([10, 20, 30, 40])
    assert reference_value(data, channel=2) == 30


def test_reference_value_channel_out_of_range_is_zero():
    data = np.array([10, 20, 30])
    assert reference_value(data, channel=10) == 0
    assert reference_value(data, channel=-1) == 0


def test_reference_value_region_sums_inclusive():
    data = np.array([10, 20, 30, 40, 50])
    assert reference_value(data, region=(1, 3)) == 90


def test_reference_value_region_clamped_to_bounds():
    data = np.array([10, 20, 30])
    assert reference_value(data, region=(-5, 100)) == 60


def test_reference_value_region_entirely_before_the_start_is_zero():
    data = np.array([10, 20, 30])
    # hi=-2 is deliberate, not just "some negative number": after
    # clamping, hi+1=-1 is still within -len(data), so Python's slice
    # indexing would silently wrap it to a real, non-empty slice
    # (data[0:-1] = [10, 20], sum 30) if the lo > hi guard in
    # reference_value() were ever removed. A more negative hi (e.g.
    # -5) doesn't expose this: -5+1=-4 falls outside -len(data), so
    # the slice clamps to empty on its own and the test would pass
    # whether or not the guard exists.
    assert reference_value(data, region=(-5, -2)) == 0


def test_normalize_factors_scales_up_to_the_maximum():
    factors = normalize_factors([50, 100, 25])
    assert factors == [2.0, 1.0, 4.0]


def test_normalize_factors_skips_zero_values():
    factors = normalize_factors([0, 100, 50])
    assert factors == [None, 1.0, 2.0]


def test_normalize_factors_all_zero_is_a_no_op():
    factors = normalize_factors([0, 0, 0])
    assert factors == [1.0, 1.0, 1.0]


def test_add_sums_with_second_spectrum_scaled_by_factor():
    a = np.array([10, 20, 30], dtype=np.int64)
    b = np.array([1, 2, 3], dtype=np.int64)
    result = add(a, b, 2.0)
    assert list(result) == [12, 24, 36]
    # float64 since 7.1.0 (was int64): see test_add_keeps_fractional_results.
    assert result.dtype == np.float64


def test_add_keeps_fractional_results():
    # 7.1.0: Multiply/Add/Subtract no longer round to integers -- rounding
    # per channel biased scaled operations at low counts (A - 0.4*B at one
    # count per channel left 29% of f*B unsubtracted) and TV's own
    # SpcAdd/SpcSub never rounded. This used to pin the rounding.
    a = np.array([10, 10], dtype=np.int64)
    b = np.array([1, 3], dtype=np.int64)
    result = add(a, b, 0.5)
    assert list(result) == [10.5, 11.5]


def test_add_does_not_clamp_negative_results():
    # add() itself never produces negatives from positive inputs and a
    # positive factor, but it must not clamp regardless -- this pins
    # down that no clamping code exists, using a factor large enough
    # that the caller could reasonably combine it with subtract() and
    # expect negatives to survive unchanged through add() too if ever
    # composed. Direct negative-result coverage is on subtract() below,
    # which is the realistic way this app produces negative results.
    a = np.array([0, 0], dtype=np.int64)
    b = np.array([5, -5], dtype=np.int64)
    result = add(a, b, 1.0)
    assert list(result) == [5, -5]


def test_subtract_scales_second_spectrum_before_subtracting():
    a = np.array([10, 20, 30], dtype=np.int64)
    b = np.array([1, 2, 3], dtype=np.int64)
    result = subtract(a, b, 2.0)
    assert list(result) == [8, 16, 24]
    # float64 since 7.1.0 (was int64).
    assert result.dtype == np.float64


def test_subtract_allows_negative_results():
    a = np.array([5, 10], dtype=np.int64)
    b = np.array([10, 5], dtype=np.int64)
    result = subtract(a, b, 1.0)
    assert list(result) == [-5, 5]


def test_subtract_by_factor_one_is_plain_subtraction():
    a = np.array([10, 20], dtype=np.int64)
    b = np.array([3, 4], dtype=np.int64)
    result = subtract(a, b, 1.0)
    assert list(result) == [7, 16]


def test_add_raises_instead_of_returning_infinity_on_overflow():
    # See test_multiply_raises_instead_of_returning_infinity_on_overflow.
    a = np.array([1, 2], dtype=np.int64)
    b = np.array([100, 200], dtype=np.int64)
    assert np.all(np.isfinite(add(a, b, 1e20)))
    with pytest.raises(ValueError):
        add(a, b, 1e307)


def test_subtract_raises_instead_of_returning_infinity_on_overflow():
    a = np.array([1, 2], dtype=np.int64)
    b = np.array([100, 200], dtype=np.int64)
    assert np.all(np.isfinite(subtract(a, b, 1e20)))
    with pytest.raises(ValueError):
        subtract(a, b, 1e307)


# ---------------------------------------------------------------------------
# v4.1.0 audit S3/S4: an operation must transform a spectrum's propagated
# variance alongside its counts.
# ---------------------------------------------------------------------------


def test_scaled_variance_squares_the_factor():
    from spectrum_operations import scaled_variance

    variance = np.array([4.0, 9.0, 0.0, 25.0])
    counts = np.array([1.0, 1.0, 1.0, 1.0])  # ignored when a variance is supplied
    assert np.allclose(scaled_variance(variance, 3.0, counts), variance * 9.0)


def test_scaled_variance_materializes_poisson_from_the_prescale_counts():
    """None means 'assume Poisson' -- a statement about the counts the
    spectrum was loaded with, which stops being true once they are
    scaled: after multiply the counts are f*N, and reading THEM as
    Poisson claims var = f*N where the truth is f**2 * N. So the Poisson
    variance must be materialized from the pre-scale counts and scaled
    like any other. (This used to pass None through, leaving every fit
    weight and error bar on a multiplied spectrum off by sqrt(f).)"""
    from spectrum_operations import scaled_variance

    counts = np.array([100.0, 4.0, 0.0])
    assert np.allclose(scaled_variance(None, 3.0, counts), [900.0, 36.0, 0.0])


def test_scaled_variance_materialization_floors_negative_counts_at_zero():
    """Same floor as poisson_variance itself: already-subtracted negative
    counts carry no Poisson variance to read off."""
    from spectrum_operations import scaled_variance

    assert np.allclose(scaled_variance(None, 2.0, np.array([-50.0, 9.0])), [0.0, 36.0])


def test_scaled_variance_keeps_none_for_a_noop_factor():
    """factor == 1 leaves the counts untouched, so the Poisson assumption
    remains exactly true and must not be materialized -- a no-op multiply
    must not change what the spectrum claims about itself."""
    from spectrum_operations import scaled_variance

    assert scaled_variance(None, 1.0, np.array([10.0, 20.0])) is None


def test_scaled_variance_of_a_fractional_factor_shrinks_it():
    from spectrum_operations import scaled_variance

    assert np.allclose(scaled_variance(np.array([100.0]), 0.5, np.array([1.0])), [25.0])


def test_rebinned_variance_adds_the_grouped_variances():
    """Variances of summed channels add, so a rebinned variance is the
    same grouping and the same sum as the counts."""
    from spectrum_operations import rebinned_variance

    variance = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    assert np.allclose(rebinned_variance(variance, 2), [3.0, 7.0, 11.0])
    assert np.allclose(rebinned_variance(variance, 3), [6.0, 15.0])


def test_rebinned_variance_matches_the_data_length_when_padding():
    """rebin() zero-pads an uneven tail; the variance must land on the
    same length or every later fit fails its own length check."""
    from spectrum_operations import rebinned_variance

    data = np.arange(7, dtype=np.int64)
    variance = np.ones(7, dtype=float)
    assert rebinned_variance(variance, 2).size == rebin(data, 2).size


def test_rebinned_variance_passes_none_through():
    from spectrum_operations import rebinned_variance

    assert rebinned_variance(None, 2) is None


# ---------------------------------------------------------------------------
# 7.1.0: no per-channel rounding in Add/Subtract/Multiply (audit 7.0.4,
# d_addsub_rounding). Each test runs the same harness against a rounded
# copy of the old behaviour as a must-fail control, so a harness that
# could not see the bias cannot pass by accident.
# ---------------------------------------------------------------------------

def _old_rounded_subtract(a, b, f):
    return np.round(a - f * b)


def _subtraction_bias(op, rng, mu=1.0, f=0.4, nch=1000, rep=200):
    """Mean residual of sum(op(A, B, f)) against the truth, as a fraction
    of sum(f*B) -- the part the subtraction is supposed to remove."""
    total = 0.0
    for _ in range(rep):
        a = rng.poisson(mu, nch)
        b = rng.poisson(mu, nch)
        total += op(a, b, f).sum() - nch * (mu - f * mu)
    return total / rep / (nch * f * mu)


def test_subtract_at_one_count_per_channel_is_unbiased():
    bias = _subtraction_bias(subtract, np.random.default_rng(1))
    assert abs(bias) < 0.03, bias
    control = _subtraction_bias(_old_rounded_subtract, np.random.default_rng(1))
    assert control > 0.2, f"must-fail control: the rounded subtraction should show the bias ({control})"


def test_multiply_at_one_count_per_channel_keeps_the_total():
    rng = np.random.default_rng(2)
    data = rng.poisson(1.0, 200_000)
    assert multiply(data, 0.4).sum() == pytest.approx(0.4 * data.sum(), rel=1e-12)
    control = np.round(data * 0.4).sum()
    assert abs(control / (0.4 * data.sum()) - 1) > 0.2, "must-fail control"


def test_combined_variance_matches_the_spread_of_the_unrounded_result():
    # 0 - 0.4*B at one count per channel: the case where rounding distorted
    # the result's spread the most (round(-0.4) = 0, round(-0.8) = -1, ...).
    from spectrum_operations import combined_variance
    rng = np.random.default_rng(3)
    nch, rep, f = 500, 800, 0.4
    sums, claimed, rounded_sums = [], [], []
    for _ in range(rep):
        a = rng.poisson(0.0, nch)
        b = rng.poisson(1.0, nch)
        sums.append(subtract(a, b, f).sum())
        rounded_sums.append(_old_rounded_subtract(a, b, f).sum())
        claimed.append(combined_variance(a, b, f).sum())
    ratio = np.var(sums) / np.mean(claimed)
    assert 0.85 < ratio < 1.15, ratio
    # Must-fail control: the claimed variance never described the rounded
    # numbers, whose spread is ~1.4x larger.
    control = np.var(rounded_sums) / np.mean(claimed)
    assert control > 1.25, control


def test_reference_value_of_a_float_spectrum_is_not_truncated():
    # int(...) used to truncate a float spectrum's reference toward zero.
    data = np.array([0.6, 0.7, 2.9])
    assert reference_value(data, channel=2) == pytest.approx(2.9)
    assert reference_value(data, region=(0, 2)) == pytest.approx(4.2)
    assert int(4.2) != 4.2  # control: what the old int() would have returned
