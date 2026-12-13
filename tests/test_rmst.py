"""Tests for restricted mean survival time."""

from __future__ import annotations

import math

import pytest

from clinical_ipd.km import kaplan_meier
from clinical_ipd.rmst import rmst, rmst_diff, rmst_from_km


def test_rmst_hand_computed():
    res = rmst([1, 2, 3], [1, 1, 1], 2.5)
    assert res.rmst == pytest.approx(1.8333333333333333)
    assert res.se == pytest.approx(0.3600411499115471)
    assert res.n == 3
    assert res.events == 3


def test_rmst_all_censored_equals_tau():
    res = rmst([1, 2, 3], [0, 0, 0], 5)
    assert res.rmst == pytest.approx(5.0)
    assert res.se == 0.0


def test_rmst_before_first_event():
    res = rmst([4, 5], [1, 1], 2)
    assert res.rmst == pytest.approx(2.0)
    assert res.se == 0.0


def test_rmst_extends_last_survival_to_tau():
    res = rmst([2, 4], [1, 0], 10)
    assert res.rmst == pytest.approx(2.0 + 8 * 0.5)


def test_rmst_single_event():
    res = rmst([2, 2], [1, 1], 3)
    assert res.rmst == pytest.approx(2.0)


def test_rmst_increases_with_tau():
    res1 = rmst([1, 2, 3], [1, 1, 0], 2)
    res2 = rmst([1, 2, 3], [1, 1, 0], 4)
    assert res2.rmst > res1.rmst


def test_rmst_ci():
    res = rmst([1, 2, 3, 4], [1, 1, 1, 0], 4)
    lo, hi = res.ci
    assert lo < res.rmst < hi


def test_rmst_from_km():
    km = kaplan_meier([1, 2, 3], [1, 1, 1])
    res = rmst_from_km(km, 2.5)
    assert res.rmst == pytest.approx(1.8333333333333333)
    assert res.tau == 2.5


def test_rmst_diff_hand_computed():
    times = [1, 2, 3, 4, 5, 6]
    events = [1, 1, 1, 1, 1, 1]
    groups = ["A", "A", "A", "B", "B", "B"]
    diff = rmst_diff(times, events, groups, 6)
    assert diff.rmst1.rmst == pytest.approx(2.0)
    assert diff.rmst2.rmst == pytest.approx(5.0)
    assert diff.diff == pytest.approx(-3.0)
    assert diff.se >= 0
    assert diff.z < 0
    assert 0 <= diff.pvalue <= 1
    assert diff.ci[0] < diff.diff < diff.ci[1]


def test_rmst_diff_zero_when_identical_arms():
    times = [1, 2, 3, 1, 2, 3]
    events = [1, 1, 1, 1, 1, 1]
    groups = [0, 0, 0, 1, 1, 1]
    diff = rmst_diff(times, events, groups, 3)
    assert diff.diff == pytest.approx(0.0, abs=1e-12)
    assert diff.se > 0
    assert diff.z == pytest.approx(0.0, abs=1e-12)


def test_rmst_diff_summary():
    diff = rmst_diff([1, 2, 3, 4], [1, 1, 1, 1], [0, 0, 1, 1], 4)
    summary = diff.summary("control", "experimental")
    for key in ("tau", "rmst", "se", "difference", "ci_lower", "ci_upper", "p_value"):
        assert key in summary
    assert set(summary["rmst"]) == {"control", "experimental"}


def test_rmst_se_is_non_negative():
    rare = rmst([1, 2, 3, 4], [1, 0, 0, 0], 4)
    common = rmst([1, 2, 3, 4], [1, 1, 1, 1], 4)
    assert rare.se >= 0
    assert common.se >= 0


@pytest.mark.parametrize("tau", [0, -1, float("nan"), float("inf")])
def test_rmst_invalid_tau(tau):
    with pytest.raises(ValueError, match="positive finite"):
        rmst([1, 2, 3], [1, 1, 1], tau)


@pytest.mark.parametrize(
    "times,events,groups,match",
    [
        ([1, 2], [1], [0, 1], "same length"),
        ([1, 2, 3], [1, 1, 1], [0, 1, 2], "exactly two groups"),
    ],
)
def test_rmst_diff_validation(times, events, groups, match):
    with pytest.raises(ValueError, match=match):
        rmst_diff(times, events, groups, 2)


def test_rmst_diff_bad_labels():
    with pytest.raises(ValueError, match="labels"):
        rmst_diff([1, 2], [1, 1], [0, 1], 2, labels=[0])
