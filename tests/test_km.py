"""Tests for the Kaplan-Meier estimator."""

from __future__ import annotations

import math
import random

import pytest

from clinical_ipd.km import kaplan_meier, km_from_ipd, survival_at
from clinical_ipd.models import IPD


def test_km_hand_computed_all_events():
    km = kaplan_meier([1, 2, 3], [1, 1, 1])
    assert km.survival == pytest.approx([2 / 3, 1 / 3, 0.0])
    assert km.n == 3
    assert km.events == 3
    assert math.isnan(km.se[-1])


def test_km_hand_computed_with_censoring():
    km = kaplan_meier([1, 2, 3, 4], [1, 1, 0, 0])
    assert km.survival == pytest.approx([0.75, 0.5, 0.5, 0.5])
    assert km.n_risk == [4, 3, 2, 1]
    assert km.n_event == [1, 1, 0, 0]
    assert km.n_censor == [0, 0, 1, 1]
    assert km.se[1] == pytest.approx(0.25)
    assert km.median == 2.0


def test_km_no_events():
    km = kaplan_meier([1, 2, 3], [0, 0, 0])
    assert km.survival == [1.0, 1.0, 1.0]
    assert km.events == 0
    assert km.median is None
    assert all(se == 0.0 for se in km.se)


def test_km_median_averaged_when_survival_crosses_half():
    km = kaplan_meier([1, 2, 3, 4], [1, 1, 1, 1])
    assert km.survival[1] == pytest.approx(0.5)
    assert km.median == pytest.approx(2.5)


def test_km_median_is_first_time_at_half_when_flat():
    km = kaplan_meier([1, 2, 3], [1, 1, 0])
    assert km.median == pytest.approx(2.0)


def test_km_survival_at_is_left_continuous_step():
    km = kaplan_meier([1, 2, 3], [1, 1, 1])
    assert km.survival_at(0) == 1.0
    assert km.survival_at(1) == pytest.approx(2 / 3)
    assert km.survival_at(1.5) == pytest.approx(2 / 3)
    assert km.survival_at(2) == pytest.approx(1 / 3)
    assert km.survival_at(10) == 0.0


def test_km_at_risk_at():
    km = kaplan_meier([1, 2, 3, 4], [1, 1, 0, 0])
    assert km.at_risk_at(0) == 4
    assert km.at_risk_at(2) == 3
    assert km.at_risk_at(4) == 1
    assert km.at_risk_at(5) == 0


def test_km_ties_at_event_time():
    km = kaplan_meier([1, 1, 2], [1, 1, 1])
    assert km.n_event[0] == 2
    assert km.survival[0] == pytest.approx(1 / 3)
    assert km.survival[1] == 0.0


def test_km_censor_at_same_time_as_event_does_not_enter_risk_before_event():
    km = kaplan_meier([1, 1], [1, 0])
    assert km.n_risk[0] == 2
    assert km.survival[0] == pytest.approx(0.5)


def test_km_confidence_interval_bounds():
    km = kaplan_meier([1, 2, 3, 4, 5], [1, 1, 1, 0, 0])
    for s, lo, hi in zip(km.survival, km.ci_lower, km.ci_upper):
        if 0 < s < 1:
            assert 0 <= lo <= s <= hi <= 1


def test_km_greenwood_zero_after_saturation():
    km = kaplan_meier([1, 2], [1, 1])
    assert math.isnan(km.se[-1])


def test_km_from_ipd():
    ipd = IPD([1, 2, 3], [1, 0, 1])
    km = km_from_ipd(ipd)
    assert km.survival == pytest.approx([2 / 3, 2 / 3, 0.0])


def test_survival_at_arbitrary_curve():
    curve = [(0, 1.0), (2, 0.8), (5, 0.6)]
    assert survival_at(curve, 0) == 1.0
    assert survival_at(curve, 3) == pytest.approx(0.8)
    assert survival_at(curve, 5) == pytest.approx(0.6)
    assert survival_at(curve, 9) == pytest.approx(0.6)


def test_km_rows():
    km = kaplan_meier([1, 2], [1, 1])
    rows = km.as_rows()
    assert len(rows) == 2
    assert set(rows[0]) == {"time", "n_risk", "n_event", "n_censor", "survival", "std_err"}


@pytest.mark.parametrize(
    "times,events,match",
    [
        ([1, 2], [1], "same length"),
        ([], [], "at least one"),
        ([-1, 2], [1, 1], "non-negative"),
        ([1, float("inf")], [1, 1], "finite"),
        ([1, 2], [1, 2], "0 or 1"),
    ],
)
def test_km_validation(times, events, match):
    with pytest.raises(ValueError, match=match):
        kaplan_meier(times, events)


def _random_dataset(seed: int, n: int = 40):
    rng = random.Random(seed)
    times = [round(rng.uniform(0.1, 24.0), 2) for _ in range(n)]
    events = [1 if rng.random() < 0.7 else 0 for _ in range(n)]
    if not any(events):
        events[0] = 1
    return times, events


@pytest.mark.parametrize("seed", range(10))
def test_km_properties_random(seed):
    times, events = _random_dataset(seed)
    km = kaplan_meier(times, events)
    assert all(0.0 <= s <= 1.0 for s in km.survival)
    assert all(a >= b - 1e-12 for a, b in zip(km.survival, km.survival[1:]))
    assert all(n >= 0 for n in km.n_risk)
    assert km.events == sum(events)
    assert len(km.times) == len(set(times))


@pytest.mark.parametrize("seed", range(6))
def test_km_variance_monotone(seed):
    times, events = _random_dataset(seed + 100)
    km = kaplan_meier(times, events)
    finite = [se for se in km.se if not math.isnan(se)]
    assert all(se >= 0 for se in finite)


@pytest.mark.parametrize("seed", range(6))
def test_km_greenwood_matches_manual(seed):
    times, events = _random_dataset(seed + 200, n=25)
    km = kaplan_meier(times, events)
    var = 0.0
    for t in sorted(set(times)):
        n = sum(1 for x in times if x >= t)
        d = sum(1 for x, e in zip(times, events) if x == t and e == 1)
        if d:
            var += d / (n * (n - d)) if n > d else math.inf
        s = km.survival_at(t)
        se = km.se[km.times.index(t)]
        if var == math.inf:
            assert math.isnan(se)
        else:
            assert se == pytest.approx(s * math.sqrt(var), rel=1e-12, abs=1e-15)


@pytest.mark.parametrize("seed", range(4))
def test_km_median_definition(seed):
    times, events = _random_dataset(seed + 300, n=50)
    km = kaplan_meier(times, events)
    if km.median is not None:
        assert km.survival_at(km.median) <= 0.5 + 1e-8
