"""Tests for the Guyot et al. (2012) reconstruction engine."""

from __future__ import annotations

import math
import random

import pytest

from clinical_ipd.km import kaplan_meier
from clinical_ipd.reconstruct import guyot_reconstruct

HAND_CURVE = [(0, 1.0), (6, 0.9), (12, 0.8), (18, 0.7), (24, 0.6), (36, 0.5)]
HAND_RISK = [(0, 100), (12, 80), (24, 50)]


def _scenario(seed: int):
    rng = random.Random(seed)
    n = 200
    times, events = [], []
    for _ in range(n):
        event_time = rng.expovariate(1 / 15)
        censor_time = rng.uniform(5, 36)
        if event_time <= censor_time:
            times.append(event_time)
            events.append(1)
        else:
            times.append(censor_time)
            events.append(0)
    km = kaplan_meier(times, events)
    curve = [(float(t), km.survival_at(t)) for t in range(0, 37)]
    risk = [(float(t), sum(1 for x in times if x >= t)) for t in (0, 6, 12, 18, 24, 30, 36)]
    return curve, risk


def test_hand_reconstruction_counts():
    result = guyot_reconstruct(HAND_CURVE, HAND_RISK)
    assert result.ipd.n == 100
    assert result.ipd.events == sum(result.events_by_interval)
    assert result.ipd.events > 0
    assert result.total_patients == 100
    assert max(result.ipd.time) <= 36


def test_hand_reconstruction_precision():
    result = guyot_reconstruct(HAND_CURVE, HAND_RISK)
    assert result.precision["max_abs_error"] < 0.02
    assert result.precision["mean_abs_error"] <= result.precision["max_abs_error"]
    assert result.precision["rmse"] >= 0


def test_hand_reconstruction_events_by_interval():
    result = guyot_reconstruct(HAND_CURVE, HAND_RISK)
    assert len(result.events_by_interval) == len(HAND_RISK)
    assert sum(result.events_by_interval) == result.ipd.events
    assert all(e >= 0 for e in result.events_by_interval)


def test_hand_reconstruction_at_risk_hat_matches_table():
    result = guyot_reconstruct(HAND_CURVE, HAND_RISK)
    assert result.at_risk_hat == [100.0, 80.0, 50.0]


def test_reconstruction_is_deterministic():
    a = guyot_reconstruct(HAND_CURVE, HAND_RISK)
    b = guyot_reconstruct(HAND_CURVE, HAND_RISK)
    assert a.ipd.time == b.ipd.time
    assert a.ipd.event == b.ipd.event


@pytest.mark.parametrize("seed", range(1, 7))
def test_random_n_patients(seed):
    curve, risk = _scenario(seed)
    result = guyot_reconstruct(curve, risk)
    assert result.ipd.n == 200


@pytest.mark.parametrize("seed", range(1, 7))
def test_random_precision(seed):
    curve, risk = _scenario(seed)
    result = guyot_reconstruct(curve, risk)
    assert result.precision["max_abs_error"] < 0.05


@pytest.mark.parametrize("seed", range(1, 7))
def test_random_events(seed):
    curve, risk = _scenario(seed)
    result = guyot_reconstruct(curve, risk)
    assert 0 < result.ipd.events < 200


@pytest.mark.parametrize("seed", range(1, 7))
def test_random_intervals(seed):
    curve, risk = _scenario(seed)
    result = guyot_reconstruct(curve, risk)
    assert len(result.events_by_interval) == len(risk)
    assert len(result.censored_by_interval) == len(risk)


@pytest.mark.parametrize("seed", range(1, 7))
def test_random_survival_grid(seed):
    curve, risk = _scenario(seed)
    result = guyot_reconstruct(curve, risk)
    km = kaplan_meier(result.ipd.time, result.ipd.event)
    for t, s in curve:
        assert abs(km.survival_at(t) - s) <= 0.05


def test_total_events_feasible():
    result = guyot_reconstruct(HAND_CURVE, HAND_RISK, total_events=37)
    assert result.ipd.events == 37
    assert not any("constraint" in w for w in result.warnings)


def test_total_events_infeasible_warns():
    result = guyot_reconstruct(HAND_CURVE, HAND_RISK, total_events=10)
    assert any("constraint" in w for w in result.warnings)


def test_total_patients_only():
    result = guyot_reconstruct(HAND_CURVE, total_patients=250)
    assert result.ipd.n == 250
    assert result.ipd.events > 0
    assert len(result.risk_times) == 1


def test_single_interval_risk_table():
    result = guyot_reconstruct(HAND_CURVE, [(0, 100)])
    assert result.ipd.n == 100
    assert len(result.events_by_interval) == 1


def test_boundary_times_are_inserted():
    curve = [(0, 1.0), (5, 0.9), (10, 0.8), (20, 0.6)]
    risk = [(0, 100), (15, 60), (20, 40)]
    result = guyot_reconstruct(curve, risk)
    assert result.ipd.n == 100
    assert result.precision["max_abs_error"] < 0.05


def test_curve_shorter_than_risk_table():
    curve = [(0, 1.0), (2, 0.9), (4, 0.8), (6, 0.7)]
    risk = [(0, 50), (4, 30), (8, 10)]
    result = guyot_reconstruct(curve, risk)
    assert result.ipd.n == 50
    assert max(result.ipd.time) <= 8


def test_risk_table_ending_in_zero():
    curve = [(0, 1.0), (3, 0.9), (6, 0.8), (9, 0.6), (12, 0.4)]
    risk = [(0, 40), (6, 20), (12, 0)]
    result = guyot_reconstruct(curve, risk)
    assert result.ipd.n == 40
    assert result.ipd.events > 0


def test_noisy_curve_is_normalized():
    curve = [(0, 1.0), (1, 0.95), (2, 0.97), (3, 0.9), (4, 0.85)]
    result = guyot_reconstruct(curve, [(0, 80), (2, 60), (4, 40)])
    assert result.ipd.n == 80
    for a, b in zip(result.curve, result.curve[1:]):
        assert a[1] >= b[1] - 1e-12


def test_duplicate_curve_times_collapsed():
    curve = [(0, 1.0), (2, 0.9), (2, 0.85), (4, 0.8), (6, 0.7)]
    result = guyot_reconstruct(curve, [(0, 60), (3, 40), (6, 20)])
    assert result.ipd.n == 60
    assert len(set(result.ipd.time)) > 1


def test_curve_starting_after_zero():
    curve = [(1, 1.0), (3, 0.9), (5, 0.8)]
    result = guyot_reconstruct(curve, [(0, 50), (4, 30), (6, 20)])
    assert result.ipd.n == 50
    assert min(result.ipd.time) >= 0


def test_group_is_empty_for_single_arm():
    result = guyot_reconstruct(HAND_CURVE, HAND_RISK)
    assert result.ipd.group == []


def test_summary_payload():
    result = guyot_reconstruct(HAND_CURVE, HAND_RISK)
    summary = result.summary()
    for key in ("n_patients", "n_events", "n_censored", "n_intervals", "precision"):
        assert key in summary
    assert summary["n_patients"] - summary["n_events"] == summary["n_censored"]


def test_max_abs_error_property():
    result = guyot_reconstruct(HAND_CURVE, HAND_RISK)
    assert result.max_abs_error == result.precision["max_abs_error"]


def test_rows_are_consistent():
    result = guyot_reconstruct(HAND_CURVE, HAND_RISK)
    rows = result.ipd.rows()
    assert len(rows) == result.ipd.n
    assert all(set(r) == {"time", "event"} for r in rows)
    assert all(r["event"] in (0, 1) for r in rows)


@pytest.mark.parametrize(
    "curve,risk,total_patients,total_events,match",
    [
        ([], None, 10, None, "at least two"),
        ([(1, 1.0)], None, 10, None, "at least two"),
        ([(0, 1.0), (1, float("nan"))], None, 10, None, "finite"),
        ([(-1, 1.0), (1, 0.9)], None, 10, None, "non-negative"),
        ([(0, 1.0), (1, 1.5)], None, 10, None, "\\[0, 1\\]"),
        ([(0, 1.0), (1, 0.9)], [], None, None, "must not be empty"),
        ([(0, 1.0), (1, 0.9)], [(1, 10)], None, None, "start at time 0"),
        ([(0, 1.0), (1, 0.9)], [(0, 10), (1, 20)], None, None, "non-increasing"),
        ([(0, 1.0), (1, 0.9)], [(0, 10), (0, 5)], None, None, "strictly increasing"),
        ([(0, 1.0), (1, 0.9)], None, None, None, "risk table or total"),
        ([(0, 1.0), (1, 0.9)], None, -5, None, "positive"),
    ],
)
def test_reconstruction_validation(curve, risk, total_patients, total_events, match):
    with pytest.raises(ValueError, match=match):
        guyot_reconstruct(curve, risk, total_events=total_events, total_patients=total_patients)


def test_negative_total_events_rejected():
    with pytest.raises(ValueError, match="non-negative"):
        guyot_reconstruct(HAND_CURVE, HAND_RISK, total_events=-1)


def test_risk_negative_count_rejected():
    with pytest.raises(ValueError, match="non-negative"):
        guyot_reconstruct(HAND_CURVE, [(0, 100), (12, -5)])


def test_precision_on_flat_curve():
    curve = [(0, 1.0), (5, 0.8), (10, 0.8), (15, 0.8)]
    result = guyot_reconstruct(curve, [(0, 50), (10, 30), (15, 20)])
    assert result.precision["max_abs_error"] < 0.02
    assert result.ipd.events > 0
