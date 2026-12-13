"""Tests for the shared data model."""

from __future__ import annotations

import pytest

from clinical_ipd.models import IPD


def test_length_and_counts():
    ipd = IPD([1, 2, 3], [1, 0, 1])
    assert len(ipd) == 3
    assert ipd.n == 3
    assert ipd.events == 2


def test_types_are_coerced():
    ipd = IPD([1, 2], [1, 0])
    assert all(isinstance(t, float) for t in ipd.time)
    assert all(isinstance(e, int) for e in ipd.event)


def test_subset():
    ipd = IPD([1, 2, 3], [1, 0, 1], ["a", "b", "a"])
    sub = ipd.subset([0, 2])
    assert sub.time == [1.0, 3.0]
    assert sub.event == [1, 1]
    assert sub.group == ["a", "a"]


def test_groups_mapping():
    ipd = IPD([1, 2, 3, 4], [1, 1, 0, 0], ["b", "a", "b", "a"])
    groups = ipd.groups()
    assert list(groups) == ["a", "b"]
    assert groups["a"].n == 2
    assert groups["b"].events == 1


def test_groups_requires_group_column():
    with pytest.raises(ValueError, match="group"):
        IPD([1], [1]).groups()


def test_rows_with_and_without_group():
    assert IPD([1], [1]).rows() == [{"time": 1.0, "event": 1}]
    assert IPD([1], [1], ["g"]).rows() == [{"time": 1.0, "event": 1, "group": "g"}]


def test_sort_by_time_then_event():
    ipd = IPD([3, 1, 2, 2], [1, 0, 0, 1])
    ordered = ipd.sort()
    assert ordered.time == [1.0, 2.0, 2.0, 3.0]
    assert ordered.event == [0, 1, 0, 1]


@pytest.mark.parametrize(
    "time,event,group,match",
    [
        ([1, 2], [1], [], "same length"),
        ([], [], [], "at least one"),
        ([1, -2], [1, 0], [], "invalid"),
        ([1, float("nan")], [1, 0], [], "invalid"),
        ([1, 2], [1, 2], [], "0 or 1"),
        ([1, 2], [1, 0], ["a"], "group"),
    ],
)
def test_validation(time, event, group, match):
    with pytest.raises(ValueError, match=match):
        IPD(time, event, group)
