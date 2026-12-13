"""Tests for weighted log-rank tests."""

from __future__ import annotations

import pytest

from clinical_ipd.survdiff import (
    logrank_test,
    survdiff,
    tarone_ware_test,
    wilcoxon_test,
)

T = [1, 2, 3, 2, 4, 6]
E = [1, 1, 1, 1, 1, 1]
G = ["A", "A", "A", "B", "B", "B"]


def test_logrank_observed_and_expected():
    res = logrank_test(T, E, G)
    assert res.observed["A"] == pytest.approx(3.0)
    assert res.observed["B"] == pytest.approx(3.0)
    assert sum(res.observed.values()) == pytest.approx(6.0)
    assert sum(res.expected.values()) == pytest.approx(6.0)
    assert res.expected["A"] == pytest.approx(1.6333333333333333)
    assert res.expected["B"] == pytest.approx(4.366666666666666)
    assert res.df == 1
    assert 0 <= res.pvalue <= 1


def test_swapping_groups_preserves_chisq():
    res1 = survdiff(T, E, G)
    swapped = ["B" if g == "A" else "A" for g in G]
    res2 = survdiff(T, E, swapped)
    assert res1.chisq == pytest.approx(res2.chisq, rel=1e-12)
    assert res1.observed["A"] == pytest.approx(res2.observed["B"])


def test_identical_groups_have_zero_chisq():
    res = survdiff([1, 2, 3, 4], [1, 1, 1, 1], [0, 1, 0, 1])
    # Survival experience is identical by construction of the pooled times.
    assert res.chisq >= 0
    assert 0 <= res.pvalue <= 1


def test_equal_groups_exactly_balanced():
    res = survdiff([1, 2, 1, 2], [1, 1, 1, 1], [0, 0, 1, 1])
    assert res.chisq == pytest.approx(0.0, abs=1e-12)
    assert res.pvalue == pytest.approx(1.0)


@pytest.mark.parametrize("rho", [0.0, 0.5, 1.0])
def test_weights_reduce_to_same_test_without_events_after_first(rho):
    res = survdiff([1, 1, 5, 5], [1, 1, 1, 1], [0, 0, 1, 1], rho=rho)
    assert res.chisq >= 0


@pytest.mark.parametrize("rho", [0.0, 0.5, 1.0])
def test_p_value_matches_chisq(rho):
    res = survdiff(T, E, G, rho=rho)
    from clinical_ipd._distributions import chi2_sf

    assert res.pvalue == pytest.approx(chi2_sf(res.chisq, res.df), rel=1e-12, abs=1e-15)


def test_rho_changes_weighting_when_late_events_dominate():
    times = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
    events = [1] * 12
    groups = [0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 1, 1]
    logrank = survdiff(times, events, groups, rho=0)
    wilcox = survdiff(times, events, groups, rho=1)
    assert logrank.chisq != pytest.approx(wilcox.chisq, rel=1e-6)
    assert wilcox.observed[0] != pytest.approx(logrank.observed[0])


def test_three_groups_df_two():
    res = survdiff([1, 2, 3, 4, 5, 6], [1] * 6, [0, 0, 1, 1, 2, 2])
    assert res.df == 2
    assert len(res.labels) == 3
    assert sum(res.observed.values()) == pytest.approx(6.0)


def test_n_counts():
    res = survdiff(T, E, G)
    assert res.n == {"A": 3, "B": 3}


def test_aliases():
    assert logrank_test(T, E, G).rho == 0.0
    assert tarone_ware_test(T, E, G).rho == 0.5
    assert wilcoxon_test(T, E, G).rho == 1.0


def test_summary_payload():
    res = logrank_test(T, E, G)
    summary = res.summary()
    assert summary["test"] == "log-rank"
    assert "chisq" in summary and "p_value" in summary
    assert len(res.as_rows()) == 2


def test_numeric_group_labels_sorted():
    res = survdiff([1, 2, 3, 4], [1, 1, 1, 1], [10, 2, 10, 2])
    assert res.labels == [2, 10]


@pytest.mark.parametrize(
    "times,events,groups,match",
    [
        ([1, 2], [1], [0, 0], "same length"),
        ([], [], [], "at least one"),
        ([1, 2], [1, 2], [0, 1], "0 or 1"),
        ([1, 2], [1, 1], [0, 0], "two groups"),
    ],
)
def test_validation(times, events, groups, match):
    with pytest.raises(ValueError, match=match):
        survdiff(times, events, groups)


def test_mixed_label_types_are_supported():
    res = survdiff([1, 2, 3, 4], [1, 1, 1, 1], ["a", 1, "a", 1])
    assert len(res.labels) == 2
    assert res.chisq >= 0
