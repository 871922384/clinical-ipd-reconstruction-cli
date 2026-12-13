"""Tests for the Cox proportional hazards implementation."""

from __future__ import annotations

import math

import pytest

from clinical_ipd.cox import cox_ph

TIMES = [1, 2, 2, 3, 4, 4, 5, 6, 6, 7, 8, 9]
EVENTS = [1, 1, 0, 1, 1, 1, 0, 1, 1, 0, 1, 1]
X = [0, 1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0]


def _loglik(beta, times, events, x):
    eta = [beta * xi for xi in x]
    ll = sum(e for e, e_i in zip(eta, events) if e_i == 1)
    for t in sorted({t for t, e in zip(times, events) if e == 1}):
        risk = [i for i in range(len(times)) if times[i] >= t]
        death = [i for i in range(len(times)) if times[i] == t and events[i] == 1]
        d = len(death)
        s0 = sum(math.exp(eta[i]) for i in risk)
        d0 = sum(math.exp(eta[i]) for i in death)
        for level in range(d):
            ll -= math.log(s0 - (level / d) * d0)
    return ll


def test_coefficient_matches_grid_search():
    best_beta, best_ll = 0.0, -math.inf
    b = -2.0
    while b <= 2.0:
        ll = _loglik(b, TIMES, EVENTS, X)
        if ll > best_ll:
            best_beta, best_ll = b, ll
        b += 0.0005
    fit = cox_ph(TIMES, EVENTS, X)
    assert fit.coef[0] == pytest.approx(best_beta, abs=0.01)
    assert fit.loglik == pytest.approx(best_ll, abs=1e-3)
    assert fit.converged


def test_standard_error_matches_numerical_hessian():
    fit = cox_ph(TIMES, EVENTS, X)
    h = 1e-4
    b = fit.coef[0]
    second = (_loglik(b + h, TIMES, EVENTS, X) - 2 * fit.loglik + _loglik(b - h, TIMES, EVENTS, X)) / (h * h)
    se_num = math.sqrt(1.0 / -second)
    assert fit.se[0] == pytest.approx(se_num, rel=1e-3)


def test_hr_and_ci():
    fit = cox_ph(TIMES, EVENTS, X)
    assert fit.hr[0] == pytest.approx(math.exp(fit.coef[0]))
    lo, hi = fit.ci()[0]
    assert lo < fit.hr[0] < hi
    assert 0 <= fit.p_values[0] <= 1
    lo90, hi90 = fit.ci(0.90)[0]
    assert lo < lo90 < hi90 < hi


def test_efron_and_breslow_differ_with_ties():
    efron = cox_ph(TIMES, EVENTS, X, ties="efron")
    breslow = cox_ph(TIMES, EVENTS, X, ties="breslow")
    assert efron.coef[0] != pytest.approx(breslow.coef[0], abs=1e-6)


def test_efron_equals_breslow_without_ties():
    times = [1, 2, 3, 4, 5, 6, 7, 8]
    events = [1, 1, 1, 0, 1, 1, 0, 1]
    x = [0, 1, 0, 1, 0, 1, 1, 0]
    efron = cox_ph(times, events, x, ties="efron")
    breslow = cox_ph(times, events, x, ties="breslow")
    assert efron.coef[0] == pytest.approx(breslow.coef[0], abs=1e-10)
    assert efron.se[0] == pytest.approx(breslow.se[0], abs=1e-10)


def test_multiple_covariates():
    x1 = [0, 1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0]
    x2 = [50, 60, 55, 62, 48, 70, 65, 58, 61, 53, 67, 59]
    fit = cox_ph(TIMES, EVENTS, [[a, b] for a, b in zip(x1, x2)], names=["arm", "age"])
    assert len(fit.coef) == 2
    assert fit.names == ["arm", "age"]
    assert all(se >= 0 for se in fit.se)
    assert fit.converged


def test_default_names():
    fit = cox_ph(TIMES, EVENTS, X)
    assert fit.names == ["x1"]
    fit2 = cox_ph(TIMES, EVENTS, [[a, b] for a, b in zip(X, X)])
    assert fit2.names == ["x1", "x2"]


def test_summary_structure():
    fit = cox_ph(TIMES, EVENTS, X)
    summary = fit.summary()
    assert summary["model"] == "coxph"
    assert summary["ties"] == "efron"
    term = summary["terms"][0]
    for key in ("coef", "se", "hr", "hr_lower", "hr_upper", "z", "p_value"):
        assert key in term


def test_separation_warns():
    times = [1, 2, 3, 4, 5, 10, 10, 10, 10, 10]
    events = [1, 1, 1, 1, 1, 0, 0, 0, 0, 0]
    x = [0, 0, 0, 0, 0, 1, 1, 1, 1, 1]
    fit = cox_ph(times, events, x, max_iter=60)
    assert fit.warnings or not fit.converged
    assert abs(fit.coef[0]) > 5


def test_constant_covariate_singular_information():
    fit = cox_ph(TIMES, EVENTS, [1.0] * len(TIMES))
    assert any("singular" in w or "cannot invert" in w for w in fit.warnings)
    assert math.isnan(fit.se[0])


@pytest.mark.parametrize(
    "times,events,covariates,match",
    [
        ([1, 2], [1], [0, 1], "same length"),
        ([], [], [], "at least one"),
        ([1, 2], [0, 0], [0, 1], "at least one event"),
        ([-1, 2], [1, 1], [0, 1], "non-negative"),
        ([1, 2], [1, 2], [0, 1], "0 or 1"),
        ([1, 2], [1, 1], [], "at least one covariate"),
        ([1, 2], [1, 1], [[1], [1, 2]], "same length"),
        ([1, 2], [1, 1], [1, 1], "singular"),
    ],
)
def test_validation(times, events, covariates, match):
    if match == "singular":
        fit = cox_ph(times, events, covariates)
        assert any("singular" in w or "cannot invert" in w for w in fit.warnings)
        return
    with pytest.raises(ValueError, match=match):
        cox_ph(times, events, covariates)


def test_invalid_ties():
    with pytest.raises(ValueError, match="efron"):
        cox_ph(TIMES, EVENTS, X, ties="exact")


def test_names_length_checked():
    with pytest.raises(ValueError, match="names"):
        cox_ph(TIMES, EVENTS, [[a, b] for a, b in zip(X, X)], names=["only_one"])


def test_non_finite_covariate_rejected():
    with pytest.raises(ValueError, match="finite"):
        cox_ph(TIMES, EVENTS, [0, 1, 0, float("nan"), 0, 1, 1, 0, 1, 0, 1, 0])


def test_loglik_negative():
    fit = cox_ph(TIMES, EVENTS, X)
    assert fit.loglik < 0
    assert fit.iterations >= 1


def test_breslow_se_runs():
    fit = cox_ph(TIMES, EVENTS, X, ties="breslow")
    assert fit.converged
    assert fit.se[0] > 0
