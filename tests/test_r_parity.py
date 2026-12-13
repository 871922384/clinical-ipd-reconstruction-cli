"""Cross-verification against R 4.6.1 / survival (tolerance 1e-6)."""

from __future__ import annotations

import math

import pytest

from clinical_ipd.cox import cox_ph
from clinical_ipd.datasets import demo_trial
from clinical_ipd.km import kaplan_meier
from clinical_ipd.models import IPD
from clinical_ipd.reconstruct import guyot_reconstruct
from clinical_ipd.rmst import rmst
from clinical_ipd.survdiff import survdiff

from conftest import R_READY, r_ipd_csv, run_r_verify

pytestmark = pytest.mark.skipif(not R_READY, reason="R with the survival package is required")

TOL = 1e-6


def _close(actual, expected, label):
    if expected is None:
        assert actual is None or (isinstance(actual, float) and math.isnan(actual)), label
        return
    if isinstance(actual, float) and math.isnan(actual):
        pytest.fail(f"{label}: Python produced NaN where R produced {expected}")
    assert actual == pytest.approx(expected, abs=TOL, rel=0), f"{label}: {actual} vs {expected}"


def _combined(arms):
    times, events, groups = [], [], []
    for name, ipd in arms.items():
        times.extend(ipd.time)
        events.extend(ipd.event)
        groups.extend([name] * ipd.n)
    return IPD(times, events, groups)


def _reconstructed_trial():
    trial = demo_trial()
    arms = {}
    for name in ("control", "treatment"):
        result = guyot_reconstruct(trial["curves"][name], trial["risk_tables"][name])
        arms[name] = result.ipd
    return _combined(arms)


def _tied_dataset():
    times = [1, 1, 2, 3, 4, 4, 5, 6, 7, 8, 1, 2, 2, 3, 3, 4, 5, 5, 6, 8]
    events = [1, 1, 1, 0, 1, 1, 0, 1, 0, 1, 1, 0, 1, 1, 0, 1, 0, 1, 1, 0]
    groups = ["A"] * 10 + ["B"] * 10
    return IPD(times, events, groups)


CASES = {
    "observed": (None, 36.0),
    "reconstructed": (None, 36.0),
    "ties": (_tied_dataset(), 8.0),
}


@pytest.fixture(scope="module", params=list(CASES))
def r_case(request, tmp_path_factory):
    ipd, tau = CASES[request.param]
    if ipd is None:
        ipd = _reconstructed_trial() if request.param == "reconstructed" else _combined(demo_trial()["arms"])
    folder = tmp_path_factory.mktemp(f"r_{request.param}")
    csv_path = r_ipd_csv(folder, ipd)
    out_path = folder / "r.json"
    data = run_r_verify(str(csv_path), tau, str(out_path))
    return request.param, ipd, tau, data


def test_r_version_is_4_6_1(r_case):
    _, _, _, data = r_case
    if not data["r_version"].startswith("R version 4.6"):
        pytest.skip(f"local R is {data['r_version']}, parity target is 4.6.1")
    assert data["r_version"].startswith("R version 4.6.1")


def test_r_km_survival(r_case):
    name, ipd, _, data = r_case
    labels = sorted(set(ipd.group))
    for g in labels:
        sub = ipd.subset(i for i, x in enumerate(ipd.group) if x == g)
        km = kaplan_meier(sub.time, sub.event)
        block = data["km"][str(g)]
        for t, s in zip(block["times"], block["surv"]):
            _close(km.survival_at(t), s, f"{name}/{g}/S({t})")


def test_r_km_std_err(r_case):
    name, ipd, _, data = r_case
    labels = sorted(set(ipd.group))
    for g in labels:
        sub = ipd.subset(i for i, x in enumerate(ipd.group) if x == g)
        km = kaplan_meier(sub.time, sub.event)
        block = data["km"][str(g)]
        for t, se in zip(block["times"], block["se"]):
            actual = 0.0
            for ti, si in zip(km.times, km.se):
                if ti > t:
                    break
                actual = si
            if se is None:
                assert actual != actual
            else:
                _close(actual, se, f"{name}/{g}/se({t})")


def test_r_logrank(r_case):
    name, ipd, _, data = r_case
    for key, rho in (("0", 0.0), ("0.5", 0.5), ("1", 1.0)):
        res = survdiff(ipd.time, ipd.event, ipd.group, rho=rho)
        block = data["logrank"][key]
        _close(res.chisq, block["chisq"], f"{name}/rho={rho}/chisq")
        _close(res.pvalue, block["pvalue"], f"{name}/rho={rho}/p")
        labels = res.labels
        for i, g in enumerate(labels):
            _close(res.observed[g], block["observed"][i], f"{name}/rho={rho}/obs/{g}")
            _close(res.expected[g], block["expected"][i], f"{name}/rho={rho}/exp/{g}")


def test_r_cox(r_case):
    name, ipd, _, data = r_case
    labels = sorted(set(ipd.group))
    design = [[1.0 if g == labels[1] else 0.0] for g in ipd.group]
    fit = cox_ph(ipd.time, ipd.event, design, names=[f"{labels[1]} vs {labels[0]}"])
    _close(fit.coef[0], data["cox"]["coef"][0], f"{name}/cox/coef")
    _close(fit.se[0], data["cox"]["se"][0], f"{name}/cox/se")
    _close(fit.hr[0], data["cox"]["hr"][0], f"{name}/cox/hr")


def test_r_rmst(r_case):
    name, ipd, tau, data = r_case
    labels = sorted(set(ipd.group))
    for i, g in enumerate(labels):
        sub = ipd.subset(j for j, x in enumerate(ipd.group) if x == g)
        res = rmst(sub.time, sub.event, tau)
        _close(res.rmst, data["rmst"]["rmean"][i], f"{name}/{g}/rmst")
        _close(res.se, data["rmst"]["se"][i], f"{name}/{g}/rmst_se")


def test_r_max_difference_below_tolerance(r_case):
    name, ipd, tau, data = r_case
    labels = sorted(set(ipd.group))
    max_diff = 0.0
    for g in labels:
        sub = ipd.subset(i for i, x in enumerate(ipd.group) if x == g)
        km = kaplan_meier(sub.time, sub.event)
        block = data["km"][str(g)]
        for t, s in zip(block["times"], block["surv"]):
            max_diff = max(max_diff, abs(km.survival_at(t) - s))
    for key, rho in (("0", 0.0), ("0.5", 0.5), ("1", 1.0)):
        res = survdiff(ipd.time, ipd.event, ipd.group, rho=rho)
        max_diff = max(max_diff, abs(res.chisq - data["logrank"][key]["chisq"]))
    design = [[1.0 if g == labels[1] else 0.0] for g in ipd.group]
    fit = cox_ph(ipd.time, ipd.event, design)
    max_diff = max(max_diff, abs(fit.coef[0] - data["cox"]["coef"][0]))
    for i, g in enumerate(labels):
        sub = ipd.subset(j for j, x in enumerate(ipd.group) if x == g)
        max_diff = max(max_diff, abs(rmst(sub.time, sub.event, tau).rmst - data["rmst"]["rmean"][i]))
    assert max_diff <= TOL, f"{name}: max difference {max_diff:.3e}"
