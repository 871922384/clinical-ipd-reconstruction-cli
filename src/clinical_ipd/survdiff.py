"""Log-rank family tests (log-rank, Wilcoxon/Peto-Peto, Tarone-Ware)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from ._distributions import chi2_sf
from ._linalg import inverse


@dataclass
class SurvDiffResult:
    labels: list
    observed: dict
    expected: dict
    var: list[list[float]]
    chisq: float
    pvalue: float
    df: int
    rho: float
    n: dict

    def summary(self) -> dict:
        return {
            "test": _test_name(self.rho),
            "rho": self.rho,
            "chisq": self.chisq,
            "p_value": self.pvalue,
            "df": self.df,
            "observed": {str(k): v for k, v in self.observed.items()},
            "expected": {str(k): v for k, v in self.expected.items()},
            "n": {str(k): v for k, v in self.n.items()},
        }

    def as_rows(self) -> list[dict]:
        return [
            {
                "group": g,
                "n": self.n[g],
                "observed": self.observed[g],
                "expected": self.expected[g],
            }
            for g in self.labels
        ]


def _test_name(rho: float) -> str:
    if abs(rho) < 1e-12:
        return "log-rank"
    if abs(rho - 0.5) < 1e-12:
        return "tarone-ware"
    if abs(rho - 1.0) < 1e-12:
        return "wilcoxon"
    return f"weighted log-rank (rho={rho:g})"


def _sorted_labels(groups: Sequence) -> list:
    try:
        return sorted(set(groups))
    except TypeError:
        return sorted(set(groups), key=str)


def survdiff(
    times: Sequence[float],
    events: Sequence[int],
    groups: Sequence,
    rho: float = 0.0,
) -> SurvDiffResult:
    """Weighted log-rank test, matching ``survival::survdiff``.

    ``rho=0`` is the log-rank test, ``rho=0.5`` is Tarone-Ware and
    ``rho=1`` is the Wilcoxon (Peto-Peto) test. The weight at an event time
    ``t`` is the pooled Kaplan-Meier survival just before ``t``, raised to
    ``rho``.
    """
    times = [float(t) for t in times]
    events = [int(e) for e in events]
    groups = list(groups)
    n = len(times)
    if len(events) != n or len(groups) != n:
        raise ValueError("times, events and groups must have the same length")
    if n == 0:
        raise ValueError("at least one observation is required")
    if any(e not in (0, 1) for e in events):
        raise ValueError("events must be 0 or 1")
    labels = _sorted_labels(groups)
    k = len(labels)
    if k < 2:
        raise ValueError("at least two groups are required")

    idx = {g: i for i, g in enumerate(labels)}
    code = [idx[g] for g in groups]
    event_times = sorted({t for t, e in zip(times, events) if e == 1})
    obs = [0.0] * k
    exp = [0.0] * k
    var = [[0.0] * k for _ in range(k)]
    s_pool = 1.0

    for t in event_times:
        n_risk = [0] * k
        d = [0] * k
        for ti, ei, gi in zip(times, events, code):
            if ti >= t:
                n_risk[gi] += 1
            if ti == t and ei == 1:
                d[gi] += 1
        n_tot = sum(n_risk)
        d_tot = sum(d)
        if d_tot == 0 or n_tot == 0:
            continue
        w = 1.0 if rho == 0 else s_pool ** rho
        for j in range(k):
            obs[j] += w * d[j]
            exp[j] += w * d_tot * n_risk[j] / n_tot
        if n_tot > 1:
            factor = w * w * d_tot * (n_tot - d_tot) / (n_tot - 1)
            for j in range(k):
                for m in range(k):
                    delta = 1.0 if j == m else 0.0
                    var[j][m] += factor * (n_risk[j] / n_tot) * (
                        delta - n_risk[m] / n_tot
                    )
        s_pool *= 1.0 - d_tot / n_tot

    # Drop groups with zero expected events, then the first remaining group,
    # exactly as survdiff does.
    keep = [j for j in range(k) if exp[j] > 0]
    if len(keep) < 2:
        chisq = 0.0
        df = 0
        p = 1.0
    else:
        use = keep[1:]
        diff = [obs[j] - exp[j] for j in use]
        sub = [[var[j][m] for m in use] for j in use]
        try:
            inv = inverse(sub)
        except ValueError:
            chisq = 0.0
            df = 0
            p = 1.0
        else:
            chisq = sum(diff[i] * sum(inv[i][j] * diff[j] for j in range(len(use))) for i in range(len(use)))
            df = len(keep) - 1
            p = chi2_sf(chisq, df)

    return SurvDiffResult(
        labels=labels,
        observed={g: obs[i] for i, g in enumerate(labels)},
        expected={g: exp[i] for i, g in enumerate(labels)},
        var=var,
        chisq=chisq,
        pvalue=p,
        df=df,
        rho=rho,
        n={g: sum(1 for x in groups if x == g) for g in labels},
    )


def logrank_test(times, events, groups) -> SurvDiffResult:
    return survdiff(times, events, groups, rho=0.0)


def wilcoxon_test(times, events, groups) -> SurvDiffResult:
    return survdiff(times, events, groups, rho=1.0)


def tarone_ware_test(times, events, groups) -> SurvDiffResult:
    return survdiff(times, events, groups, rho=0.5)
