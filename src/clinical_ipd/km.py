"""Kaplan-Meier product-limit estimator (Greenwood variance, log-log CI)."""

from __future__ import annotations

from dataclasses import dataclass
from math import exp, inf, isfinite, nan, sqrt
from typing import Sequence

Z_975 = 1.959963984540054


@dataclass
class KMResult:
    times: list[float]
    survival: list[float]
    n_risk: list[int]
    n_event: list[int]
    n_censor: list[int]
    se: list[float]
    ci_lower: list[float]
    ci_upper: list[float]
    n: int
    events: int
    median: float | None

    def survival_at(self, t: float) -> float:
        """Step-function survival probability at (and after) ``t``."""
        s = 1.0
        for ti, si in zip(self.times, self.survival):
            if ti > t:
                break
            s = si
        return s

    def at_risk_at(self, t: float) -> int:
        """Number at risk immediately before ``t`` (as in a risk table)."""
        for ti, ni in zip(self.times, self.n_risk):
            if ti >= t:
                return ni
        return 0

    def as_rows(self) -> list[dict]:
        return [
            {
                "time": self.times[i],
                "n_risk": self.n_risk[i],
                "n_event": self.n_event[i],
                "n_censor": self.n_censor[i],
                "survival": self.survival[i],
                "std_err": self.se[i],
            }
            for i in range(len(self.times))
        ]


def _median(times: Sequence[float], survival: Sequence[float]) -> float | None:
    """Replicate R survival:::survmean's median rule (ties averaged)."""
    tol = 1.4901161193847656e-08
    below = [i for i, s in enumerate(survival) if s < 0.5 + tol]
    if not below:
        return None
    first = below[0]
    if abs(survival[first] - 0.5) < tol:
        later = [i for i in below if survival[i] < survival[first]]
        if later:
            return (times[first] + times[later[0]]) / 2.0
    return times[first]


def kaplan_meier(times: Sequence[float], events: Sequence[int]) -> KMResult:
    """Fit the Kaplan-Meier estimator.

    Uses the standard product-limit estimate with Greenwood's variance and
    the log-transformed confidence interval of ``survival::survfit``
    (``conf.type = "log"``).
    """
    times = [float(t) for t in times]
    events = [int(e) for e in events]
    if len(times) != len(events):
        raise ValueError("times and events must have the same length")
    if not times:
        raise ValueError("at least one observation is required")
    if any((not isfinite(t)) or t < 0 for t in times):
        raise ValueError("follow-up times must be finite and non-negative")
    if any(e not in (0, 1) for e in events):
        raise ValueError("events must be 0 or 1")

    unique_times = sorted(set(times))
    out_t: list[float] = []
    out_s: list[float] = []
    out_n: list[int] = []
    out_d: list[int] = []
    out_c: list[int] = []
    out_se: list[float] = []
    ci_lo: list[float] = []
    ci_hi: list[float] = []
    var_acc = 0.0
    s = 1.0

    for t in unique_times:
        n_risk = sum(1 for x in times if x >= t)
        d = sum(1 for x, e in zip(times, events) if x == t and e == 1)
        c = sum(1 for x, e in zip(times, events) if x == t and e == 0)
        if d:
            s *= 1.0 - d / n_risk
            if n_risk > d:
                var_acc += d / (n_risk * (n_risk - d))
            else:
                var_acc = inf
        se_t = nan if (var_acc == inf or s == 0.0) else s * sqrt(var_acc)

        if s <= 0.0 or s >= 1.0 or se_t != se_t:
            lo = hi = s
        else:
            factor = Z_975 * se_t / s
            lo = max(0.0, s * exp(-factor))
            hi = min(1.0, s * exp(factor))

        out_t.append(t)
        out_s.append(s)
        out_n.append(n_risk)
        out_d.append(d)
        out_c.append(c)
        out_se.append(se_t)
        ci_lo.append(lo)
        ci_hi.append(hi)

    return KMResult(
        times=out_t,
        survival=out_s,
        n_risk=out_n,
        n_event=out_d,
        n_censor=out_c,
        se=out_se,
        ci_lower=ci_lo,
        ci_upper=ci_hi,
        n=len(times),
        events=sum(events),
        median=_median(out_t, out_s),
    )


def km_from_ipd(ipd) -> KMResult:
    return kaplan_meier(ipd.time, ipd.event)


def survival_at(curve, t: float) -> float:
    """Evaluate a step curve (KMResult or list of (time, survival))."""
    if isinstance(curve, KMResult):
        return curve.survival_at(t)
    s = 1.0
    for ti, si in curve:
        if ti > t:
            break
        s = si
    return s
