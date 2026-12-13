"""Restricted mean survival time (RMST) with Greenwood-type variance."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite, sqrt
from typing import Sequence

from ._distributions import norm_sf
from .km import kaplan_meier

Z_975 = 1.959963984540054


@dataclass
class RMSTResult:
    tau: float
    rmst: float
    se: float
    n: int
    events: int

    @property
    def ci(self) -> tuple[float, float]:
        return (self.rmst - Z_975 * self.se, self.rmst + Z_975 * self.se)


@dataclass
class RMSTDiffResult:
    tau: float
    rmst1: RMSTResult
    rmst2: RMSTResult
    diff: float
    se: float

    @property
    def ci(self) -> tuple[float, float]:
        return (self.diff - Z_975 * self.se, self.diff + Z_975 * self.se)

    @property
    def z(self) -> float:
        return self.diff / self.se if self.se > 0 else float("nan")

    @property
    def pvalue(self) -> float:
        z = self.z
        if z != z:
            return float("nan")
        return 2.0 * norm_sf(abs(z))

    def summary(self, label1="group 1", label2="group 2") -> dict:
        return {
            "tau": self.tau,
            "rmst": {str(label1): self.rmst1.rmst, str(label2): self.rmst2.rmst},
            "se": {str(label1): self.rmst1.se, str(label2): self.rmst2.se},
            "difference": self.diff,
            "se_difference": self.se,
            "ci_lower": self.ci[0],
            "ci_upper": self.ci[1],
            "z": self.z,
            "p_value": self.pvalue,
        }


def rmst_from_km(km, tau: float) -> RMSTResult:
    """RMST of a fitted KM curve, replicating ``survfit(rmean=tau)``.

    The integral is taken from 0 to ``tau``; if ``tau`` exceeds the largest
    observed time it is truncated there (as R does, with a warning).
    """
    if not isfinite(tau) or tau <= 0:
        raise ValueError("tau must be a positive finite number")
    tau_eff = tau

    times = [t for t in km.times if t <= tau_eff]
    surv = [km.survival[i] for i, t in enumerate(km.times) if t <= tau_eff]
    h = []
    for i, t in enumerate(km.times):
        if t > tau_eff:
            continue
        n = km.n_risk[i]
        d = km.n_event[i]
        h.append(0.0 if (d == 0 or n == d) else d / (n * (n - d)))

    # Segments: [0, t1) with S=1, [t1, t2) with S1, ..., [tk, tau] with Sk.
    rectangles: list[float] = []
    prev_t, prev_s = 0.0, 1.0
    for ti, si in zip(times, surv):
        rectangles.append((ti - prev_t) * prev_s)
        prev_t, prev_s = ti, si
    rectangles.append((tau_eff - prev_t) * prev_s)

    mean = sum(rectangles)
    # Area from each event time to tau, then Var = sum h_j * area_j^2.
    var = 0.0
    running = 0.0
    for j in range(len(times) - 1, -1, -1):
        running += (times[j + 1] - times[j]) * surv[j] if j + 1 < len(times) else (tau_eff - times[j]) * surv[j]
        var += h[j] * running * running

    return RMSTResult(
        tau=tau_eff,
        rmst=mean,
        se=sqrt(max(var, 0.0)),
        n=km.n,
        events=km.events,
    )


def rmst(times: Sequence[float], events: Sequence[int], tau: float) -> RMSTResult:
    return rmst_from_km(kaplan_meier(times, events), tau)


def rmst_diff(
    times: Sequence[float],
    events: Sequence[int],
    groups: Sequence,
    tau: float,
    labels: Sequence | None = None,
) -> RMSTDiffResult:
    """Difference in RMST between exactly two groups (first minus second)."""
    times = [float(t) for t in times]
    events = [int(e) for e in events]
    groups = list(groups)
    if len(times) != len(events) or len(times) != len(groups):
        raise ValueError("times, events and groups must have the same length")
    uniq = sorted(set(groups))
    if len(uniq) != 2:
        raise ValueError("rmst_diff requires exactly two groups")
    if labels is not None:
        if len(labels) != 2:
            raise ValueError("labels must contain two values")
        g1, g2 = labels
    else:
        g1, g2 = uniq
    idx1 = [i for i, g in enumerate(groups) if g == g1]
    idx2 = [i for i, g in enumerate(groups) if g == g2]
    if not idx1 or not idx2:
        raise ValueError("both groups must be non-empty")
    r1 = rmst([times[i] for i in idx1], [events[i] for i in idx1], tau)
    r2 = rmst([times[i] for i in idx2], [events[i] for i in idx2], tau)
    return RMSTDiffResult(
        tau=tau,
        rmst1=r1,
        rmst2=r2,
        diff=r1.rmst - r2.rmst,
        se=sqrt(r1.se ** 2 + r2.se ** 2),
    )
