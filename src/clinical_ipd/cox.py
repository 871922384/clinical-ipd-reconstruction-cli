"""Cox proportional hazards regression (Newton-Raphson, Efron ties)."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import exp, isfinite, log, sqrt
from typing import Sequence

from ._distributions import norm_sf
from ._linalg import dot, inverse, mat_vec, zeros

Z_975 = 1.959963984540054


@dataclass
class CoxResult:
    names: list[str]
    coef: list[float]
    se: list[float]
    loglik: float
    n: int
    events: int
    iterations: int
    converged: bool
    ties: str = "efron"
    warnings: list[str] = field(default_factory=list)

    @property
    def hr(self) -> list[float]:
        return [exp(b) for b in self.coef]

    @property
    def z(self) -> list[float]:
        return [b / s if s > 0 else float("nan") for b, s in zip(self.coef, self.se)]

    @property
    def p_values(self) -> list[float]:
        return [2.0 * norm_sf(abs(z)) for z in self.z]

    def ci(self, level: float = 0.95) -> list[tuple[float, float]]:
        zq = 1.959963984540054 if level == 0.95 else _z_for(level)
        out = []
        for b, s in zip(self.coef, self.se):
            out.append((exp(b - zq * s), exp(b + zq * s)))
        return out

    def summary(self) -> dict:
        ci = self.ci()
        return {
            "model": "coxph",
            "ties": self.ties,
            "n": self.n,
            "events": self.events,
            "loglik": self.loglik,
            "iterations": self.iterations,
            "converged": self.converged,
            "terms": [
                {
                    "name": name,
                    "coef": self.coef[i],
                    "se": self.se[i],
                    "hr": self.hr[i],
                    "hr_lower": ci[i][0],
                    "hr_upper": ci[i][1],
                    "z": self.z[i],
                    "p_value": self.p_values[i],
                }
                for i, name in enumerate(self.names)
            ],
            "warnings": list(self.warnings),
        }


def _z_for(level: float) -> float:
    # Bisection on the normal survival function; only used for non-95% CIs.
    target = (1.0 - level) / 2.0
    lo, hi = 0.0, 10.0
    for _ in range(100):
        mid = (lo + hi) / 2.0
        if norm_sf(mid) > target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def _as_design(covariates, n: int) -> list[list[float]]:
    if not covariates:
        raise ValueError("at least one covariate is required")
    first = covariates[0]
    if isinstance(first, (int, float)):
        rows = [[float(x)] for x in covariates]
    else:
        rows = [[float(x) for x in row] for row in covariates]
    if len(rows) != n:
        raise ValueError("covariates and times must have the same length")
    p = len(rows[0])
    if p == 0:
        raise ValueError("covariate matrix must have at least one column")
    if any(len(r) != p for r in rows):
        raise ValueError("covariate rows must all have the same length")
    if any(not isfinite(x) for r in rows for x in r):
        raise ValueError("covariates must be finite")
    return rows


def cox_ph(
    times: Sequence[float],
    events: Sequence[int],
    covariates,
    names: Sequence[str] | None = None,
    ties: str = "efron",
    max_iter: int = 100,
    tol: float = 1e-11,
) -> CoxResult:
    """Fit a Cox proportional hazards model by maximum partial likelihood.

    ``covariates`` may be a flat sequence (one covariate) or a sequence of
    rows. Ties are handled with Efron's approximation (R's default).
    """
    times = [float(t) for t in times]
    events = [int(e) for e in events]
    n = len(times)
    if len(events) != n:
        raise ValueError("times and events must have the same length")
    if n == 0:
        raise ValueError("at least one observation is required")
    if any(not isfinite(t) or t < 0 for t in times):
        raise ValueError("follow-up times must be finite and non-negative")
    if any(e not in (0, 1) for e in events):
        raise ValueError("events must be 0 or 1")
    if sum(events) == 0:
        raise ValueError("the model requires at least one event")
    if ties not in ("efron", "breslow"):
        raise ValueError("ties must be 'efron' or 'breslow'")

    x = _as_design(covariates, n)
    p = len(x[0])
    if names is None:
        names = ["x1"] if p == 1 else [f"x{i + 1}" for i in range(p)]
    if len(names) != p:
        raise ValueError("names must match the number of covariates")

    # Group indices by event time, and keep all unique times for risk sets.
    event_times = sorted({t for t, e in zip(times, events) if e == 1})
    risk_sets: list[list[int]] = []
    death_sets: list[list[int]] = []
    for t in event_times:
        risk_sets.append([i for i in range(n) if times[i] >= t])
        death_sets.append([i for i in range(n) if times[i] == t and events[i] == 1])

    def loglik(beta: list[float]) -> float:
        eta = [dot(xi, beta) for xi in x]
        ll = sum(eta[i] for i in range(n) if events[i] == 1)
        for t_idx, risk in enumerate(risk_sets):
            d = len(death_sets[t_idx])
            e_risk = [exp(eta[i]) for i in risk]
            e_death = [exp(eta[i]) for i in death_sets[t_idx]]
            s0 = sum(e_risk)
            d0 = sum(e_death)
            if ties == "efron":
                for l in range(d):
                    denom = s0 - (l / d) * d0
                    if denom <= 0:
                        return -float("inf")
                    ll -= log(denom)
            else:
                ll -= d * log(s0)
        return ll

    def derivatives(beta: list[float]):
        eta = [dot(xi, beta) for xi in x]
        grad = [0.0] * p
        hess = zeros(p)
        for i in range(n):
            if events[i] == 1:
                for j in range(p):
                    grad[j] += x[i][j]
        for t_idx, risk in enumerate(risk_sets):
            d = len(death_sets[t_idx])
            e_risk = [exp(eta[i]) for i in risk]
            e_death = [exp(eta[i]) for i in death_sets[t_idx]]
            s0 = sum(e_risk)
            s1 = [sum(e * x[i][j] for e, i in zip(e_risk, risk)) for j in range(p)]
            s2 = zeros(p)
            for e, i in zip(e_risk, risk):
                for a in range(p):
                    for b in range(p):
                        s2[a][b] += e * x[i][a] * x[i][b]
            d0 = sum(e_death)
            d1 = [sum(e * x[i][j] for e, i in zip(e_death, death_sets[t_idx])) for j in range(p)]
            d2 = zeros(p)
            for e, i in zip(e_death, death_sets[t_idx]):
                for a in range(p):
                    for b in range(p):
                        d2[a][b] += e * x[i][a] * x[i][b]
            if ties == "efron":
                fracs = [l / d for l in range(d)]
            else:
                fracs = [0.0] * d
            for frac in fracs:
                denom = s0 - frac * d0
                if denom <= 0:
                    denom = 1e-300
                num1 = [s1[j] - frac * d1[j] for j in range(p)]
                num2 = [[s2[a][b] - frac * d2[a][b] for b in range(p)] for a in range(p)]
                m = [v / denom for v in num1]
                for j in range(p):
                    grad[j] -= m[j]
                for a in range(p):
                    for b in range(p):
                        hess[a][b] -= num2[a][b] / denom - m[a] * m[b]
        return grad, hess

    beta = [0.0] * p
    current = loglik(beta)
    iterations = 0
    converged = False
    warnings: list[str] = []
    for iterations in range(1, max_iter + 1):
        grad, hess = derivatives(beta)
        try:
            delta = mat_vec(inverse([[-hess[a][b] for b in range(p)] for a in range(p)]), grad)
        except ValueError:
            warnings.append("information matrix is singular")
            break
        if max(abs(d) for d in delta) < tol:
            converged = True
            break
        step = 1.0
        improved = False
        while step > 1e-10:
            candidate = [b + step * d for b, d in zip(beta, delta)]
            value = loglik(candidate)
            if value >= current - 1e-10 * (1.0 + abs(current)):
                beta = candidate
                current = value
                improved = True
                break
            step /= 2.0
        if not improved:
            warnings.append("step halving failed to improve the partial likelihood")
            break
        if max(abs(d) for d in delta) * step < tol:
            converged = True
            break
    else:
        warnings.append("maximum number of iterations reached")

    grad, hess = derivatives(beta)
    info = [[-hess[a][b] for b in range(p)] for a in range(p)]
    try:
        cov = inverse(info)
        se = [sqrt(max(cov[j][j], 0.0)) for j in range(p)]
    except ValueError:
        warnings.append("cannot invert the information matrix; standard errors unavailable")
        se = [float("nan")] * p

    if any(not isfinite(b) or abs(b) > 25 for b in beta):
        warnings.append("coefficient estimate is extreme; the data may be separated")

    return CoxResult(
        names=list(names),
        coef=beta,
        se=se,
        loglik=current,
        n=n,
        events=sum(events),
        iterations=iterations,
        converged=converged,
        ties=ties,
        warnings=warnings,
    )
