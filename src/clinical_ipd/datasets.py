"""Deterministic synthetic two-arm trial used by the demo and tests."""

from __future__ import annotations

import random

from .km import kaplan_meier
from .models import IPD

HORIZON = 36.0
GRID = [float(t) for t in range(0, 37)]
RISK_GRID = [0.0, 6.0, 12.0, 18.0, 24.0, 30.0, 36.0]


def _arm(rng: random.Random, n: int, rate: float) -> IPD:
    times, events = [], []
    for _ in range(n):
        event_time = max(rng.expovariate(rate), 0.1)
        loss = max(rng.uniform(4.0, HORIZON), 0.1)
        if event_time <= min(loss, HORIZON):
            times.append(round(event_time, 1))
            events.append(1)
        else:
            times.append(round(min(loss, HORIZON), 1))
            events.append(0)
    return IPD(times, events)


def demo_trial(seed: int = 2718, n_per_arm: int = 120) -> dict:
    """Return a dict with the two IPD arms and their digitized curves."""
    rng = random.Random(seed)
    arms = {
        "control": _arm(rng, n_per_arm, rate=1.0 / 14.0),
        "treatment": _arm(rng, n_per_arm, rate=1.0 / 22.0),
    }
    curves, risk_tables = {}, {}
    for name, ipd in arms.items():
        km = kaplan_meier(ipd.time, ipd.event)
        curves[name] = [(t, km.survival_at(t)) for t in GRID]
        risk_tables[name] = [
            (t, sum(1 for x in ipd.time if x >= t)) for t in RISK_GRID
        ]
    return {"arms": arms, "curves": curves, "risk_tables": risk_tables, "grid": list(GRID)}


def demo_curve(group: str = "control") -> list[tuple[float, float]]:
    return demo_trial()["curves"][group]


def demo_risk_table(group: str = "control") -> list[tuple[float, float]]:
    return demo_trial()["risk_tables"][group]


def demo_ipd(group: str = "control") -> IPD:
    return demo_trial()["arms"][group]
