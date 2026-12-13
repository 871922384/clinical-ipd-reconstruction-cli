"""Core data types shared across the package."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite
from typing import Iterable, Sequence


@dataclass
class IPD:
    """Individual patient data in long (one row per patient) form.

    ``time`` is the follow-up time, ``event`` is 1 for an observed event and
    0 for a right-censored observation. ``group`` is an optional parallel
    list of group labels.
    """

    time: list[float]
    event: list[int]
    group: list = field(default_factory=list)

    def __post_init__(self) -> None:
        self.time = [float(t) for t in self.time]
        self.event = [int(e) for e in self.event]
        n = len(self.time)
        if len(self.event) != n:
            raise ValueError("time and event must have the same length")
        if self.group and len(self.group) != n:
            raise ValueError("group must be empty or match the length of time")
        if n == 0:
            raise ValueError("IPD must contain at least one patient")
        for t in self.time:
            if not isfinite(t) or t < 0:
                raise ValueError(f"invalid follow-up time: {t!r}")
        for e in self.event:
            if e not in (0, 1):
                raise ValueError("event must be 0 or 1")

    def __len__(self) -> int:
        return len(self.time)

    @property
    def n(self) -> int:
        return len(self.time)

    @property
    def events(self) -> int:
        return sum(self.event)

    def subset(self, indices: Iterable[int]) -> "IPD":
        idx = list(indices)
        return IPD(
            [self.time[i] for i in idx],
            [self.event[i] for i in idx],
            [self.group[i] for i in idx] if self.group else [],
        )

    def groups(self) -> dict:
        """Return an ordered mapping label -> IPD subset (labels sorted)."""
        if not self.group:
            raise ValueError("IPD has no group column")
        labels = sorted(set(self.group), key=str)
        return {g: self.subset(i for i, x in enumerate(self.group) if x == g) for g in labels}

    def rows(self) -> list[dict]:
        out = []
        for i in range(len(self.time)):
            row = {"time": self.time[i], "event": self.event[i]}
            if self.group:
                row["group"] = self.group[i]
            out.append(row)
        return out

    def sort(self) -> "IPD":
        idx = sorted(range(len(self.time)), key=lambda i: (self.time[i], -self.event[i]))
        return self.subset(idx)


@dataclass
class ReconstructionResult:
    """Output of :func:`clinical_ipd.reconstruct.guyot_reconstruct`."""

    ipd: IPD
    curve: list[tuple[float, float]]
    risk_times: list[float]
    risk_counts: list[float]
    events_by_interval: list[int]
    censored_by_interval: list[int]
    at_risk_hat: list[float]
    total_events: int
    total_patients: float
    precision: dict
    warnings: list[str] = field(default_factory=list)

    @property
    def max_abs_error(self) -> float:
        return float(self.precision["max_abs_error"])

    def summary(self) -> dict:
        return {
            "n_patients": self.ipd.n,
            "n_events": self.ipd.events,
            "n_censored": self.ipd.n - self.ipd.events,
            "n_intervals": len(self.risk_times),
            "total_events_target": self.total_events,
            "precision": dict(self.precision),
            "warnings": list(self.warnings),
        }
