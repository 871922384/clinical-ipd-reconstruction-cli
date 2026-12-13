"""Guyot et al. (2012) iterative Kaplan-Meier to IPD reconstruction."""

from __future__ import annotations

from math import isfinite, sqrt
from typing import Sequence

from .km import kaplan_meier, survival_at
from .models import IPD, ReconstructionResult


def _prepare_curve(curve: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    pts = []
    for pair in curve:
        if len(pair) != 2:
            raise ValueError("each curve point must be (time, survival)")
        t, s = float(pair[0]), float(pair[1])
        if not isfinite(t) or not isfinite(s):
            raise ValueError("curve coordinates must be finite")
        if t < 0:
            raise ValueError("curve times must be non-negative")
        if s < 0 or s > 1:
            raise ValueError("survival probabilities must lie in [0, 1]")
        pts.append((t, s))
    if len(pts) < 2:
        raise ValueError("at least two curve points are required")
    pts.sort(key=lambda p: p[0])

    # Collapse duplicate times (keep the lowest survival at that time).
    collapsed: list[tuple[float, float]] = []
    for t, s in pts:
        if collapsed and t == collapsed[-1][0]:
            collapsed[-1] = (t, min(collapsed[-1][1], s))
        else:
            collapsed.append((t, s))

    # KM curves are non-increasing; enforce it to absorb digitizing noise.
    monotone: list[tuple[float, float]] = []
    running = 1.0
    for t, s in collapsed:
        running = min(running, s)
        monotone.append((t, running))

    if monotone[0][0] == 0.0:
        monotone[0] = (0.0, 1.0)
    else:
        monotone.insert(0, (0.0, 1.0))
    if len(monotone) < 2:
        raise ValueError("curve must span a positive follow-up time")
    return monotone


def _prepare_risk(
    risk_table: Sequence[tuple[float, float]] | None,
    total_patients: float | None,
    curve: list[tuple[float, float]],
) -> tuple[list[float], list[float], int]:
    if risk_table is None:
        if total_patients is None:
            raise ValueError("provide a risk table or total_patients")
        total = float(total_patients)
        if total <= 0 or not isfinite(total):
            raise ValueError("total_patients must be positive and finite")
        return [0.0], [total], 0

    rows = []
    for pair in risk_table:
        if len(pair) != 2:
            raise ValueError("each risk-table row must be (time, n_at_risk)")
        t, n = float(pair[0]), float(pair[1])
        if not isfinite(t) or not isfinite(n):
            raise ValueError("risk-table values must be finite")
        if t < 0 or n < 0:
            raise ValueError("risk-table times and counts must be non-negative")
        rows.append((t, n))
    if not rows:
        raise ValueError("risk table must not be empty")
    rows.sort(key=lambda r: r[0])
    for (t0, _), (t1, _) in zip(rows, rows[1:]):
        if t1 <= t0:
            raise ValueError("risk-table times must be strictly increasing")
    times = [r[0] for r in rows]
    counts = [r[1] for r in rows]
    if times[0] != 0.0:
        raise ValueError("the risk table must start at time 0")
    if counts[0] <= 0:
        raise ValueError("the number at risk at time 0 must be positive")
    for a, b in zip(counts, counts[1:]):
        if b > a:
            raise ValueError("numbers at risk must be non-increasing")
    return times, counts, 0


def _insert_boundaries(
    curve: list[tuple[float, float]], risk_times: list[float]
) -> list[tuple[float, float]]:
    pts = list(curve)
    existing = {t for t, _ in pts}
    for t in risk_times:
        if t > pts[-1][0]:
            pts.append((t, pts[-1][1]))
            existing.add(t)
        elif t not in existing:
            s = survival_at(pts, t)
            pts.append((t, s))
            existing.add(t)
    pts.sort(key=lambda p: p[0])
    # Safety: re-enforce monotonicity after inserting step values.
    out = []
    running = 1.0
    for t, s in pts:
        running = min(running, s)
        out.append((t, running))
    return out


def _interval_bounds(times: list[float], risk_times: list[float]) -> list[tuple[int, int]]:
    bounds = []
    for i, start in enumerate(risk_times):
        end = risk_times[i + 1] if i + 1 < len(risk_times) else float("inf")
        lo = next((k for k, t in enumerate(times) if t >= start), None)
        if lo is None:
            lo = len(times) - 1
        hi = lo - 1
        for k in range(lo, len(times)):
            if times[k] < end:
                hi = k
            else:
                break
        if hi < lo:
            hi = lo
        bounds.append((lo, hi))
    return bounds


def _spread_censored(ncen: int, times: list[float], lo: int, hi: int) -> list[int]:
    counts = [0] * (hi - lo + 1)
    if ncen <= 0:
        return counts
    if hi <= lo:
        counts[-1] = ncen
        return counts
    start, end = times[lo], times[hi]
    for j in range(1, ncen + 1):
        c = start + j * (end - start) / (ncen + 1)
        m = lo
        for k in range(lo, hi + 1):
            m = k
            if k == hi or c < times[k + 1]:
                break
        counts[m - lo] += 1
    return counts


def guyot_reconstruct(
    curve: Sequence[tuple[float, float]],
    risk_table: Sequence[tuple[float, float]] | None = None,
    total_events: int | None = None,
    total_patients: float | None = None,
) -> ReconstructionResult:
    """Reconstruct IPD from a digitized KM curve (Guyot et al., 2012).

    Parameters
    ----------
    curve:
        Digitized ``(time, survival)`` coordinates of the published KM curve.
    risk_table:
        ``(time, n_at_risk)`` pairs read from the numbers-at-risk table. The
        first time must be 0. When omitted, ``total_patients`` is required and
        a single interval is assumed.
    total_events:
        Optional constraint on the total number of events.
    total_patients:
        Initial sample size, used only when no risk table is supplied.
    """
    pts = _prepare_curve(curve)
    original_curve = list(pts)
    risk_times, risk_counts, endpts = _prepare_risk(risk_table, total_patients, pts)
    if total_events is not None:
        total_events = int(total_events)
        if total_events < 0:
            raise ValueError("total_events must be non-negative")

    pts = _insert_boundaries(pts, risk_times)
    times = [p[0] for p in pts]
    surv_in = [p[1] for p in pts]
    bounds = _interval_bounds(times, risk_times)
    m = len(pts)
    k_int = len(risk_times)
    warnings: list[str] = []

    nhat = [0.0] * (m + 1)
    d = [0] * m
    cen = [0] * m
    km_hat = [1.0] * m
    last_event_idx = 0
    ncensor = [0] * k_int
    n_at_risk_hat = [0.0] * k_int

    def simulate(lo: int, hi: int, nc: int, las_start: int) -> tuple[float, int]:
        """Fill d/cen for one interval; return (at-risk after hi, last event index)."""
        counts = _spread_censored(nc, times, lo, hi)
        for offset, k in enumerate(range(lo, hi + 1)):
            cen[k] = counts[offset]
        las = las_start
        for k in range(lo, hi + 1):
            if k == 0:
                d[k] = 0
                km_hat[k] = 1.0
            else:
                base = km_hat[las]
                if base > 0 and nhat[k] > 0:
                    raw = nhat[k] * (1.0 - surv_in[k] / base)
                    d[k] = int(round(raw))
                    d[k] = max(0, min(d[k], int(max(nhat[k] - cen[k], 0))))
                else:
                    d[k] = 0
                if nhat[k] > 0:
                    km_hat[k] = base * (1.0 - d[k] / nhat[k])
                else:
                    km_hat[k] = base
            nhat[k + 1] = nhat[k] - d[k] - cen[k]
            if nhat[k + 1] < 0:
                nhat[k + 1] = 0.0
                cen[k] = int(max(nhat[k] - d[k], 0))
            if d[k] != 0:
                las = k
        return nhat[hi + 1], las

    for i in range(k_int):
        lo, hi = bounds[i]
        n0 = risk_counts[i]
        n_at_risk_hat[i] = n0
        nhat[lo] = n0
        if i + 1 < k_int:
            n_next = risk_counts[i + 1]
            lo_next = bounds[i + 1][0]
            ratio = surv_in[lo_next] / surv_in[lo] if surv_in[lo] > 0 else 0.0
            ideal = n0 * ratio - n_next
            cap = int(max(n0 - n_next, 0))
            nc = max(0, min(int(round(ideal)), cap))
            las_start = last_event_idx
            for _ in range(200):
                at_risk_after, las_end = simulate(lo, hi, nc, las_start)
                diff = at_risk_after - n_next
                if abs(diff) < 1e-12:
                    break
                new_nc = max(0, min(int(round(nc + diff)), cap))
                if new_nc == nc:
                    break
                nc = new_nc
            last_event_idx = las_end
            ncensor[i] = nc
            if abs(nhat[hi + 1] - n_next) > 0.5:
                warnings.append(
                    f"interval {i + 1}: reconstructed at-risk ({nhat[hi + 1]:.0f}) "
                    f"differs from the reported {n_next:.0f}"
                )
        else:
            events_before = sum(d[:lo])
            left = 0
            if total_events is not None:
                left = max(0, total_events - events_before)
            if k_int > 1:
                prev_span = risk_times[-1] - risk_times[-2]
                mean_cen = sum(ncensor[: k_int - 1]) / max(k_int - 1, 1)
                span = times[-1] - risk_times[-1]
                nc = int(round(mean_cen * span / prev_span)) if prev_span > 0 else 0
                cap = int(max(risk_counts[-1] - endpts - left, 0))
                nc = max(0, min(nc, cap))
            else:
                nc = int(max(risk_counts[-1] - left, 0)) if total_events is not None else 0
            last_event_idx = simulate(lo, hi, nc, last_event_idx)[1]
            ncensor[i] = nc

    # Patients still at risk after the last read-in point are censored at the
    # last observed time.
    tail = int(round(max(nhat[m], 0.0)))

    rows_t: list[float] = []
    rows_e: list[int] = []
    for k in range(m):
        if d[k]:
            rows_t.extend([times[k]] * d[k])
            rows_e.extend([1] * d[k])
        if cen[k]:
            ctime = (times[k] + times[k + 1]) / 2.0 if k + 1 < m else times[k]
            rows_t.extend([ctime] * cen[k])
            rows_e.extend([0] * cen[k])
    if tail:
        rows_t.extend([times[-1]] * tail)
        rows_e.extend([0] * tail)

    # Reconcile rounding leaks so that the reconstructed cohort has exactly
    # the reported initial sample size. Only censoring rows are touched.
    target_total = int(round(risk_counts[0]))
    delta = target_total - len(rows_t)
    if delta > 0:
        rows_t.extend([times[-1]] * delta)
        rows_e.extend([0] * delta)
    elif delta < 0:
        need = -delta
        kept_t, kept_e = [], []
        for t, e in zip(reversed(rows_t), reversed(rows_e)):
            if need > 0 and e == 0:
                need -= 1
                continue
            kept_t.append(t)
            kept_e.append(e)
        rows_t, rows_e = kept_t[::-1], kept_e[::-1]
        if need:
            warnings.append(
                f"could not reconcile the cohort size ({len(rows_t)} vs {target_total})"
            )

    ipd = IPD(rows_t, rows_e)
    achieved_events = ipd.events
    if total_events is not None and achieved_events != total_events:
        warnings.append(
            f"total events constraint {total_events} could not be met exactly "
            f"(reconstructed {achieved_events})"
        )

    km = kaplan_meier(ipd.time, ipd.event)
    diffs = []
    for t, s in original_curve:
        diffs.append(km.survival_at(t) - s)
    if diffs:
        max_ae = max(abs(x) for x in diffs)
        mean_ae = sum(abs(x) for x in diffs) / len(diffs)
        rmse = sqrt(sum(x * x for x in diffs) / max(len(diffs) - 1, 1))
    else:  # pragma: no cover - curve always has points
        max_ae = mean_ae = rmse = 0.0

    events_by_interval = [
        sum(d[bounds[i][0] : bounds[i][1] + 1]) for i in range(k_int)
    ]
    censored_by_interval = [
        sum(cen[bounds[i][0] : bounds[i][1] + 1]) for i in range(k_int)
    ]

    return ReconstructionResult(
        ipd=ipd,
        curve=list(original_curve),
        risk_times=list(risk_times),
        risk_counts=list(risk_counts),
        events_by_interval=events_by_interval,
        censored_by_interval=censored_by_interval,
        at_risk_hat=[float(x) for x in n_at_risk_hat],
        total_events=achieved_events,
        total_patients=float(risk_counts[0]),
        precision={
            "max_abs_error": max_ae,
            "mean_abs_error": mean_ae,
            "rmse": rmse,
        },
        warnings=warnings,
    )
