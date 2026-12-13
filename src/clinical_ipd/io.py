"""CSV / JSON / Markdown input-output helpers."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Iterable, Sequence

from .models import IPD

CURVE_COLUMNS = {
    "time": ("time", "t", "time_months", "months"),
    "survival": ("survival", "surv", "s", "probability", "survival_probability"),
}
RISK_COLUMNS = {
    "time": ("time", "t", "time_months", "months"),
    "at_risk": ("at_risk", "n_at_risk", "nrisk", "n_risk", "risk", "count"),
}
IPD_COLUMNS = {
    "time": ("time", "t", "follow_up", "followup", "time_months"),
    "event": ("event", "status", "event_status", "dead", "death"),
    "group": ("group", "arm", "treatment", "treat", "trt", "arm_id"),
}


def _find_column(fieldnames: Sequence[str] | None, candidates: Sequence[str], kind: str) -> str:
    if not fieldnames:
        raise ValueError(f"empty {kind} file")
    lower = {f.strip().lower(): f for f in fieldnames}
    for cand in candidates:
        if cand in lower:
            return lower[cand]
    raise ValueError(f"could not find a {kind} column among {list(fieldnames)}")


def _coerce_group(value: str):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return value
    if number.is_integer():
        return int(number)
    return number


def read_curve_csv(path: str | Path) -> list[tuple[float, float]]:
    with open(path, newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        tcol = _find_column(reader.fieldnames, CURVE_COLUMNS["time"], "time")
        scol = _find_column(reader.fieldnames, CURVE_COLUMNS["survival"], "survival")
        pts = []
        for row in reader:
            if row[tcol] in (None, "") or row[scol] in (None, ""):
                continue
            pts.append((float(row[tcol]), float(row[scol])))
    if not pts:
        raise ValueError(f"no curve points found in {path}")
    return pts


def read_risk_csv(path: str | Path) -> list[tuple[float, float]]:
    with open(path, newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        tcol = _find_column(reader.fieldnames, RISK_COLUMNS["time"], "time")
        ncol = _find_column(reader.fieldnames, RISK_COLUMNS["at_risk"], "at-risk")
        rows = []
        for row in reader:
            if row[tcol] in (None, "") or row[ncol] in (None, ""):
                continue
            rows.append((float(row[tcol]), float(row[ncol])))
    if not rows:
        raise ValueError(f"no risk-table rows found in {path}")
    return rows


def read_ipd_csv(
    path: str | Path,
    time_col: str | None = None,
    event_col: str | None = None,
    group_col: str | None = None,
) -> IPD:
    with open(path, newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        fields = reader.fieldnames
        tcol = time_col or _find_column(fields, IPD_COLUMNS["time"], "time")
        ecol = event_col or _find_column(fields, IPD_COLUMNS["event"], "event")
        gcol = group_col
        if gcol is None:
            try:
                gcol = _find_column(fields, IPD_COLUMNS["group"], "group")
            except ValueError:
                gcol = None
        times, events, groups = [], [], []
        for row in reader:
            if row[tcol] in (None, "") or row[ecol] in (None, ""):
                continue
            times.append(float(row[tcol]))
            events.append(int(float(row[ecol])))
            if gcol:
                groups.append(_coerce_group(row[gcol]))
    if not times:
        raise ValueError(f"no patient rows found in {path}")
    return IPD(times, events, groups)


def _sanitize(value):
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    if isinstance(value, dict):
        return {str(k): _sanitize(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize(v) for v in value]
    return value


def to_json(payload) -> str:
    return json.dumps(_sanitize(payload), indent=2, sort_keys=False) + "\n"


def ipd_rows(ipd: IPD) -> list[dict]:
    return ipd.rows()


def write_text(text: str, path: str | Path | None) -> None:
    if path in (None, "-"):
        print(text, end="" if text.endswith("\n") else "\n")
    else:
        Path(path).write_text(text, encoding="utf-8")


def rows_to_csv(rows: Sequence[dict], columns: Sequence[str] | None = None) -> str:
    import io

    if not rows:
        return ""
    if columns is None:
        columns = list(rows[0].keys())
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(columns), extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: row.get(k, "") for k in columns})
    return buf.getvalue()


def csv_text(rows: Iterable[dict], columns: Sequence[str] | None = None) -> str:
    return rows_to_csv(list(rows), columns)


def format_value(value) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        if math.isnan(value):
            return "nan"
        if math.isinf(value):
            return "inf" if value > 0 else "-inf"
        return f"{value:.6g}"
    return str(value)


def markdown_table(headers: Sequence[str], rows: Sequence[Sequence]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(format_value(v) for v in row) + " |")
    return "\n".join(lines) + "\n"
