"""Shared pytest fixtures and helpers."""

from __future__ import annotations

import json
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path

import pytest

from clinical_ipd.datasets import demo_trial
from clinical_ipd.models import IPD

R_SCRIPT = Path(__file__).with_name("r_verify.R")


def r_ready() -> bool:
    if shutil.which("Rscript") is None:
        return False
    try:
        proc = subprocess.run(
            ["Rscript", "-e", 'suppressPackageStartupMessages(library(survival)); cat("ok")'],
            capture_output=True,
            text=True,
            timeout=120,
        )
    except Exception:
        return False
    return proc.returncode == 0 and "ok" in proc.stdout


R_READY = r_ready()
requires_r = pytest.mark.skipif(not R_READY, reason="R 4.x with the survival package is required")


@lru_cache(maxsize=32)
def run_r_verify(csv_path: str, tau: float, out_path: str) -> dict:
    proc = subprocess.run(
        ["Rscript", str(R_SCRIPT), csv_path, repr(tau), out_path],
        capture_output=True,
        text=True,
        timeout=300,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"R verification failed: {proc.stderr}\n{proc.stdout}")
    return json.loads(Path(out_path).read_text())


@pytest.fixture(scope="session")
def trial():
    return demo_trial()


@pytest.fixture(scope="session")
def combined_ipd(trial) -> IPD:
    times, events, groups = [], [], []
    for name in ("control", "treatment"):
        ipd = trial["arms"][name]
        times.extend(ipd.time)
        events.extend(ipd.event)
        groups.extend([name] * ipd.n)
    return IPD(times, events, groups)


def write_text(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


def csv_file(tmp_path: Path, name: str, rows, columns) -> Path:
    from clinical_ipd.io import csv_text

    return write_text(tmp_path / name, csv_text(rows, columns))


def ipd_csv(tmp_path: Path, ipd: IPD, name: str = "ipd.csv") -> Path:
    rows = ipd.rows()
    columns = ["time", "event"] + (["group"] if ipd.group else [])
    return csv_file(tmp_path, name, rows, columns)


def r_ipd_csv(tmp_path: Path, ipd: IPD, name: str = "r_ipd.csv") -> Path:
    """CSV shaped for tests/r_verify.R (time, status, group)."""
    rows = [
        {"time": t, "status": e, "group": g}
        for t, e, g in zip(ipd.time, ipd.event, ipd.group)
    ]
    return csv_file(tmp_path, name, rows, ["time", "status", "group"])

