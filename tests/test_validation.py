"""Validation-focused tests (KM re-estimation error against the input curve)."""

from __future__ import annotations

import math

import pytest

from clinical_ipd.datasets import demo_trial
from clinical_ipd.io import csv_text
from clinical_ipd.km import kaplan_meier
from clinical_ipd.reconstruct import guyot_reconstruct

CURVE = [(0, 1.0), (6, 0.9), (12, 0.8), (18, 0.7), (24, 0.6), (36, 0.5)]
RISK = [(0, 100), (12, 80), (24, 50)]


def test_precision_matches_manual_computation():
    result = guyot_reconstruct(CURVE, RISK)
    km = kaplan_meier(result.ipd.time, result.ipd.event)
    diffs = [km.survival_at(t) - s for t, s in CURVE]
    max_ae = max(abs(d) for d in diffs)
    mean_ae = sum(abs(d) for d in diffs) / len(diffs)
    rmse = math.sqrt(sum(d * d for d in diffs) / (len(diffs) - 1))
    assert result.precision["max_abs_error"] == pytest.approx(max_ae)
    assert result.precision["mean_abs_error"] == pytest.approx(mean_ae)
    assert result.precision["rmse"] == pytest.approx(rmse)


def test_demo_reconstruction_within_tolerance():
    trial = demo_trial()
    for arm in ("control", "treatment"):
        result = guyot_reconstruct(trial["curves"][arm], trial["risk_tables"][arm])
        assert result.precision["max_abs_error"] < 0.02
        assert result.ipd.n == 120


def test_more_risk_intervals_improve_fit():
    trial = demo_trial()
    curve = trial["curves"]["control"]
    coarse = guyot_reconstruct(curve, [(0, 120), (24, 60)])
    fine = guyot_reconstruct(curve, trial["risk_tables"]["control"])
    assert fine.precision["max_abs_error"] <= coarse.precision["max_abs_error"] + 0.01


def test_validation_output_json(tmp_path, capsys):
    from clinical_ipd.cli import main

    curve_path = tmp_path / "curve.csv"
    curve_path.write_text(csv_text([{"time": t, "survival": s} for t, s in CURVE]))
    risk_path = tmp_path / "risk.csv"
    risk_path.write_text(csv_text([{"time": t, "at_risk": n} for t, n in RISK]))
    ipd_path = tmp_path / "ipd.csv"
    assert main(["reconstruct", "-i", str(curve_path), "--risk-table", str(risk_path), "-o", str(ipd_path)]) == 0
    md = tmp_path / "validate.md"
    assert main(["validate", "--curve", str(curve_path), "-d", str(ipd_path), "--md", str(md)]) == 0
    assert "KM validation" in md.read_text()


def test_validation_mismatch_flagged(tmp_path, capsys):
    from clinical_ipd.cli import main

    curve_path = tmp_path / "curve.csv"
    curve_path.write_text(csv_text([{"time": t, "survival": s} for t, s in CURVE]))
    ipd_path = tmp_path / "bad.csv"
    ipd_path.write_text(csv_text([{"time": 1, "event": 0}, {"time": 2, "event": 0}]))
    assert main(["validate", "--curve", str(curve_path), "-d", str(ipd_path), "--tolerance", "0.001"]) == 0
    assert "FAIL" in capsys.readouterr().out


def test_validation_rows_csv(tmp_path, capsys):
    from clinical_ipd.cli import main

    curve_path = tmp_path / "curve.csv"
    curve_path.write_text(csv_text([{"time": t, "survival": s} for t, s in CURVE]))
    ipd_path = tmp_path / "ipd.csv"
    ipd_path.write_text(csv_text([{"time": t, "event": 1} for t in [6, 12, 18, 24, 36]]))
    assert main(["validate", "--curve", str(curve_path), "-d", str(ipd_path), "--csv"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("time,input_survival,estimated_survival,difference")
