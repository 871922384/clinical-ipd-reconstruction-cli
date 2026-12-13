"""Tests for the command line interface."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET

import pytest

from clinical_ipd.cli import main
from clinical_ipd.io import csv_text
from clinical_ipd.models import IPD

CURVE = [(0, 1.0), (6, 0.9), (12, 0.8), (18, 0.7), (24, 0.6), (36, 0.5)]
RISK = [(0, 100), (12, 80), (24, 50)]


@pytest.fixture()
def curve_file(tmp_path):
    path = tmp_path / "curve.csv"
    path.write_text(csv_text([{"time": t, "survival": s} for t, s in CURVE]))
    return path


@pytest.fixture()
def risk_file(tmp_path):
    path = tmp_path / "risk.csv"
    path.write_text(csv_text([{"time": t, "at_risk": n} for t, n in RISK]))
    return path


@pytest.fixture()
def ipd_file(tmp_path, combined_ipd):
    path = tmp_path / "ipd.csv"
    path.write_text(csv_text(combined_ipd.rows(), ["time", "event", "group"]))
    return path


def test_reconstruct_default_output(curve_file, risk_file, capsys):
    assert main(["reconstruct", "-i", str(curve_file), "--risk-table", str(risk_file)]) == 0
    out = capsys.readouterr().out
    assert "reconstructed 100 patients" in out
    assert "max |dS|" in out


def test_reconstruct_csv_stdout(curve_file, risk_file, capsys):
    assert main(["reconstruct", "-i", str(curve_file), "--risk-table", str(risk_file), "--csv"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("time,event")
    assert len(out.strip().splitlines()) == 101


def test_reconstruct_json_file(curve_file, risk_file, tmp_path):
    out = tmp_path / "out.json"
    assert main(["reconstruct", "-i", str(curve_file), "--risk-table", str(risk_file), "--json", str(out)]) == 0
    payload = json.loads(out.read_text())
    assert payload["summary"]["n_patients"] == 100
    assert len(payload["rows"]) == 100
    assert len(payload["intervals"]) == 3


def test_reconstruct_md_file(curve_file, risk_file, tmp_path):
    out = tmp_path / "out.md"
    assert main(["reconstruct", "-i", str(curve_file), "--risk-table", str(risk_file), "--md", str(out)]) == 0
    text = out.read_text()
    assert "# IPD reconstruction summary" in text
    assert "## Intervals" in text


def test_reconstruct_out_file(curve_file, risk_file, tmp_path):
    out = tmp_path / "ipd.csv"
    assert main(["reconstruct", "-i", str(curve_file), "--risk-table", str(risk_file), "-o", str(out)]) == 0
    assert out.read_text().startswith("time,event")


def test_reconstruct_total_events(curve_file, risk_file, capsys):
    code = main(
        ["reconstruct", "-i", str(curve_file), "--risk-table", str(risk_file), "--total-events", "37"]
    )
    assert code == 0
    assert "37 events" in capsys.readouterr().out


def test_reconstruct_total_patients(curve_file, capsys):
    assert main(["reconstruct", "-i", str(curve_file), "--total-patients", "80"]) == 0
    assert "80 patients" in capsys.readouterr().out


def test_reconstruct_missing_file(tmp_path, capsys):
    code = main(["reconstruct", "-i", str(tmp_path / "nope.csv")])
    assert code == 2
    assert "error" in capsys.readouterr().err


def test_reconstruct_requires_input():
    with pytest.raises(SystemExit) as exc:
        main(["reconstruct"])
    assert exc.value.code == 2


def test_compare_json(ipd_file, tmp_path):
    out = tmp_path / "compare.json"
    assert main(["compare", "-d", str(ipd_file), "--json", str(out)]) == 0
    payload = json.loads(out.read_text())
    assert payload["n"] == 240
    assert set(payload["logrank"]) == {"log-rank", "tarone-ware", "wilcoxon"}
    assert len(payload["cox"]["terms"]) == 1
    assert "difference" in payload["rmst"]


def test_compare_csv(ipd_file, capsys):
    assert main(["compare", "-d", str(ipd_file), "--csv"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("section,metric,group,value")
    assert "logrank" in out


def test_compare_md(ipd_file, capsys):
    assert main(["compare", "-d", str(ipd_file), "--md"]) == 0
    out = capsys.readouterr().out
    assert "# Survival comparison" in out
    assert "Cox proportional hazards" in out
    assert "RMST" in out


def test_compare_tau(ipd_file, tmp_path):
    out = tmp_path / "compare.json"
    assert main(["compare", "-d", str(ipd_file), "--tau", "12", "--json", str(out)]) == 0
    assert json.loads(out.read_text())["tau"] == 12


def test_compare_requires_group(tmp_path, capsys):
    path = tmp_path / "nogroup.csv"
    path.write_text("time,event\n1,1\n2,0\n")
    assert main(["compare", "-d", str(path)]) == 2
    assert "group" in capsys.readouterr().err


def test_compare_three_groups(tmp_path):
    rows = []
    for i, g in enumerate(["a", "b", "c"]):
        for t in range(1, 8):
            rows.append({"time": t + i * 0.5, "event": 1 if t % 2 else 0, "group": g})
    path = tmp_path / "three.csv"
    path.write_text(csv_text(rows, ["time", "event", "group"]))
    out = tmp_path / "three.json"
    assert main(["compare", "-d", str(path), "--json", str(out)]) == 0
    payload = json.loads(out.read_text())
    assert len(payload["cox"]["terms"]) == 2
    assert payload["rmst"]["tau"] > 0


def test_rmst_json(ipd_file, tmp_path):
    out = tmp_path / "rmst.json"
    assert main(["rmst", "-d", str(ipd_file), "--tau", "24", "--json", str(out)]) == 0
    payload = json.loads(out.read_text())
    assert payload["tau"] == 24
    assert "difference" in payload


def test_rmst_csv(ipd_file, capsys):
    assert main(["rmst", "-d", str(ipd_file), "--tau", "24", "--csv"]) == 0
    out = capsys.readouterr().out
    assert "group,rmst,se" in out


def test_rmst_requires_tau(ipd_file):
    with pytest.raises(SystemExit) as exc:
        main(["rmst", "-d", str(ipd_file)])
    assert exc.value.code == 2


def test_plot_writes_svg(curve_file, tmp_path, combined_ipd):
    ipd_path = tmp_path / "ipd.csv"
    ipd_path.write_text(csv_text(combined_ipd.rows(), ["time", "event", "group"]))
    out = tmp_path / "plot.svg"
    assert main(["plot", "--curve", str(curve_file), "-d", str(ipd_path), "--svg", str(out)]) == 0
    root = ET.fromstring(out.read_text())
    assert root.tag.endswith("svg")


def test_plot_stdout_svg(curve_file, tmp_path, combined_ipd, capsys):
    ipd_path = tmp_path / "ipd.csv"
    ipd_path.write_text(csv_text(combined_ipd.rows(), ["time", "event", "group"]))
    assert main(["plot", "--curve", str(curve_file), "-d", str(ipd_path), "--svg", "-"]) == 0
    assert capsys.readouterr().out.startswith("<svg")


def test_validate_pass(curve_file, risk_file, tmp_path):
    ipd_path = tmp_path / "ipd.csv"
    assert main(["reconstruct", "-i", str(curve_file), "--risk-table", str(risk_file), "-o", str(ipd_path)]) == 0
    assert main(["validate", "--curve", str(curve_file), "-d", str(ipd_path), "--tolerance", "0.02"]) == 0


def test_validate_strict_fail(curve_file, risk_file, tmp_path, capsys):
    ipd_path = tmp_path / "ipd.csv"
    assert main(["reconstruct", "-i", str(curve_file), "--risk-table", str(risk_file), "-o", str(ipd_path)]) == 0
    code = main(
        ["validate", "--curve", str(curve_file), "-d", str(ipd_path), "--tolerance", "0.0001", "--strict"]
    )
    assert code == 1
    assert "FAIL" in capsys.readouterr().out


def test_validate_json(curve_file, risk_file, tmp_path):
    ipd_path = tmp_path / "ipd.csv"
    main(["reconstruct", "-i", str(curve_file), "--risk-table", str(risk_file), "-o", str(ipd_path)])
    out = tmp_path / "val.json"
    assert main(["validate", "--curve", str(curve_file), "-d", str(ipd_path), "--json", str(out)]) == 0
    payload = json.loads(out.read_text())
    assert payload["pass"] is True
    assert payload["n_points"] == len(CURVE)
    assert 0 <= payload["max_abs_error"] < 0.02


def test_demo_creates_files(tmp_path, capsys):
    outdir = tmp_path / "demo"
    assert main(["demo", "--outdir", str(outdir)]) == 0
    out = capsys.readouterr().out
    assert "demo written" in out
    for name in (
        "control_curve.csv",
        "control_risk.csv",
        "control_ipd.csv",
        "treatment_ipd.csv",
        "combined_ipd.csv",
        "overlay_control.svg",
        "risk_table.svg",
        "report.json",
    ):
        assert (outdir / name).exists()


def test_demo_json_option(tmp_path):
    outdir = tmp_path / "demo"
    report = tmp_path / "report.json"
    assert main(["demo", "--outdir", str(outdir), "--json", str(report)]) == 0
    payload = json.loads(report.read_text())
    assert set(payload["arms"]) == {"control", "treatment"}


def test_version(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert "1.0.0" in capsys.readouterr().out


def test_no_command():
    with pytest.raises(SystemExit) as exc:
        main([])
    assert exc.value.code == 2


def test_ipd_model_helper():
    ipd = IPD([1, 2], [1, 0], ["a", "b"])
    assert ipd.events == 1
    assert len(ipd.rows()) == 2
