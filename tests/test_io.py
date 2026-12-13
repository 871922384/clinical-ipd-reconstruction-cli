"""Tests for CSV/JSON/Markdown helpers."""

from __future__ import annotations

import json
import math

import pytest

from clinical_ipd.io import (
    csv_text,
    format_value,
    ipd_rows,
    markdown_table,
    read_curve_csv,
    read_ipd_csv,
    read_risk_csv,
    to_json,
    write_text,
)
from clinical_ipd.models import IPD


def test_ipd_roundtrip(tmp_path):
    ipd = IPD([1.0, 2.0, 3.0], [1, 0, 1], ["a", "a", "b"])
    path = tmp_path / "ipd.csv"
    path.write_text(csv_text(ipd.rows(), ["time", "event", "group"]))
    loaded = read_ipd_csv(path)
    assert loaded.time == ipd.time
    assert loaded.event == ipd.event
    assert loaded.group == ipd.group


def test_ipd_column_aliases(tmp_path):
    path = tmp_path / "alias.csv"
    path.write_text("t,status,arm\n1,1,0\n2,0,1\n3,1,0\n")
    loaded = read_ipd_csv(path)
    assert loaded.time == [1.0, 2.0, 3.0]
    assert loaded.event == [1, 0, 1]
    assert loaded.group == [0, 1, 0]


def test_ipd_explicit_columns(tmp_path):
    path = tmp_path / "custom.csv"
    path.write_text("id,duration,dead,cohort\n1,5,1,x\n2,6,0,y\n")
    loaded = read_ipd_csv(path, time_col="duration", event_col="dead", group_col="cohort")
    assert loaded.time == [5.0, 6.0]
    assert loaded.group == ["x", "y"]


def test_ipd_group_coercion(tmp_path):
    path = tmp_path / "groups.csv"
    path.write_text("time,event,group\n1,1,1.0\n2,0,2.5\n3,1,txt\n")
    loaded = read_ipd_csv(path)
    assert loaded.group == [1, 2.5, "txt"]


def test_curve_reader_aliases(tmp_path):
    path = tmp_path / "curve.csv"
    path.write_text("T,Surv\n0,1\n6,0.8\n12,0.6\n")
    pts = read_curve_csv(path)
    assert pts == [(0.0, 1.0), (6.0, 0.8), (12.0, 0.6)]


def test_curve_reader_skips_blank_rows(tmp_path):
    path = tmp_path / "curve.csv"
    path.write_text("time,survival\n0,1\n\n6,0.8\n")
    assert len(read_curve_csv(path)) == 2


def test_curve_reader_missing_column(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("foo,bar\n1,2\n")
    with pytest.raises(ValueError, match="could not find"):
        read_curve_csv(path)


def test_curve_reader_empty(tmp_path):
    path = tmp_path / "empty.csv"
    path.write_text("time,survival\n")
    with pytest.raises(ValueError, match="no curve points"):
        read_curve_csv(path)


def test_risk_reader(tmp_path):
    path = tmp_path / "risk.csv"
    path.write_text("time,n_at_risk\n0,100\n12,80\n")
    assert read_risk_csv(path) == [(0.0, 100.0), (12.0, 80.0)]


def test_risk_reader_alias(tmp_path):
    path = tmp_path / "risk.csv"
    path.write_text("t,nrisk\n0,50\n6,40\n")
    assert read_risk_csv(path) == [(0.0, 50.0), (6.0, 40.0)]


def test_risk_reader_empty(tmp_path):
    path = tmp_path / "risk.csv"
    path.write_text("time,at_risk\n")
    with pytest.raises(ValueError, match="no risk-table"):
        read_risk_csv(path)


def test_ipd_reader_empty(tmp_path):
    path = tmp_path / "ipd.csv"
    path.write_text("time,event\n")
    with pytest.raises(ValueError, match="no patient"):
        read_ipd_csv(path)


def test_to_json_sanitizes_non_finite():
    payload = {"a": float("nan"), "b": float("inf"), "c": [1.0, float("-inf")]}
    loaded = json.loads(to_json(payload))
    assert loaded == {"a": None, "b": None, "c": [1.0, None]}


def test_to_json_roundtrip():
    payload = {"x": 1, "y": [1.5, 2.5], "z": {"k": "v"}}
    assert json.loads(to_json(payload)) == payload


def test_markdown_table():
    text = markdown_table(["a", "b"], [[1, 2.5], [3, None]])
    assert "| a | b |" in text
    assert "| 1 | 2.5 |" in text
    assert "| 3 |  |" in text


def test_format_value():
    assert format_value(None) == ""
    assert format_value(float("nan")) == "nan"
    assert format_value(float("inf")) == "inf"
    assert format_value(float("-inf")) == "-inf"
    assert format_value(1.23456789) == "1.23457"


def test_csv_text_quotes_commas():
    text = csv_text([{"a": "x,y", "b": 1}])
    assert '"x,y"' in text


def test_csv_text_empty():
    assert csv_text([]) == ""


def test_csv_text_column_subset():
    text = csv_text([{"a": 1, "b": 2}], ["a"])
    assert "b" not in text
    assert "a" in text


def test_write_text_file(tmp_path):
    path = tmp_path / "out.txt"
    write_text("hello", path)
    assert path.read_text() == "hello"


def test_write_text_stdout(capsys):
    write_text("hello", "-")
    assert capsys.readouterr().out == "hello\n"


def test_ipd_rows_include_group():
    ipd = IPD([1, 2], [1, 0], ["a", "b"])
    assert ipd_rows(ipd) == [
        {"time": 1.0, "event": 1, "group": "a"},
        {"time": 2.0, "event": 0, "group": "b"},
    ]


def test_ipd_file_not_found():
    with pytest.raises(OSError):
        read_ipd_csv("/nonexistent/path/file.csv")
