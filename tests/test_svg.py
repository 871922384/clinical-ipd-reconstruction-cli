"""Tests for the SVG renderers."""

from __future__ import annotations

import xml.etree.ElementTree as ET

import pytest

from clinical_ipd.datasets import demo_trial
from clinical_ipd.km import kaplan_meier
from clinical_ipd.svg import overlay_km_svg, risk_table_svg


def _parse(svg: str):
    return ET.fromstring(svg)


def _root_tag(root) -> str:
    return root.tag.split("}")[-1]


def test_overlay_is_valid_xml():
    trial = demo_trial()
    svg = overlay_km_svg(trial["curves"]["control"], trial["arms"]["control"])
    root = _parse(svg)
    assert _root_tag(root) == "svg"
    assert svg.startswith("<svg")


def test_overlay_has_two_curves():
    trial = demo_trial()
    svg = overlay_km_svg(trial["curves"]["control"], trial["arms"]["control"])
    root = _parse(svg)
    paths = [el for el in root.iter() if el.tag.endswith("path")]
    assert len(paths) == 2


def test_overlay_title_is_escaped():
    trial = demo_trial()
    svg = overlay_km_svg(trial["curves"]["control"], trial["arms"]["control"], title="A < B & C")
    root = _parse(svg)
    texts = [el.text for el in root.iter() if el.tag.endswith("text")]
    assert "A < B & C" in texts


def test_overlay_custom_dimensions():
    trial = demo_trial()
    svg = overlay_km_svg(trial["curves"]["control"], trial["arms"]["control"], width=500, height=300)
    assert 'width="500"' in svg
    assert 'height="300"' in svg


def test_overlay_legend_labels():
    trial = demo_trial()
    svg = overlay_km_svg(
        trial["curves"]["control"],
        trial["arms"]["control"],
        dpi_label="Published",
        rec_label="Reconstructed",
    )
    assert "Published" in svg
    assert "Reconstructed" in svg


def test_overlay_accepts_km_result():
    trial = demo_trial()
    ipd = trial["arms"]["treatment"]
    km = kaplan_meier(ipd.time, ipd.event)
    svg = overlay_km_svg(trial["curves"]["treatment"], km)
    assert _parse(svg) is not None


def test_overlay_max_time_controls_axis():
    trial = demo_trial()
    svg = overlay_km_svg(trial["curves"]["control"], trial["arms"]["control"], max_time=10)
    assert ">10<" in svg or ">10.00<" in svg


def test_overlay_contains_step_path():
    trial = demo_trial()
    svg = overlay_km_svg(trial["curves"]["control"], trial["arms"]["control"])
    paths = [el.get("d", "") for el in _parse(svg).iter() if el.tag.endswith("path")]
    assert all(p.startswith("M ") for p in paths)
    assert any("L " in p for p in paths)


def test_risk_table_valid_xml():
    svg = risk_table_svg([0, 6, 12], {"control": [100, 80, 60], "treatment": [100, 90, 75]})
    assert _root_tag(_parse(svg)) == "svg"


def test_risk_table_contains_counts():
    svg = risk_table_svg([0, 6, 12], {"control": [100, 80, 60]})
    texts = [el.text for el in _parse(svg).iter() if el.tag.endswith("text")]
    for value in ("100", "80", "60"):
        assert value in texts


def test_risk_table_contains_labels():
    svg = risk_table_svg([0], {"Arm A": [42]})
    assert "Arm A" in svg
    assert "42" in svg


def test_risk_table_escapes_labels():
    svg = risk_table_svg([0], {"A & B": [1]})
    assert "A &amp; B" in svg
    assert _parse(svg) is not None


def test_risk_table_custom_width():
    svg = risk_table_svg([0, 1], {"x": [1, 0]}, width=900)
    assert 'width="900"' in svg


def test_risk_table_short_row_padded():
    svg = risk_table_svg([0, 6, 12], {"x": [5]})
    assert "0" in svg
    assert _parse(svg) is not None


def test_risk_table_empty_counts():
    svg = risk_table_svg([0], {"x": []})
    assert _parse(svg) is not None


def test_overlay_unicode_title():
    trial = demo_trial()
    svg = overlay_km_svg(trial["curves"]["control"], trial["arms"]["control"], title="生存曲線")
    assert "生存曲線" in svg
    assert _parse(svg) is not None
