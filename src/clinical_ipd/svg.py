"""Dependency-free SVG plotters for KM overlays and risk tables."""

from __future__ import annotations

from html import escape
from typing import Mapping, Sequence

from .km import KMResult, kaplan_meier

PALETTE = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e"]


def _fmt(value: float) -> str:
    return f"{value:.4g}"


def _step_points(curve) -> list[tuple[float, float]]:
    if isinstance(curve, KMResult):
        pts = [(0.0, 1.0)] + list(zip(curve.times, curve.survival))
    else:
        pts = [(float(t), float(s)) for t, s in curve]
    pts.sort()
    if pts[0][0] > 0:
        pts.insert(0, (0.0, 1.0))
    return pts


def _step_path(pts: Sequence[tuple[float, float]], xs, ys) -> str:
    if not pts:
        return ""
    parts = [f"M {xs(pts[0][0]):.2f},{ys(pts[0][1]):.2f}"]
    prev_x, prev_y = pts[0]
    for x, y in pts[1:]:
        parts.append(f"L {xs(x):.2f},{ys(prev_y):.2f}")
        parts.append(f"L {xs(x):.2f},{ys(y):.2f}")
        prev_x, prev_y = x, y
    return " ".join(parts)


def overlay_km_svg(
    digitized,
    reconstructed,
    title: str = "Digitized vs reconstructed Kaplan-Meier",
    width: int = 760,
    height: int = 460,
    max_time: float | None = None,
    dpi_label: str = "Digitized",
    rec_label: str = "Reconstructed",
) -> str:
    """Render a step-curve overlay as a standalone SVG string."""
    dig = _step_points(digitized)
    if isinstance(reconstructed, KMResult):
        rec = _step_points(reconstructed)
    elif hasattr(reconstructed, "time") and hasattr(reconstructed, "event"):
        rec = _step_points(kaplan_meier(reconstructed.time, reconstructed.event))
    else:
        rec = _step_points(reconstructed)

    max_t = max_time if max_time is not None else max(dig[-1][0], rec[-1][0], 1e-9)
    left, right, top, bottom = 64, 24, 44, 52
    plot_w = width - left - right
    plot_h = height - top - bottom

    def xs(t: float) -> float:
        return left + (t / max_t) * plot_w if max_t > 0 else left

    def ys(s: float) -> float:
        return top + (1.0 - s) * plot_h

    chunks = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-label="{escape(title)}">',
        f"<title>{escape(title)}</title>",
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{left}" y="26" font-family="Helvetica,Arial,sans-serif" font-size="16" '
        f'font-weight="600" fill="#222">{escape(title)}</text>',
    ]

    # Grid and y-axis labels
    for i in range(5):
        frac = i / 4.0
        y = ys(frac)
        chunks.append(
            f'<line x1="{left}" y1="{y:.2f}" x2="{left + plot_w}" y2="{y:.2f}" '
            f'stroke="#e6e6e6" stroke-width="1"/>'
        )
        chunks.append(
            f'<text x="{left - 8}" y="{y + 4:.2f}" text-anchor="end" '
            f'font-family="Helvetica,Arial,sans-serif" font-size="11" fill="#555">{frac:.2f}</text>'
        )

    # x-axis ticks
    for i in range(6):
        t = max_t * i / 5.0
        x = xs(t)
        chunks.append(
            f'<line x1="{x:.2f}" y1="{top + plot_h}" x2="{x:.2f}" y2="{top + plot_h + 5}" '
            f'stroke="#555" stroke-width="1"/>'
        )
        chunks.append(
            f'<text x="{x:.2f}" y="{top + plot_h + 20}" text-anchor="middle" '
            f'font-family="Helvetica,Arial,sans-serif" font-size="11" fill="#555">{_fmt(t)}</text>'
        )

    chunks.append(
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_h}" stroke="#333" stroke-width="1.2"/>'
    )
    chunks.append(
        f'<line x1="{left}" y1="{top + plot_h}" x2="{left + plot_w}" y2="{top + plot_h}" '
        f'stroke="#333" stroke-width="1.2"/>'
    )
    chunks.append(
        f'<text x="{left + plot_w / 2:.2f}" y="{height - 10}" text-anchor="middle" '
        f'font-family="Helvetica,Arial,sans-serif" font-size="12" fill="#333">Time</text>'
    )
    chunks.append(
        f'<text transform="translate(16,{top + plot_h / 2:.2f}) rotate(-90)" text-anchor="middle" '
        f'font-family="Helvetica,Arial,sans-serif" font-size="12" fill="#333">Survival probability</text>'
    )

    chunks.append(
        f'<path d="{_step_path(dig, xs, ys)}" fill="none" stroke="#777777" stroke-width="2" '
        f'stroke-dasharray="6 4"/>'
    )
    chunks.append(
        f'<path d="{_step_path(rec, xs, ys)}" fill="none" stroke="{PALETTE[0]}" stroke-width="2.6"/>'
    )

    # Legend
    lx, ly = left + plot_w - 190, top + 6
    chunks.append(f'<rect x="{lx}" y="{ly}" width="184" height="48" fill="#ffffff" stroke="#ddd" rx="4"/>')
    chunks.append(
        f'<line x1="{lx + 10}" y1="{ly + 15}" x2="{lx + 40}" y2="{ly + 15}" stroke="#777777" '
        f'stroke-width="2" stroke-dasharray="6 4"/>'
    )
    chunks.append(
        f'<text x="{lx + 46}" y="{ly + 19}" font-family="Helvetica,Arial,sans-serif" '
        f'font-size="11" fill="#333">{escape(dpi_label)}</text>'
    )
    chunks.append(
        f'<line x1="{lx + 10}" y1="{ly + 34}" x2="{lx + 40}" y2="{ly + 34}" stroke="{PALETTE[0]}" '
        f'stroke-width="2.6"/>'
    )
    chunks.append(
        f'<text x="{lx + 46}" y="{ly + 38}" font-family="Helvetica,Arial,sans-serif" '
        f'font-size="11" fill="#333">{escape(rec_label)}</text>'
    )

    chunks.append("</svg>")
    return "\n".join(chunks) + "\n"


def risk_table_svg(
    times: Sequence[float],
    counts_by_group: Mapping[str, Sequence[int]],
    title: str = "Number at risk",
    width: int | None = None,
) -> str:
    """Render a numbers-at-risk table as a standalone SVG string."""
    labels = list(counts_by_group.keys())
    ncols = len(times)
    label_w = 120
    col_w = 72
    row_h = 26
    width = width or max(label_w + col_w * ncols + 24, 360)
    height = 34 + row_h * (len(labels) + 1) + 12

    chunks = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-label="{escape(title)}">',
        f"<title>{escape(title)}</title>",
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="12" y="22" font-family="Helvetica,Arial,sans-serif" font-size="14" '
        f'font-weight="600" fill="#222">{escape(title)}</text>',
    ]

    y = 34
    chunks.append(
        f'<text x="12" y="{y + 17}" font-family="Helvetica,Arial,sans-serif" font-size="11" '
        f'fill="#666">Group</text>'
    )
    for j, t in enumerate(times):
        x = label_w + j * col_w + col_w / 2
        chunks.append(
            f'<text x="{x:.2f}" y="{y + 17}" text-anchor="middle" '
            f'font-family="Helvetica,Arial,sans-serif" font-size="11" fill="#666">{_fmt(t)}</text>'
        )
    chunks.append(
        f'<line x1="12" y1="{y + row_h - 4}" x2="{width - 12}" y2="{y + row_h - 4}" '
        f'stroke="#ddd" stroke-width="1"/>'
    )

    for i, label in enumerate(labels):
        ry = y + (i + 1) * row_h
        chunks.append(
            f'<text x="12" y="{ry + 17}" font-family="Helvetica,Arial,sans-serif" font-size="12" '
            f'fill="#222">{escape(str(label))}</text>'
        )
        counts = list(counts_by_group[label])
        for j in range(ncols):
            value = counts[j] if j < len(counts) else 0
            x = label_w + j * col_w + col_w / 2
            chunks.append(
                f'<text x="{x:.2f}" y="{ry + 17}" text-anchor="middle" '
                f'font-family="Helvetica,Arial,sans-serif" font-size="12" fill="#333">{value}</text>'
            )
        chunks.append(
            f'<line x1="12" y1="{ry + row_h - 4}" x2="{width - 12}" y2="{ry + row_h - 4}" '
            f'stroke="#f0f0f0" stroke-width="1"/>'
        )

    chunks.append("</svg>")
    return "\n".join(chunks) + "\n"
