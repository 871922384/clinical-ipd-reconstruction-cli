"""Command line interface: ``clinical-ipd``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__
from .cox import cox_ph
from .datasets import demo_trial
from .io import (
    csv_text,
    ipd_rows,
    markdown_table,
    read_curve_csv,
    read_ipd_csv,
    read_risk_csv,
    to_json,
    write_text,
)
from .km import kaplan_meier
from .models import IPD
from .reconstruct import guyot_reconstruct
from .rmst import rmst, rmst_diff
from .survdiff import survdiff
from .svg import overlay_km_svg, risk_table_svg


def _add_format_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--csv",
        nargs="?",
        const="-",
        metavar="PATH",
        help="write CSV output (stdout when PATH is omitted)",
    )
    parser.add_argument(
        "--json",
        nargs="?",
        const="-",
        metavar="PATH",
        help="write JSON output (stdout when PATH is omitted)",
    )
    parser.add_argument(
        "--md",
        nargs="?",
        const="-",
        metavar="PATH",
        help="write Markdown output (stdout when PATH is omitted)",
    )


def _emit(args, *, csv=None, json=None, md=None, default=None) -> None:
    wrote = False
    if args.csv is not None:
        write_text(csv or "", args.csv)
        wrote = True
    if args.json is not None:
        write_text(to_json(json or {}), args.json)
        wrote = True
    if args.md is not None:
        write_text(md or "", args.md)
        wrote = True
    if not wrote and default is not None:
        print(default)


def _group_labels(ipd: IPD) -> list:
    if not ipd.group:
        raise ValueError("the input data needs a group column")
    labels = sorted(set(ipd.group))
    if len(labels) < 2:
        raise ValueError("at least two groups are required")
    return labels


def _cox_design(ipd: IPD, labels: list):
    ref = labels[0]
    rows = []
    for g in ipd.group:
        rows.append([1.0 if g == label else 0.0 for label in labels[1:]])
    names = [f"{label} vs {ref}" for label in labels[1:]]
    return rows, names


def _reconstruct_payload(result) -> tuple[list[dict], dict, str]:
    rows = ipd_rows(result.ipd)
    intervals = []
    for i, t in enumerate(result.risk_times):
        intervals.append(
            {
                "interval": i + 1,
                "risk_time": t,
                "n_at_risk": result.risk_counts[i],
                "events": result.events_by_interval[i],
                "censored": result.censored_by_interval[i],
            }
        )
    payload = {
        "summary": result.summary(),
        "intervals": intervals,
        "rows": rows,
    }
    md_lines = ["# IPD reconstruction summary", ""]
    md_lines.append(
        markdown_table(
            ["patients", "events", "censored", "max |dS|", "mean |dS|", "RMSE"],
            [
                [
                    result.ipd.n,
                    result.ipd.events,
                    result.ipd.n - result.ipd.events,
                    result.precision["max_abs_error"],
                    result.precision["mean_abs_error"],
                    result.precision["rmse"],
                ]
            ],
        )
    )
    md_lines.append("## Intervals")
    md_lines.append("")
    md_lines.append(
        markdown_table(
            ["interval", "risk time", "n at risk", "events", "censored"],
            [
                [r["interval"], r["risk_time"], r["n_at_risk"], r["events"], r["censored"]]
                for r in intervals
            ],
        )
    )
    if result.warnings:
        md_lines.append("## Warnings")
        md_lines.extend(f"- {w}" for w in result.warnings)
    return rows, payload, "\n".join(md_lines) + "\n"


def _compare_payload(ipd: IPD, tau: float | None) -> tuple[list[dict], dict, str]:
    labels = _group_labels(ipd)
    groups = {g: ipd.subset(i for i, x in enumerate(ipd.group) if x == g) for g in labels}
    max_time = max(ipd.time)
    tau = float(tau) if tau is not None else max_time
    if tau <= 0:
        raise ValueError("tau must be positive")

    km_rows = {}
    km_md = []
    for g in labels:
        fit = kaplan_meier(groups[g].time, groups[g].event)
        km_rows[str(g)] = {
            "n": fit.n,
            "events": fit.events,
            "median": fit.median,
            "survival_at_tau": fit.survival_at(tau),
        }
        km_md.append([g, fit.n, fit.events, fit.median, fit.survival_at(tau)])

    tests = {}
    test_md = []
    for rho, name in ((0.0, "log-rank"), (0.5, "tarone-ware"), (1.0, "wilcoxon")):
        res = survdiff(ipd.time, ipd.event, ipd.group, rho=rho)
        tests[name] = {
            "rho": rho,
            "chisq": res.chisq,
            "df": res.df,
            "p_value": res.pvalue,
        }
        test_md.append([name, res.chisq, res.df, res.pvalue])

    design, names = _cox_design(ipd, labels)
    cox = cox_ph(ipd.time, ipd.event, design, names=names)
    cox_summary = cox.summary()

    rmst_summary = None
    rmst_md = []
    if len(labels) == 2:
        diff = rmst_diff(ipd.time, ipd.event, ipd.group, tau)
        rmst_summary = diff.summary(str(labels[0]), str(labels[1]))
        for g, res in ((labels[0], diff.rmst1), (labels[1], diff.rmst2)):
            rmst_md.append([g, res.rmst, res.se, res.ci[0], res.ci[1]])
    else:
        rmst_summary = {"tau": tau, "groups": {}}
        for g in labels:
            res = rmst(groups[g].time, groups[g].event, tau)
            rmst_summary["groups"][str(g)] = {"rmst": res.rmst, "se": res.se}
            rmst_md.append([g, res.rmst, res.se, res.ci[0], res.ci[1]])

    payload = {
        "n": ipd.n,
        "events": ipd.events,
        "tau": tau,
        "kaplan_meier": km_rows,
        "logrank": tests,
        "cox": cox_summary,
        "rmst": rmst_summary,
    }

    md = ["# Survival comparison", ""]
    md.append(markdown_table(["group", "n", "events", "median", f"S({tau:g})"], km_md))
    md.append("## Weighted log-rank tests")
    md.append("")
    md.append(markdown_table(["test", "chi-square", "df", "p-value"], test_md))
    md.append("## Cox proportional hazards")
    md.append("")
    md.append(
        markdown_table(
            ["term", "HR", "95% CI", "z", "p-value"],
            [
                [
                    t["name"],
                    t["hr"],
                    f"{t['hr_lower']:.4g} - {t['hr_upper']:.4g}",
                    t["z"],
                    t["p_value"],
                ]
                for t in cox_summary["terms"]
            ],
        )
    )
    md.append(f"## RMST (tau = {tau:g})")
    md.append("")
    md.append(markdown_table(["group", "RMST", "SE", "95% CI low", "95% CI high"], rmst_md))
    if rmst_summary and "difference" in rmst_summary:
        md.append(
            f"\nRMST difference ({labels[0]} - {labels[1]}): "
            f"{rmst_summary['difference']:.4g} "
            f"(95% CI {rmst_summary['ci_lower']:.4g} to {rmst_summary['ci_upper']:.4g}, "
            f"p = {rmst_summary['p_value']:.4g})"
        )

    csv_rows = []
    for g in labels:
        csv_rows.append({"section": "kaplan_meier", "metric": "median", "group": g, "value": km_rows[str(g)]["median"]})
        csv_rows.append({"section": "kaplan_meier", "metric": "n", "group": g, "value": km_rows[str(g)]["n"]})
    for name, t in tests.items():
        csv_rows.append({"section": "logrank", "metric": f"{name}_chisq", "group": "", "value": t["chisq"]})
        csv_rows.append({"section": "logrank", "metric": f"{name}_p", "group": "", "value": t["p_value"]})
    for term in cox_summary["terms"]:
        csv_rows.append({"section": "cox", "metric": "hr", "group": term["name"], "value": term["hr"]})
        csv_rows.append({"section": "cox", "metric": "se", "group": term["name"], "value": term["se"]})
    for row in rmst_md:
        csv_rows.append({"section": "rmst", "metric": "rmst", "group": row[0], "value": row[1]})
        csv_rows.append({"section": "rmst", "metric": "se", "group": row[0], "value": row[2]})
    return csv_rows, payload, "\n".join(md) + "\n"


def _cmd_reconstruct(args) -> int:
    curve = read_curve_csv(args.input)
    risk = read_risk_csv(args.risk_table) if args.risk_table else None
    result = guyot_reconstruct(
        curve,
        risk_table=risk,
        total_events=args.total_events,
        total_patients=args.total_patients,
    )
    rows, payload, md = _reconstruct_payload(result)
    if args.out:
        Path(args.out).write_text(csv_text(rows, ["time", "event"]), encoding="utf-8")
    _emit(
        args,
        csv=csv_text(rows, ["time", "event"]),
        json=payload,
        md=md,
        default=(
            f"reconstructed {result.ipd.n} patients, {result.ipd.events} events; "
            f"max |dS| = {result.precision['max_abs_error']:.4g}"
        ),
    )
    return 0


def _cmd_compare(args) -> int:
    ipd = read_ipd_csv(args.data, args.time_col, args.event_col, args.group_col)
    rows, payload, md = _compare_payload(ipd, args.tau)
    _emit(args, csv=csv_text(rows), json=payload, md=md, default=md)
    return 0


def _cmd_rmst(args) -> int:
    ipd = read_ipd_csv(args.data, args.time_col, args.event_col, args.group_col)
    tau = float(args.tau)
    labels = _group_labels(ipd)
    if len(labels) == 2:
        diff = rmst_diff(ipd.time, ipd.event, ipd.group, tau)
        payload = diff.summary(str(labels[0]), str(labels[1]))
        rows = [
            {"group": labels[0], "rmst": diff.rmst1.rmst, "se": diff.rmst1.se},
            {"group": labels[1], "rmst": diff.rmst2.rmst, "se": diff.rmst2.se},
        ]
        md = f"# RMST (tau = {tau:g})\n\n" + markdown_table(
            ["group", "RMST", "SE"],
            [[labels[0], diff.rmst1.rmst, diff.rmst1.se], [labels[1], diff.rmst2.rmst, diff.rmst2.se]],
        )
        md += (
            f"\nDifference ({labels[0]} - {labels[1]}): {diff.diff:.6g} "
            f"(95% CI {diff.ci[0]:.6g} to {diff.ci[1]:.6g}, p = {diff.pvalue:.6g})\n"
        )
    else:
        payload = {"tau": tau, "groups": {}}
        rows = []
        for g in labels:
            sub = ipd.subset(i for i, x in enumerate(ipd.group) if x == g)
            res = rmst(sub.time, sub.event, tau)
            payload["groups"][str(g)] = {"rmst": res.rmst, "se": res.se}
            rows.append({"group": g, "rmst": res.rmst, "se": res.se})
        md = f"# RMST (tau = {tau:g})\n\n" + markdown_table(
            ["group", "RMST", "SE"], [[g, dict(row)["rmst"], dict(row)["se"]] for g, row in zip(labels, rows)]
        )
    _emit(args, csv=csv_text(rows), json=payload, md=md, default=to_json(payload))
    return 0


def _cmd_plot(args) -> int:
    curve = read_curve_csv(args.curve)
    ipd = read_ipd_csv(args.data, args.time_col, args.event_col, args.group_col)
    svg = overlay_km_svg(curve, ipd, title=args.title)
    write_text(svg, args.svg)
    if args.svg != "-":
        print(f"wrote {args.svg}")
    return 0


def _cmd_validate(args) -> int:
    curve = read_curve_csv(args.curve)
    ipd = read_ipd_csv(args.data, args.time_col, args.event_col, args.group_col)
    km = kaplan_meier(ipd.time, ipd.event)
    diffs = [(km.survival_at(t), s, km.survival_at(t) - s) for t, s in curve]
    max_ae = max(abs(d[2]) for d in diffs)
    mean_ae = sum(abs(d[2]) for d in diffs) / len(diffs)
    rmse = (sum(d[2] ** 2 for d in diffs) / max(len(diffs) - 1, 1)) ** 0.5
    passed = max_ae <= args.tolerance
    payload = {
        "n_points": len(diffs),
        "max_abs_error": max_ae,
        "mean_abs_error": mean_ae,
        "rmse": rmse,
        "tolerance": args.tolerance,
        "pass": passed,
    }
    rows = [
        {"time": t, "input_survival": s, "estimated_survival": e, "difference": d}
        for t, s, e, d in [(c[0], c[1], diff[0], diff[2]) for c, diff in zip(curve, diffs)]
    ]
    md = "# KM validation\n\n" + markdown_table(
        ["points", "max |dS|", "mean |dS|", "RMSE", "tolerance", "result"],
        [[len(diffs), f"{max_ae:.6g}", f"{mean_ae:.6g}", f"{rmse:.6g}", args.tolerance, "PASS" if passed else "FAIL"]],
    )
    _emit(args, csv=csv_text(rows), json=payload, md=md, default=(
        f"{'PASS' if passed else 'FAIL'}: max |dS| = {max_ae:.6g} (tolerance {args.tolerance})"
    ))
    return 0 if passed or not args.strict else 1


def _cmd_demo(args) -> int:
    trial = demo_trial()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    report = {"arms": {}, "files": []}
    for name in ("control", "treatment"):
        curve = trial["curves"][name]
        risk = trial["risk_tables"][name]
        result = guyot_reconstruct(curve, risk)
        curve_path = outdir / f"{name}_curve.csv"
        risk_path = outdir / f"{name}_risk.csv"
        ipd_path = outdir / f"{name}_ipd.csv"
        curve_path.write_text(csv_text([{"time": t, "survival": s} for t, s in curve]), encoding="utf-8")
        risk_path.write_text(csv_text([{"time": t, "at_risk": n} for t, n in risk]), encoding="utf-8")
        ipd_path.write_text(csv_text(ipd_rows(result.ipd), ["time", "event"]), encoding="utf-8")
        overlay_path = outdir / f"overlay_{name}.svg"
        overlay_path.write_text(overlay_km_svg(curve, result.ipd, title=f"{name}: digitized vs reconstructed"), encoding="utf-8")
        report["arms"][name] = result.summary()
        report["files"].extend([str(curve_path), str(risk_path), str(ipd_path), str(overlay_path)])

    combined = []
    for name in ("control", "treatment"):
        for row in ipd_rows(trial["arms"][name]):
            combined.append({"time": row["time"], "event": row["event"], "group": name})
    combined_path = outdir / "combined_ipd.csv"
    combined_path.write_text(csv_text(combined, ["time", "event", "group"]), encoding="utf-8")
    report["files"].append(str(combined_path))

    times = trial["grid"]
    counts = {}
    for name in ("control", "treatment"):
        counts[name] = [sum(1 for t in trial["arms"][name].time if t >= g) for g in times]
    rt_path = outdir / "risk_table.svg"
    rt_path.write_text(risk_table_svg(times, counts, title="Number at risk (synthetic trial)"), encoding="utf-8")
    report["files"].append(str(rt_path))

    report_path = outdir / "report.json"
    report_path.write_text(to_json(report), encoding="utf-8")
    report["files"].append(str(report_path))

    if args.json is not None:
        write_text(to_json(report), args.json)
    else:
        print(f"demo written to {outdir}")
        for name, summary in report["arms"].items():
            print(
                f"  {name}: {summary['n_patients']} patients, {summary['n_events']} events, "
                f"max |dS| = {summary['precision']['max_abs_error']:.4g}"
            )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="clinical-ipd",
        description="Guyot IPD reconstruction from digitized Kaplan-Meier curves",
    )
    parser.add_argument("--version", action="version", version=f"clinical-ipd {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("reconstruct", help="reconstruct patient-level data from a digitized curve")
    p.add_argument("-i", "--input", required=True, help="digitized curve CSV (time,survival)")
    p.add_argument("--risk-table", help="numbers-at-risk CSV (time,at_risk)")
    p.add_argument("--total-events", type=int, help="optional total number of events")
    p.add_argument("--total-patients", type=float, help="initial sample size when no risk table is given")
    p.add_argument("-o", "--out", help="write the reconstructed IPD CSV here")
    _add_format_args(p)
    p.set_defaults(func=_cmd_reconstruct)

    p = sub.add_parser("compare", help="Kaplan-Meier, log-rank, Cox and RMST comparison")
    p.add_argument("-d", "--data", required=True, help="IPD CSV (time,event,group)")
    p.add_argument("--time-col")
    p.add_argument("--event-col")
    p.add_argument("--group-col")
    p.add_argument("--tau", type=float, help="RMST horizon (default: largest observed time)")
    _add_format_args(p)
    p.set_defaults(func=_cmd_compare)

    p = sub.add_parser("rmst", help="restricted mean survival time")
    p.add_argument("-d", "--data", required=True, help="IPD CSV (time,event,group)")
    p.add_argument("--tau", type=float, required=True, help="RMST horizon")
    p.add_argument("--time-col")
    p.add_argument("--event-col")
    p.add_argument("--group-col")
    _add_format_args(p)
    p.set_defaults(func=_cmd_rmst)

    p = sub.add_parser("plot", help="overlay digitized and reconstructed KM curves")
    p.add_argument("--curve", required=True, help="digitized curve CSV")
    p.add_argument("-d", "--data", required=True, help="IPD CSV")
    p.add_argument("--time-col")
    p.add_argument("--event-col")
    p.add_argument("--group-col")
    p.add_argument("--svg", default="km_overlay.svg", help="output SVG path ('-' for stdout)")
    p.add_argument("--title", default="Digitized vs reconstructed Kaplan-Meier")
    p.set_defaults(func=_cmd_plot)

    p = sub.add_parser("validate", help="measure KM re-estimation error against the input curve")
    p.add_argument("--curve", required=True, help="digitized curve CSV")
    p.add_argument("-d", "--data", required=True, help="reconstructed IPD CSV")
    p.add_argument("--time-col")
    p.add_argument("--event-col")
    p.add_argument("--group-col")
    p.add_argument("--tolerance", type=float, default=0.02, help="maximum acceptable |dS|")
    p.add_argument("--strict", action="store_true", help="exit with status 1 when validation fails")
    _add_format_args(p)
    p.set_defaults(func=_cmd_validate)

    p = sub.add_parser("demo", help="run the full pipeline on a synthetic two-arm trial")
    p.add_argument("--outdir", default="demo_output")
    p.add_argument("--json", nargs="?", const="-", default=None, metavar="PATH")
    p.set_defaults(func=_cmd_demo)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (ValueError, OSError) as exc:
        print(f"clinical-ipd: error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
