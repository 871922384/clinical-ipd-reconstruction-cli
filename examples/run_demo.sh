#!/usr/bin/env bash
set -euo pipefail

# Run from the repository root.
clinical-ipd reconstruct -i examples/demo_curve_control.csv \
  --risk-table examples/demo_risk_control.csv \
  --csv examples/control_ipd.csv --md examples/control_report.md

clinical-ipd plot --curve examples/demo_curve_control.csv \
  -d examples/control_ipd.csv --svg examples/control_overlay.svg

clinical-ipd validate --curve examples/demo_curve_control.csv \
  -d examples/control_ipd.csv --tolerance 0.02 --strict

clinical-ipd demo --outdir examples/demo_output
