# clinical-ipd

[![CI](https://github.com/871922384/clinical-ipd-reconstruction-cli/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/871922384/clinical-ipd-reconstruction-cli/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)
![R](https://img.shields.io/badge/R-4.6.1-276DC3)
![License](https://img.shields.io/badge/license-MIT-green)
![Runtime dependencies](https://img.shields.io/badge/runtime%20dependencies-none-brightgreen)

Reconstruct individual patient data (IPD) from digitized Kaplan-Meier curves with
the Guyot et al. (2012) algorithm, then validate the reconstruction and estimate
treatment effects with a pure-stdlib Python toolkit. Every statistical engine is
cross-verified against R 4.6.1 / `survival` 3.8.6 to a **1e-6** absolute tolerance.

## Why

Published trials often report only a Kaplan-Meier curve and a numbers-at-risk
table. The iterative algorithm of Guyot et al. recovers a patient-level
`(time, event)` dataset that reproduces the published curve. That IPD makes it
possible to pool trials in meta-analyses, re-estimate hazard ratios and RMST, and
run sensitivity analyses without access to the original data.

`clinical-ipd` implements the full workflow with **no runtime dependencies** —
only the Python standard library.

## Features

- **Guyot reconstruction** from digitized `(time, survival)` points plus
  numbers-at-risk intervals, with optional total-events and sample-size
  constraints.
- **Kaplan-Meier re-estimation** with Greenwood variance and log-transformed
  confidence intervals, plus `max |ΔS|`, MAE and RMSE reconstruction diagnostics.
- **Cox proportional hazards** with Efron (default) or Breslow ties, Wald tests
  and 95% hazard-ratio intervals.
- **Weighted log-rank tests**: log-rank (`ρ = 0`), Tarone-Ware (`ρ = 0.5`) and
  Wilcoxon/Peto-Peto (`ρ = 1`).
- **RMST** and RMST difference with Greenwood-type variance.
- **Dependency-free SVG**: digitized-vs-reconstructed KM overlay and a
  numbers-at-risk table.
- **CLI**: `reconstruct`, `compare`, `rmst`, `plot`, `validate`, `demo` with
  `--csv`, `--json`, `--md` and `--svg` output.
- **278 pytest tests** and an R cross-verification harness run on every push.

## Installation

Requires Python 3.10 or newer. R is only needed to run the parity tests.

```bash
git clone https://github.com/871922384/clinical-ipd-reconstruction-cli.git
cd clinical-ipd-reconstruction-cli
python -m pip install .
```

Or install the wheel attached to the `v1.0.0` GitHub release:

```bash
pip install clinical_ipd-1.0.0-py3-none-any.whl
```

For development (tests, build, twine):

```bash
python -m venv .venv
.venv/bin/pip install -e ".[dev]"
```

## Quick start

### Library

```python
from clinical_ipd import guyot_reconstruct, kaplan_meier, cox_ph, survdiff, rmst_diff, overlay_km_svg

# Digitized curve: (time, survival probability)
curve = [(0, 1.0), (6, 0.90), (12, 0.80), (18, 0.70), (24, 0.60), (36, 0.50)]

# Numbers at risk: (time, n_at_risk)
risk = [(0, 100), (12, 80), (24, 50)]

result = guyot_reconstruct(curve, risk, total_events=37)
print(result.ipd.n, result.ipd.events)          # 100 37
print(result.precision["max_abs_error"])        # ~0.005

km = kaplan_meier(result.ipd.time, result.ipd.event)
svg = overlay_km_svg(curve, result.ipd)
open("overlay.svg", "w").write(svg)
```

Two-arm comparison:

```python
from clinical_ipd import cox_ph, rmst_diff, survdiff

logrank = survdiff(times, events, groups)                 # rho=0 by default
tarone  = survdiff(times, events, groups, rho=0.5)
wilcox  = survdiff(times, events, groups, rho=1.0)

design = [[1.0 if g == "treatment" else 0.0] for g in groups]
cox = cox_ph(times, events, design, names=["treatment vs control"])
print(cox.hr[0], cox.ci()[0], cox.p_values[0])

diff = rmst_diff(times, events, groups, tau=24)
print(diff.diff, diff.ci, diff.pvalue)
```

### CLI

```bash
# Reconstruct IPD and write CSV + Markdown report
clinical-ipd reconstruct -i examples/demo_curve.csv \
  --risk-table examples/demo_risk_table.csv \
  --csv reconstructed_ipd.csv --md reconstruction_report.md

# Compare two arms
clinical-ipd compare -d combined_ipd.csv --tau 24 --md comparison.md
clinical-ipd compare -d combined_ipd.csv --json comparison.json

# RMST only
clinical-ipd rmst -d combined_ipd.csv --tau 24 --csv

# Overlay the digitized and reconstructed curves
clinical-ipd plot --curve examples/demo_curve.csv -d reconstructed_ipd.csv --svg overlay.svg

# Check KM re-estimation error (exit code 1 with --strict when above tolerance)
clinical-ipd validate --curve examples/demo_curve.csv -d reconstructed_ipd.csv --tolerance 0.02 --strict

# End-to-end demo on a deterministic synthetic two-arm trial
clinical-ipd demo --outdir demo_output
```

`python -m clinical_ipd ...` is equivalent to the `clinical-ipd` entry point.

## Input formats

| File | Required columns | Accepted aliases |
| --- | --- | --- |
| Digitized curve | `time,survival` | `t`, `surv`, `s`, `probability` |
| Numbers at risk | `time,at_risk` | `t`, `n_at_risk`, `nrisk`, `n_risk` |
| IPD | `time,event[,group]` | `t`, `status`, `arm`, `treatment`, `treat` |

Survival probabilities must be in `[0, 1]` (use `survival`, not percentages).
Risk-table times must start at 0 and the counts must be non-increasing.

## Algorithm

For consecutive numbers-at-risk intervals, the implementation follows Guyot
et al. (2012):

1. Normalize the digitized curve: sort, collapse duplicate times, enforce a
   non-increasing step function and anchor the start at `(0, 1)`.
2. Insert curve points at risk-table boundaries using the step function.
3. For each interval, estimate the number of events at every curve point from
   the conditional survival drop:
   `d_k = round(n_k * (1 - S_k / S_last_event))`.
4. Calibrate the number of censored patients iteratively so that the
   reconstructed number at risk at the next boundary matches the published
   risk table.
5. For the terminal interval, assume the censoring rate observed in earlier
   intervals; the optional total-events constraint caps terminal censoring.
6. Emit one row per event (at the curve time) and per censored patient (at the
   interval midpoint), then reconcile rounding leaks by adjusting censoring
   rows only.
7. Re-fit the KM curve and report `max |ΔS|`, mean absolute error and RMSE
   against the digitized input.

## Cross-verification against R 4.6.1

`tests/r_verify.R` reconstructs Kaplan-Meier estimates, Greenwood standard
errors, weighted log-rank statistics, Cox estimates and RMST with
`survival::survfit`, `survival::survdiff` and `survival::coxph` on the same IPD,
and the pytest suite enforces an absolute tolerance of `1e-6` on the observed
differences.

| Quantity | R reference | Max abs difference |
| --- | --- | --- |
| KM survival `S(t)` | `survfit` | `1.1e-16` |
| Greenwood standard error | `survfit` | `5.6e-17` |
| Log-rank χ² (`ρ = 0, 0.5, 1`) | `survdiff` | `7.3e-14` |
| Cox coefficient | `coxph(ties="efron")` | `2.8e-15` |
| Cox standard error | `coxph` | `1.1e-16` |
| RMST | `survfit(rmean=)` | `1.1e-14` |
| RMST standard error | `survfit(rmean=)` | `6.7e-16` |

Measured on three fixtures: 240 observed patients, 240 reconstructed patients
and a 20-patient dataset with heavy tied event times. R 4.6.1, `survival` 3.8.6.
The CI matrix repeats this comparison on Python 3.10, 3.11 and 3.12.

## Testing

```bash
.venv/bin/python -m pytest -q
```

- 278 tests covering reconstruction, KM, log-rank family, Cox, RMST, SVG,
  I/O, the CLI and validation.
- Tests that need R are skipped automatically when `Rscript` or the `survival`
  package is unavailable; CI installs R 4.6.1 and runs them.
- Build and metadata checks:

```bash
python -m build
twine check dist/*
```

## Project layout

```
src/clinical_ipd/
  reconstruct.py   Guyot iterative reconstruction
  km.py            Kaplan-Meier, Greenwood variance, log-log CI
  survdiff.py      log-rank / Tarone-Ware / Wilcoxon
  cox.py           Cox PH (Newton-Raphson, Efron/Breslow ties)
  rmst.py          RMST and RMST difference
  svg.py           zero-dependency SVG plotters
  io.py            CSV / JSON / Markdown helpers
  cli.py           argparse CLI
  datasets.py      deterministic synthetic trial for demos and tests
tests/
  r_verify.R       R 4.6.1 cross-verification harness
  test_*.py        278 pytest tests
examples/          example curve and risk-table CSVs
```

## Compliance and disclaimer

- Reconstructing IPD from a published figure may be restricted by the original
  article's license or the publisher's terms. You are responsible for ensuring
  that you have the right to digitize and reuse the source data, and for citing
  the original trial publication.
- If you use this software, cite the method: Guyot P, Ades AE, Ouwens MJNM,
  Welton NJ. *Enhanced secondary analysis of survival data: reconstructing the
  data from published Kaplan-Meier survival curves.* BMC Med Res Methodol.
  2012;12:9. doi:10.1186/1471-2288-12-9.
- This package is a research tool. It is not a medical device, has not been
  validated for clinical decision-making, and is provided without warranty of
  any kind under the MIT license.
- Digitized coordinates and reconstructed event times are estimates. Always
  report reconstruction diagnostics (`max |ΔS|`, MAE, RMSE) and run sensitivity
  analyses.

## Citation

See [`CITATION.cff`](CITATION.cff). Software citation:

```text
clinical-ipd contributors. clinical-ipd: Individual Patient Data Reconstruction
from Digitized Kaplan-Meier Curves (v1.0.0). 2026.
https://github.com/871922384/clinical-ipd-reconstruction-cli
```

## License

MIT — see [`LICENSE`](LICENSE).
