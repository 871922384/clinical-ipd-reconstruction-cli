# Changelog

All notable changes to this project are documented here.

## [1.0.0] - 2026-12-13

### Added
- Exact Guyot et al. (2012) iterative Kaplan-Meier to IPD reconstruction from
  digitized `(time, survival)` coordinates and numbers-at-risk intervals. Supports
  an optional total-events constraint and an optional initial sample size.
- Kaplan-Meier re-estimation with Greenwood variance and log-transformed
  confidence intervals, plus `max |ΔS|` / MAE / RMSE reconstruction diagnostics.
- Cox proportional hazards regression with Efron and Breslow ties, Wald tests
  and 95% hazard-ratio intervals.
- Log-rank, Tarone-Ware (`rho = 0.5`) and Wilcoxon/Peto-Peto (`rho = 1`) tests.
- Restricted mean survival time and RMST difference with Greenwood-type
  variance.
- Dependency-free SVG plotters: digitized-vs-reconstructed KM overlay and
  numbers-at-risk table.
- `clinical-ipd` CLI with `reconstruct`, `compare`, `rmst`, `plot`, `validate`
  and `demo` subcommands, each with `--csv`, `--json`, `--md` and `--svg`
  output.
- R 4.6.1 cross-verification harness (`tests/r_verify.R`) covering KM survival,
  Greenwood SE, weighted log-rank χ², Cox coefficient/SE and RMST.
- 278 pytest tests, including parity tests enforcing a `1e-6` absolute
  tolerance against `survival` 3.8.6.
- Wheel and sdist build, `twine check`, GitHub Actions matrix on Python
  3.10/3.11/3.12 with R 4.6.1.
