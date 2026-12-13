#!/usr/bin/env Rscript
# Cross-verification harness for clinical-ipd (R 4.6.1 + survival).
# Usage: Rscript r_verify.R <ipd.csv> <tau> <out.json>
# The input CSV must have columns time, status (0/1) and group (two levels).

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 3) {
  stop("usage: Rscript r_verify.R <ipd.csv> <tau> <out.json>")
}
ipd_path <- args[[1]]
tau <- as.numeric(args[[2]])
out_path <- args[[3]]

suppressPackageStartupMessages(library(survival))
d <- read.csv(ipd_path, stringsAsFactors = FALSE)
if (!all(c("time", "status", "group") %in% names(d))) {
  stop("input must contain time, status and group columns")
}
d$status <- as.integer(d$status)
d$group <- as.factor(d$group)

fit <- survfit(Surv(time, status) ~ group, data = d)
groups <- sub("^group=", "", names(fit$strata))
if (length(groups) != 2) stop("exactly two groups are required")

grid <- sort(unique(c(0, d$time)))
sm <- summary(fit, times = grid, extend = TRUE)

json_num <- function(x) {
  if (length(x) != 1) stop("json_num expects a scalar")
  if (is.na(x) || is.nan(x) || is.infinite(x)) return("null")
  sprintf("%.17g", x)
}
json_str <- function(s) paste0('"', gsub('"', '\\\\"', s), '"')
json_vec <- function(v, fun = json_num) paste0("[", paste(vapply(v, fun, ""), collapse = ","), "]")

# Kaplan-Meier survival and Greenwood standard errors at the grid.
km_blocks <- c()
for (j in seq_along(groups)) {
  keep <- which(as.character(sm$strata) == paste0("group=", groups[j]))
  surv <- sm$surv[keep]
  se <- sm$std.err[keep]
  km_blocks <- c(
    km_blocks,
    paste0(
      json_str(groups[j]), ':{"times":', json_vec(grid),
      ',"surv":', json_vec(surv), ',"se":', json_vec(se), "}"
    )
  )
}

# Weighted log-rank tests.
lr_blocks <- c()
for (rho in c(0, 0.5, 1)) {
  sd <- survdiff(Surv(time, status) ~ group, data = d, rho = rho)
  lr_blocks <- c(
    lr_blocks,
    paste0(
      json_str(format(rho, trim = TRUE, scientific = FALSE)), ':{"chisq":',
      json_num(sd$chisq), ',"pvalue":', json_num(sd$pvalue),
      ',"observed":', json_vec(as.numeric(sd$obs)),
      ',"expected":', json_vec(as.numeric(sd$exp)), "}"
    )
  )
}

# Cox proportional hazards (Efron ties, R default).
cox <- coxph(Surv(time, status) ~ group, data = d, ties = "efron")
b <- as.numeric(coef(cox))
se <- as.numeric(sqrt(diag(vcov(cox))))
ci <- exp(confint(cox))
cox_block <- paste0(
  '{"coef":', json_vec(b), ',"se":', json_vec(se),
  ',"hr":', json_vec(exp(b)),
  ',"lower":', json_vec(ci[, 1]), ',"upper":', json_vec(ci[, 2]),
  ',"loglik":', json_num(as.numeric(logLik(cox))), "}"
)

# Restricted mean survival time at tau (survfit's rmean, truncated if needed).
rm <- suppressWarnings(summary(fit, rmean = tau))
tab <- rm$table
if (is.null(dim(tab))) tab <- matrix(tab, nrow = 1)
rmean_vals <- as.numeric(tab[, "rmean"])
se_mean_vals <- as.numeric(tab[, "se(rmean)"])
rmst_block <- paste0(
  '{"tau":', json_num(tau),
  ',"rmean":', json_vec(rmean_vals),
  ',"se":', json_vec(se_mean_vals), "}"
)

json <- paste0(
  '{"r_version":', json_str(R.version.string),
  ',"survival_version":', json_str(as.character(packageVersion("survival"))),
  ',"n":', nrow(d),
  ',"events":', sum(d$status),
  ',"groups":', json_vec(groups, json_str),
  ',"km":{', paste(km_blocks, collapse = ","), "}",
  ',"logrank":{', paste(lr_blocks, collapse = ","), "}",
  ',"cox":', cox_block,
  ',"rmst":', rmst_block, "}"
)

writeLines(json, out_path)
cat(json, "\n")
