"""clinical-ipd: Guyot IPD reconstruction and survival validation.

Pure-stdlib Python toolkit for reconstructing individual patient data from
digitized Kaplan-Meier curves and validating the result with Kaplan-Meier
re-estimation, Cox proportional hazards, weighted log-rank tests and RMST.
"""

from .cox import CoxResult, cox_ph
from .datasets import demo_curve, demo_ipd, demo_risk_table, demo_trial
from .km import KMResult, kaplan_meier, survival_at
from .models import IPD, ReconstructionResult
from .reconstruct import guyot_reconstruct
from .rmst import RMSTDiffResult, RMSTResult, rmst, rmst_diff, rmst_from_km
from .survdiff import (
    SurvDiffResult,
    logrank_test,
    survdiff,
    tarone_ware_test,
    wilcoxon_test,
)
from .svg import overlay_km_svg, risk_table_svg

__version__ = "1.0.0"

__all__ = [
    "IPD",
    "KMResult",
    "CoxResult",
    "RMSTResult",
    "RMSTDiffResult",
    "SurvDiffResult",
    "ReconstructionResult",
    "guyot_reconstruct",
    "kaplan_meier",
    "survival_at",
    "cox_ph",
    "survdiff",
    "logrank_test",
    "wilcoxon_test",
    "tarone_ware_test",
    "rmst",
    "rmst_diff",
    "rmst_from_km",
    "overlay_km_svg",
    "risk_table_svg",
    "demo_trial",
    "demo_curve",
    "demo_ipd",
    "demo_risk_table",
    "__version__",
]
