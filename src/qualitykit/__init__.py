"""qualitykit: small, tested functions for everyday quality engineering.

Capability (Cp, Cpk, Pp, Ppk), control chart limits (I-MR, X-bar R), Gage R&R (ANOVA and
average-and-range), measurement uncertainty budgets, FMEA ranking, Pareto, OEE, takt time,
rolled throughput yield and DPMO / sigma level. Only NumPy and SciPy are needed.
"""
from .capability import capability
from .spc import imr_limits, xbar_r_limits, western_electric
from .msa import gage_rr_anova, gage_rr_average_range
from .uncertainty import uncertainty_budget
from .lean import oee, takt_time, rolled_throughput_yield, sigma_level, pareto, fmea_rank

__all__ = ["capability", "imr_limits", "xbar_r_limits", "western_electric", "gage_rr_anova",
           "gage_rr_average_range", "uncertainty_budget", "oee", "takt_time",
           "rolled_throughput_yield", "sigma_level", "pareto", "fmea_rank"]
__version__ = "0.1.0"
