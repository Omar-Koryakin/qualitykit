from ._util import plain
import math
import numpy as np
from .constants import K1, K2, K3


def _cube(data):
    a = np.asarray(data, dtype=float)
    if a.ndim != 3:
        raise ValueError("data must be operators x parts x trials")
    return a


def gage_rr_anova(data, tolerance=None):
    """Gage R&R by two-way ANOVA with interaction. data[operator][part][trial].

    Returns variance components and %GRR of study variation (and of tolerance with 6 sigma).
    Negative variance components are set to zero, as in the AIAG MSA manual.
    """
    a = _cube(data); o, p, r = a.shape
    gm = a.mean()
    ss_o = p * r * ((a.mean(axis=(1, 2)) - gm) ** 2).sum()
    ss_p = o * r * ((a.mean(axis=(0, 2)) - gm) ** 2).sum()
    cell = a.mean(axis=2)
    ss_e = ((a - cell[:, :, None]) ** 2).sum()
    ss_i = ((a - gm) ** 2).sum() - ss_o - ss_p - ss_e
    ms_o, ms_p, ms_i, ms_e = ss_o / (o - 1), ss_p / (p - 1), ss_i / ((o - 1) * (p - 1)), ss_e / (o * p * (r - 1))
    ev = ms_e
    inter = max(0.0, (ms_i - ms_e) / r)
    op = max(0.0, (ms_o - ms_i) / (p * r))
    part = max(0.0, (ms_p - ms_i) / (o * r))
    grr = ev + op + inter; total = grr + part
    out = {"repeatability_var": ev, "operator_var": op, "interaction_var": inter, "grr_var": grr, "part_var": part,
           "pct_grr_study": 100 * math.sqrt(grr / total), "ndc": math.floor(1.41 * math.sqrt(part / grr)) if grr else None}
    if tolerance:
        out["pct_grr_tolerance"] = 100 * 6 * math.sqrt(grr) / tolerance
    return plain(out)


def gage_rr_average_range(data, tolerance=None):
    """Gage R&R by the AIAG average and range method (2 or 3 operators and trials, 2 to 10 parts)."""
    a = _cube(data); o, p, r = a.shape
    rbar = (a.max(2) - a.min(2)).mean()
    xdiff = np.ptp(a.mean(axis=(1, 2)))
    rp = np.ptp(a.mean(axis=(0, 2)))
    ev = rbar * K1[r]
    av = math.sqrt(max(0.0, (xdiff * K2[o]) ** 2 - ev ** 2 / (p * r)))
    grr = math.hypot(ev, av); pv = rp * K3[p]; tv = math.hypot(grr, pv)
    out = {"EV": ev, "AV": av, "GRR": grr, "PV": pv, "TV": tv, "pct_grr_study": 100 * grr / tv,
           "ndc": math.floor(1.41 * pv / grr)}
    if tolerance:
        out["pct_grr_tolerance"] = 100 * 6 * grr / tolerance
    return plain(out)
