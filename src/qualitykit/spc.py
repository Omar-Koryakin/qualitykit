from ._util import plain
import numpy as np
from .constants import A2, D3, D4
from scipy.special import gammaln


def imr_limits(x):
    """Individuals and moving range chart limits."""
    x = np.asarray(x, dtype=float)
    mr = np.abs(np.diff(x)); mrbar = mr.mean(); c = x.mean()
    return plain({"center": c, "ucl": c + 2.66 * mrbar, "lcl": c - 2.66 * mrbar,
            "mr_bar": mrbar, "mr_ucl": 3.267 * mrbar, "sigma": mrbar / 1.128,
            "out_of_control": np.where((x > c + 2.66 * mrbar) | (x < c - 2.66 * mrbar))[0].tolist()})


def xbar_r_limits(subgroups):
    """X-bar and R chart limits from a 2-D array (one row per subgroup of equal size 2 to 10)."""
    s = np.asarray(subgroups, dtype=float); n = s.shape[1]
    xbar, r = s.mean(1), s.max(1) - s.min(1)
    xbb, rbar = xbar.mean(), r.mean()
    return plain({"xbar_center": xbb, "xbar_ucl": xbb + A2[n] * rbar, "xbar_lcl": xbb - A2[n] * rbar,
            "r_center": rbar, "r_ucl": D4[n] * rbar, "r_lcl": D3[n] * rbar,
            "out_of_control": np.where((xbar > xbb + A2[n] * rbar) | (xbar < xbb - A2[n] * rbar))[0].tolist()})


def western_electric(x, center, sigma):
    """Indexes of points breaking the four Western Electric rules.

    1: one point beyond 3 sigma. 2: two of three beyond 2 sigma on one side.
    3: four of five beyond 1 sigma on one side. 4: eight in a row on one side.
    The index reported is the last point of the run.
    """
    z = (np.asarray(x, dtype=float) - center) / sigma
    hits = {1: [], 2: [], 3: [], 4: []}
    for i in range(len(z)):
        if abs(z[i]) > 3: hits[1].append(i)
        for side in (1, -1):
            w3, w5, w8 = z[max(0, i - 2):i + 1] * side, z[max(0, i - 4):i + 1] * side, z[max(0, i - 7):i + 1] * side
            if len(w3) == 3 and (w3 > 2).sum() >= 2 and z[i] * side > 2: hits[2].append(i)
            if len(w5) == 5 and (w5 > 1).sum() >= 4 and z[i] * side > 1: hits[3].append(i)
            if len(w8) == 8 and (w8 > 0).all(): hits[4].append(i)
    return {k: sorted(set(v)) for k, v in hits.items()}


def c4(n):
    """Bias constant c4 for the sample standard deviation, any n of 2 or more."""
    return float(np.sqrt(2 / (n - 1)) * np.exp(gammaln(n / 2) - gammaln((n - 1) / 2)))


def xbar_s_limits(subgroups):
    """X-bar and S chart limits from a 2-D array (one row per subgroup, equal size, best for n above 10).

    A3, B3 and B4 are computed from c4, so any subgroup size works.
    """
    s = np.asarray(subgroups, dtype=float); n = s.shape[1]
    xbar, sd = s.mean(1), s.std(1, ddof=1)
    xbb, sbar, k = xbar.mean(), sd.mean(), c4(n)
    a3, w = 3 / (k * np.sqrt(n)), 3 * np.sqrt(1 - k * k) / k
    return plain({"xbar_center": xbb, "xbar_ucl": xbb + a3 * sbar, "xbar_lcl": xbb - a3 * sbar,
                  "s_center": sbar, "s_ucl": (1 + w) * sbar, "s_lcl": max(0.0, 1 - w) * sbar,
                  "sigma": sbar / k, "A3": a3, "B3": max(0.0, 1 - w), "B4": 1 + w,
                  "out_of_control": np.where((xbar > xbb + a3 * sbar) | (xbar < xbb - a3 * sbar))[0].tolist()})
