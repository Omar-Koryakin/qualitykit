"""Attribute control charts (p, np, c, u), a two-proportion test and acceptance sampling OC curves."""
import numpy as np
from scipy import stats, optimize
from ._util import plain


def _out(x, lcl, ucl):
    x, lcl, ucl = np.asarray(x, float), np.broadcast_to(lcl, np.shape(x)), np.broadcast_to(ucl, np.shape(x))
    return np.where((x > ucl) | (x < lcl))[0].tolist()


def p_chart(defectives, sample_sizes):
    """p chart: fraction defective per sample. Limits move with each sample size."""
    d, n = np.asarray(defectives, float), np.asarray(sample_sizes, float)
    p, pbar = d / n, d.sum() / n.sum()
    s = np.sqrt(pbar * (1 - pbar) / n)
    ucl, lcl = pbar + 3 * s, np.clip(pbar - 3 * s, 0, None)
    return plain({"p": p.tolist(), "center": pbar, "ucl": ucl.tolist(), "lcl": lcl.tolist(),
                  "out_of_control": _out(p, lcl, ucl)})


def np_chart(defectives, sample_size):
    """np chart: number of defective units, all samples the same size."""
    d = np.asarray(defectives, float); n = float(sample_size)
    pbar = d.mean() / n; c = n * pbar; s = np.sqrt(c * (1 - pbar))
    return plain({"center": c, "ucl": c + 3 * s, "lcl": max(0.0, c - 3 * s), "p_bar": pbar,
                  "out_of_control": _out(d, max(0.0, c - 3 * s), c + 3 * s)})


def c_chart(counts):
    """c chart: number of defects per unit, same area of opportunity each time."""
    x = np.asarray(counts, float); c = x.mean()
    return plain({"center": c, "ucl": c + 3 * np.sqrt(c), "lcl": max(0.0, c - 3 * np.sqrt(c)),
                  "out_of_control": _out(x, max(0.0, c - 3 * np.sqrt(c)), c + 3 * np.sqrt(c))})


def u_chart(counts, units):
    """u chart: defects per unit when the number of units inspected changes."""
    x, n = np.asarray(counts, float), np.asarray(units, float)
    u, ubar = x / n, x.sum() / n.sum()
    s = np.sqrt(ubar / n)
    ucl, lcl = ubar + 3 * s, np.clip(ubar - 3 * s, 0, None)
    return plain({"u": u.tolist(), "center": ubar, "ucl": ucl.tolist(), "lcl": lcl.tolist(),
                  "out_of_control": _out(u, lcl, ucl)})


def two_proportion_test(x1, n1, x2, n2, confidence=0.95):
    """Is proportion 1 different from proportion 2? Pooled z-test, two-sided, with an unpooled CI of p1 - p2."""
    p1, p2 = x1 / n1, x2 / n2
    pp = (x1 + x2) / (n1 + n2)
    z = (p1 - p2) / np.sqrt(pp * (1 - pp) * (1 / n1 + 1 / n2))
    se = np.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
    k = stats.norm.ppf(0.5 + confidence / 2)
    return plain({"p1": p1, "p2": p2, "difference": p1 - p2, "z": z, "p_value": 2 * stats.norm.sf(abs(z)),
                  "ci_low": p1 - p2 - k * se, "ci_high": p1 - p2 + k * se})


def oc_curve(n, c, p):
    """Probability of accepting a lot (binomial) for sample size n, acceptance number c, at fraction defective p."""
    return stats.binom.cdf(c, n, np.asarray(p, float))


def sampling_plan(n, c, producer_risk=0.05, consumer_risk=0.10):
    """The quality levels a single sampling plan protects: the fraction defective accepted 95% of the time
    (AQL side, producer's risk 5%) and the one accepted only 10% of the time (LTPD, consumer's risk 10%)."""
    f = lambda target: optimize.brentq(lambda p: stats.binom.cdf(c, n, p) - target, 1e-12, 1 - 1e-12)
    return plain({"n": n, "c": c, "p_at_95_accept": f(1 - producer_risk), "ltpd": f(consumer_risk)})
