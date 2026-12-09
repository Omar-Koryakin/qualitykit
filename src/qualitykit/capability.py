from ._util import plain
import numpy as np
from scipy.stats import norm
from .constants import D2


def capability(data, lsl=None, usl=None, subgroup_size=None):
    """Cp, Cpk, Pp, Ppk and expected ppm out of spec.

    data: 1-D readings in time order, or a 2-D array (one row per subgroup).
    Within-subgroup sigma: R-bar / d2 for subgroups, or MR-bar / 1.128 for individuals.
    Overall sigma: the sample standard deviation. One-sided specs are allowed (lsl or usl None).
    """
    x = np.asarray(data, dtype=float)
    if x.ndim == 1 and subgroup_size:
        n = len(x) // subgroup_size * subgroup_size
        x = x[:n].reshape(-1, subgroup_size)
    if x.ndim == 2:
        k = x.shape[1]
        sigma_within = np.mean(x.max(1) - x.min(1)) / D2[k]
        flat = x.ravel()
    else:
        sigma_within = np.mean(np.abs(np.diff(x))) / D2[2]
        flat = x
    if lsl is None and usl is None:
        raise ValueError("give at least one specification limit")
    mean, sigma_overall = flat.mean(), flat.std(ddof=1)
    out = {"n": flat.size, "mean": mean, "sigma_within": sigma_within, "sigma_overall": sigma_overall}
    for tag, s in (("C", sigma_within), ("P", sigma_overall)):
        upper = (usl - mean) / (3 * s) if usl is not None else np.inf
        lower = (mean - lsl) / (3 * s) if lsl is not None else np.inf
        out[f"{tag}p"] = (usl - lsl) / (6 * s) if lsl is not None and usl is not None else None
        out[f"{tag}pk"] = min(upper, lower)
    below = norm.cdf((lsl - mean) / sigma_overall) if lsl is not None else 0.0
    above = norm.sf((usl - mean) / sigma_overall) if usl is not None else 0.0
    out["ppm_out_of_spec"] = (below + above) * 1e6
    return plain(out)
