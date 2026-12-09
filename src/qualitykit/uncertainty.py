import math

DIVISORS = {"normal": 1.0, "std": 1.0, "k2": 2.0, "rect": math.sqrt(3), "rectangular": math.sqrt(3),
            "tri": math.sqrt(6), "triangular": math.sqrt(6), "u": math.sqrt(2)}


def uncertainty_budget(sources, k=2.0, tolerance=None):
    """GUM-style budget for uncorrelated inputs.

    sources: list of (name, value, distribution[, sensitivity]). distribution is one of
    std, k2, rect, tri, u (U-shaped). Returns each standard uncertainty, the combined u_c,
    the expanded U = k * u_c and, with a tolerance (half-width), the test uncertainty ratio.
    """
    rows = []
    for s in sources:
        name, value, dist = s[:3]; c = s[3] if len(s) > 3 else 1.0
        u = abs(c) * value / DIVISORS[dist]
        rows.append({"source": name, "value": value, "distribution": dist, "u": u})
    uc = math.sqrt(sum(r["u"] ** 2 for r in rows))
    for r in rows:
        r["share"] = r["u"] ** 2 / uc ** 2 if uc else 0.0
    out = {"rows": rows, "u_c": uc, "U": k * uc, "k": k}
    if tolerance:
        out["TUR"] = tolerance / (k * uc)
    return out
