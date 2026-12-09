import math
from scipy.stats import norm


def oee(planned_min, stop_min, ideal_cycle_s, total_count, good_count):
    run = planned_min - stop_min
    a = run / planned_min
    p = total_count * ideal_cycle_s / 60 / run
    q = good_count / total_count
    return {"availability": a, "performance": p, "quality": q, "oee": a * p * q}


def takt_time(available_s, demand):
    return available_s / demand


def rolled_throughput_yield(yields):
    y = [v / 100 if v > 1 else v for v in yields]
    rty = math.prod(y)
    return {"rty": rty, "normalised_yield": rty ** (1 / len(y)), "dpu": -math.log(rty)}


def sigma_level(defects, units, opportunities, shift=1.5):
    dpo = defects / (units * opportunities)
    return {"dpmo": dpo * 1e6, "yield": 1 - dpo, "sigma": norm.ppf(1 - dpo) + shift}


def pareto(counts):
    """counts: dict category -> count. Returns rows sorted largest first with cumulative share."""
    total = sum(counts.values()); run = 0; rows = []
    for k, v in sorted(counts.items(), key=lambda kv: -kv[1]):
        run += v; rows.append((k, v, v / total, run / total))
    return rows


def fmea_rank(items):
    """items: list of (name, S, O, D). Sorted by RPN, then severity; flags severity 9-10."""
    rows = [{"name": n, "S": s, "O": o, "D": d, "RPN": s * o * d, "severity_flag": s >= 9} for n, s, o, d in items]
    return sorted(rows, key=lambda r: (-r["RPN"], -r["S"]))
