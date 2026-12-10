import math
import numpy as np
import pytest
from scipy import stats
import qualitykit as qk

RNG = np.random.default_rng(42)


def test_capability_individuals_matches_hand_calculation():
    x = np.array([10.02, 9.98, 10.05, 10.01, 9.97, 10.03, 10.00, 9.99, 10.04, 10.02])
    r = qk.capability(x, lsl=9.9, usl=10.1)
    sw = np.mean(np.abs(np.diff(x))) / 1.128
    so = x.std(ddof=1); m = x.mean()
    assert r["Cp"] == pytest.approx(0.2 / (6 * sw))
    assert r["Cpk"] == pytest.approx(min(10.1 - m, m - 9.9) / (3 * sw))
    assert r["Ppk"] == pytest.approx(min(10.1 - m, m - 9.9) / (3 * so))
    ppm = (stats.norm.cdf((9.9 - m) / so) + stats.norm.sf((10.1 - m) / so)) * 1e6
    assert r["ppm_out_of_spec"] == pytest.approx(ppm)


def test_capability_subgroups_and_one_sided():
    s = np.random.default_rng(0).normal(5.0, 0.1, size=(25, 5))
    r = qk.capability(s, lsl=4.6, usl=5.4)
    assert r["sigma_within"] == pytest.approx(np.mean(s.max(1) - s.min(1)) / 2.326)
    one = qk.capability(s, usl=5.4)
    assert one["Cp"] is None and one["Cpk"] == pytest.approx((5.4 - s.mean()) / (3 * r["sigma_within"]))
    # a stable normal process with sigma 0.1 and +-0.4 limits has Cp near 1.33
    assert 1.1 < r["Cp"] < 1.6


def test_imr_limits():
    x = [25.02, 24.98, 25.05, 25.01, 24.97, 25.03, 25.00, 24.99, 25.04, 25.02, 25.13]
    r = qk.imr_limits(x)
    mr = np.mean(np.abs(np.diff(x)))
    assert r["ucl"] == pytest.approx(np.mean(x) + 2.66 * mr)
    assert r["mr_ucl"] == pytest.approx(3.267 * mr)


def test_xbar_r_constants_n5():
    s = RNG.normal(0, 1, size=(30, 5))
    r = qk.xbar_r_limits(s)
    rbar = np.mean(s.max(1) - s.min(1))
    assert r["xbar_ucl"] - r["xbar_center"] == pytest.approx(0.577 * rbar)
    assert r["r_ucl"] == pytest.approx(2.114 * rbar)


def test_western_electric_rules():
    base = [0.0] * 10
    assert qk.western_electric(base + [3.5], 0, 1)[1] == [10]
    assert 12 in qk.western_electric(base + [2.5, 0.5, 2.5], 0, 1)[2]
    assert 14 in qk.western_electric(base + [1.5, 1.5, 0.2, 1.5, 1.5], 0, 1)[3]
    assert qk.western_electric([0.5] * 8, 0, 1)[4] == [7]


def _gauge_data():
    true = np.array([10.05, 9.85, 10.20, 9.98, 10.11, 9.89, 10.04, 10.17, 9.93, 10.08])
    bias = np.array([0.0, 0.015, -0.01])
    return true[None, :, None] + bias[:, None, None] + RNG.normal(0, 0.012, size=(3, 10, 3))


def test_gage_rr_anova_matches_statsmodels():
    pd = pytest.importorskip("pandas"); smf = pytest.importorskip("statsmodels.formula.api")
    sm = pytest.importorskip("statsmodels.api")
    a = _gauge_data()
    df = pd.DataFrame([(o, p, a[o, p, t]) for o in range(3) for p in range(10) for t in range(3)], columns=["op", "part", "y"])
    t = sm.stats.anova_lm(smf.ols("y ~ C(op) * C(part)", df).fit(), typ=2)
    ms = t["sum_sq"] / t["df"]
    ms_o, ms_p, ms_i, ms_e = ms["C(op)"], ms["C(part)"], ms["C(op):C(part)"], ms["Residual"]
    grr = ms_e + max(0, (ms_i - ms_e) / 3) + max(0, (ms_o - ms_i) / 30)
    part = max(0, (ms_p - ms_i) / 9)
    r = qk.gage_rr_anova(a, tolerance=0.4)
    assert r["grr_var"] == pytest.approx(grr)
    assert r["pct_grr_study"] == pytest.approx(100 * math.sqrt(grr / (grr + part)))
    assert r["pct_grr_tolerance"] == pytest.approx(600 * math.sqrt(grr) / 0.4)


def test_gage_rr_average_range_by_hand():
    a = _gauge_data()
    rbar = (a.max(2) - a.min(2)).mean(); ev = rbar * 0.5908
    xd = np.ptp(a.mean(axis=(1, 2))); av = math.sqrt(max(0, (xd * 0.5231) ** 2 - ev ** 2 / 30))
    pv = np.ptp(a.mean(axis=(0, 2))) * 0.3146
    r = qk.gage_rr_average_range(a)
    assert r["EV"] == pytest.approx(ev) and r["AV"] == pytest.approx(av) and r["PV"] == pytest.approx(pv)
    assert r["pct_grr_study"] == pytest.approx(100 * math.hypot(ev, av) / math.hypot(math.hypot(ev, av), pv))


def test_uncertainty_budget_example():
    src = [("cal cert", 1.2, "k2"), ("resolution", 0.5, "rect"), ("repeatability", 0.8, "std"), ("temperature", 1.0, "rect"), ("operator", 0.6, "tri")]
    r = qk.uncertainty_budget(src, tolerance=10)
    uc = math.sqrt(0.6 ** 2 + (0.5 / math.sqrt(3)) ** 2 + 0.8 ** 2 + (1 / math.sqrt(3)) ** 2 + (0.6 / math.sqrt(6)) ** 2)
    assert r["u_c"] == pytest.approx(uc) and r["U"] == pytest.approx(2 * uc)
    assert r["TUR"] == pytest.approx(10 / (2 * uc))
    assert sum(x["share"] for x in r["rows"]) == pytest.approx(1)


def test_sigma_level_six_sigma():
    r = qk.sigma_level(3.4, 1_000_000, 1)
    assert r["sigma"] == pytest.approx(6.0, abs=0.01)


def test_lean_helpers():
    o = qk.oee(480, 60, 30, 800, 776)
    assert o["oee"] == pytest.approx((420 / 480) * (800 * 30 / 60 / 420) * (776 / 800))
    assert qk.takt_time(860 * 60, 820) == pytest.approx(62.93, abs=0.01)
    assert qk.rolled_throughput_yield([98.5, 96.0, 99.2, 94.5, 97.8])["rty"] == pytest.approx(0.8669, abs=1e-4)
    rows = qk.pareto({"a": 10, "b": 30, "c": 60})
    assert [r[0] for r in rows] == ["c", "b", "a"] and rows[-1][3] == pytest.approx(1)
    f = qk.fmea_rank([("x", 7, 4, 5), ("y", 9, 2, 7)])
    assert f[0]["name"] == "x" and f[1]["severity_flag"]


def test_xbar_s_matches_published_constants():
    # ASTM / AIAG tables: n=5 A3 1.427 B3 0 B4 2.089 c4 0.9400; n=25 A3 0.606 B3 0.565 B4 1.435
    s = RNG.normal(0, 1, size=(20, 5))
    r = qk.xbar_s_limits(s)
    assert qk.c4(5) == pytest.approx(0.9400, abs=5e-5)
    assert r["A3"] == pytest.approx(1.427, abs=5e-4) and r["B3"] == 0 and r["B4"] == pytest.approx(2.089, abs=5e-4)
    r25 = qk.xbar_s_limits(RNG.normal(0, 1, size=(10, 25)))
    assert (r25["A3"], r25["B3"], r25["B4"]) == pytest.approx((0.606, 0.565, 1.435), abs=5e-4)


def test_p_chart_by_hand():
    d, n = [4, 6, 3, 18], [200, 250, 150, 200]
    r = qk.p_chart(d, n)
    pbar = 31 / 800
    assert r["center"] == pytest.approx(pbar)
    assert r["ucl"][0] == pytest.approx(pbar + 3 * math.sqrt(pbar * (1 - pbar) / 200))
    assert r["out_of_control"] == [3]           # 18/200 = 0.09 is above its UCL of 0.0797


def test_np_c_u_charts_by_hand():
    r = qk.np_chart([3, 5, 4, 2, 6], 100)
    assert r["center"] == pytest.approx(4.0) and r["ucl"] == pytest.approx(4 + 3 * math.sqrt(4 * 0.96))
    c = qk.c_chart([2, 4, 3, 5, 1, 15])
    assert c["center"] == pytest.approx(5.0) and c["ucl"] == pytest.approx(5 + 3 * math.sqrt(5)) and c["out_of_control"] == [5]
    u = qk.u_chart([10, 12, 30], [5, 6, 5])
    assert u["center"] == pytest.approx(52 / 16) and u["ucl"][1] == pytest.approx(52 / 16 + 3 * math.sqrt(52 / 16 / 6))


def test_two_proportion_matches_statsmodels():
    from statsmodels.stats.proportion import proportions_ztest
    r = qk.two_proportion_test(120, 3000, 80, 3200)
    z, p = proportions_ztest([120, 80], [3000, 3200])
    assert r["z"] == pytest.approx(z) and r["p_value"] == pytest.approx(p)
    assert r["ci_low"] < r["difference"] < r["ci_high"]


def test_sampling_plan_n50_c1():
    # same numbers as the site's OC curve calculator: 0.72% accepted 95% of the time, LTPD 7.56%
    r = qk.sampling_plan(50, 1)
    assert r["p_at_95_accept"] == pytest.approx(0.0072, abs=5e-5) and r["ltpd"] == pytest.approx(0.0756, abs=5e-5)
    assert qk.oc_curve(50, 1, 0.0) == pytest.approx(1.0)
