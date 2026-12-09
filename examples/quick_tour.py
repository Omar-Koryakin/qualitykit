"""Run: python examples/quick_tour.py"""
import numpy as np
import qualitykit as qk

rng = np.random.default_rng(7)
discs = rng.normal(1.80, 0.012, size=(40, 5))          # 40 subgroups of 5 brake discs
print("Capability:", {k: round(v, 3) for k, v in qk.capability(discs, lsl=1.75, usl=1.85).items() if v is not None})
print("X-bar R:", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in qk.xbar_r_limits(discs).items()})

true = np.linspace(1.76, 1.84, 10)
gauge = true[None, :, None] + np.array([0, 0.004, -0.003])[:, None, None] + rng.normal(0, 0.003, (3, 10, 3))
print("Gage R&R (ANOVA):", {k: round(v, 2) for k, v in qk.gage_rr_anova(gauge, tolerance=0.10).items() if k.startswith("pct") or k == "ndc"})

b = qk.uncertainty_budget([("calibration (k=2)", 1.2, "k2"), ("resolution", 0.5, "rect"), ("repeatability", 0.8, "std")], tolerance=10)
print(f"Uncertainty: u_c = {b['u_c']:.3f}, U = {b['U']:.3f}, TUR = {b['TUR']:.1f}:1")
print("OEE:", round(qk.oee(480, 45, 30, 820, 801)["oee"], 3))
