# qualitykit

[![PyPI](https://img.shields.io/pypi/v/qualitykit)](https://pypi.org/project/qualitykit/) [![Python](https://img.shields.io/pypi/pyversions/qualitykit)](https://pypi.org/project/qualitykit/) [![tests](https://github.com/Omar-Koryakin/qualitykit/actions/workflows/tests.yml/badge.svg)](https://github.com/Omar-Koryakin/qualitykit/actions/workflows/tests.yml) [![License: MIT](https://img.shields.io/badge/license-MIT-blue)](https://github.com/Omar-Koryakin/qualitykit/blob/main/LICENSE)

Small, tested Python functions for everyday quality engineering.

I'm a quality manager in manufacturing. Most quality maths is short, but it's easy to get a constant or a divisor wrong, and the big statistics packages make you dig for it. This library collects the calculations I use most, each checked by a test against a hand calculation or an independent library.

| Area | Functions |
|---|---|
| Capability | `capability`: Cp, Cpk, Pp, Ppk, ppm out of spec (subgroups or individuals, one-sided specs) |
| SPC, variables | `imr_limits`, `xbar_r_limits`, `xbar_s_limits` (A3, B3, B4 from `c4`, any subgroup size), `western_electric` (rules 1 to 4) |
| SPC, attributes | `p_chart` (limits move with sample size), `np_chart`, `c_chart`, `u_chart` |
| Tests and sampling | `two_proportion_test` (did the change really cut scrap?), `oc_curve`, `sampling_plan` (95% acceptance point and LTPD of an n, c plan) |
| Measurement systems | `gage_rr_anova` (two-way ANOVA with interaction), `gage_rr_average_range` (AIAG constants) |
| Metrology | `uncertainty_budget` (GUM style: std, k2, rectangular, triangular, U-shaped; TUR) |
| Lean and Six Sigma | `oee`, `takt_time`, `rolled_throughput_yield`, `sigma_level`, `pareto`, `fmea_rank` |

Only NumPy and SciPy are needed.

## Install

```bash
pip install qualitykit
```

## Quick tour

```python
import numpy as np
import qualitykit as qk

discs = np.random.default_rng(7).normal(1.80, 0.012, size=(40, 5))   # 40 subgroups of 5
qk.capability(discs, lsl=1.75, usl=1.85)      # Cp, Cpk, Pp, Ppk, ppm_out_of_spec, ...
qk.xbar_r_limits(discs)                        # centre lines, limits, out-of-control subgroups

# gauge[operator][part][trial]
qk.gage_rr_anova(gauge, tolerance=0.10)        # pct_grr_study, pct_grr_tolerance, ndc, variance components

qk.p_chart([4, 6, 3, 18], [200, 250, 150, 200])        # fraction defective, limits per sample, out-of-control samples
qk.two_proportion_test(120, 3000, 80, 3200)            # z, p-value, CI of the difference
qk.sampling_plan(50, 1)                                # p accepted 95% of the time 0.72%, LTPD 7.56%

qk.uncertainty_budget([("calibration (k=2)", 1.2, "k2"),
                       ("resolution", 0.5, "rect"),
                       ("repeatability", 0.8, "std")], tolerance=10)   # u_c, U (k=2), TUR
```

Run [`examples/quick_tour.py`](https://github.com/Omar-Koryakin/qualitykit/blob/main/examples/quick_tour.py) for a full example. For real data to try it on, the free [Brightline dataset on Kaggle](https://www.kaggle.com/datasets/omarkoryakin/brightline-manufacturing-sales-and-quality-data) has brake-disc thickness checks, a Gage R&R study and machine weeks for OEE.

## Notes on the methods

- **Within sigma** is R-bar / d2 for subgroups and MR-bar / 1.128 for individuals; **overall sigma** is the sample standard deviation. Check stability on a control chart before you trust Cpk.
- **Gage R&R (ANOVA)** keeps the operator-by-part interaction and sets negative variance components to zero (AIAG MSA). Some software pools the interaction when its p-value is above 0.25, which can change results slightly.
- **Uncertainty budgets** assume uncorrelated inputs; pass a sensitivity coefficient as the fourth item when a source is in another unit.
- **Sigma level** uses the conventional 1.5 shift; pass `shift=0` to report without it.

## Tests

```bash
pip install -e ".[test]"
pytest
```

The Gage R&R test compares the result with an ANOVA from `statsmodels`; the other tests compare with hand calculations.

## Related

- [Cpk and control charts in Python](https://omar-koryakin.github.io/cpk-in-python.html): worked examples of every function with real output
- [Free online calculators](https://omar-koryakin.github.io/tools/) for Cpk, Gage R&R, control charts, uncertainty, FMEA and more
- [Free Excel templates](https://omar-koryakin.github.io/templates.html): PFMEA, Gage R&R, I-MR, Cpk, Pareto, 8D
- [Awesome Quality Engineering](https://github.com/Omar-Koryakin/awesome-quality-engineering): a curated list of free resources

If you want the methods explained step by step, I teach them in [Statistics & Probability for Data Science & Business](https://www.udemy.com/course/statistics-probability-from-zero-real-life-examples/?referralCode=B4E03C5D83E52D935283) and [Metrology for Professionals](https://www.udemy.com/course/metrology-for-professionals-precision-in-manufacturing/?referralCode=4A83EEA2304A4C4B6311).

## License

MIT. Made by [Omar Koryakin](https://github.com/Omar-Koryakin).
