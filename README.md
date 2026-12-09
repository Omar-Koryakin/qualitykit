# qualitykit

Small, tested Python functions for everyday quality engineering.

I'm a quality manager in manufacturing. Most quality maths is short, but it's easy to get a constant or a divisor wrong, and the big statistics packages make you dig for it. This library collects the calculations I use most, each checked by a test against a hand calculation or an independent library.

| Area | Functions |
|---|---|
| Capability | `capability`: Cp, Cpk, Pp, Ppk, ppm out of spec (subgroups or individuals, one-sided specs) |
| SPC | `imr_limits`, `xbar_r_limits`, `western_electric` (rules 1 to 4) |
| Measurement systems | `gage_rr_anova` (two-way ANOVA with interaction), `gage_rr_average_range` (AIAG constants) |
| Metrology | `uncertainty_budget` (GUM style: std, k2, rectangular, triangular, U-shaped; TUR) |
| Lean and Six Sigma | `oee`, `takt_time`, `rolled_throughput_yield`, `sigma_level`, `pareto`, `fmea_rank` |

Only NumPy and SciPy are needed.

## Install

```bash
pip install git+https://github.com/Omar-Koryakin/qualitykit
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

qk.uncertainty_budget([("calibration (k=2)", 1.2, "k2"),
                       ("resolution", 0.5, "rect"),
                       ("repeatability", 0.8, "std")], tolerance=10)   # u_c, U (k=2), TUR
```

Run `python examples/quick_tour.py` for a full example.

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

- [Free online calculators](https://omar-koryakin.github.io/tools/) for Cpk, Gage R&R, control charts, uncertainty, FMEA and more
- [Free Excel templates](https://omar-koryakin.github.io/templates.html): PFMEA, Gage R&R, I-MR, Cpk, Pareto, 8D
- [Awesome Quality Engineering](https://github.com/Omar-Koryakin/awesome-quality-engineering): a curated list of free resources

## License

MIT. Made by [Omar Koryakin](https://github.com/Omar-Koryakin).
