# Target slope by angle optimization: test for review

Test scripts only. Nothing in `pypalc` is changed and the GUI does not use
them yet. The aim is to decide whether this method replaces the current
target slope, which adapts the PALC weights.

## Method

The user draws a target line for the SPL over distance. The tilt angles are
then optimized directly:

- **Start:** PALC without weighting.
- **Variables:** top tilt (PALC start ±10°) and the angles between
  neighbouring cabinets (0° to 10°).
- **Range:** the distances from the first to the last target point. The level
  may shift by a constant, because the target is relative.
- **Sound field:** the same equations as pyPALC, computed for all frequencies
  at once. Only the circular piston directivity is implemented.

| | Fast mode | Multi-objective mode |
|---|---|---|
| Script | `fast_mode.py` | `multi_objective.py` |
| Goal | match the target line | match the target line and keep H(f) low |
| Solver | `scipy.optimize.least_squares`, at most 40 steps | NSGA-II (pymoo), 60 arrays x 80 generations |
| Result | one array | a compromise curve from which the user picks |

`rms` is the deviation from the target after the best level shift. `H` is the
homogeneity (10-90 % spread over all venue points), averaged over the frequency
range of the SPL over distance. Lower is better for both.

## Results

All values are rms / H in dB. The "knee" is the point of the curve closest to
the best value of both goals. The current target slope was run only for the two
setups that use it.

| Case (cabinets) | PALC start | Current target slope | Fast mode | Knee | Best homogeneity |
|---|---|---|---|---|---|
| `target_slope` (4) | 2.55 / 12.56 | 0.96 / 8.30 | 0.32 / 8.36 | 0.37 / 7.51 | 0.51 / 7.14 |
| `gap_soft_margin_target_slope` (6) | 2.26 / 11.74 | 0.45 / 7.30 | 0.20 / 7.35 | 0.23 / 6.95 | 0.28 / 6.77 |
| Amphitheater, flat target (16) | 4.37 / 12.85 | - | 0.13 / 8.17 | 0.29 / 6.27 | 0.75 / 5.53 |
| Amphitheater, -6 dB (16) | 2.69 / 12.85 | - | 0.25 / 8.14 | 0.65 / 6.52 | 1.49 / 5.61 |
| Venue with gap, flat target (16) | 3.03 / 9.93 | - | 0.38 / 8.46 | 0.44 / 6.93 | 0.78 / 6.46 |

| Run time | 4 and 6 cabinets | 16 cabinets |
|---|---|---|
| Fast mode | 0.1 to 0.2 s | 2 to 8 s |
| Multi-objective mode (12 processes) | 4 to 5 s | 80 to 120 s |

The figures of all cases are in `reports/`: the PNG files open on GitHub, the
HTML files (interactive) after downloading them.

- [Fast mode](reports/fast_mode.png)
- [Multi-objective mode](reports/multi_objective.png)

## Known limits

- With 16 cabinets, the lowest joints reach the 10° limit, and the fast mode
  often puts several neighbouring cabinets at 0° to each other.
- Audience coverage is not checked.
- It is not checked whether the compromise curve still improves after 80
  generations.

## Questions for the review

1. Are the arrays acoustically plausible, or should jumps between neighbouring
   angles be penalized?
2. Are 0° to 10° between cabinets realistic for real rigging?
3. Should audience coverage be a condition?
4. Is homogeneity the right second goal, and is the knee a good default?
5. Is the run time of the multi-objective mode acceptable?

## Run

From the repository root, with Python 3.12 or newer:

```
pip install -e .
python experiments/target_slope_optimization/check_model.py
python experiments/target_slope_optimization/fast_mode.py
pip install pymoo==0.6.2
python experiments/target_slope_optimization/multi_objective.py
```

`check_model.py` compares the sound field, its derivatives and the homogeneity
with pyPALC. The levels agree within 1e-7 dB, the homogeneity within 0.03 dB.
