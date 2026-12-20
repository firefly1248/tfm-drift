"""drift_power_v2.py: simulated power of the exact signed-rank TOST of plan_v2.md (normal per-dataset values).

Usage: uv run python -m scripts.drift_power_v2   (writes results/v2/power.csv and results/v2/power_t.csv)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from scripts.drift_analysis_v2 import OUT, one_sided_p

# v1's per-dataset SD of H1, H2, H4 over the nine datasets without hill-valley-with-noise, and over all ten
SDS = {"nine": {"E1": 0.0041, "E2": 0.0041, "E3": 0.0066}, "ten": {"E1": 0.0072, "E2": 0.0068, "E3": 0.0089}}
MARGIN = {"E1": 0.005, "E2": 0.005, "E3": 0.009}
SHIFTS = {"E1": (0.0, 0.002, 0.003), "E2": (0.0, 0.002, 0.003), "E3": (0.0, 0.003, 0.006)}
REPS = 4_000

# Family T (center tilt), tests E1t and E3t: the across-dataset SD of the per-dataset value at 5 seeds is a grid
# from 0.0046 (E1's SD in the B2 control comparison) to 0.009. At 5 seeds part of it is seed noise of 0.0043 (the RMS seed
# standard error of E1's per-dataset values); that part scales with 5 / seeds, the rest is spread between datasets.
T_SD5 = (0.0046, 0.0065, 0.009)
T_SEED_SE5 = 0.0043
T_SHIFTS = {"E1t": (0.0, 0.002), "E3t": (0.0, 0.003)}
T_MARGIN = {"E1t": 0.005, "E3t": 0.009}


def power(test: str, sd: float, shift: float, n: int, alpha: float, rng: np.random.Generator, margin: float | None = None) -> float:
    margin = MARGIN[test] if margin is None else margin
    hits = 0
    for _ in range(REPS):
        v = rng.normal(shift, sd, n)
        hits += max(one_sided_p(v + margin), one_sided_p(margin - v)) < alpha
    return hits / REPS


def sd_at(sd5: float, seeds: int) -> float:
    """The across-dataset SD at a number of seeds, given its value at 5 seeds."""
    return float(np.sqrt(sd5 ** 2 - T_SEED_SE5 ** 2 + T_SEED_SE5 ** 2 * 5 / seeds))


def power_t(rng: np.random.Generator) -> pd.DataFrame:
    """Power of the exact TOST of E1t and E3t, unadjusted and at the first step of Holm over two."""
    rows = [dict(test=t, sd_at_5_seeds=sd5, seeds=seeds, sd=sd_at(sd5, seeds), true_shift=shift, n=n,
                 power_alpha_05=power(t, sd_at(sd5, seeds), shift, n, 0.05, rng, T_MARGIN[t]),
                 power_holm_first_step=power(t, sd_at(sd5, seeds), shift, n, 0.025, rng, T_MARGIN[t]))
            for t in T_SHIFTS for sd5 in T_SD5 for seeds in (3, 5) for shift in T_SHIFTS[t] for n in (25, 27, 29)]
    return pd.DataFrame(rows)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    rows = [dict(sd_over=k, test=t, sd=sd[t], true_shift=s, n=n, power_alpha_05=power(t, sd[t], s, n, 0.05, rng),
                 power_holm_first_step=power(t, sd[t], s, n, 0.05 / 3, rng))
            for k, sd in SDS.items() for t in sd for s in SHIFTS[t] for n in (25, 30, 40)]
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "power.csv", index=False)
    print(pd.DataFrame(rows).round(2).to_string(index=False))
    t = power_t(np.random.default_rng(1))
    t.to_csv(OUT / "power_t.csv", index=False)
    print(t.round(3).to_string(index=False))
