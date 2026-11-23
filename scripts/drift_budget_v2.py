"""drift_budget_v2.py: the machine hours of the v2 queue, projected from the pilot's timings, for each step of
the reduction ladder of plan_v2.md section 10. No judgment enters: the table is a lookup. There is no cap on the
hours (the owner's rule is as many as the quality of the result needs), so the queue runs the first row; the
ladder is a fallback, and --cap-hours picks the first row at or under a cap if one is ever set.

A Study B2 pair costs, per category of work, a power law in the file's rows fitted to the pilot's three B2
datasets (all seven models summed, since the queue runs them one after another). A Study C pair costs the mean
of the pilot's two Study C datasets (the range is the minimum and maximum). Features and class balance are not
in the fit: that is the projection's main uncertainty, and the pilot's own variation shows its size.

Usage: uv run python -m scripts.drift_budget_v2 [--cap-hours H]   (writes results/v2/budget.csv)
"""
from __future__ import annotations

import argparse

import joblib
import numpy as np
import pandas as pd

from scripts.drift_analysis_v2 import OUT  # noqa: I001
from scripts.drift_queue_v2 import PILOT_JOBS
from scripts.drift_run_v2 import PILOT, population

SMALL_ROWS = 2_000
LADDER = ["all of plan_v2.md", "1 S1r only on control, tilt, xup", "2 seeds 3 and later of datasets under 2,000 rows dropped",
          "3 S2 tuning reuses B1's parameters", "4 Study C with 2 seeds", "5 Study C without xup and xdown",
          "6 without the reserve datasets"]


def category(stage: str) -> str:
    """The kind of work a timing record belongs to, for the reductions that remove it."""
    if "S1r" in stage:
        return "S1r_xdown" if "xdown" in stage else "S1r"
    if stage.startswith("tune S2"):
        return "S2_tune"
    words = stage.split()
    if "B1x_" in stage or " xup" in stage or " xdown" in stage or words[1:2] == ["U"] or stage.startswith("tune U"):
        return "extrapolation"
    return "base"


def pilot_seconds(study: str) -> pd.DataFrame:
    """Per pilot dataset and category, the seconds of all seven models together."""
    rows = []
    for ds in PILOT_JOBS[study]:
        for path in (PILOT / study / ds).glob("*.joblib"):
            for t in joblib.load(path)["times"]:
                rows.append(dict(dataset=ds, category=category(t["stage"]), seconds=t["seconds"]))
    return pd.DataFrame(rows).groupby(["dataset", "category"]).seconds.sum().unstack(fill_value=0.0)


def fit_power(rows: np.ndarray, seconds: np.ndarray):
    """seconds = a * rows ** b through the pilot points (a flat fit if the category is absent)."""
    if (seconds <= 0).any():
        return lambda r: np.full_like(np.asarray(r, dtype=float), seconds.mean())
    b, la = np.polyfit(np.log(rows), np.log(seconds), 1)
    return lambda r: np.exp(la) * np.asarray(r, dtype=float) ** b


def b2_pair_seconds(pop: pd.DataFrame, pilot: pd.DataFrame, pilot_rows: np.ndarray, drop: tuple[str, ...]) -> np.ndarray:
    rows = pilot_rows
    total = np.zeros(len(pop))
    for cat in pilot.columns:
        if cat not in drop:
            total += fit_power(rows, pilot[cat].to_numpy())(pop.rows.to_numpy(dtype=float))
    return total


def hours(pop_b2: pd.DataFrame, pop_c: pd.DataFrame, pb: pd.DataFrame, pc: pd.DataFrame) -> pd.DataFrame:
    out = []
    pilot_rows = pop_b2.set_index("name").loc[pb.index, "rows"].to_numpy(dtype=float)
    for step, label in enumerate(LADDER):
        pop = pop_b2[~pop_b2.reserve.astype(bool)] if step >= 6 else pop_b2
        drop_b = tuple(c for c, s in (("S1r_xdown", 1), ("S2_tune", 3)) if step >= s)
        seeds = np.where(pop.rows < SMALL_ROWS, 2, pop.seeds) if step >= 2 else pop.seeds.to_numpy()
        h_b2 = float((b2_pair_seconds(pop, pb, pilot_rows, drop_b) * seeds).sum() / 3600)
        c_cats = [c for c in pc.columns if not (step >= 5 and c == "extrapolation")]
        per_pair = pc[c_cats].sum(axis=1)
        n_c, c_seeds = len(pop_c), 2 if step >= 4 else 3
        out.append(dict(step=label, b2_hours=h_b2, c_hours=n_c * c_seeds * per_pair.mean() / 3600,
                        c_hours_min=n_c * c_seeds * per_pair.min() / 3600, c_hours_max=n_c * c_seeds * per_pair.max() / 3600))
    t = pd.DataFrame(out)
    t["total_hours"] = t.b2_hours + t.c_hours
    return t


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap-hours", type=float, help="the first ladder step whose total is at or under this many hours")
    a = ap.parse_args()
    t = hours(population("b2"), population("c"), pilot_seconds("b2"), pilot_seconds("c"))
    t.to_csv(OUT / "budget.csv", index=False)
    print(t.round(1).to_string(index=False))
    if a.cap_hours:
        fit = t[t.total_hours <= a.cap_hours]
        print(f"cap {a.cap_hours} h: " + (f"step '{fit.iloc[0].step}'" if len(fit) else "no step fits"))


if __name__ == "__main__":
    main()
