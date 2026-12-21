"""drift_margin_sensitivity_v2.py: TOST of each equivalence test at margins narrower than the pre-set one.

Exploratory, no verdict: the pre-set margins (0.005 in ROC AUC, 0.009 in log loss) stay the ones the readings use.
Each row is one test at one margin, with the unadjusted TOST p-value; the last column is the smallest margin on the grid
where that p-value is below 0.05 (Holm across the family would raise the p-values).

Usage: uv run python -m scripts.drift_margin_sensitivity_v2   (writes results/v2/margin_sensitivity.csv)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from scripts.drift_analysis_v2 import OUT, tost

FRACTIONS = (1.0, 0.8, 0.6, 0.4, 0.3, 0.2)
MARGINS = {"E1": 0.005, "E2": 0.005, "E3": 0.009, "E1t": 0.005, "E3t": 0.009, "X1": 0.005, "X2": 0.009}


def values() -> dict[str, pd.Series]:
    b = pd.read_csv(OUT / "values_b2.csv", index_col=0)
    t = pd.read_csv(OUT / "t_by_dataset.csv", index_col=0)
    t = t[t.status == "used"]
    x = pd.read_csv(OUT / "x_by_dataset.csv", index_col=0)
    return {"E1": b.E1, "E2": b.E2, "E3": b.E3, "E1t": t.E1t, "E3t": t.E3t, "X1": x.X1_T4, "X2": x.X2_T4}


def sensitivity(v: dict[str, pd.Series]) -> pd.DataFrame:
    rows = []
    for test, margin in MARGINS.items():
        ps = {f: tost(v[test], margin * f)["p"] for f in FRACTIONS}
        ok = [margin * f for f, p in ps.items() if p < 0.05]
        for f, p in ps.items():
            rows.append(dict(test=test, n=int(v[test].notna().sum()), margin=margin * f, fraction=f, tost_p=p,
                             smallest_margin_below_05=min(ok) if ok else np.nan))
    return pd.DataFrame(rows)


def main() -> None:
    sensitivity(values()).to_csv(OUT / "margin_sensitivity.csv", index=False)


if __name__ == "__main__":
    main()
