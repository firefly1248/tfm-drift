"""drift_gate_tiltc.py: the model-free gate of the center-tilt arm (plan_v2.md, Amendment 2) on every Study B2
dataset, one row each, to results/v2/gate_tiltc.csv. Nothing here fits a model.

Usage: uv run python -m scripts.drift_gate_tiltc
"""
from __future__ import annotations

import pandas as pd

from scripts.drift_run_v2 import ROOT, load, population
from scripts.drift_windows_v2 import gate_tiltc


def main() -> None:
    rows = []
    for d, n in zip(population("b2_tiltc").name, population("b2_tiltc").seeds):
        X, y, cats = load("b2_tiltc", d)
        rows.append(gate_tiltc(d, X, y, cats, range(int(n))))
        print(rows[-1], flush=True)
    g = pd.DataFrame(rows)
    g.to_csv(ROOT / "results" / "v2" / "gate_tiltc.csv", index=False)
    print(f"{(g.verdict == 'pass').sum()} of {len(g)} pass")


if __name__ == "__main__":
    main()
