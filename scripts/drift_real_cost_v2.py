"""drift_real_cost_v2.py: two descriptive tables from existing runs. The real streams of v1's Study A (lead trajectories of the
static model and of the refits, in ROC AUC, log loss and ECE), and the cost of a refresh from the v2 checkpoints' timings.

Usage: uv run python -m scripts.drift_real_cost_v2 [--jobs 2]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd

from scripts.drift_analysis_v2 import OUT, RESULTS_V2, lead_v2, population
from scripts.drift_run import TFMS

ROOT = Path(__file__).resolve().parent.parent
C_CPU = {"albert", "kick", "sf-police-incidents"}
C_ISOLATED = {("Diabetes130US", 2), ("adult", 2), ("Higgs", 2), ("MiniBooNE", 2), ("airlines", 2), ("road-safety", 1), ("road-safety", 2)}
B2_BUCKETS = ((0, 500, "under 500"), (500, 1_000, "500 to 999"), (1_000, 2_500, "1,000 to 2,499"))
NOTES = ("Checkpoint times carry no clock stamps and the machine was shared, so overlap with other jobs is unknown.",
         "TabFM is summarized from one-process MPS cells only; CPU and isolated-process cells are left out.",
         "B2 windows are one-fifth of the dataset (about 200 to 2,000 rows) and are grouped by size; Study C windows are 1,000, 5,000 and 20,000 rows.",
         "Study C boosters search up to 2,000 trees and B2 boosters up to 500; Study C TabICLv2 ran at batch size 1 and B2 at 4.",
         "In B2 the fixed-parameter refit is the S1 fit and the re-tuned one the S1r tuning plus fit, on the same window; in Study C the fixed-parameter "
         "refit is the fit with the parameters found for that window and the re-tuned one adds the 50-trial tuning.",
         "Window size and strategy are never mixed in one comparison.")


def real_streams() -> pd.DataFrame:
    """Lead (TFM family mean minus booster family mean) of v1's Study A datasets at T1 to T4 under S0, S1 and S2."""
    S = pd.read_csv(ROOT / "results" / "drift_scores.csv")
    S = S[S.study == "A"]
    nseeds = S.groupby("dataset").seed.nunique().to_dict()
    rows = []
    for strategy in ("S0", "S1", "S2"):
        for metric in ("auc", "logloss", "ece"):
            for h in (1, 2, 3, 4) if strategy == "S0" else (2, 3, 4):
                for ds, v in lead_v2(S, metric, "none", strategy, h, nseeds).items():
                    rows.append(dict(dataset=ds, strategy=strategy, metric=metric, block=h, lead=v))
    return pd.DataFrame(rows)


def real_summary(t: pd.DataFrame) -> pd.DataFrame:
    at4 = t[t.block == 4]
    rows = []
    for strategy in ("S0", "S1", "S2"):
        a = at4[(at4.strategy == strategy) & (at4.metric == "auc")].lead
        ll = at4[(at4.strategy == strategy) & (at4.metric == "logloss")].lead
        rows.append(dict(strategy=strategy, datasets=len(a), tfm_ahead_in_auc=int((a > 0).sum()), tfm_worse_in_logloss=int((ll > 0).sum())))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- cost

def tabfm_mode(study: str, ds: str, seed: int) -> str:
    assert study in ("b2", "c")
    if study == "b2":
        return "cpu" if ds == "madelon" else ("mps isolated" if seed >= 3 else "mps one-process")
    return "cpu" if ds in C_CPU else ("mps isolated" if (ds, seed) in C_ISOLATED else "mps one-process")


def cost_cells(study: str, d: dict) -> list[dict]:
    """Per refit of one checkpoint: fit and tuning seconds, prediction seconds per 1,000 block rows, window rows."""
    t = {x["stage"]: x for x in d["times"]}
    cells = []
    if study == "b2":
        for h in (2, 3, 4):
            f, p = t[f"fit S1 none {h}"], t[f"predict S1 none {h}"]
            cells.append(dict(strategy="fixed parameters", window=f["rows"], fit=f["seconds"], tune=0.0, predict=p["seconds"] / p["rows"] * 1000))
            if f"tune S1r_none_{h}" in t:
                tu, f2, p2 = t[f"tune S1r_none_{h}"], t[f"fit S1r none {h}"], t[f"predict S1r none {h}"]
                cells.append(dict(strategy="re-tuned", window=f2["rows"], fit=f2["seconds"], tune=tu["seconds"], predict=p2["seconds"] / p2["rows"] * 1000))
    else:
        for w in (1_000, 5_000, 20_000):
            f, p = t[f"fit S0 {w}"], t[f"predict S0 {w}"]
            cells.append(dict(strategy="fixed parameters", window=w, fit=f["seconds"], tune=0.0, predict=p["seconds"] / p["rows"] * 1000))
            if d["model"] not in TFMS:
                cells.append(dict(strategy="re-tuned", window=w, fit=f["seconds"], tune=t[f"tune B1_{w}"]["seconds"], predict=p["seconds"] / p["rows"] * 1000))
    return cells


def bucket(study: str, window: float) -> str:
    if study == "c":
        return f"{int(window):,}"
    return next(label for lo, hi, label in B2_BUCKETS if lo <= window < hi)


def refresh_cost_v2() -> pd.DataFrame:
    rows = []
    for study in ("b2", "c"):
        for ds in population(study).name:
            for path in sorted((RESULTS_V2 / study / ds).glob("*.joblib")):
                d = joblib.load(path)
                mode = tabfm_mode(study, ds, d["seed"]) if d["model"] == "tabfm" else "cpu"
                if d["model"] == "tabfm" and mode != "mps one-process":
                    continue
                for c in cost_cells(study, d):
                    rows.append(dict(study=study, dataset=ds, model=d["model"], device_and_mode="cpu" if mode == "cpu" else mode, seed=d["seed"], **c))
    t = pd.DataFrame(rows)
    t["window_size"] = [bucket(s, w) for s, w in zip(t.study, t.window)]
    keys = ["study", "model", "device_and_mode", "strategy", "window_size"]
    per = t.groupby(keys + ["dataset"]).agg(window_rows=("window", "median"), fit_s=("fit", "median"), tune_s=("tune", "median"),
                                           predict_s_per_1000_rows=("predict", "median"), refits=("fit", "size")).reset_index()
    med = per.groupby(keys).agg(window_rows=("window_rows", "median"), fit_s=("fit_s", "median"), tune_s=("tune_s", "median"),
                                predict_s_per_1000_rows=("predict_s_per_1000_rows", "median"), refits=("refits", "sum"),
                                datasets=("dataset", "nunique")).reset_index().assign(dataset="median over datasets")
    per, med = (x.sort_values(["study", "model", "device_and_mode", "strategy", "window_rows"]) for x in (per, med))
    notes = pd.DataFrame({"dataset": "note", "note": list(NOTES)})
    return pd.concat([per, med, notes], ignore_index=True)


def main() -> None:
    argparse.ArgumentParser().parse_args()
    s = real_streams()
    s.to_csv(OUT / "real_streams.csv", index=False)
    summary = real_summary(s)
    summary.to_csv(OUT / "real_streams_summary.csv", index=False)
    print(summary.to_string(index=False))
    c = refresh_cost_v2()
    c.to_csv(OUT / "refresh_cost_v2.csv", index=False)
    print(c[c.dataset == "median over datasets"].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
