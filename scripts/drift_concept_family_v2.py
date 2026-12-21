"""drift_concept_family_v2.py: family K of plan_v2.md (Amendment 4), a label flip above a moving threshold of the top
feature, applied to the stored control S0 blocks.

K1 is the change of the TFM lead in ROC AUC at T4, flipped minus control (margin 0.005), K2 the same in log loss (margin
0.009); TOST and Holm over the two, at least 15 datasets, the reading by the sign-aware rule. No model is run: the
scores are the stored control ones and only the labels change.

Usage: uv run python -m scripts.drift_concept_family_v2 [--jobs 2]   (after scripts.drift_analysis_v2 has scored b2)
"""
from __future__ import annotations

import argparse

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from scripts.drift_analysis import metrics
from scripts.drift_analysis_v2 import MARGINS, OUT, RESULTS_V2, cell, equivalence_family, famean, lead_v2, population, tost, x_population
from scripts.drift_companions_v2 import hl_row
from scripts.drift_concept_v2 import flip_labels, shares, top_column
from scripts.drift_family_t_v2 import complete_seeds, only_common
from scripts.drift_run import BOOSTERS, TFMS
from scripts.drift_run_v2 import load
from scripts.drift_windows import MIN_MINORITY, pools

M_MAX = 0.05
ARM = "conceptK"
K_MARGINS = {"K1": MARGINS["E1"], "K2": MARGINS["E3"]}
MIN_DATASETS = 15
HS = (1, 2, 3, 4)
FAMILY_MODELS = (*TFMS, *BOOSTERS)


def score_dataset_k(ds: str) -> tuple[list[dict], dict]:
    """One score row per model, seed and block of a dataset under the flipped labels, and the dataset's status."""
    X, y, cats = load("b2", ds)
    x = top_column(X, y, cats)
    if x is None:
        return [], dict(dataset=ds, status="dropped", reason="no top feature", smallest_class=np.nan, flipped_t4=np.nan)
    rows, small, flipped = [], [], []
    for path in sorted((RESULTS_V2 / "b2" / ds).glob("*.joblib")):
        d = joblib.load(path)
        b1x = x[pools(y, d["seed"])[0]]
        for h, share in zip(HS, shares(M_MAX)):
            key = ("none", "S0", h)
            lab = d["labels"][key]
            lab2 = flip_labels(lab, x[d["rows"][key]], b1x, share)
            small.append(min(int(lab2.sum()), int(len(lab2) - lab2.sum())))
            if h == 4:
                flipped.append(float((lab2 != lab).mean()))
            rows.append(dict(study="b2", dataset=ds, model=d["model"], seed=d["seed"], scenario=ARM, strategy="S0", block=h,
                             **metrics(d["preds"][key], lab2)))
    status = "dropped" if min(small) < MIN_MINORITY else "used"
    reason = f"a flipped block has {min(small)} rows of its smaller class" if status == "dropped" else ""
    return rows, dict(dataset=ds, status=status, reason=reason, smallest_class=min(small), flipped_t4=float(np.mean(flipped)))


def score_k(datasets: list[str], n_jobs: int = 2) -> tuple[pd.DataFrame, pd.DataFrame]:
    out = Parallel(n_jobs=n_jobs)(delayed(score_dataset_k)(d) for d in datasets)
    return pd.DataFrame([r for rows, _ in out for r in rows]), pd.DataFrame([s for _, s in out])


def fall(S: pd.DataFrame, nseeds: dict, metric: str, models, h: int = 4) -> pd.Series:
    return famean(cell(S, metric, ARM, "S0", h), models, nseeds) - famean(cell(S, metric, "none", "S0", h), models, nseeds)


def lead_change(S: pd.DataFrame, nseeds: dict, metric: str, h: int = 4, tfms=TFMS) -> pd.Series:
    return lead_v2(S, metric, ARM, "S0", h, nseeds, tfms) - lead_v2(S, metric, "none", "S0", h, nseeds, tfms)


def k_values(S: pd.DataFrame, nseeds: dict) -> pd.DataFrame:
    v = pd.DataFrame(index=sorted(nseeds))
    for h in HS:
        v[f"K1_T{h}"], v[f"K2_T{h}"] = lead_change(S, nseeds, "auc", h), lead_change(S, nseeds, "logloss", h)
    v["K1"], v["K2"] = v["K1_T4"], v["K2_T4"]
    for metric in ("auc", "logloss"):
        for f, models in (("tfm", TFMS), ("booster", BOOSTERS)):
            for h in HS:
                v[f"{f}_change_{metric}_T{h}"] = fall(S, nseeds, metric, models, h)
            v[f"{f}_change_{metric}"] = v[f"{f}_change_{metric}_T4"]
    for m in (*FAMILY_MODELS, "logreg"):
        for metric in ("auc", "logloss"):
            v[f"model_change_{metric}_{m}"] = fall(S, nseeds, metric, (m,))
    for k, metric in (("K1", "auc"), ("K2", "logloss")):
        v[f"{k}_without_tabfm"] = lead_change(S, nseeds, metric, tfms=tuple(m for m in TFMS if m != "tabfm"))
        for m in TFMS:
            v[f"{k}_{m}"] = lead_change(S, nseeds, metric, tfms=(m,))
    return v


def reading_table(v: pd.DataFrame) -> pd.DataFrame:
    moves = {"K1": dict(tfm=v.tfm_change_auc, booster=v.booster_change_auc, metric="auc"),
             "K2": dict(tfm=v.tfm_change_logloss, booster=v.booster_change_logloss, metric="logloss")}
    return equivalence_family({k: v[k] for k in K_MARGINS}, K_MARGINS, min_n=MIN_DATASETS, moves=moves)


def companions(v: pd.DataFrame, S: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for k, m in K_MARGINS.items():
        rows.append(hl_row(f"{k}: two-sided estimate and 95% interval", v[k], margin=m))
        rows.append(dict(item=f"{k}: datasets outside the margin", est=int((v[k].abs() > m).sum()), n=int(v[k].notna().sum()), label="exploratory"))
    for f in ("tfm", "booster"):
        for metric in ("auc", "logloss"):
            for h in HS:
                rows.append(hl_row(f"{f} family change from control to flipped, {metric}, T{h}", v[f"{f}_change_{metric}_T{h}"]))
        for metric, k in (("auc", "K1"), ("logloss", "K2")):
            beyond = (v[f"{f}_change_{metric}"] * (-1 if metric == "auc" else 1) > K_MARGINS[k]).sum()
            rows.append(dict(item=f"datasets where the {f} family's {metric} moved against it by more than the {k} margin", est=int(beyond), n=len(v), label="exploratory"))
    for h in HS:
        rows += [hl_row(f"K1 at T{h} (dose)", v[f"K1_T{h}"]), hl_row(f"K2 at T{h} (dose)", v[f"K2_T{h}"])]
    for k, mg in K_MARGINS.items():
        for f in (1.5, 2, 3, 4, 6):
            rows.append(dict(item=f"{k} unadjusted TOST p at {f:g} times the margin", margin=mg * f, tost_p=tost(v[k], mg * f)["p"], n=len(v), label="exploratory"))
    prev = S[(S.strategy == "S0") & (S.block == 4) & (S.model == "catboost")].groupby(["dataset", "scenario"]).prevalence.mean().unstack()
    r = prev[ARM] / prev["none"]
    rows.append(dict(item="T4 prevalence ratio, flipped against control, median with min as lo and max as hi", n=int(r.notna().sum()), est=r.median(),
                     lo=r.min(), hi=r.max(), label="exploratory"))
    for k, mg in K_MARGINS.items():
        rows.append(hl_row(f"{k} without TabFM", v[f"{k}_without_tabfm"], tost_p=tost(v[f"{k}_without_tabfm"], mg)["p"], margin=mg))
        for m in TFMS:
            rows.append(hl_row(f"{k} {m} against the booster family mean", v[f"{k}_{m}"]))
        p = {d: tost(v[k].drop(d), mg)["p"] for d in v.index}
        lo, hi = min(p, key=p.get), max(p, key=p.get)
        rows += [dict(item=f"{k} leave one out, smallest TOST p", n=len(v) - 1, p=p[lo], note=f"omitting {lo}", label="exploratory"),
                 dict(item=f"{k} leave one out, largest TOST p", n=len(v) - 1, p=p[hi], note=f"omitting {hi}", label="exploratory")]
    for m in (*FAMILY_MODELS, "logreg"):
        for metric in ("auc", "logloss"):
            rows.append(hl_row(f"{m} change from control to flipped, {metric}", v[f"model_change_{metric}_{m}"], table="per model change"))
    rows += [dict(item="chance of at least one false rejection across the five families, Bonferroni bound", est=0.25, note="no independence assumed"),
             dict(item="chance of at least one false rejection across the five families if independent", est=1 - 0.95 ** 5)]
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=2)
    a = ap.parse_args()
    pop = population("b2")
    datasets = [d for d in x_population(pop)]
    Sk, status = score_k(datasets, a.jobs)
    Sk.to_csv(OUT / "scores_k_b2.csv", index=False)
    Sb = pd.read_csv(OUT / "scores_b2.csv")
    ctl = complete_seeds(Sb, "none")
    used = status[status.status == "used"].dataset
    common = {d: sorted(ctl.get(d, set())) for d in used if ctl.get(d)}
    S = only_common(pd.concat([Sb[Sb.scenario == "none"], Sk]), common)
    nseeds = {d: len(s) for d, s in common.items()}
    status["seeds_used"] = status.dataset.map(nseeds).fillna(0).astype(int)
    status.to_csv(OUT / "k_datasets.csv", index=False)
    v = k_values(S, nseeds)
    v.to_csv(OUT / "k_by_dataset.csv")
    fam = reading_table(v)
    fam.to_csv(OUT / "k_family.csv", index=False)
    companions(v, S).to_csv(OUT / "k_companions.csv", index=False)
    print(status.to_string())
    print(fam.round(4).to_string())


if __name__ == "__main__":
    main()
