"""drift_tiltc_reference_v2.py: the reference fit of plan_v2.md Amendment 3, the S1 refit under the center tilt `tiltc`.

For each family (TFMs, boosters), each model and h = 2, 3, 4, in ROC AUC and log loss: fall_S0 (tiltc S0 minus control
S0 at T_h), fall_S1 (the same under S1) and recovery = fall_S1 - fall_S0, and the TFM-minus-booster lead of each.
All exploratory: Hodges-Lehmann estimate, 95 % interval, exact two-sided p, no Holm step, no verdict.
Reading of the headline (h = 4): "shift harm present" if for a family the interval of the recovery lies entirely on the
side of less harm (above zero in ROC AUC, below zero in log loss), else "no shift harm shown, the fall is the harder rows".

Usage: uv run python -m scripts.drift_tiltc_reference_v2   (after drift_analysis_v2 scored b2_tiltc_s1 and drift_family_t_v2 ran)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from scripts.drift_analysis_v2 import OUT, TILT_ARM, cell, famean, population
from scripts.drift_companions_v2 import EXPLORATORY, hl
from scripts.drift_family_t_v2 import FAMILY_MODELS, dataset_status, only_common
from scripts.drift_run import BOOSTERS, TFMS

H = (2, 3, 4)
METRICS = ("auc", "logloss")
GROUPS = {"tfm": TFMS, "booster": BOOSTERS, **{m: (m,) for m in (*FAMILY_MODELS, "logreg")}}
QUANTITIES = ("fall_S0", "fall_S1", "recovery")
HARMLESS_SIGN = {"auc": 1, "logloss": -1}   # the sign of a recovery that removes harm
SHIFT = {True: "shift harm present", False: "no shift harm shown, the fall is the harder rows"}


def s1_complete_seeds(S: pd.DataFrame, scenario: str) -> dict[str, set[int]]:
    """Per dataset: the seeds for which all six family models have S1 cells at T2 to T4 of the scenario."""
    d = S[(S.scenario == scenario) & (S.strategy == "S1") & S.block.isin(H) & S.model.isin(FAMILY_MODELS)]
    n = d.groupby(["dataset", "seed"]).size()
    return n[n == len(FAMILY_MODELS) * len(H)].reset_index().groupby("dataset").seed.apply(set).to_dict()


def common_seeds(Sb: pd.DataFrame, St: pd.DataFrame, Ss: pd.DataFrame, pop: pd.DataFrame, gate: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, list[int]]]:
    """Family T's used datasets and seeds, cut to the seeds that also have the control S1 and the tiltc S1."""
    status, common = dataset_status(Sb, St, pop, gate)
    ctl, ref = s1_complete_seeds(Sb, "none"), s1_complete_seeds(Ss, TILT_ARM)
    out = {}
    for d, seeds in common.items():
        keep = sorted(set(seeds) & ctl.get(d, set()) & ref.get(d, set()))
        if len(keep) >= 3:
            out[d] = keep
        else:
            status.loc[status.dataset == d, ["status", "reason"]] = ["dropped", f"{len(keep)} common seeds with the control S1 and the tiltc S1, under 3"]
    status["seeds_reference"] = status.dataset.map({d: len(s) for d, s in out.items()}).fillna(0).astype(int)
    return status, out


def falls(Sb: pd.DataFrame, St: pd.DataFrame, Ss: pd.DataFrame, nseeds: dict[str, int]) -> pd.DataFrame:
    """Per-dataset fall_S0, fall_S1 and recovery of every group, metric and h, plus the lead of each."""
    cols = {}
    for metric in METRICS:
        for h in H:
            for g, models in GROUPS.items():
                f0 = famean(cell(St, metric, TILT_ARM, "S0", h), models, nseeds) - famean(cell(Sb, metric, "none", "S0", h), models, nseeds)
                f1 = famean(cell(Ss, metric, TILT_ARM, "S1", h), models, nseeds) - famean(cell(Sb, metric, "none", "S1", h), models, nseeds)
                for q, x in zip(QUANTITIES, (f0, f1, f1 - f0)):
                    cols[f"{q}|{g}|{metric}|{h}"] = x
            for q in QUANTITIES:
                cols[f"{q}|lead|{metric}|{h}"] = cols[f"{q}|tfm|{metric}|{h}"] - cols[f"{q}|booster|{metric}|{h}"]
    return pd.DataFrame(cols, index=sorted(nseeds))


def summary(v: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in v.columns:
        q, g, metric, h = col.split("|")
        x = v[col]
        rows.append(dict(quantity=q, group=g, metric=metric, h=int(h), **hl(x), n_positive=int((x > 0).sum()), label=EXPLORATORY))
    return pd.DataFrame(rows)


def shift_harm(s: pd.DataFrame, metric: str) -> bool:
    """True if for a family the whole interval of the recovery at h = 4 lies on the side of less harm."""
    r = s[(s.quantity == "recovery") & (s.metric == metric) & (s.h == 4) & s.group.isin(["tfm", "booster"])]
    return bool(((HARMLESS_SIGN[metric] * r.lo > 0) & (HARMLESS_SIGN[metric] * r.hi > 0)).any())


def add_reading(t: pd.DataFrame, s: pd.DataFrame) -> pd.DataFrame:
    """The reference columns of t_family.csv; the committed reading column is left as it is."""
    t = t.drop(columns=[c for c in ("recovery_tfm", "recovery_booster", "shift_harm", "reading_ref") if c in t.columns]).copy()
    for k, metric in (("E1t", "auc"), ("E3t", "logloss")):
        i = t.index[t.test == k][0]
        r = s[(s.quantity == "recovery") & (s.metric == metric) & (s.h == 4)].set_index("group").est
        t.loc[i, "recovery_tfm"], t.loc[i, "recovery_booster"] = r["tfm"], r["booster"]
        harm = shift_harm(s, metric)
        t.loc[i, "shift_harm"] = SHIFT[harm]
        t.loc[i, "reading_ref"] = f"equivalent, {SHIFT[harm]}" if t.loc[i, "holm_p"] < 0.05 else "no equivalence shown at this margin"
    return t


def main() -> None:
    Sb, St, Ss = (pd.read_csv(OUT / f"scores_{s}.csv") for s in ("b2", "b2_tiltc", "b2_tiltc_s1"))
    status, common = common_seeds(Sb, St, Ss, population("b2"), pd.read_csv(OUT / "gate_tiltc.csv"))
    nseeds = {d: len(s) for d, s in common.items()}
    keep = lambda S: only_common(S, common)
    v = falls(keep(Sb), keep(St), keep(Ss), nseeds)
    s = summary(v)
    committed = pd.read_csv(OUT / "t_by_dataset.csv", index_col=0)
    check = max((v[f"fall_S0|{g}|auc|4"] - committed.loc[v.index, f"{g}_change_auc"]).abs().max() for g in ("tfm", "booster"))
    s.loc[len(s)] = dict(quantity="check: largest per-dataset difference of fall_S0 at h = 4 to the committed family T change, ROC AUC",
                         group="tfm,booster", metric="auc", h=4, n=len(v), est=check, label=EXPLORATORY)
    s.to_csv(OUT / "tc_reference.csv", index=False)
    v.to_csv(OUT / "tc_reference_by_dataset.csv")
    status.to_csv(OUT / "tc_reference_datasets.csv", index=False)
    add_reading(pd.read_csv(OUT / "t_family.csv"), s).to_csv(OUT / "t_family.csv", index=False)
    print(f"{len(v)} datasets; largest difference of fall_S0 to the committed changes {check:.2e}")
    print(s[(s.h == 4) & s.group.isin(["tfm", "booster"]) & (s.metric == "auc")].round(4).to_string(index=False))
    assert check < 1e-4, "fall_S0 does not reproduce the committed family changes"


if __name__ == "__main__":
    main()
