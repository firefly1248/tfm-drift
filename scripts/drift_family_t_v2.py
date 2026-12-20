"""drift_family_t_v2.py: family T of plan_v2.md (Amendment 2), the center tilt `tiltc` against the stored control.

E1t is the change of the TFM lead in ROC AUC at T4 under S0, tiltc minus control (margin 0.005), E3t the same in log loss
(margin 0.009). TOST and Holm over the two as in section 7.1, at least 25 datasets, the reading by the sign-aware rule.
Both arms are filtered to their common complete seeds before the family means; a dataset that cannot be used is
listed with its reason. Everything else is reported with estimates and intervals only.

Usage: uv run python -m scripts.drift_family_t_v2 [--jobs 2]   (after scripts.drift_analysis_v2 has scored b2_tiltc)
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from scripts.drift_analysis_v2 import (
    MARGINS,
    OUT,
    TILT_ARM,
    cell,
    equivalence_family,
    famean,
    lead_v2,
    population,
    tost,
)
from scripts.drift_companions_v2 import hl_row, star_study
from scripts.drift_run import BOOSTERS, TFMS

T_MARGINS = {"E1t": MARGINS["E1"], "E3t": MARGINS["E3"]}
METRIC = {"E1t": "auc", "E3t": "logloss"}
FAMILY_MODELS = (*TFMS, *BOOSTERS)
MIN_SEEDS = 3
MIN_DATASETS = 25
HS = (1, 2, 3, 4)


def complete_seeds(S: pd.DataFrame, arm: str) -> dict[str, set[int]]:
    """Per dataset: the seeds for which all six family models have S0 cells at T1 to T4 of the arm."""
    d = S[(S.scenario == arm) & (S.strategy == "S0") & S.block.isin(HS) & S.model.isin(FAMILY_MODELS)]
    n = d.groupby(["dataset", "seed"]).size()
    ok = n[n == len(FAMILY_MODELS) * len(HS)].reset_index()
    return ok.groupby("dataset").seed.apply(set).to_dict()


def dataset_status(Sb: pd.DataFrame, St: pd.DataFrame, pop: pd.DataFrame, gate: pd.DataFrame, min_seeds: int = MIN_SEEDS) -> tuple[pd.DataFrame, dict[str, list[int]]]:
    """One row per B2 dataset: used or dropped, the reason, and the common seeds that enter the family means."""
    ctl, tlt = complete_seeds(Sb, "none"), complete_seeds(St, TILT_ARM)
    verdict = gate.set_index("dataset").verdict
    rows, common = [], {}
    for d, planned in zip(pop.name, pop.seeds.astype(int)):
        c = sorted(ctl.get(d, set()) & tlt.get(d, set()))
        if verdict[d] != "pass":
            status, reason = "dropped", f"gate: {verdict[d]}"
        elif len(c) < min_seeds:
            status, reason = "dropped", f"{len(c)} common complete seeds of {planned} planned, under {min_seeds}"
        else:
            status, reason = "used", ""
            common[d] = c
        rows.append(dict(dataset=d, status=status, reason=reason, seeds_planned=planned, seeds_control=len(ctl.get(d, ())),
                         seeds_tiltc=len(tlt.get(d, ())), seeds_used=len(c) if status == "used" else 0))
    return pd.DataFrame(rows), common


def only_common(S: pd.DataFrame, common: dict[str, list[int]]) -> pd.DataFrame:
    keep = pd.MultiIndex.from_tuples([(d, s) for d, ss in common.items() for s in ss], names=["dataset", "seed"])
    return S[pd.MultiIndex.from_frame(S[["dataset", "seed"]]).isin(keep)]


def pool_scores(Sb: pd.DataFrame, St: pd.DataFrame, common: dict[str, list[int]]) -> tuple[pd.DataFrame, dict[str, int]]:
    """Control, committed-tilt and tiltc rows of the used datasets at their common seeds, and the matching seed counts."""
    S = pd.concat([Sb[Sb.scenario.isin(["none", "cov"])], St[St.scenario == TILT_ARM]])
    return only_common(S, common), {d: len(s) for d, s in common.items()}


def family_value(S: pd.DataFrame, nseeds: dict, metric: str, arm: str, models, h: int = 4) -> pd.Series:
    return famean(cell(S, metric, arm, "S0", h), models, nseeds)


def lead_change(S: pd.DataFrame, nseeds: dict, metric: str, h: int = 4, arm: str = TILT_ARM, tfms=TFMS) -> pd.Series:
    return lead_v2(S, metric, arm, "S0", h, nseeds, tfms) - lead_v2(S, metric, "none", "S0", h, nseeds, tfms)


def t_values(S: pd.DataFrame, nseeds: dict, star: pd.DataFrame | None) -> pd.DataFrame:
    v = pd.DataFrame(index=sorted(nseeds))
    for h in HS:
        v[f"E1t_T{h}"] = lead_change(S, nseeds, "auc", h)
        v[f"E3t_T{h}"] = lead_change(S, nseeds, "logloss", h)
    v["E1t"], v["E3t"] = v["E1t_T4"], v["E3t_T4"]
    for metric in ("auc", "logloss"):
        for f, models in (("tfm", TFMS), ("booster", BOOSTERS)):
            v[f"{f}_change_{metric}"] = family_value(S, nseeds, metric, TILT_ARM, models) - family_value(S, nseeds, metric, "none", models)
    v["E1_same"], v["E3_same"] = lead_change(S, nseeds, "auc", 4, "cov"), lead_change(S, nseeds, "logloss", 4, "cov")
    for metric in ("brier", "ece", "skill"):
        v[f"{metric}_lead_change"] = lead_change(S, nseeds, metric)
    prev = S[(S.strategy == "S0") & (S.block == 4) & (S.model == "catboost")].groupby(["dataset", "scenario"]).prevalence.mean().unstack()
    v["prevalence_control"], v["prevalence_tiltc"] = prev["none"], prev[TILT_ARM]
    v["prevalence_ratio"] = prev[TILT_ARM] / prev["none"]
    for m in TFMS:
        for k, metric in (("E1t", "auc"), ("E3t", "logloss")):
            v[f"{k}_{m}"] = lead_change(S, nseeds, metric, tfms=(m,))
    for k, metric in (("E1t", "auc"), ("E3t", "logloss")):
        v[f"{k}_without_tabfm"] = lead_change(S, nseeds, metric, tfms=tuple(m for m in TFMS if m != "tabfm"))
    for f, models in (("tfm", TFMS), ("booster", BOOSTERS)):
        for h in HS:
            v[f"{f}_change_auc_T{h}"] = family_value(S, nseeds, "auc", TILT_ARM, models, h) - family_value(S, nseeds, "auc", "none", models, h)
    for m in (*FAMILY_MODELS, "logreg"):
        for metric in ("auc", "logloss"):
            v[f"model_change_{metric}_{m}"] = family_value(S, nseeds, metric, TILT_ARM, (m,)) - family_value(S, nseeds, metric, "none", (m,))
    if star is not None:
        for ver in ("plan", "proxy", "oracle"):
            v[f"E3t_star_{ver}"] = lead_change(star, nseeds, f"logloss_{ver}")
    return v


def reading_table(v: pd.DataFrame) -> pd.DataFrame:
    moves = {"E1t": dict(tfm=v.tfm_change_auc, booster=v.booster_change_auc, metric="auc"),
             "E3t": dict(tfm=v.tfm_change_logloss, booster=v.booster_change_logloss, metric="logloss")}
    return equivalence_family({k: v[k] for k in T_MARGINS}, T_MARGINS, min_n=MIN_DATASETS, moves=moves)


def variants(v: pd.DataFrame, pop: pd.DataFrame) -> dict[str, list[str]]:
    g = pop.set_index("name").reindex(v.index)
    return {"without TabArena": list(v.index[~g.source.str.contains("TabArena")]),
            "without reserve datasets": list(v.index[~g.reserve.astype(bool)]),
            "without low-signal": list(v.index[~g.low_signal.astype(bool)]),
            "open terms only": list(v.index[g.lic == "open"])}


def power_range(power: pd.DataFrame) -> list[dict]:
    rows = []
    for (test, shift), g in power.groupby(["test", "true_shift"]):
        rows.append(dict(item=f"power of {test} at a true change of {shift:g}, range over SD 0.0046 to 0.009, n 25 to 29, 3 and 5 seeds",
                         est=g.power_alpha_05.median(), lo=g.power_alpha_05.min(), hi=g.power_alpha_05.max(),
                         note=f"unadjusted; at the first Holm step {g.power_holm_first_step.min():.2f} to {g.power_holm_first_step.max():.2f}"))
    return rows


def companions(v: pd.DataFrame, pop: pd.DataFrame, power: pd.DataFrame | None) -> pd.DataFrame:
    rows = []
    for k, m in T_MARGINS.items():
        rows.append(hl_row(f"{k}: two-sided estimate and 95% interval", v[k], margin=m))
        rows.append(dict(item=f"{k}: datasets outside the margin", est=int((v[k].abs() > m).sum()), n=int(v[k].notna().sum()), label="exploratory"))
    for f in ("tfm", "booster"):
        for metric in ("auc", "logloss"):
            r = hl_row(f"{f} family change from control to tiltc, {metric}", v[f"{f}_change_{metric}"])
            rows.append(r | dict(note="sign: " + ("rise" if r["est"] > 0 else "fall")))
    for h in HS:
        rows += [hl_row(f"E1t at T{h} (dose)", v[f"E1t_T{h}"]), hl_row(f"E3t at T{h} (dose)", v[f"E3t_T{h}"])]
    for k in ("E1t", "E3t"):
        slope = pd.Series({d: np.polyfit(HS, [v.loc[d, f"{k}_T{h}"] for h in HS], 1)[0] for d in v.index})
        rows.append(hl_row(f"{k} dose slope over T1 to T4 (change per block)", slope))
    for label, names in variants(v, pop).items():
        for k, m in T_MARGINS.items():
            t = tost(v.loc[names, k], m)
            rows.append(hl_row(f"{k} {label}", v.loc[names, k], tost_p=t["p"], margin=m))
    for k, m in T_MARGINS.items():
        p = {d: tost(v[k].drop(d), m)["p"] for d in v.index}
        lo, hi = min(p, key=p.get), max(p, key=p.get)
        rows += [dict(item=f"{k} leave one out, smallest TOST p", n=len(v) - 1, p=p[lo], note=f"omitting {lo}", label="exploratory"),
                 dict(item=f"{k} leave one out, largest TOST p", n=len(v) - 1, p=p[hi], note=f"omitting {hi}", label="exploratory")]
    for m in TFMS:
        rows += [hl_row(f"E1t {m} against the booster family mean", v[f"E1t_{m}"]), hl_row(f"E3t {m} against the booster family mean", v[f"E3t_{m}"])]
    for k, mg in T_MARGINS.items():
        rows.append(hl_row(f"{k} without TabFM", v[f"{k}_without_tabfm"], tost_p=tost(v[f"{k}_without_tabfm"], mg)["p"], margin=mg))
    for f in ("tfm", "booster"):
        for h in HS:
            rows.append(hl_row(f"{f} family change in ROC AUC from control to tiltc at T{h} (dose)", v[f"{f}_change_auc_T{h}"]))
        outside = int((v[f"{f}_change_auc"] < -T_MARGINS["E1t"]).sum())
        rows.append(dict(item=f"datasets where the {f} family's ROC AUC fell by more than the E1t margin", est=outside, n=len(v), label="exploratory"))
    for m in (*FAMILY_MODELS, "logreg"):
        for metric in ("auc", "logloss"):
            rows.append(hl_row(f"{m} change from control to tiltc, {metric}", v[f"model_change_{metric}_{m}"], table="per model change"))
    r = v.prevalence_ratio
    rows.append(dict(item="T4 prevalence ratio, tiltc against control, median with min as lo and max as hi", n=int(r.notna().sum()), est=r.median(),
                     lo=r.min(), hi=r.max(), label="exploratory"))
    for metric in ("brier", "ece", "skill"):
        rows.append(hl_row(f"change of the lead in {metric} under tiltc, T4 S0", v[f"{metric}_lead_change"]))
    for ver in ("plan", "proxy", "oracle"):
        if f"E3t_star_{ver}" in v:
            rows.append(hl_row(f"E3t recalibrated, {ver}", v[f"E3t_star_{ver}"]))
    rows += [hl_row("E1 on the same datasets and seeds (committed tilt)", v.E1_same), hl_row("E3 on the same datasets and seeds (committed tilt)", v.E3_same)]
    rows += [dict(item="chance of at least one false rejection across the four families, Bonferroni bound", est=0.20,
                  note="no independence assumed"),
             dict(item="chance of at least one false rejection across the four families if independent", est=1 - 0.95 ** 4)]
    if power is not None:
        rows += power_range(power)
    return pd.DataFrame(rows)


def family_t(Sb: pd.DataFrame, St: pd.DataFrame, pop: pd.DataFrame, gate: pd.DataFrame, power: pd.DataFrame | None = None,
             star_b: pd.DataFrame | None = None, star_t: pd.DataFrame | None = None, min_seeds: int = MIN_SEEDS) -> dict[str, pd.DataFrame]:
    status, common = dataset_status(Sb, St, pop, gate, min_seeds)
    assert common, f"no dataset has {min_seeds} common complete seeds of both arms yet"
    S, nseeds = pool_scores(Sb, St, common)
    star = only_common(pd.concat([star_b[star_b.scenario == "none"], star_t]), common) if star_b is not None else None
    v = t_values(S, nseeds, star)
    fam = reading_table(v)
    dropped = status[status.status == "dropped"]
    fam = pd.concat([fam, pd.DataFrame({"test": "dropped dataset", "dataset": dropped.dataset, "note": dropped.reason})], ignore_index=True)
    return dict(family=fam, companions=companions(v, pop, power), by_dataset=status.set_index("dataset").join(v))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=2)
    a = ap.parse_args()
    if (pd.read_csv(OUT / "checks_b2_tiltc.csv").status == "FAILED").any() or (pd.read_csv(OUT / "checks_b2.csv").status == "FAILED").any():
        print("FAILED checks: family T is skipped")
        return
    pop = population("b2")
    star_t = star_study("b2_tiltc", a.jobs)
    out = family_t(pd.read_csv(OUT / "scores_b2.csv"), pd.read_csv(OUT / "scores_b2_tiltc.csv"), pop, pd.read_csv(OUT / "gate_tiltc.csv"),
                   pd.read_csv(OUT / "power_t.csv"), pd.read_csv(OUT / "scores_star_b2.csv"), star_t)
    out["family"].to_csv(OUT / "t_family.csv", index=False)
    out["companions"].to_csv(OUT / "t_companions.csv", index=False)
    out["by_dataset"].to_csv(OUT / "t_by_dataset.csv")
    print(out["family"].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
