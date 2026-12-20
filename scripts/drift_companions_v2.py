"""drift_companions_v2.py: the exploratory companions of plan_v2.md 7.1 to 7.5 on existing checkpoints. Estimates, 95 %
Hodges-Lehmann intervals and exact two-sided signed-rank p-values, no Holm and no verdict, unless a table says
otherwise. All X quantities are on the 23 datasets of the X population.

Usage: uv run python -m scripts.drift_companions_v2 [--jobs 2]   (after scripts.drift_analysis_v2)
"""
from __future__ import annotations

import argparse

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import spearmanr

from scripts.drift_analysis import s0_star, signed_rank
from scripts.drift_analysis_v2 import (
    MARGINS,
    OUT,
    RESULTS_V2,
    STUDIES,
    TILT_ARM,
    WINDOWS,
    b2_values,
    cell,
    equivalence_family,
    famean,
    lead_v2,
    n_seeds,
    one_sided_p,
    population,
    tost,
    x_population,
)
from scripts.drift_run import BOOSTERS, TFMS

SIX = (*TFMS, *BOOSTERS)
TFMS_NO_TABFM = ("tabpfn35", "tabicl")
EXPLORATORY = "exploratory"
VERSIONS = ("plan", "proxy", "oracle")
X_MARGIN = {"X1": 0.005, "X2": 0.009}


def hl(values: pd.Series, level: float = 0.95) -> dict:
    r = signed_rank(values, level)
    return dict(n=r["n_datasets"], est=r["est"], lo=r["lo"], hi=r["hi"], p=r["p"])


def hl_row(item: str, values: pd.Series, **extra) -> dict:
    return dict(item=item, **hl(values), label=EXPLORATORY, **extra)


def checks_failed(study: str) -> bool:
    return bool((pd.read_csv(OUT / f"checks_{study}.csv").status == "FAILED").any())


# ---------------------------------------------------------------- recalibrated log loss

def clipped_logloss(p: np.ndarray, lab: np.ndarray) -> float:
    q = np.clip(p.astype(np.float64), 1e-6, 1 - 1e-6)
    return float(-(lab * np.log(q) + (1 - lab) * np.log(1 - q)).mean())


def star_cells(d: dict, arms: tuple[str, ...]) -> list[dict]:
    """Log loss of a checkpoint's S0 and U scores at T3 and T4 after an intercept refit, three ways: on the two blocks before
    T_h of the same arm and fit (plan), on the block T_(h-1) only (proxy), and on T_h's own labels (oracle)."""
    out = []
    for arm in arms:
        for st in ("S0", "U"):
            if st == "U" and arm not in ("xup", "xdown"):
                continue
            for h in (3, 4):
                p, lab = d["preds"][arm, st, h], d["labels"][arm, st, h]
                win = [(d["preds"][arm, st, h - k], d["labels"][arm, st, h - k]) for k in (1, 2)]
                plan = s0_star(np.concatenate([w[0] for w in win]), np.concatenate([w[1] for w in win]), p)
                proxy = s0_star(*win[0], p)
                oracle = s0_star(p, lab, p)
                out.append(dict(dataset=d["dataset"], model=d["model"], seed=d["seed"], scenario=arm, strategy=st, block=h,
                                logloss=clipped_logloss(p, lab), logloss_plan=clipped_logloss(plan, lab),
                                logloss_proxy=clipped_logloss(proxy, lab), logloss_oracle=clipped_logloss(oracle, lab)))
    return out


def star_dataset(study: str, ds: str) -> list[dict]:
    assert study in STUDIES, f"unknown study {study}"
    arms = {"b2": ("none", "cov", "xup", "xdown"), "b2_tiltc": (TILT_ARM,)}.get(study)
    assert arms is not None, "recalibration is defined for the B2 studies"
    rows = []
    for path in sorted((RESULTS_V2 / study / ds).glob("*.joblib")):
        rows += star_cells(joblib.load(path), arms)
    return rows


def star_study(study: str, n_jobs: int = 2) -> pd.DataFrame:
    from scripts import drift_companions_v2 as me
    parts = Parallel(n_jobs=n_jobs)(delayed(me.star_dataset)(study, ds) for ds in population(study).name)
    return pd.DataFrame([r for part in parts for r in part])


# ---------------------------------------------------------------- per-dataset quantities of X

def x_lead(S: pd.DataFrame, nb: dict, metric: str, h: int = 4, d: str | None = None, tfms=TFMS) -> pd.Series:
    """The extrapolation quantity at T_h: lead of the fit on B1x minus the lead of the fit on U, on the same rows; mean of
    the two directions unless d is given."""
    ds = (d,) if d else ("up", "down")
    return sum(lead_v2(S, metric, f"x{k}", "S0", h, nb, tfms) - lead_v2(S, metric, f"x{k}", "U", h, nb, tfms) for k in ds) / len(ds)


def x_by_dataset(S: pd.DataFrame, nb: dict, star: pd.DataFrame, xpop: list[str]) -> pd.DataFrame:
    v = pd.DataFrame(index=sorted(S.dataset.unique()))
    for h in (1, 2, 3, 4):
        for metric, name in (("auc", "X1"), ("logloss", "X2")):
            v[f"{name}_T{h}"] = x_lead(S, nb, metric, h)
    for d in ("up", "down"):
        for metric, name in (("auc", "X1"), ("logloss", "X2")):
            v[f"{name}_{d}"] = x_lead(S, nb, metric, 4, d)
    for ver in VERSIONS:
        for h in (3, 4):
            for d in (None, "up", "down"):
                v[f"X2_star_{ver}_T{h}" + (f"_{d}" if d else "")] = x_lead(star, nb, f"logloss_{ver}", h, d)
    return v.loc[v.index.isin(xpop)]


def model_x(S: pd.DataFrame, nb: dict, model: str, metric: str, d: str | None = None) -> pd.Series:
    """One model's change from its own U fit to its own B1x fit, both on the same xup and xdown T4 rows."""
    ds = (d,) if d else ("up", "down")
    return sum(famean(cell(S, metric, f"x{k}", "S0", 4), [model], nb) - famean(cell(S, metric, f"x{k}", "U", 4), [model], nb) for k in ds) / len(ds)


# ---------------------------------------------------------------- B1 to B7

def b1_b2(xv: pd.DataFrame) -> pd.DataFrame:
    rows = [hl_row(f"{n} {d}", xv[f"{n}_{d}"], table="direction") for n in ("X1", "X2") for d in ("up", "down")]
    rows += [hl_row(f"{n} at T{h}", xv[f"{n}_T{h}"], table="dose") for n in ("X1", "X2") for h in (1, 2, 3, 4)]
    return pd.DataFrame(rows)


def b3(xv: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for h in (3, 4):
        rows.append(hl_row(f"X2 at T{h}, no recalibration", xv[f"X2_T{h}"], table="X2_star"))
        for ver in VERSIONS:
            for d in (None, "up", "down"):
                rows.append(hl_row(f"X2_star {ver} at T{h}" + (f", {d}" if d else ""), xv[f"X2_star_{ver}_T{h}" + (f"_{d}" if d else "")], table="X2_star"))
    return pd.DataFrame(rows)


def extrapolation_share(xpop: list[str], nb: dict) -> pd.DataFrame:
    """Per dataset: the share of the arm's T4 rows with a numeric feature outside B1x's range, the same share of the control's
    T4 rows against the same B1x (block_shares), and their difference. A categorical level unseen in B1x is not counted,
    unlike plan 6.2."""
    from scripts.drift_run_v2 import load
    from scripts.drift_windows import pools
    from scripts.drift_windows_v2 import beyond, block_shares, z_extrap
    out = {}
    for ds in xpop:
        X, y, cats = load("b2", ds)
        z = z_extrap(X, cats, y)
        arm, ctl = [], []
        for seed in range(nb[ds]):
            P0 = pools(y, seed)[0]
            d = joblib.load(RESULTS_V2 / "b2" / ds / f"catboost_seed{seed}.joblib")
            for k in ("up", "down"):
                b1x = P0[~beyond(z, k)[P0]]
                arm.append(block_shares(X, z, b1x, d["rows"][f"x{k}", "S0", 4], k)[1])
                stored = next(s for s in d["extra"]["shares"] if s["arm"] == f"x{k}" and s["block"] == 4)["share_feature"]
                assert np.isclose(arm[-1], stored, equal_nan=True), (ds, seed, k)
                ctl.append(block_shares(X, z, b1x, d["rows"]["none", "S0", 4], k)[1])
        out[ds] = dict(arm_share=np.mean(arm), control_share=np.mean(ctl), extrap_share=np.mean(arm) - np.mean(ctl))
    return pd.DataFrame(out).T


def b4(xv: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col, label in (("extrap_share", "arm minus control"), ("arm_share", "arm")):
        s = xv[col]
        rows += [dict(item=f"extrapolation share ({label}), median with min as lo and max as hi", n=int(s.notna().sum()), est=s.median(), lo=s.min(),
                      hi=s.max(), label=EXPLORATORY, table="extrapolation share"),
                 dict(item=f"datasets under 0.05, share ({label})", n=int(s.notna().sum()), est=int((s < 0.05).sum()), label=EXPLORATORY, table="extrapolation share"),
                 dict(item=f"datasets under 0.10, share ({label})", n=int(s.notna().sum()), est=int((s < 0.10).sum()), label=EXPLORATORY, table="extrapolation share")]
    s = xv.extrap_share
    high = s > s.median()
    for half, mask in (("above the median share", high), ("at or below the median share", ~high & s.notna())):
        for name in ("X1_T4", "X2_T4", "X2_star_plan_T4"):
            rows.append(hl_row(f"{name.replace('_T4', '')} {half}", xv.loc[mask, name], table="extrapolation split"))
    return pd.DataFrame(rows)


def variants(v: pd.Series, pop: pd.DataFrame) -> dict[str, pd.Series]:
    g = pop.set_index("name")
    return {"all": v, "without TabArena": v[~g.source.reindex(v.index).str.contains("TabArena")],
            "open terms only": v[g.lic.reindex(v.index) == "open"],
            "without the three largest absolute values": v.drop(v.abs().nlargest(3).index),
            "without hazelnut-spread-contaminant-detection": v.drop("hazelnut-spread-contaminant-detection", errors="ignore"),
            "without hazelnut-spread-contaminant-detection and MiniBooNE": v.drop(["hazelnut-spread-contaminant-detection", "MiniBooNE"], errors="ignore")}


def leave_one_out(name: str, v: pd.Series, one_sided: bool = False) -> list[dict]:
    p = {d: (one_sided_p(v.drop(d).dropna().to_numpy()) if one_sided else signed_rank(v.drop(d))["p"]) for d in v.dropna().index}
    lo, hi = min(p, key=p.get), max(p, key=p.get)
    return [dict(item=f"{name} leave one out, smallest p", n=len(p) - 1, p=p[lo], note=lo, label=EXPLORATORY),
            dict(item=f"{name} leave one out, largest p", n=len(p) - 1, p=p[hi], note=hi, label=EXPLORATORY)]


def b5(xv: pd.DataFrame, vc: pd.DataFrame, pop: pd.DataFrame, pop_c: pd.DataFrame) -> pd.DataFrame:
    rows = [hl_row(f"X2 {k}", v, table="X2 sensitivity") for k, v in variants(xv.X2_T4, pop).items() if k != "all"]
    rows += leave_one_out("X2", xv.X2_T4)
    for name in ("C0", "C3"):
        rows += leave_one_out(name, vc[name].dropna(), one_sided=name == "C0")
    rows.append(hl_row("C0 without albert and kick", vc.C0.dropna().drop(["albert", "kick"]), table="C sensitivity"))
    # Study C's TFM family is TabPFN-3.5 and TabICLv2 (TabFM sees at most 5,000 rows of context); the three-model rows
    for name in ("C0", "C3"):
        v3 = vc[f"{name}_three"].dropna()
        r = hl_row(f"{name} with all three TFMs", v3, table="C sensitivity")
        if name == "C0":
            r["p"] = one_sided_p(v3.to_numpy())
        rows.append(r | dict(note=f"{int((v3 > 0).sum())} of {len(v3)} datasets positive"))
    c3 = vc.C3.dropna()
    rows.append(dict(item="C3 datasets with a negative change", n=len(c3), est=int((c3 < 0).sum()), label=EXPLORATORY, table="C sensitivity"))
    return pd.DataFrame(rows)


def b6(S: pd.DataFrame, nb: dict, xpop: list[str], xv: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for m in SIX:
        for metric, name in (("auc", "X1"), ("logloss", "X2")):
            rows.append(hl_row(f"{name} {m} against its own U fit", model_x(S, nb, m, metric).loc[xpop], table="per model X"))
    v = b2_values(S, nb)
    for f in ("tfm", "booster"):
        for metric, label in (("auc", "ROC AUC"), ("logloss", "log loss")):
            for d in ("up", "down"):
                rows.append(hl_row(f"{f} family change from U to B1x, {label}, {d}", v.loc[xpop, f"xmove_{f}_{metric}_{d}"], table="family change"))
    return pd.DataFrame(rows)


def b7(s1r: pd.DataFrame, xpop: list[str]) -> pd.DataFrame:
    s = s1r.loc[xpop]
    rows = [hl_row(f"lead in the refit gain at T4, {c}", s[c], table="refit gain, X") for c in ("S1_xup", "S1_xdown", "S1r_xup", "S1r_xdown")]
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- B8, B9, B10

def model_lead(S: pd.DataFrame, nb: dict, model: str, metric: str, arm: str, strategy: str, h: int = 4) -> pd.Series:
    x = cell(S, metric, arm, strategy, h)
    return famean(x, [model], nb) - famean(x, BOOSTERS, nb)


def b8(Sb: pd.DataFrame, nb: dict, Sc: pd.DataFrame, nc: dict, xpop: list[str]) -> pd.DataFrame:
    """Each TFM alone against the booster family mean."""
    rows = []
    for m in TFMS:
        e1 = model_lead(Sb, nb, m, "auc", "cov", "S0") - model_lead(Sb, nb, m, "auc", "none", "S0")
        e3 = model_lead(Sb, nb, m, "logloss", "cov", "S0") - model_lead(Sb, nb, m, "logloss", "none", "S0")
        x1 = sum(model_lead(Sb, nb, m, "auc", f"x{d}", "S0") - model_lead(Sb, nb, m, "auc", f"x{d}", "U") for d in ("up", "down")) / 2
        x2 = sum(model_lead(Sb, nb, m, "logloss", f"x{d}", "S0") - model_lead(Sb, nb, m, "logloss", f"x{d}", "U") for d in ("up", "down")) / 2
        rows += [hl_row(f"E1 {m}", e1, table="per model"), hl_row(f"E3 {m}", e3, table="per model"),
                 hl_row(f"X1 {m}", x1.loc[xpop], table="per model"), hl_row(f"X2 {m}", x2.loc[xpop], table="per model")]
        lead = {w: model_lead(Sc, nc, m, "auc", "none", f"S0@{w}") for w in WINDOWS}
        for w in WINDOWS:
            rows.append(hl_row(f"control lead in ROC AUC at {w} rows, {m}", lead[w], table="window size"))
        rows += [hl_row(f"C0 {m}", lead[20_000], table="per model"), hl_row(f"C3 {m}", lead[20_000] - lead[1_000], table="per model")]
    return pd.DataFrame(rows)


def per_seed_value(S: pd.DataFrame, metric: str) -> pd.DataFrame:
    """E1 or E3 per dataset and seed: the lead under the tilt minus the lead under the control, T4, S0."""
    def lead(arm):
        x = cell(S, metric, arm, "S0", 4).unstack("model")
        return x[list(TFMS)].mean(axis=1, skipna=False) - x[list(BOOSTERS)].mean(axis=1, skipna=False)
    return (lead("cov") - lead("none")).dropna().rename("v").reset_index()


def b9(S: pd.DataFrame, vb: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for k, metric in (("E1", "auc"), ("E3", "logloss")):
        ps = per_seed_value(S, metric).groupby("dataset").v.agg(["std", "count"])
        se = (ps["std"] / np.sqrt(ps["count"])).reindex(vb.index)
        sd = vb[k].std()
        rms = float(np.sqrt((se ** 2).mean()))
        out = ((vb[k].abs() > MARGINS[k]) & (vb[k].abs() > 2 * se)).sum()
        rows.append(dict(test=k, between_dataset_sd=sd, rms_seed_se=rms, implied_heterogeneity_sd=float(np.sqrt(max(sd ** 2 - rms ** 2, 0))),
                         outside_margin=int((vb[k].abs() > MARGINS[k]).sum()), outside_margin_and_over_2_se=int(out), n=int(vb[k].notna().sum()),
                         label=EXPLORATORY))
    return pd.DataFrame(rows)


def b10(S: pd.DataFrame, nb: dict, vb: pd.DataFrame) -> pd.DataFrame:
    big = (vb.tfm_change_auc.abs() > 0.005) | (vb.booster_change_auc.abs() > 0.005)
    move = vb[["tfm_change_auc", "booster_change_auc"]].abs().max(axis=1)
    e1 = {h: lead_v2(S, "auc", "cov", "S0", h, nb) - lead_v2(S, "auc", "none", "S0", h, nb) for h in (1, 2, 3, 4)}
    slope = pd.Series({d: np.polyfit([1, 2, 3, 4], [e1[h][d] for h in (1, 2, 3, 4)], 1)[0] for d in vb.index})
    r, p = spearmanr(vb.E1.abs(), move)
    return pd.DataFrame([hl_row("E1 on datasets where a family moved by more than 0.005", vb.E1[big], note=f"{int(big.sum())} datasets"),
                         dict(item="Spearman of |E1| and the larger family move", n=len(vb), est=r, p=p),
                         hl_row("E1 dose slope over T1 to T4 (change per block)", slope)]).assign(label="exploratory, post hoc")


# ---------------------------------------------------------------- B13 to B19

def b13(Sc: pd.DataFrame, nc: dict, vc: pd.DataFrame) -> pd.DataFrame:
    rows = [hl_row("C1: tilt effect on the lead, 20,000 minus 1,000 rows", vc.C1), hl_row("C2: X1 at 20,000 minus 1,000 rows", vc.C2),
            hl_row("tilt effect on the lead at 20,000 rows", vc.tilt_20000)]
    ll = {w: lead_v2(Sc, "logloss", "none", f"S0@{w}", 4, nc, ("tabpfn35", "tabicl")) for w in WINDOWS}
    rows += [hl_row("C0 in log loss (control lead at 20,000 rows)", ll[20_000]), hl_row("C3 in log loss (20,000 minus 1,000 rows)", ll[20_000] - ll[1_000])]
    c3 = vc.C3
    rows += [dict(item=f"C3 in ROC AUC, {d}", n=1, est=v, note="opposite sign to the typical change" if np.sign(v) != np.sign(c3.median()) else "", label=EXPLORATORY)
             for d, v in c3.items()]
    return pd.DataFrame(rows)


def b14(s1r: pd.DataFrame, xpop: list[str]) -> pd.DataFrame:
    x = s1r.loc[xpop]
    xs1, xs1r = (x.S1_xup + x.S1_xdown) / 2, (x.S1r_xup + x.S1r_xdown) / 2
    return pd.DataFrame([hl_row("E2 with S1 (30 datasets)", s1r.E2_S1), hl_row("E2 with S1r (30 datasets)", s1r.E2_S1r),
                         hl_row("E2 with S1r minus E2 with S1", s1r.E2_S1r - s1r.E2_S1),
                         hl_row("X refit contrast with S1, mean of directions", xs1), hl_row("X refit contrast with S1r, mean of directions", xs1r),
                         hl_row("X refit contrast, S1r minus S1", xs1r - xs1)])


def b15(Sb: pd.DataFrame, xpop: list[str], xv: pd.DataFrame, St: pd.DataFrame | None = None) -> pd.DataFrame:
    def prev(S, arm, strategy="S0"):
        return S[(S.scenario == arm) & (S.strategy == strategy) & (S.block == 4) & (S.model == "catboost")].groupby("dataset").prevalence.mean()
    ctl = prev(Sb, "none")
    rows = []
    for arm in ("xup", "xdown", "cov"):
        s = prev(Sb, arm)
        ratio = (s / ctl).loc[xpop if arm != "cov" else ctl.index]
        rows.append(dict(item=f"T4 prevalence ratio, {arm} against control", n=len(ratio), est=ratio.median(), lo=ratio.min(), hi=ratio.max(),
                         note="median | min | max", label=EXPLORATORY))
        if arm == "xup":
            r, p = spearmanr((s - ctl).loc[xpop], xv.X2_up.loc[xpop])
            rows.append(dict(item="Spearman of the up arm's prevalence shift (arm minus control) and X2_up", n=len(xpop), est=r, p=p, label=EXPLORATORY))
    if St is not None:
        ratio = prev(St, TILT_ARM) / ctl.reindex(prev(St, TILT_ARM).index)
        rows.append(dict(item="T4 prevalence ratio, tiltc against control", n=len(ratio), est=ratio.median(), lo=ratio.min(), hi=ratio.max(),
                         note="median | min | max", label=EXPLORATORY))
    return pd.DataFrame(rows)


def b16(Sb: pd.DataFrame, nb: dict, Sc: pd.DataFrame, nc: dict) -> pd.DataFrame:
    """The boosters' tuning metric: the control lead in log loss (positive: TFMs worse)."""
    lb = lead_v2(Sb, "logloss", "none", "S0", 4, nb)
    rows = [hl_row("Study B2 control lead in log loss at T4, S0", lb, note=f"TFM better on {int((lb < 0).sum())} of {int(lb.notna().sum())}")]
    for w in WINDOWS:
        lc = lead_v2(Sc, "logloss", "none", f"S0@{w}", 4, nc, ("tabpfn35", "tabicl"))
        rows.append(hl_row(f"Study C control lead in log loss at {w} rows, T4, S0", lc, note=f"TFM better on {int((lc < 0).sum())} of {int(lc.notna().sum())}"))
    return pd.DataFrame(rows)


def b17(vb: pd.DataFrame, xpop: list[str]) -> pd.DataFrame:
    """TOST of X1 and X2 at the E margins, Holm over the two, read by the sign-aware rule; the minimum of the X family (20) applies."""
    v = vb.loc[xpop]
    moves = {"X1": dict(tfm=v.xmove_tfm_auc, booster=v.xmove_booster_auc, metric="auc"),
             "X2": dict(tfm=v.xmove_tfm_logloss, booster=v.xmove_booster_logloss, metric="logloss")}
    t = equivalence_family({k: v[k] for k in X_MARGIN}, X_MARGIN, min_n=20, moves=moves)
    return t.assign(note="not planned in plan 7.2; X is the arm that degrades; the family changes are the fit on B1x against the fit on U")


def b18(Sb: pd.DataFrame, nb: dict, Sc: pd.DataFrame, nc: dict, star: pd.DataFrame, xpop: list[str]) -> pd.DataFrame:
    rows = []
    for metric in ("skill", "ece", "brier"):
        e = lead_v2(Sb, metric, "cov", "S0", 4, nb) - lead_v2(Sb, metric, "none", "S0", 4, nb)
        x = x_lead(Sb, nb, metric).loc[xpop]
        rows += [hl_row(f"E-type: change of the lead in {metric} under the tilt, T4 S0", e, table="calibration"),
                 hl_row(f"X-type: lead in {metric}, B1x against U, T4", x, table="calibration"),
                 hl_row(f"control lead in {metric}, Study B2, T4 S0", lead_v2(Sb, metric, "none", "S0", 4, nb), table="calibration")]
        c = {w: lead_v2(Sc, metric, "none", f"S0@{w}", 4, nc, ("tabpfn35", "tabicl")) for w in WINDOWS}
        rows += [hl_row(f"control lead in {metric}, Study C at {w} rows", c[w], table="calibration") for w in WINDOWS]
        rows.append(hl_row(f"C3-type: control lead in {metric}, 20,000 minus 1,000 rows", c[20_000] - c[1_000], table="calibration"))
    for ver in ("none", *VERSIONS):
        col = "logloss" if ver == "none" else f"logloss_{ver}"
        e3 = lead_v2(star, col, "cov", "S0", 4, nb) - lead_v2(star, col, "none", "S0", 4, nb)
        rows.append(hl_row(f"E3 recalibrated, {ver}" if ver != "none" else "E3 from the same rescored cells, no recalibration", e3, table="recalibrated E3"))
    return pd.DataFrame(rows)


def b19(S: pd.DataFrame, nb: dict, xpop: list[str]) -> pd.DataFrame:
    """E1, E3, X1 and X2 with the TFM family of TabPFN-3.5 and TabICLv2; E1 and E3 also on the datasets that pass the center-tilt gate."""
    gate = pd.read_csv(OUT / "gate_tiltc.csv")
    survivors = list(gate[gate.verdict == "pass"].dataset)
    rows = []
    for label, tfms in (("with all three TFMs", TFMS), ("without TabFM", TFMS_NO_TABFM)):
        v = b2_values(S, nb, tfms)
        for k in ("E1", "E3"):
            for sub, names in (("all datasets", list(v.index)), ("datasets that pass the center-tilt gate", survivors)):
                t = tost(v.loc[names, k], MARGINS[k])
                rows.append(hl_row(f"{k} {label}, {sub}", v.loc[names, k], tost_p=t["p"], margin=MARGINS[k]))
        for k in ("X1", "X2"):
            rows.append(hl_row(f"{k} {label}", v.loc[xpop, k]))
    return pd.DataFrame(rows).assign(table="TabFM sensitivity")


# ---------------------------------------------------------------- main

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=2)
    a = ap.parse_args()
    for study in ("b2", "c"):
        if checks_failed(study):
            print(f"FAILED checks in study {study}: the companions are skipped")
            return
    pop, pop_c = population("b2"), population("c")
    xpop = x_population(pop)
    Sb, Sc = pd.read_csv(OUT / "scores_b2.csv"), pd.read_csv(OUT / "scores_c.csv")
    nb, nc = n_seeds("b2"), n_seeds("c")
    vb, vc = pd.read_csv(OUT / "values_b2.csv", index_col=0), pd.read_csv(OUT / "values_c.csv", index_col=0)
    s1r = pd.read_csv(OUT / "s1r_values.csv", index_col=0)
    star = star_study("b2", a.jobs)
    star.to_csv(OUT / "scores_star_b2.csv", index=False)
    xv = x_by_dataset(Sb, nb, star, xpop)
    xv = xv.join(extrapolation_share(xpop, nb))
    xv.to_csv(OUT / "x_by_dataset.csv")
    x_companions = pd.concat([b1_b2(xv), b3(xv), b4(xv), b5(xv, vc, pop, pop_c), b6(Sb, nb, xpop, xv), b7(s1r, xpop)], ignore_index=True)
    x_companions.to_csv(OUT / "x_companions.csv", index=False)
    b17(vb, xpop).to_csv(OUT / "x_tost.csv", index=False)
    b8(Sb, nb, Sc, nc, xpop).to_csv(OUT / "model_tables.csv", index=False)
    b9(Sb, vb).to_csv(OUT / "seed_noise.csv", index=False)
    b10(Sb, nb, vb).to_csv(OUT / "post_hoc_e1.csv", index=False)
    b13(Sc, nc, vc).to_csv(OUT / "window_size.csv", index=False)
    b14(s1r, xpop).to_csv(OUT / "refit_contrasts.csv", index=False)
    St = pd.read_csv(OUT / "scores_b2_tiltc.csv") if (OUT / "scores_b2_tiltc.csv").exists() else None
    b15(Sb, xpop, xv, St).to_csv(OUT / "prior_shift.csv", index=False)
    b16(Sb, nb, Sc, nc).to_csv(OUT / "metric_check.csv", index=False)
    b18(Sb, nb, Sc, nc, star, xpop).to_csv(OUT / "calibration_tables.csv", index=False)
    b19(Sb, nb, xpop).to_csv(OUT / "tabfm_sensitivity.csv", index=False)
    print(pd.read_csv(OUT / "x_tost.csv").round(4).to_string(index=False))


if __name__ == "__main__":
    main()
