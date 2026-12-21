"""drift_analysis_v2.py: the analysis of plan_v2.md. Part 0 (cost of a refresh) reads the v1 checkpoints.

Usage: uv run python -m scripts.drift_analysis_v2
"""
from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from scripts.drift_analysis import holm, metrics, signed_rank, signed_rank_null
from scripts.drift_run import BOOSTERS, MODELS, RESULTS, TFMS
from scripts.drift_run_v2 import RESULTS as RESULTS_V2
from scripts.drift_run_v2 import population as runner_population
from scripts.drift_windows import PUBLIC_A, STUDY_B

OUT = Path(__file__).resolve().parent.parent / "results" / "v2"
TFMS_C = ("tabpfn35", "tabicl")        # the TFMs that see the whole window at every size in Study C
MARGINS = {"E1": 0.005, "E2": 0.005, "E3": 0.009}
MIN_N = {"X": 20, "C": 8}
WINDOWS = (1_000, 5_000, 20_000)
DEVICE = {"tabfm": "mps"}  # SDB's TabFM wrapper defaults to mps; every other model ran on cpu
STUDIES = ("b2", "b2_tiltc", "b2_tiltc_s1", "c")
B2_STUDIES = ("b2", "b2_tiltc", "b2_tiltc_s1")
TILT_ARM = "tiltc"
STATE_WORDS = {"degrading": "equivalent, drift strong enough",
               "easier": "equivalent, the shift made the task easier (stability, not robustness)",
               "weak": "equivalent, drift too weak to test robustness"}


def population(study: str) -> pd.DataFrame:
    """The study's datasets: b2_tiltc and b2_tiltc_s1 run on the b2 population."""
    if study in B2_STUDIES:
        return runner_population("b2")
    assert study == "c", f"unknown study {study}"
    return runner_population("c")


def x_population(pop: pd.DataFrame) -> list[str]:
    return sorted(pop[pop.population == "E+X"].name)


def refresh_rows(model: str, times: list[dict], scenario: str = "none") -> list[dict]:
    """One row per refresh at T2 to T4 of the control scenario (Study A has none: scenario "") and strategy S1 or S2: the fit on the window
    plus the prediction of the block (a TFM fits lazily, so its cost is in the prediction), and for S2 the
    re-tuning of a booster on that window. A model's cost has two parts, reported apart: the fit (and tuning) per
    1,000 window rows, and the prediction per 1,000 block rows."""
    t = {x["stage"]: x for x in times}
    rows = []
    for strategy in ("S1", "S2"):
        for h in (2, 3, 4):
            tag = f"{strategy} {scenario} {h}".replace("  ", " ")
            fit, pred = t[f"fit {tag}"], t[f"predict {tag}"]
            tune = t.get(f"tune S2_{h}", {"seconds": 0.0}) if strategy == "S2" else {"seconds": 0.0}
            rows.append(dict(model=model, device=DEVICE.get(model, "cpu"), strategy=strategy, block=h, window_rows=fit["rows"],
                             block_rows=pred["rows"], fit=fit["seconds"], predict=pred["seconds"], tune=tune["seconds"],
                             refresh=fit["seconds"] + pred["seconds"] + tune["seconds"]))
    return rows


def refresh_cost(runs: Path = RESULTS) -> pd.DataFrame:
    rows = []
    for ds in (*STUDY_B, *PUBLIC_A):  # restricted datasets are left out
        for p in sorted((runs / ds).glob("*.joblib")):
            r = joblib.load(p)
            rows += [dict(row, dataset=ds, seed=r["seed"])
                     for row in refresh_rows(r["model"], r["times"], "none" if ds in STUDY_B else "")]
    d = pd.DataFrame(rows).assign(fit_per_1000_window_rows=lambda x: (x.fit + x.tune) / x.window_rows * 1000,
                                  predict_per_1000_block_rows=lambda x: x.predict / x.block_rows * 1000)
    g = d.groupby(["model", "device", "strategy"])
    return g.agg(refreshes=("refresh", "size"), median_window_rows=("window_rows", "median"), median_block_rows=("block_rows", "median"),
                 median_fit=("fit", "median"), median_tune=("tune", "median"), median_predict=("predict", "median"),
                 median_refresh=("refresh", "median"), fit_per_1000_window_rows=("fit_per_1000_window_rows", "median"),
                 predict_per_1000_block_rows=("predict_per_1000_block_rows", "median")).reset_index()


def one_sided_p(d: np.ndarray) -> float:
    """Exact one-sided signed-rank p-value that the center of symmetry of d is above zero. Zeros are dropped and
    the absolute differences must be distinct."""
    d = d[d != 0]
    n = len(d)
    assert len(np.unique(np.abs(d))) == n, "tied absolute differences: the exact p-value would not be exact"
    w = int(round(np.sum(np.argsort(np.argsort(np.abs(d))) [d > 0] + 1)))
    return float(signed_rank_null(n)[w:].sum() / 2.0 ** n)


def tost(values: pd.Series, margin: float) -> dict:
    """Two one-sided exact signed-rank tests that the pseudo-median of the per-dataset values lies inside
    (-margin, margin): the values shifted by +margin must have a center above zero, and shifted by -margin below.
    The TOST p-value is the larger of the two."""
    v = values.dropna().to_numpy(dtype=float)
    lower, upper = one_sided_p(v + margin), one_sided_p(margin - v)
    return dict(n=len(v), margin=margin, p_lower=lower, p_upper=upper, p=max(lower, upper))


def drift_state(tfm: dict, booster: dict, margin: float, metric: str) -> str:
    """The strength of the drift from each family's own change in its metric, each a Hodges-Lehmann dict with the
    95% interval: "degrading" if one family's whole interval lies beyond the margin in the harmful direction
    (ROC AUC down, log loss up), "easier" if none does and one family's whole interval lies beyond it the other
    way, otherwise "weak"."""
    sign = -1 if metric == "auc" else 1
    harm = [sorted((sign * m["lo"], sign * m["hi"])) for m in (tfm, booster)]
    if max(lo for lo, _ in harm) > margin:
        return "degrading"
    return "easier" if min(hi for _, hi in harm) < -margin else "weak"


def reading(holm_p: float, state: str, alpha: float = 0.05) -> str:
    if np.isnan(holm_p):
        return "underpowered"
    return STATE_WORDS[state] if holm_p < alpha else "no equivalence shown at this margin"


def equivalence_family(values: dict[str, pd.Series], margins: dict[str, float], min_n: int = 25, alpha: float = 0.05,
                       moves: dict[str, dict] | None = None) -> pd.DataFrame:
    """E1 to E3: the verdict is the Holm-adjusted TOST p-value; each interval is the Hodges-Lehmann interval at
    the level the adjusted test uses, 1 - 2 * alpha / rank of the test in the Holm order. moves gives, per test,
    the per-dataset change of each family in the metric that measures the strength of the drift
    (dict(tfm=Series, booster=Series, metric="auc" or "logloss")); the table then also holds each family's
    Hodges-Lehmann change, the drift state and the reading."""
    t = {k: tost(values[k], margins[k]) for k in values}
    testable = {k: r["p"] for k, r in t.items() if r["n"] >= min_n}
    adj = holm(testable) if testable else {}
    order = sorted(testable, key=testable.get)
    rows = []
    for k, r in t.items():
        step = len(testable) - order.index(k) if k in testable else 1
        ci = signed_rank(values[k], level=1 - 2 * alpha / step)
        row = dict(test=k, n=r["n"], margin=r["margin"], est=ci["est"], lo=ci["lo"], hi=ci["hi"], ci_level=1 - 2 * alpha / step,
                   tost_p=r["p"], holm_p=adj.get(k, np.nan),
                   verdict="underpowered" if r["n"] < min_n else ("equivalent" if adj[k] < alpha else "no equivalence shown"))
        if moves is not None:
            m = moves[k]
            tfm, booster = signed_rank(m["tfm"]), signed_rank(m["booster"])
            state = drift_state(tfm, booster, r["margin"], m["metric"])
            row |= dict(family_move_tfm=tfm["est"], family_move_tfm_lo=tfm["lo"], family_move_tfm_hi=tfm["hi"],
                        family_move_booster=booster["est"], family_move_booster_lo=booster["lo"], family_move_booster_hi=booster["hi"],
                        drift_state=state, reading=reading(row["holm_p"], state, alpha))
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- scoring

def score_dataset_v2(study: str, ds: str) -> list[dict]:
    """One row per model, seed, arm, strategy and block of a dataset's v2 checkpoints (the sanity rescore of a
    b2_tiltc checkpoint is not a score)."""
    assert study in STUDIES, f"unknown study {study}"
    rows = []
    for path in sorted((RESULTS_V2 / study / ds).glob("*.joblib")):
        d = joblib.load(path)
        for (arm, strategy, h), p in d["preds"].items():
            if arm == "chk":
                continue
            rows.append(dict(study=study, dataset=ds, model=d["model"], seed=d["seed"], scenario=arm, strategy=strategy,
                             block=h, **metrics(p, d["labels"][arm, strategy, h])))
    return rows


def score_study(study: str, n_jobs: int = 2) -> pd.DataFrame:
    from scripts import drift_analysis_v2 as me
    assert study in STUDIES, f"unknown study {study}"
    parts = Parallel(n_jobs=n_jobs)(delayed(me.score_dataset_v2)(study, ds) for ds in population(study).name)
    return pd.DataFrame([r for part in parts for r in part])


def n_seeds(study: str) -> dict[str, int]:
    pop = population(study)
    if study in B2_STUDIES:
        return dict(zip(pop.name, pop.seeds.astype(int)))
    assert study == "c", f"unknown study {study}"
    return {d: 3 for d in pop.name}


def cell(S: pd.DataFrame, metric: str, arm: str, strategy: str, h: int) -> pd.Series:
    d = S[(S.scenario == arm) & (S.strategy == strategy) & (S.block == h)]
    return d.set_index(["dataset", "seed", "model"])[metric]


def famean(x: pd.Series, models, nseeds: dict[str, int]) -> pd.Series:
    """Per dataset: the mean over the family's models, then over seeds; missing if any cell or any seed is missing."""
    per = x.unstack("model")[list(models)].mean(axis=1, skipna=False)
    g = per.groupby("dataset")
    return g.mean().where(g.count() == pd.Series({d: nseeds[d] for d in g.count().index}))


def lead_v2(S, metric, arm, strategy, h, nseeds, tfms=TFMS) -> pd.Series:
    x = cell(S, metric, arm, strategy, h)
    return famean(x, tfms, nseeds) - famean(x, BOOSTERS, nseeds)


def b2_values(S: pd.DataFrame, nseeds: dict[str, int], tfms=TFMS) -> pd.DataFrame:
    """Per-dataset quantities of families E and X and their companions (plan_v2.md 7.1, 7.2)."""
    def L(metric, arm, strategy, h):
        return lead_v2(S, metric, arm, strategy, h, nseeds, tfms)

    def fam(metric, arm, models, strategy="S0"):
        return famean(cell(S, metric, arm, strategy, 4), models, nseeds)

    v = pd.DataFrame(index=sorted(S.dataset.unique()))
    v["E1"] = L("auc", "cov", "S0", 4) - L("auc", "none", "S0", 4)
    v["E2"] = (L("auc", "cov", "S1", 4) - L("auc", "cov", "S0", 4)) - (L("auc", "none", "S1", 4) - L("auc", "none", "S0", 4))
    v["E3"] = L("logloss", "cov", "S0", 4) - L("logloss", "none", "S0", 4)
    for metric, name in (("auc", "X1"), ("logloss", "X2")):
        for d in ("up", "down"):
            v[f"{name}_{d}"] = L(metric, f"x{d}", "S0", 4) - L(metric, f"x{d}", "U", 4)
        v[name] = (v[f"{name}_up"] + v[f"{name}_down"]) / 2
    v["control_lead_auc"], v["control_lead_logloss"] = L("auc", "none", "S0", 4), L("logloss", "none", "S0", 4)
    for metric, name in (("auc", "auc"), ("logloss", "logloss")):
        v[f"tfm_change_{name}"] = fam(metric, "cov", tfms) - fam(metric, "none", tfms)
        v[f"booster_change_{name}"] = fam(metric, "cov", BOOSTERS) - fam(metric, "none", BOOSTERS)
    v["refit_gain_tfm"] = famean(cell(S, "auc", "cov", "S1", 4) - cell(S, "auc", "cov", "S0", 4), tfms, nseeds)
    v["refit_gain_booster"] = famean(cell(S, "auc", "cov", "S1", 4) - cell(S, "auc", "cov", "S0", 4), BOOSTERS, nseeds)

    def log_error_ratio(arm):
        t, b = fam("auc", arm, tfms), fam("auc", arm, BOOSTERS)
        return np.log((1 - t) / (1 - b))
    v["control_log_error_ratio"] = log_error_ratio("none")
    v["log_error_ratio_change"] = log_error_ratio("cov") - v["control_log_error_ratio"]
    for f, models in (("tfm", tfms), ("booster", BOOSTERS)):  # each family's own change from the U fit to the B1x fit
        for metric in ("auc", "logloss"):
            for d in ("up", "down"):
                v[f"xmove_{f}_{metric}_{d}"] = fam(metric, f"x{d}", models) - fam(metric, f"x{d}", models, "U")
            v[f"xmove_{f}_{metric}"] = (v[f"xmove_{f}_{metric}_up"] + v[f"xmove_{f}_{metric}_down"]) / 2
    return v


def mask_x(v: pd.DataFrame, xpop: list[str]) -> pd.DataFrame:
    """The X columns of a per-dataset table are defined on the X population only."""
    v = v.copy()
    cols = [c for c in v if c.startswith(("X1", "X2", "xmove"))]
    v.loc[~v.index.isin(xpop), cols] = np.nan
    return v


def c_values(S: pd.DataFrame, nseeds: dict[str, int]) -> pd.DataFrame:
    """Per-dataset quantities of family C (plan_v2.md 7.3) with the primary TFM family, and the three-model version."""
    def L(arm, strategy, tfms, metric="auc"):
        return lead_v2(S, metric, arm, strategy, 4, nseeds, tfms)

    v = pd.DataFrame(index=sorted(S.dataset.unique()))
    for fam_name, tfms in (("", TFMS_C), ("_three", TFMS)):
        for w in WINDOWS:
            v[f"lead{fam_name}_{w}"] = L("none", f"S0@{w}", tfms)
            v[f"tilt{fam_name}_{w}"] = L("cov", f"S0@{w}", tfms) - v[f"lead{fam_name}_{w}"]
            v[f"X1{fam_name}_{w}"] = sum(L(f"x{d}", f"S0@{w}", tfms) - L(f"x{d}", f"U@{w}", tfms) for d in ("up", "down")) / 2
        v[f"C0{fam_name}"] = v[f"lead{fam_name}_20000"]
        v[f"C3{fam_name}"] = v[f"lead{fam_name}_20000"] - v[f"lead{fam_name}_1000"]
        v[f"C1{fam_name}"] = v[f"tilt{fam_name}_20000"] - v[f"tilt{fam_name}_1000"]
        v[f"C2{fam_name}"] = v[f"X1{fam_name}_20000"] - v[f"X1{fam_name}_1000"]
    return v


# ---------------------------------------------------------------- tests

def x_family(v: pd.DataFrame, xpop: list[str], alpha: float = 0.05) -> pd.DataFrame:
    """X1 and X2 on the datasets of the X population: two-sided exact signed-rank tests, Hodges-Lehmann estimate and
    95 % interval, Holm over the testable."""
    v = v[v.index.isin(xpop)]
    r = {k: signed_rank(v[k]) for k in ("X1", "X2")}
    ok = {k: x["p"] for k, x in r.items() if x["n_nonzero"] >= MIN_N["X"]}
    adj = holm(ok) if ok else {}
    return pd.DataFrame([dict(test=k, n=x["n_nonzero"], est=x["est"], lo=x["lo"], hi=x["hi"], p=x["p"], holm_p=adj.get(k, np.nan),
                              verdict="underpowered" if k not in ok else ("reject" if adj[k] < alpha else "not rejected"))
                         for k, x in r.items()])


def c_family(v: pd.DataFrame, alpha: float = 0.05) -> pd.DataFrame:
    """C0 (one-sided: the control lead at 20,000 is above zero) and C3 (two-sided), Holm over both; C1 and C2 are estimates."""
    rows, ps = [], {}
    for k in ("C0", "C3"):
        x = signed_rank(v[k])
        p = one_sided_p(v[k].dropna().to_numpy(dtype=float)) if k == "C0" else x["p"]
        rows.append(dict(test=k, n=x["n_nonzero"], est=x["est"], lo=x["lo"], hi=x["hi"], p=p))
        if x["n_nonzero"] >= MIN_N["C"]:
            ps[k] = p
    adj = holm(ps) if ps else {}
    out = pd.DataFrame(rows).assign(holm_p=lambda d: d.test.map(adj))
    out["verdict"] = np.where(~out.test.isin(ps), "underpowered", np.where(out.holm_p < alpha, "reject", "not rejected"))
    for k in ("C1", "C2"):
        x = signed_rank(v[k])
        out.loc[len(out)] = dict(test=k, n=x["n_nonzero"], est=x["est"], lo=x["lo"], hi=x["hi"], p=np.nan, holm_p=np.nan, verdict="estimate only")
    return out


def bootstrap_mean(x: pd.Series, reps: int = 10_000) -> tuple[float, float, float]:
    a = x.dropna().to_numpy()
    m = np.random.default_rng(0).choice(a, (reps, len(a))).mean(axis=1)
    return float(a.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def e_companions(v: pd.DataFrame, pop: pd.DataFrame) -> pd.DataFrame:
    """Reported next to E1 to E3, no verdict: datasets outside the margin, the mean change with a bootstrap interval,
    each family's own change from control to tilt, the control lead and each margin's share of it, the log error ratio,
    and the sensitivity of E1 to the datasets left out."""
    rows = []
    for k, m in MARGINS.items():
        mean, lo, hi = bootstrap_mean(v[k])
        lead = v["control_lead_auc" if k != "E3" else "control_lead_logloss"].abs().median()
        rows.append(dict(item=f"{k} outside margin", value=int((v[k].abs() > m).sum()), n=int(v[k].notna().sum())))
        rows.append(dict(item=f"{k} mean change", value=mean, lo=lo, hi=hi))
        rows.append(dict(item=f"{k} margin as share of the median control lead", value=m / lead))
    for name in ("tfm_change_auc", "booster_change_auc", "refit_gain_tfm", "refit_gain_booster", "log_error_ratio_change"):
        r = signed_rank(v[name])
        rows.append(dict(item=name, value=r["est"], lo=r["lo"], hi=r["hi"], n=r["n_nonzero"]))
    g = pop.set_index("name")
    subsets = {"without TabArena": ~g.source.str.contains("TabArena"), "without reserve datasets": ~g.reserve.astype(bool),
               "without low-signal": ~g.low_signal.astype(bool), "without unresolved terms": g.lic != "unresolved"}
    for label, keep in subsets.items():
        names = [d for d in v.index if keep.get(d, True)]
        rows.append(dict(item=f"E1 {label}", **{k: x for k, x in tost(v.loc[names, "E1"], MARGINS["E1"]).items() if k in ("n", "p")}))
    for f in ("tfm", "booster"):
        r = signed_rank(v[f"{f}_change_logloss"])
        rows.append(dict(item=f"{f}_change_logloss", value=r["est"], lo=r["lo"], hi=r["hi"], n=r["n_nonzero"]))
    big = ((v.tfm_change_auc.abs() > MARGINS["E1"]) | (v.booster_change_auc.abs() > MARGINS["E1"])).sum()
    rows.append(dict(item="datasets where a family's ROC AUC change exceeds 0.005 in absolute value", value=int(big), n=int(v.tfm_change_auc.notna().sum())))
    for f in ("tfm", "booster"):
        for metric, label in (("auc", "ROC AUC"), ("logloss", "log loss")):
            c = v[f"{f}_change_{metric}"]
            rows.append(dict(item=f"{f} median absolute change, {label}", value=float(c.abs().median()), n=int(c.notna().sum())))
        c = v[f"{f}_change_auc"]
        rows += [dict(item=f"datasets where the {f} family's ROC AUC rose", value=int((c > 0).sum()), n=int(c.notna().sum())),
                 dict(item=f"datasets where the {f} family's ROC AUC fell", value=int((c < 0).sum()), n=int(c.notna().sum()))]
    share = MARGINS["E1"] / v.control_lead_auc.abs().median()
    ler_margin = share * v.control_log_error_ratio.abs().median()
    r = signed_rank(v["log_error_ratio_change"])
    rows.append(dict(item="log error ratio margin", value=ler_margin,
                     note="share of the median absolute control lead in ROC AUC that E1's margin is, times the median absolute control "
                          "log error ratio; v1's rule applied to v2's control, fixed after the E1 estimate was seen"))
    rows.append(dict(item="log error ratio interval half-width", value=(r["hi"] - r["lo"]) / 2,
                     note="estimate and interval only, no p-value"))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- checks

ARMS_OF = {"b2": ("none", "cov", "xup", "xdown"), "b2_tiltc": (TILT_ARM,), "b2_tiltc_s1": (TILT_ARM,), "c": ("none", "cov", "xup", "xdown")}
SANITY_TOL = 1e-5      # largest absolute difference of the rescored control T1 scores, a one-process or CPU run
SANITY_TOL_ISOLATED = 1e-2


def expected_keys(model: str, study: str) -> set[tuple]:
    assert study in STUDIES, f"unknown study {study}"
    if study == "c":
        out = {(a, f"S0@{w}", h) for a in ("none", "cov") for w in WINDOWS for h in (1, 2, 3, 4)}
        return out | {(a, f"{s}@{w}", h) for a in ("xup", "xdown") for s in ("S0", "U") for w in WINDOWS for h in (1, 2, 3, 4)}
    if study == "b2_tiltc":
        return {(TILT_ARM, "S0", h) for h in (1, 2, 3, 4)} | {("chk", "S0", 1)}
    if study == "b2_tiltc_s1":
        return {(TILT_ARM, "S1", h) for h in (2, 3, 4)}
    out = {(a, "S0", h) for a in ("none", "cov", "xup", "xdown") for h in (1, 2, 3, 4)}
    out |= {(a, s, h) for a in ("none", "cov", "xup", "xdown") for s in ("S1", "S2") for h in (2, 3, 4)}
    out |= {(a, "U", h) for a in ("xup", "xdown") for h in (1, 2, 3, 4)}
    if model in BOOSTERS:
        out |= {(a, "S1r", h) for a in ("none", "cov", "xup", "xdown") for h in (2, 3, 4)}
    return out


def sanity_tolerance(model: str, dataset: str, seed: int) -> float:
    """TabFM from seed 3 on runs in isolated processes (madelon on the CPU, in one process): bit-equal to a one-process run is not expected."""
    return SANITY_TOL_ISOLATED if model == "tabfm" and seed >= 3 and dataset != "madelon" else SANITY_TOL


def checks_v2(study: str) -> pd.DataFrame:
    """Plan 9, from the checkpoints: every cell present and finite, block rows disjoint within an arm, the extrapolation
    shares as built, the block rows of S0 and U equal on the extrapolation arms, and for b2_tiltc the sanity rescore.
    One row per check, as counts."""
    assert study in STUDIES, f"unknown study {study}"
    missing = nonfinite = overlap = share = rows_differ = files = sanity = 0
    sanity_runs = []
    s0_names = [f"S0@{w}" for w in WINDOWS] if study == "c" else ["S1"] if study == "b2_tiltc_s1" else ["S0"]
    for ds in population(study).name:
        for model in MODELS:
            for seed in range(n_seeds(study)[ds]):
                path = RESULTS_V2 / study / ds / f"{model}_seed{seed}.joblib"
                if not path.exists():
                    files += 1
                    continue
                d = joblib.load(path)
                missing += len(expected_keys(model, study) - set(d["preds"]))
                nonfinite += sum(not np.isfinite(p).all() for p in d["preds"].values())
                for arm in ARMS_OF[study]:
                    for s0 in s0_names:
                        rows = [d["rows"][(arm, s0, h)] for h in (1, 2, 3, 4) if (arm, s0, h) in d["rows"]]
                        overlap += len(np.concatenate(rows)) - len(np.unique(np.concatenate(rows))) if rows else 0
                if study in ("b2", "c"):
                    for arm in ("xup", "xdown"):
                        for h in (1, 2, 3, 4):
                            for s0, u in zip(s0_names, [f"U@{w}" for w in WINDOWS] if study == "c" else ["U"]):
                                if (arm, u, h) in d["rows"]:
                                    rows_differ += not np.array_equal(d["rows"][(arm, u, h)], d["rows"][(arm, s0, h)])
                if study == "b2" and model == MODELS[0]:
                    mx = d["extra"]["mx"]
                    for sh in d["extra"]["shares"]:
                        want = round(mx * sh["block"] / 4) / mx
                        share += abs(sh["share_z"] - want) > 1e-9
                if study == "b2_tiltc":
                    tol = sanity_tolerance(model, ds, seed)
                    sanity += d["extra"]["chk_max_abs_diff"] > tol
                    sanity_runs.append(dict(dataset=ds, model=model, seed=seed, max_abs_diff=d["extra"]["chk_max_abs_diff"], tolerance=tol))
    rows = [("checkpoint files missing", files, False), ("cells missing", missing, False),
            ("non-finite scores", nonfinite, False), ("block rows repeated within an arm", overlap, True)]
    if study in ("b2", "c"):
        rows.append(("U and S0 score different rows", rows_differ, False))
    if study == "b2":
        rows.append(("extrapolation share differs from m_x h / 4", int(share), False))
    if study == "b2_tiltc":
        pd.DataFrame(sanity_runs).to_csv(OUT / "sanity_b2_tiltc.csv", index=False)
        rows.append(("sanity rescore differs from the stored control scores by more than its tolerance", int(sanity), False))
    return pd.DataFrame(rows, columns=["check", "count", "hard"]).pipe(mark)


def mark(c: pd.DataFrame) -> pd.DataFrame:
    """Status of every check row: a nonzero leakage count is FAILED, any other nonzero count "reported"."""
    c = c.copy()
    c["status"] = np.where(c["count"] == 0, "pass", np.where(c["hard"], "FAILED", "reported"))
    return c.drop(columns="hard")


def checks_scores(S: pd.DataFrame, study: str) -> pd.DataFrame:
    """Checks 2 to 4 of plan.md section 6 as counts, on the scored table. Reported, never stopping."""
    assert study in STUDIES, f"unknown study {study}"
    arm = TILT_ARM if study in ("b2_tiltc", "b2_tiltc_s1") else "none"
    plain = S[S.scenario.isin(["none", "cov", TILT_ARM])]
    by_mean = plain.groupby(["dataset", "model", "scenario", "strategy", "block"])[["ap", "prevalence"]].mean()
    first = S[S.strategy.str.startswith("S0") & (S.block == 1) & (S.scenario == arm)].groupby(["dataset", "model", "strategy"]).auc.mean()
    prev = S[S.scenario == arm].groupby("dataset").prevalence.mean()
    rows = [("scored cells with a missing score", int(S[["auc", "ap", "logloss", "brier", "ece"]].isna().any(axis=1).sum())),
            ("scored cells with one distinct score", int((S.n_unique == 1).sum())),
            ("control and tilt cells within 0.01 of the AP floor, mean over seeds", int(((by_mean.ap - by_mean.prevalence) < 0.01).sum())),
            ("control and tilt cells within 0.01 of the AP floor, single seeds", int(((plain.ap - plain.prevalence) < 0.01).sum())),
            ("datasets with a mean prevalence above 0.51", int((prev > 0.51).sum())),
            ("dataset-model pairs with a mean S0 ROC AUC at T1 below 0.5", int((first < 0.5).sum()))]
    return pd.DataFrame(rows, columns=["check", "count"]).assign(hard=False).pipe(mark)


def leak_counts(blocks: dict[str, list[np.ndarray]], windows_: dict[tuple, np.ndarray], train: dict[str, np.ndarray]) -> dict[str, int]:
    """Leakage counts from row indices. blocks: arm to its four test blocks; windows_: (arm, kind, h) to the S1 or S2
    window before T_h, the block it must not hold being blocks[arm][h - 1]; train: name to the rows of a fit that is
    never tested (B1, B1x, U, a Study C window), checked against every block of every arm."""
    every = np.concatenate([b for bs in blocks.values() for b in bs])
    return {"rows in two blocks of one scenario": sum(len(np.concatenate(bs)) - len(np.unique(np.concatenate(bs))) for bs in blocks.values()),
            "window rows inside the block the window precedes": sum(len(np.intersect1d(w, blocks[arm][h - 1])) for (arm, _, h), w in windows_.items()),
            "rows of a fit that is never tested found in a test block": sum(len(np.intersect1d(t, every)) for t in train.values())}


def geometry(study: str, X: pd.DataFrame, y: np.ndarray, cats: list[str], seed: int, z: dict) -> dict:
    """The blocks, windows and untested fits of one seed, rebuilt from the data as the runner builds them."""
    from scripts.drift_windows import pools, windows
    from scripts.drift_windows_v2 import beyond, block_size, extrap_windows, study_c, tiltc_blocks
    assert study in STUDIES, f"unknown study {study}"
    if study == "b2_tiltc":
        P = pools(y, seed)
        return dict(blocks={TILT_ARM: [b[0] for b in tiltc_blocks(y, P, z["pc"], seed)]}, windows={}, train={"B1": P[0]}, shares=[])
    if study == "b2_tiltc_s1":
        from scripts.drift_windows import s1_window, t0
        P = pools(y, seed)
        tb = tiltc_blocks(y, P, z["pc"], seed)
        wins = {(TILT_ARM, "s1", h): s1_window(h, tb, t0(P, seed), y)[0] for h in (2, 3, 4)}
        return dict(blocks={TILT_ARM: [b[0] for b in tb]}, windows=wins, train={"B1": P[0]}, shares=[])
    if study == "b2":
        P = pools(y, seed)
        W = {sc: windows(sc, seed, y, P, z["pc"], None) for sc in ("none", "cov")}
        mx = block_size(z["x"], P)
        E = extrap_windows(y, P, z["x"], seed, mx)
        arms = {"none": W["none"], "cov": W["cov"], "xup": E["up"], "xdown": E["down"]}
        blocks = {a: [b[0] for b in arms[a]["blocks"]] for a in arms}
        wins = {(a, k, h): arms[a][k][h][0] for a in arms for k in ("s1", "s2") for h in (2, 3, 4)}
        train = {"B1": P[0], "B1x_up": E["up"]["b1x"], "B1x_down": E["down"]["b1x"], "U": E["u"]}
        shares = [(round(mx * h / 4) / mx, beyond(z["x"], d)[blocks[f"x{d}"][h - 1]].mean()) for d in ("up", "down") for h in (1, 2, 3, 4)]
        return dict(blocks=blocks, windows=wins, train=train, shares=shares)
    from scripts.drift_windows_v2 import WINDOWS_C
    c = study_c(y, z["c"], seed)
    W = {sc: windows(sc, seed, y, c["P"], z["c"], None) for sc in ("none", "cov")}
    blocks = {"none": [b[0] for b in W["none"]["blocks"]], "cov": [b[0] for b in W["cov"]["blocks"]],
              "xup": [b[0] for b in c["blocks"]["up"]], "xdown": [b[0] for b in c["blocks"]["down"]]}
    train = {"P1": c["P"][0]}
    for w in WINDOWS_C:
        train |= {f"win{w}": c[w]["win"], f"u{w}": c[w]["u"]} | {f"b1x_{d}_{w}": c[w]["b1x"][d] for d in ("up", "down")}
    shares = [(round(c["mx"] * h / 4) / c["mx"], beyond(z["c"], d)[blocks[f"x{d}"][h - 1]].mean()) for d in ("up", "down") for h in (1, 2, 3, 4)]
    return dict(blocks=blocks, windows={}, train=train, shares=shares)


def load_study(study: str, ds: str):
    """The study's data as its runner loads it: b2_tiltc reads the b2 file, Study C its 36,000-row file."""
    from scripts.drift_run_v2 import load
    if study in B2_STUDIES:
        return load("b2", ds)
    assert study == "c", f"unknown study {study}"
    return load("c", ds)


def leakage_dataset(study: str, ds: str) -> dict[str, int]:
    """Leakage, rebuilt-share and stored-row counts of one dataset over its seeds."""
    from scripts.drift_windows import pc_score
    from scripts.drift_windows_v2 import LEVELS_C, z_extrap
    X, y, cats = load_study(study, ds)
    z = {"pc": pc_score(X, cats)} if study != "c" else {}
    if study == "b2":
        z["x"] = z_extrap(X, cats, y)
    if study == "c":
        z["c"] = z_extrap(X, cats, y, max_levels=LEVELS_C)
    out: dict[str, int] = {}
    for seed in range(n_seeds(study)[ds]):
        g = geometry(study, X, y, cats, seed, z)
        for k, n in leak_counts(g["blocks"], g["windows"], g["train"]).items():
            out[k] = out.get(k, 0) + n
        out["rebuilt extrapolation share differs from m_x h / 4"] = out.get("rebuilt extrapolation share differs from m_x h / 4", 0) \
            + sum(abs(a - b) > 1e-9 for a, b in g["shares"])
        s0 = {"c": [f"S0@{w}" for w in WINDOWS], "b2_tiltc_s1": ["S1"]}.get(study, ["S0"])
        different = 0
        for path in sorted((RESULTS_V2 / study / ds).glob(f"*_seed{seed}.joblib")):
            rows = joblib.load(path)["rows"]
            different += sum(not np.array_equal(np.sort(rows[(a, st, h)]), np.sort(g["blocks"][a][h - 1]))
                             for a in g["blocks"] for st in s0 for h in (1, 2, 3, 4) if (a, st, h) in rows)
        out["stored block rows differ from the rebuilt ones as sets"] = out.get("stored block rows differ from the rebuilt ones as sets", 0) + different
    return out


HARD_LEAKAGE = ("rows in two blocks of one scenario", "window rows inside the block the window precedes",
                "rows of a fit that is never tested found in a test block")


def leakage_v2(study: str, n_jobs: int = 2) -> pd.DataFrame:
    from scripts import drift_analysis_v2 as me
    assert study in STUDIES, f"unknown study {study}"
    parts = Parallel(n_jobs=n_jobs)(delayed(me.leakage_dataset)(study, ds) for ds in population(study).name)
    total = pd.DataFrame(parts).sum()
    return pd.DataFrame({"check": total.index, "count": total.to_numpy().astype(int), "hard": total.index.isin(HARD_LEAKAGE)}).pipe(mark)


def failed(c: pd.DataFrame) -> bool:
    return bool((c.status == "FAILED").any())


# ---------------------------------------------------------------- secondary, control diagnostic, main

def refit_gain_lead(S: pd.DataFrame, arm: str, nseeds: dict[str, int], refit: str) -> pd.Series:
    """Lead in the refit gain at T4: TFMs' (S1 - S0) minus boosters' (refit - S0), refit S1 or S1r."""
    s0 = cell(S, "auc", arm, "S0", 4)
    tfm = famean(cell(S, "auc", arm, "S1", 4) - s0, TFMS, nseeds)
    booster = famean(cell(S, "auc", arm, refit, 4) - s0, BOOSTERS, nseeds)
    return tfm - booster


def s1r_values(S: pd.DataFrame, nseeds: dict[str, int], xpop: list[str]) -> pd.DataFrame:
    """The refit-gain leads per arm; the extrapolation arms are defined on the X population only."""
    v = pd.DataFrame(index=sorted(S.dataset.unique()))
    for refit in ("S1", "S1r"):
        for arm in ("none", "cov", "xup", "xdown"):
            v[f"{refit}_{arm}"] = refit_gain_lead(S, arm, nseeds, refit)
        v[f"E2_{refit}"] = v[f"{refit}_cov"] - v[f"{refit}_none"]
    v.loc[~v.index.isin(xpop), [c for c in v if c.endswith(("xup", "xdown"))]] = np.nan
    return v


def control_diagnostic(S: pd.DataFrame, nseeds: dict[str, int], strategy: str = "S0") -> pd.DataFrame:
    """Under the control, the 99 % Hodges-Lehmann interval over datasets of the lead's change from T1 to T4, per outcome."""
    rows = []
    for metric in ("auc", "logloss"):
        change = lead_v2(S, metric, "none", strategy, 4, nseeds) - lead_v2(S, metric, "none", strategy, 1, nseeds)
        r = signed_rank(change, level=0.99)
        rows.append(dict(strategy=strategy, metric=metric, n=r["n_nonzero"], est=r["est"], lo=r["lo"], hi=r["hi"],
                         excludes_zero=bool(r["lo"] > 0 or r["hi"] < 0)))
    return pd.DataFrame(rows)


def has_runs(study: str) -> bool:
    return any((RESULTS_V2 / study).glob("*/*.joblib"))


def write_checks(study: str, c: pd.DataFrame) -> None:
    c.to_csv(OUT / f"checks_{study}.csv", index=False)
    print(f"checks, study {study}:\n{c.to_string(index=False)}")
    for r in c[c.status == "FAILED"].itertuples():
        print(f"FAILED: study {study}: {r.check}: {r.count}")


def b2_tables(Sb: pd.DataFrame, nb: dict[str, int], pop: pd.DataFrame) -> pd.DataFrame:
    xpop = x_population(pop)
    vb = b2_values(Sb, nb)
    x_family(vb, list(vb.index)).to_csv(OUT / "x_family_30_not_planned.csv", index=False)
    vb = mask_x(vb, xpop)
    vb.to_csv(OUT / "values_b2.csv")
    moves = {"E1": dict(tfm=vb.tfm_change_auc, booster=vb.booster_change_auc, metric="auc"),
             "E3": dict(tfm=vb.tfm_change_logloss, booster=vb.booster_change_logloss, metric="logloss")}
    moves["E2"] = moves["E1"]
    e = equivalence_family({k: vb[k] for k in MARGINS}, MARGINS, moves=moves)
    x = x_family(vb, xpop)
    e.to_csv(OUT / "e_family.csv", index=False)
    x.to_csv(OUT / "x_family.csv", index=False)
    e_companions(vb, pop).to_csv(OUT / "e_companions.csv", index=False)
    s1r_values(Sb, nb, xpop).to_csv(OUT / "s1r_values.csv")
    for name, table in (("e_family", e), ("x_family", x)):
        print(f"{name}:\n{table.round(4).to_string(index=False)}")
    return control_diagnostic(Sb, nb).assign(study="b2")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part0", action="store_true", help="only the cost of a refresh, from v1's checkpoints")
    ap.add_argument("--jobs", type=int, default=2, help="worker processes")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.part0:
        cost = refresh_cost()
        cost.to_csv(OUT / "refresh_cost.csv", index=False)
        print(cost.round(3).to_string(index=False))
        return
    S, diags = {}, []
    for study in STUDIES:
        if not has_runs(study):
            continue
        c = pd.concat([checks_v2(study), leakage_v2(study, a.jobs)], ignore_index=True)
        if failed(c):
            write_checks(study, c)
            print(f"study {study}: the tables that depend on it are skipped")
            continue
        S[study] = score_study(study, a.jobs)
        write_checks(study, pd.concat([c, checks_scores(S[study], study)], ignore_index=True))
        S[study].to_csv(OUT / f"scores_{study}.csv", index=False)
    pop = population("b2")
    if "b2" in S:
        diags.append(b2_tables(S["b2"], n_seeds("b2"), pop))
    if "c" in S:
        nc = n_seeds("c")
        vc = c_values(S["c"], nc)
        vc.to_csv(OUT / "values_c.csv")
        diags += [control_diagnostic(S["c"], nc, f"S0@{w}").assign(study="c") for w in WINDOWS]
        cf = c_family(vc)
        cf.to_csv(OUT / "c_family.csv", index=False)
        print(f"c_family:\n{cf.round(4).to_string(index=False)}")
    if diags:
        diag = pd.concat(diags)
        diag.to_csv(OUT / "control_diagnostic.csv", index=False)
        if diag.excludes_zero.any():
            print(f"control diagnostic excludes zero:\n{diag[diag.excludes_zero].to_string(index=False)}")


if __name__ == "__main__":
    main()
