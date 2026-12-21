import joblib
import numpy as np
import pandas as pd

from scripts import drift_analysis_v2 as a2
from scripts.drift_family_t_v2 import family_t
from scripts.drift_run import BOOSTERS, MODELS, TFMS

def frame(datasets, seeds_of, arm, shift_tfm, shift_booster, rng, blocks=(1, 2, 3, 4)):
    rows = []
    for d in datasets:
        for s in range(seeds_of[d]):
            for m in MODELS:
                for h in blocks:
                    base = 0.75 + (0.03 if m in TFMS else 0.0) + rng.normal(0, 0.003)
                    move = shift_tfm if m in TFMS else shift_booster
                    auc = base + move + rng.normal(0, 0.001)
                    rows.append(dict(dataset=d, seed=s, model=m, scenario=arm, strategy="S0", block=h, auc=auc, logloss=0.5 - auc + 0.75 + rng.normal(0, 0.001),
                                     brier=0.15 + rng.normal(0, 0.001), ece=0.03 + rng.normal(0, 0.001), skill=0.3 + rng.normal(0, 0.001),
                                     prevalence=0.2 if arm != "tiltc" else 0.19))
    return pd.DataFrame(rows)


def synthetic(n=28):
    rng = np.random.default_rng(0)
    names = [f"d{i}" for i in range(n)]
    pop = pd.DataFrame({"name": names, "seeds": 5, "source": "OpenML-CC18", "reserve": False, "low_signal": False, "lic": "open"})
    ctl = {d: 5 for d in names}
    tlt = dict(ctl)
    tlt["d1"] = 2           # too few common seeds
    tlt["d2"] = 4           # one seed short, still used
    Sb = pd.concat([frame(names, ctl, "none", 0.0, 0.0, rng), frame(names, ctl, "cov", 0.003, 0.004, rng)])
    St = frame(names, tlt, "tiltc", -0.02, -0.0205, rng)
    gate = pd.DataFrame({"dataset": names, "verdict": ["pass"] * n})
    gate.loc[gate.dataset == "d0", "verdict"] = "block min class 11"
    return Sb, St, pop, gate


def test_family_t_filters_to_common_seeds_lists_dropped_datasets_and_reads_a_degrading_shift():
    Sb, St, pop, gate = synthetic()
    out = family_t(Sb, St, pop, gate)
    f = out["family"].set_index("test", drop=False)
    assert f.loc["E1t", "n"] == 26 and f.loc["E3t", "n"] == 26
    dropped = out["family"][out["family"].test == "dropped dataset"].set_index("dataset").note
    assert dropped["d0"] == "gate: block min class 11" and dropped["d1"].startswith("2 common complete seeds of 5 planned")
    assert set(dropped.index) == {"d0", "d1"}
    b = out["by_dataset"]
    assert b.loc["d2", "seeds_used"] == 4 and b.loc["d3", "seeds_used"] == 5 and b.loc["d1", "status"] == "dropped"
    assert f.loc["E1t", "drift_state"] == "degrading" and f.loc["E1t", "family_move_tfm"] < -0.015
    assert f.loc["E1t", "reading"] == "equivalent, drift strong enough"
    c = out["companions"].set_index("item")
    assert c.loc["T4 prevalence ratio, tiltc against control, median with min as lo and max as hi", "est"] == 0.95


def test_family_t_is_underpowered_below_25_datasets():
    Sb, St, pop, gate = synthetic(26)
    out = family_t(Sb, St, pop, gate)
    f = out["family"].set_index("test")
    assert f.loc["E1t", "n"] == 24 and f.loc["E1t", "verdict"] == "underpowered" and f.loc["E1t", "reading"] == "underpowered"


def test_scoring_b2_tiltc_checkpoints_in_a_temp_folder_skips_the_sanity_rescore(tmp_path, monkeypatch):
    monkeypatch.setattr(a2, "RESULTS_V2", tmp_path)
    monkeypatch.setattr(a2, "OUT", tmp_path)
    monkeypatch.setattr(a2, "population", lambda study: pd.DataFrame({"name": ["ds"], "seeds": [2]}))
    rng = np.random.default_rng(1)
    for m in MODELS:
        for seed in range(2):
            keys = a2.expected_keys(m, "b2_tiltc")
            labels = {k: rng.integers(0, 2, 40) for k in keys}
            d = dict(model=m, dataset="ds", seed=seed, preds={k: rng.random(40).astype(np.float32) for k in keys}, labels=labels,
                     rows={k: np.arange(40) + 40 * k[2] for k in keys}, extra=dict(chk_max_abs_diff=0.0))
            (tmp_path / "b2_tiltc" / "ds").mkdir(parents=True, exist_ok=True)
            joblib.dump(d, tmp_path / "b2_tiltc" / "ds" / f"{m}_seed{seed}.joblib")
    S = a2.score_study("b2_tiltc", n_jobs=1)
    assert set(S.scenario) == {"tiltc"} and set(S.block) == {1, 2, 3, 4} and len(S) == 7 * 2 * 4
    assert (a2.checks_v2("b2_tiltc")["count"] == 0).all()
