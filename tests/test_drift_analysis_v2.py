import pytest

from scripts.drift_analysis_v2 import refresh_rows


def times(scenario: str) -> list[dict]:
    tag = f"{scenario} " if scenario else ""
    out = [dict(stage=f"tune S2_{h}", rows=100 * h, seconds=10.0 * h) for h in (2, 3, 4)]
    for s in ("S1", "S2"):
        for h in (2, 3, 4):
            out += [dict(stage=f"fit {s} {tag}{h}", rows=500, seconds=1.0), dict(stage=f"predict {s} {tag}{h}", rows=250, seconds=0.5)]
    return out


@pytest.mark.parametrize("scenario", ["none", ""])
def test_refresh_is_fit_plus_predict_and_s2_adds_the_retune(scenario):
    r = refresh_rows("catboost", times(scenario), scenario)
    assert len(r) == 6
    s1 = next(x for x in r if x["strategy"] == "S1" and x["block"] == 3)
    s2 = next(x for x in r if x["strategy"] == "S2" and x["block"] == 3)
    assert s1["refresh"] == 1.5 and s2["refresh"] == 1.5 + 30.0 and s1["device"] == "cpu"


def test_tabfm_is_on_mps():
    assert refresh_rows("tabfm", times("none"))[0]["device"] == "mps"


def test_one_sided_p_matches_scipy_and_tost_is_the_larger_shifted_p():
    import numpy as np
    import pandas as pd
    from scipy.stats import wilcoxon

    from scripts.drift_analysis_v2 import equivalence_family, one_sided_p, tost
    rng = np.random.default_rng(0)
    d = rng.normal(0.4, 1, 14)
    assert np.isclose(one_sided_p(d), wilcoxon(d, alternative="greater", method="exact").pvalue)
    v = pd.Series(rng.normal(0, 0.002, 25))
    r = tost(v, 0.005)
    assert np.isclose(r["p_lower"], wilcoxon(v + 0.005, alternative="greater", method="exact").pvalue)
    assert np.isclose(r["p_upper"], wilcoxon(0.005 - v, alternative="greater", method="exact").pvalue)
    assert r["p"] == max(r["p_lower"], r["p_upper"])
    fam = equivalence_family({"E1": v, "E2": v + 0.01, "E3": v.iloc[:10]}, {"E1": 0.005, "E2": 0.005, "E3": 0.009})
    f = fam.set_index("test")
    assert f.loc["E1", "verdict"] == "equivalent" and f.loc["E2", "verdict"] == "no equivalence shown"
    assert f.loc["E3", "verdict"] == "underpowered" and np.isnan(f.loc["E3", "holm_p"])


# ---------------------------------------------------------------- v2 families on synthetic scores

def _scores(study: str, datasets: list[str], seeds: int, arms_strategies, value) :
    import pandas as pd

    from scripts.drift_run import BOOSTERS, TFMS
    rows = []
    for d in datasets:
        for s in range(seeds):
            for m in (*TFMS, *BOOSTERS):
                for arm, st, h in arms_strategies:
                    a, ll = value(d, m, arm, st, h)
                    rows.append(dict(dataset=d, seed=s, model=m, scenario=arm, strategy=st, block=h, auc=a, logloss=ll))
    return pd.DataFrame(rows)


def test_b2_values_compose_e_and_x_from_leads():
    import numpy as np

    from scripts.drift_analysis_v2 import b2_values
    from scripts.drift_run import TFMS
    keys = [(a, s, 4) for a in ("none", "cov", "xup", "xdown") for s in ("S0", "S1")] + [(a, "U", 4) for a in ("xup", "xdown")] \
        + [(a, s, 1) for a in ("none",) for s in ("S0",)]

    def value(d, m, arm, st, h):
        tfm = m in TFMS
        auc = 0.70 + (0.03 if tfm else 0.0) + {"cov": 0.01 if tfm else 0.02, "xup": 0.0, "xdown": 0.0}.get(arm, 0.0)
        auc += {"S1": 0.01, "U": 0.02 if tfm else 0.01}.get(st, 0.0) * (1 if arm != "none" else 1)
        return auc, 0.5 - (auc - 0.7)

    S = _scores("b2", ["a", "b"], 2, keys, value)
    v = b2_values(S, {"a": 2, "b": 2})
    # lead under S0: none 0.03, cov 0.03 + 0.01 - 0.02 = 0.02, so E1 = -0.01
    assert np.allclose(v["E1"], -0.01)
    # S1 adds 0.01 to every model: the refit gain has lead 0 everywhere, so E2 = 0
    assert np.allclose(v["E2"], 0.0)
    # xup: S0 lead is 0.03; U adds 0.02 (TFM) and 0.01 (booster), so the U lead is 0.04 and X1 = 0.03 - 0.04
    assert np.allclose(v["X1"], -0.01) and np.allclose(v["X1_up"], v["X1_down"])
    assert np.allclose(v["tfm_change_auc"], 0.01) and np.allclose(v["booster_change_auc"], 0.02)


def test_x_and_c_families_apply_their_minimums_and_holm():
    import numpy as np
    import pandas as pd

    from scripts.drift_analysis_v2 import c_family, x_family
    rng = np.random.default_rng(0)
    big = pd.DataFrame({"X1": rng.normal(0.02, 0.01, 22), "X2": rng.normal(0, 0.01, 22)})
    r = x_family(big, list(big.index)).set_index("test")
    assert r.loc["X1", "verdict"] == "reject" and r.loc["X2", "verdict"] == "not rejected"
    assert x_family(big.iloc[:15], list(big.index[:15])).verdict.eq("underpowered").all()
    v = pd.DataFrame({"C0": rng.normal(0.03, 0.01, 9), "C3": rng.normal(-0.02, 0.01, 9),
                      "C1": rng.normal(0, 0.01, 9), "C2": rng.normal(0, 0.01, 9)})
    c = c_family(v).set_index("test")
    assert c.loc["C0", "verdict"] == "reject" and c.loc["C3", "verdict"] == "reject"
    assert c.loc["C1", "verdict"] == "estimate only" and np.isnan(c.loc["C1", "p"])
    assert c_family(v.iloc[:6]).set_index("test").loc["C0", "verdict"] == "underpowered"


def test_checks_find_a_missing_cell_a_repeated_row_and_a_wrong_share(tmp_path, monkeypatch):
    import joblib
    import numpy as np
    import pandas as pd

    from scripts import drift_analysis_v2 as a2
    from scripts.drift_run import MODELS
    monkeypatch.setattr(a2, "RESULTS_V2", tmp_path)
    monkeypatch.setattr(a2, "population", lambda study: pd.DataFrame({"name": ["ds"], "seeds": [1]}))
    for m in MODELS:
        keys = a2.expected_keys(m, "b2")
        rows = {k: np.arange(10) + 10 * k[2] for k in keys}
        d = dict(preds={k: np.full(10, 0.5, dtype=np.float32) for k in keys}, rows=rows, labels={k: np.zeros(10, int) for k in keys},
                 extra=dict(mx=8, shares=[dict(arm="xup", block=h, share_z=round(8 * h / 4) / 8) for h in (1, 2, 3, 4)]))
        (tmp_path / "b2" / "ds").mkdir(parents=True, exist_ok=True)
        joblib.dump(d, tmp_path / "b2" / "ds" / f"{m}_seed0.joblib")
    ok = a2.checks_v2("b2").set_index("check")["count"]
    assert (ok == 0).all()
    d = joblib.load(tmp_path / "b2" / "ds" / "tabfm_seed0.joblib")
    del d["preds"][("none", "S1", 2)]
    d["rows"][("none", "S0", 2)] = d["rows"][("none", "S0", 1)]
    d["extra"]["shares"][0]["share_z"] = 0.0
    joblib.dump(d, tmp_path / "b2" / "ds" / "tabfm_seed0.joblib")
    bad = a2.checks_v2("b2").set_index("check")["count"]
    assert bad["cells missing"] == 1 and bad["block rows repeated within an arm"] == 10 and bad["extrapolation share differs from m_x h / 4"] == 1


# ---------------------------------------------------------------- X population, reading, study labels, checks

def test_x_family_uses_only_the_x_population_and_masks_the_rest():
    import numpy as np
    import pandas as pd

    from scripts.drift_analysis_v2 import mask_x, x_family
    rng = np.random.default_rng(1)
    names = [f"d{i}" for i in range(30)]
    v = pd.DataFrame({"X1": rng.normal(0.0, 0.01, 30), "X2": rng.normal(0.0, 0.01, 30), "X1_up": 0.1, "xmove_tfm_auc": 0.1}, index=names)
    xpop = names[:23]
    v.loc[names[23:], ["X1", "X2"]] = 5.0 + rng.normal(0, 1, (7, 2))  # would move the estimate if used
    r = x_family(v, xpop).set_index("test")
    assert (r.n == 23).all()
    only = x_family(v.iloc[:23], xpop).set_index("test")
    assert np.isclose(r.loc["X1", "est"], only.loc["X1", "est"]) and np.isclose(r.loc["X2", "p"], only.loc["X2", "p"])
    m = mask_x(v, xpop)
    assert m.loc[names[23:], ["X1", "X2", "X1_up", "xmove_tfm_auc"]].isna().all().all() and m.loc[names[:23], "X1"].notna().all()


def test_drift_state_and_reading_are_sign_aware():
    import numpy as np

    from scripts.drift_analysis_v2 import STATE_WORDS, drift_state, reading
    def mv(est, half=0.001):
        return dict(est=est, lo=est - half, hi=est + half)
    assert drift_state(mv(-0.007), mv(0.001), 0.005, "auc") == "degrading"
    assert drift_state(mv(-0.006), mv(0.001), 0.005, "auc") == "weak"
    assert drift_state(mv(0.007), mv(0.001), 0.005, "auc") == "easier"
    assert drift_state(mv(0.003), mv(-0.002), 0.005, "auc") == "weak"
    assert drift_state(mv(0.0), mv(0.011), 0.009, "logloss") == "degrading" and drift_state(mv(0.0), mv(-0.011), 0.009, "logloss") == "easier"
    assert drift_state(mv(0.0), mv(0.0095), 0.009, "logloss") == "weak"
    assert drift_state(mv(-0.007), mv(0.007), 0.005, "auc") == "degrading"
    assert reading(0.2, "degrading") == "no equivalence shown at this margin"
    assert reading(0.01, "easier") == STATE_WORDS["easier"] and reading(0.01, "weak") == STATE_WORDS["weak"]
    assert reading(np.nan, "weak") == "underpowered"


def test_equivalence_family_adds_the_family_moves_and_the_reading():
    import numpy as np
    import pandas as pd

    from scripts.drift_analysis_v2 import equivalence_family
    rng = np.random.default_rng(0)
    v = pd.Series(rng.normal(0, 0.002, 25))
    move = dict(tfm=pd.Series(rng.normal(0.003, 0.001, 25)), booster=pd.Series(rng.normal(0.004, 0.001, 25)), metric="auc")
    f = equivalence_family({"E1": v}, {"E1": 0.005}, moves={"E1": move}).iloc[0]
    assert f.drift_state == "weak" and f.reading.endswith("too weak to test robustness")
    move["tfm"] = pd.Series(rng.normal(0.02, 0.001, 25))
    assert equivalence_family({"E1": v}, {"E1": 0.005}, moves={"E1": move}).iloc[0].drift_state == "easier"
    move["tfm"] = pd.Series(rng.normal(-0.02, 0.001, 25))
    assert equivalence_family({"E1": v}, {"E1": 0.005}, moves={"E1": move}).iloc[0].reading == "equivalent, drift strong enough"


def test_every_study_branch_knows_b2_tiltc_and_asserts_on_unknown_labels(monkeypatch):
    import pandas as pd
    import pytest

    from scripts import drift_analysis_v2 as a2
    pop = pd.DataFrame({"name": ["a", "b"], "seeds": [10, 5]})
    monkeypatch.setattr(a2, "runner_population", lambda study: pop)
    assert a2.n_seeds("b2_tiltc") == a2.n_seeds("b2") == {"a": 10, "b": 5}
    assert a2.n_seeds("c") == {"a": 3, "b": 3}
    assert a2.expected_keys("catboost", "b2_tiltc") == {("tiltc", "S0", h) for h in (1, 2, 3, 4)} | {("chk", "S0", 1)}
    for fn in (a2.population, a2.n_seeds, lambda s: a2.expected_keys("tabfm", s), a2.checks_v2, a2.score_study, a2.leakage_v2):
        with pytest.raises(AssertionError):
            fn("b3")


def test_checks_of_b2_tiltc_count_the_sanity_rescore(tmp_path, monkeypatch):
    import joblib
    import numpy as np
    import pandas as pd

    from scripts import drift_analysis_v2 as a2
    from scripts.drift_run import MODELS
    monkeypatch.setattr(a2, "RESULTS_V2", tmp_path)
    monkeypatch.setattr(a2, "OUT", tmp_path)
    monkeypatch.setattr(a2, "population", lambda study: pd.DataFrame({"name": ["ds"], "seeds": [4]}))
    for m in MODELS:
        for seed in range(4):
            keys = a2.expected_keys(m, "b2_tiltc")
            d = dict(preds={k: np.full(10, 0.5, dtype=np.float32) for k in keys}, rows={k: np.arange(10) + 10 * k[2] for k in keys},
                     labels={k: np.zeros(10, int) for k in keys}, extra=dict(chk_max_abs_diff=1e-3 if (m, seed) == ("tabfm", 3) else 0.0))
            (tmp_path / "b2_tiltc" / "ds").mkdir(parents=True, exist_ok=True)
            joblib.dump(d, tmp_path / "b2_tiltc" / "ds" / f"{m}_seed{seed}.joblib")
    c = a2.checks_v2("b2_tiltc").set_index("check")
    assert (c["count"] == 0).all()          # isolated TabFM from seed 3 may differ by 1e-2
    d = joblib.load(tmp_path / "b2_tiltc" / "ds" / "lgbm_seed0.joblib")
    d["extra"]["chk_max_abs_diff"] = 1e-3
    joblib.dump(d, tmp_path / "b2_tiltc" / "ds" / "lgbm_seed0.joblib")
    bad = a2.checks_v2("b2_tiltc").set_index("check")
    row = bad[bad.index.str.startswith("sanity")]
    assert row["count"].item() == 1 and row["status"].item() == "reported"


def test_leak_counts_find_a_shared_row_a_window_row_and_a_tested_fit_row():
    import numpy as np

    from scripts.drift_analysis_v2 import leak_counts
    blocks = {"none": [np.arange(0, 5), np.arange(5, 10), np.arange(10, 15), np.arange(15, 20)]}
    clean = leak_counts(blocks, {("none", "s1", 2): np.arange(0, 5), ("none", "s2", 3): np.arange(0, 10)}, {"B1": np.arange(100, 120)})
    assert all(n == 0 for n in clean.values())
    blocks["none"][3] = np.r_[np.arange(15, 19), 0]
    bad = leak_counts(blocks, {("none", "s1", 2): np.array([5, 6])}, {"U": np.array([7, 100])})
    assert bad["rows in two blocks of one scenario"] == 1
    assert bad["window rows inside the block the window precedes"] == 2
    assert bad["rows of a fit that is never tested found in a test block"] == 1


def test_a_failed_leakage_check_is_written_as_failed_and_skips_the_dependent_tables(tmp_path, monkeypatch, capsys):
    import sys

    import pandas as pd

    from scripts import drift_analysis_v2 as a2
    ok = pd.DataFrame({"check": ["cells missing"], "count": [0], "hard": [False]}).pipe(a2.mark)
    leak = pd.DataFrame({"check": ["rows in two blocks of one scenario"], "count": [3], "hard": [True]}).pipe(a2.mark)
    assert a2.failed(leak) and not a2.failed(ok)
    monkeypatch.setattr(a2, "OUT", tmp_path)
    monkeypatch.setattr(a2, "has_runs", lambda study: study == "b2")
    monkeypatch.setattr(a2, "checks_v2", lambda study: ok)
    monkeypatch.setattr(a2, "leakage_v2", lambda study, n_jobs: leak)
    monkeypatch.setattr(a2, "score_study", lambda *a, **k: (_ for _ in ()).throw(AssertionError("scored")))
    monkeypatch.setattr(a2, "population", lambda study: pd.DataFrame({"name": ["x"], "seeds": [1], "population": ["E+X"]}))
    monkeypatch.setattr(sys, "argv", ["drift_analysis_v2"])
    a2.main()
    assert "FAILED" in (tmp_path / "checks_b2.csv").read_text() and "FAILED: study b2" in capsys.readouterr().out
    assert not (tmp_path / "values_b2.csv").exists() and not (tmp_path / "e_family.csv").exists()
