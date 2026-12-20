import numpy as np
import pandas as pd
from scipy.special import expit, logit

from scripts.drift_companions_v2 import b17, leave_one_out, star_cells
from scripts.drift_power_v2 import sd_at
from scripts.drift_real_cost_v2 import bucket, cost_cells, tabfm_mode


def test_recalibration_removes_an_intercept_shift_three_ways():
    rng = np.random.default_rng(0)
    p_true = rng.uniform(0.05, 0.6, 20_000)
    y = (rng.random(20_000) < p_true).astype(int)
    shifted = expit(logit(p_true) + 1.0).astype(np.float32)
    d = dict(dataset="ds", model="catboost", seed=0, preds={}, labels={})
    for st in ("S0", "U"):
        for h in (1, 2, 3, 4):
            sl = slice((h - 1) * 5_000, h * 5_000)
            d["preds"]["xup", st, h], d["labels"]["xup", st, h] = shifted[sl], y[sl]
    rows = pd.DataFrame(star_cells(d, ("xup",)))
    assert set(rows.strategy) == {"S0", "U"} and set(rows.block) == {3, 4}
    for col in ("logloss_plan", "logloss_proxy", "logloss_oracle"):
        assert (rows[col] < rows.logloss - 0.05).all()
    assert (rows.logloss_oracle <= rows.logloss_proxy + 1e-9).all()


def test_x_tost_reads_with_the_family_changes_of_the_b1x_fit_against_u():
    rng = np.random.default_rng(1)
    names = [f"d{i}" for i in range(23)]
    v = pd.DataFrame({"X1": rng.normal(0, 0.002, 23), "X2": rng.normal(0, 0.003, 23), "xmove_tfm_auc": rng.normal(-0.02, 0.005, 23),
                      "xmove_booster_auc": rng.normal(-0.02, 0.005, 23), "xmove_tfm_logloss": rng.normal(0.04, 0.01, 23),
                      "xmove_booster_logloss": rng.normal(0.04, 0.01, 23)}, index=names)
    t = b17(v, names).set_index("test")
    assert (t.n == 23).all() and (t.drift_state == "degrading").all()
    assert (t.reading == "equivalent, drift strong enough").all()
    v["X1"] += 0.01
    assert b17(v, names).set_index("test").loc["X1", "reading"] == "no equivalence shown at this margin"


def test_leave_one_out_names_the_dataset_that_moves_p_most():
    v = pd.Series(np.r_[np.linspace(0.01, 0.2, 12), -5.0], index=[f"d{i}" for i in range(13)])
    lo, hi = leave_one_out("X", v)
    assert lo["note"] != hi["note"] and lo["p"] <= hi["p"] and lo["n"] == 12


def test_power_spread_scales_the_seed_part_only():
    assert np.isclose(sd_at(0.0046, 5), 0.0046)
    assert sd_at(0.0046, 3) > 0.0046 and sd_at(0.0046, 10) < 0.0046


def test_cost_cells_keep_window_and_strategy_apart_and_tabfm_modes():
    t = [dict(stage=f"{k} S1 none {h}", rows=300, seconds=1.0) for h in (2, 3, 4) for k in ("fit",)]
    t += [dict(stage=f"predict S1 none {h}", rows=150, seconds=0.3) for h in (2, 3, 4)]
    t += [dict(stage=f"tune S1r_none_{h}", rows=300, seconds=20.0) for h in (2, 3, 4)]
    t += [dict(stage=f"fit S1r none {h}", rows=300, seconds=2.0) for h in (2, 3, 4)] + [dict(stage=f"predict S1r none {h}", rows=150, seconds=0.3) for h in (2, 3, 4)]
    c = pd.DataFrame(cost_cells("b2", dict(model="catboost", times=t)))
    assert sorted(c.strategy.unique()) == ["fixed parameters", "re-tuned"] and (c.window == 300).all()
    assert np.isclose(c.predict.iloc[0], 2.0)
    assert bucket("b2", 300) == "under 500" and bucket("b2", 2000) == "1,000 to 2,499" and bucket("c", 5000.0) == "5,000"
    assert tabfm_mode("b2", "madelon", 0) == "cpu" and tabfm_mode("b2", "adult", 3) == "mps isolated" and tabfm_mode("b2", "adult", 1) == "mps one-process"
    assert tabfm_mode("c", "albert", 0) == "cpu" and tabfm_mode("c", "adult", 2) == "mps isolated" and tabfm_mode("c", "adult", 0) == "mps one-process"
