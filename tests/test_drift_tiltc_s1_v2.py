import pandas as pd
import joblib
import numpy as np
import pytest

from scripts import drift_run_v2 as v2
from scripts.drift_run import Run
from scripts.drift_windows import pc_score, pools, s1_window, t0
from scripts.drift_windows_v2 import tiltc_blocks
from tests.test_drift_run_v2 import synthetic


@pytest.fixture
def layout(tmp_path, monkeypatch):
    """A synthetic dataset with the stored b2 (B1 parameters) and b2_tiltc (block rows) checkpoints of one pair."""
    X, y = synthetic(2_400)
    r = Run("logreg", "synthetic", 0, X, ["e"])
    r.tune("B1", pools(y, 0)[0], y[pools(y, 0)[0]], v2.strat(y[pools(y, 0)[0]], 0))
    blocks = tiltc_blocks(y, pools(y, 0), pc_score(X, ["e"]), 0)
    for study, d in (("b2", dict(params=r.params)), ("b2_tiltc", dict(rows={("tiltc", "S0", h): blocks[h - 1][0] for h in (1, 2, 3, 4)}))):
        path = tmp_path / study / "synthetic" / "logreg_seed0.joblib"
        path.parent.mkdir(parents=True)
        joblib.dump(d, path)
    monkeypatch.setattr(v2, "RESULTS", tmp_path)
    return X, y, blocks, tmp_path


def test_the_regenerated_blocks_equal_the_stored_rows_and_no_window_row_lies_in_the_block_it_precedes(layout):
    X, y, blocks, _ = layout
    r = Run("logreg", "synthetic", 0, X, ["e"])
    r.extra = {}
    v2.run_tiltc_s1(r, X, y)
    assert {k for k in r.preds} == {("tiltc", "S1", h) for h in (2, 3, 4)}
    half_b1 = t0(pools(y, 0), 0)
    for h in (2, 3, 4):
        assert np.array_equal(r.rows[("tiltc", "S1", h)], blocks[h - 1][0]) and np.array_equal(r.labels[("tiltc", "S1", h)], y[blocks[h - 1][0]])
        idx, lab = s1_window(h, blocks, half_b1, y)
        assert not set(idx) & set(blocks[h - 1][0]) and np.array_equal(lab, y[idx])
    assert set(r.extra) == {"amendment_sha256", "code_sha256"}


def test_a_stored_block_that_differs_fails_the_pair(layout):
    X, y, _, tmp = layout
    path = tmp / "b2_tiltc" / "synthetic" / "logreg_seed0.joblib"
    d = joblib.load(path)
    d["rows"][("tiltc", "S0", 3)] = d["rows"][("tiltc", "S0", 3)][::-1]
    joblib.dump(d, path)
    r = Run("logreg", "synthetic", 0, X, ["e"])
    r.extra = {}
    with pytest.raises(AssertionError, match="block 3"):
        v2.run_tiltc_s1(r, X, y)


def _scores(scenario, strategy, auc, ll, datasets=("a", "b", "c")):
    from scripts.drift_run import MODELS
    return pd.DataFrame([dict(dataset=d, seed=0, model=m, scenario=scenario, strategy=strategy, block=h, auc=auc + 0.001 * i, logloss=ll)
                         for i, d in enumerate(datasets) for m in MODELS for h in (2, 3, 4)])


def test_the_recovery_is_the_s1_fall_minus_the_s0_fall():
    from scripts.drift_tiltc_reference_v2 import falls

    Sb = pd.concat([_scores("none", "S0", 0.80, 0.40), _scores("none", "S1", 0.81, 0.39)])
    St = _scores("tiltc", "S0", 0.78, 0.45)
    Ss = _scores("tiltc", "S1", 0.805, 0.40)
    v = falls(Sb, St, Ss, {"a": 1, "b": 1, "c": 1})
    for h in (2, 3, 4):
        # ROC AUC: S0 falls 0.02, S1 falls 0.005, so the refit recovers 0.015; the same offsets cancel in every dataset
        assert np.allclose(v[f"fall_S0|tfm|auc|{h}"], -0.02) and np.allclose(v[f"fall_S1|booster|auc|{h}"], -0.005)
        assert np.allclose(v[f"recovery|tfm|auc|{h}"], 0.015) and np.allclose(v[f"recovery|lead|auc|{h}"], 0.0)
        # log loss: S0 rises 0.05, S1 rises 0.01, so the recovery is -0.04
        assert np.allclose(v[f"recovery|logreg|logloss|{h}"], -0.04)


def test_the_reading_asks_for_the_whole_recovery_interval_on_the_side_of_less_harm():
    from scripts.drift_tiltc_reference_v2 import add_reading, shift_harm

    def row(metric, group, lo, hi):
        return dict(quantity="recovery", group=group, metric=metric, h=4, est=(lo + hi) / 2, lo=lo, hi=hi)
    s = pd.DataFrame([row("auc", "tfm", -0.001, 0.004), row("auc", "booster", 0.0005, 0.006),
                      row("logloss", "tfm", -0.01, 0.002), row("logloss", "booster", -0.02, 0.001)])
    assert shift_harm(s, "auc") and not shift_harm(s, "logloss")
    t = pd.DataFrame(dict(test=["E1t", "E3t"], holm_p=[0.001, 0.2]))
    r = add_reading(t, s).set_index("test")
    assert r.loc["E1t", "reading_ref"] == "equivalent, shift harm present"
    assert r.loc["E3t", "reading_ref"] == "no equivalence shown at this margin"
    assert r.loc["E1t", "recovery_tfm"] == pytest.approx(0.0015)
