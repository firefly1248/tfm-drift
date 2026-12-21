import numpy as np
import pandas as pd

from scripts import drift_concept_family_v2 as k
from scripts.drift_concept_v2 import flip_labels, shares
from scripts.drift_run import BOOSTERS, TFMS


def test_flip_labels_flips_exactly_the_rows_above_the_quantile_and_never_a_missing_value():
    b1 = np.arange(100.0)
    xv = np.array([0.0, 50.0, 94.0, 96.0, 99.0, np.nan])
    lab = np.array([0, 1, 0, 1, 0, 1])
    out = flip_labels(lab, xv, b1, 0.05)  # threshold: the 0.95 quantile of b1 = 94.05
    assert out.tolist() == [0, 1, 0, 0, 1, 1]
    assert lab.tolist() == [0, 1, 0, 1, 0, 1]


def test_shares_grow_to_the_maximum_at_t4():
    s = shares(0.05)
    assert s == sorted(s) and s[-1] == 0.05 and abs(s[0] - 0.0125) < 1e-12


def synthetic(n_datasets=16):
    """Control ROC AUC 0.8 and log loss 0.5; flipped: the TFMs fall by 0.05 - 1e-4 d and the boosters by 0.05 - 5e-5 d, log loss
    rises by 0.04 + 2e-4 d and 0.04 + 1e-4 d. The lead change is 5e-5 d in ROC AUC and 1e-4 d in log loss."""
    rows = []
    for d in range(n_datasets):
        for model in (*TFMS, *BOOSTERS):
            tfm = model in TFMS
            drops = {"none": (0.0, 0.0),
                     k.ARM: (0.05 - (1e-4 if tfm else 5e-5) * d, 0.04 + (2e-4 if tfm else 1e-4) * d)}
            for arm, (da, dl) in drops.items():
                rows.append(dict(study="b2", dataset=f"d{d}", model=model, seed=0, scenario=arm, strategy="S0", block=4,
                                 auc=0.8 - da, logloss=0.5 + dl))
    return pd.DataFrame(rows)


NSEEDS = {f"d{d}": 1 for d in range(16)}


def test_fall_and_lead_change_arithmetic_on_a_hand_computed_example():
    S = synthetic()
    d = np.arange(16)
    order = [f"d{i}" for i in d]
    assert np.allclose(k.fall(S, NSEEDS, "auc", TFMS)[order], -(0.05 - 1e-4 * d))
    assert np.allclose(k.fall(S, NSEEDS, "auc", BOOSTERS)[order], -(0.05 - 5e-5 * d))
    assert np.allclose(k.lead_change(S, NSEEDS, "auc")[order], 5e-5 * d)       # lead = TFM mean minus booster mean
    assert np.allclose(k.lead_change(S, NSEEDS, "logloss")[order], 1e-4 * d)


def test_reading_table_marks_a_strong_drift_with_an_equivalent_lead():
    S = synthetic()
    fam = k.reading_table(pd.DataFrame({
        "K1": k.lead_change(S, NSEEDS, "auc"), "K2": k.lead_change(S, NSEEDS, "logloss"),
        "tfm_change_auc": k.fall(S, NSEEDS, "auc", TFMS), "booster_change_auc": k.fall(S, NSEEDS, "auc", BOOSTERS),
        "tfm_change_logloss": k.fall(S, NSEEDS, "logloss", TFMS), "booster_change_logloss": k.fall(S, NSEEDS, "logloss", BOOSTERS)}))
    f = fam.set_index("test")
    assert (f.verdict == "equivalent").all() and (f.drift_state == "degrading").all()
    assert f.loc["K1", "reading"] == "equivalent, drift strong enough"
