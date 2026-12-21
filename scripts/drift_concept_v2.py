"""Concept arm K of v2: a label flip above a moving threshold of the top feature, applied to the stored control
blocks of the S0 fits. S0 never refits, so no model is run: the rows and scores are the stored control ones and only
the labels change (the rule of v1's region arm, with a maximum share m_max at T4)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from scripts.drift_windows import FRACS, pools, top_feature


def flip_labels(lab: np.ndarray, xv: np.ndarray, b1_x: np.ndarray, share: float) -> np.ndarray:
    """Labels with those of the rows whose top feature lies above the (1 - share) quantile of B1's flipped."""
    out = lab.copy()
    out[xv > np.nanquantile(b1_x, 1 - share)] ^= 1
    return out


def shares(m_max: float) -> list[float]:
    """The share of the B1 distribution above the threshold at T1 to T4."""
    return [m_max * f for f in FRACS]


def top_column(X: pd.DataFrame, y: np.ndarray, cat_cols: list[str]) -> np.ndarray | None:
    name, _ = top_feature(X, y, cat_cols)
    return None if name is None else X[name].astype(float).to_numpy()
