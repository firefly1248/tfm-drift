import numpy as np
import pandas as pd

from scripts.drift_margin_sensitivity_v2 import FRACTIONS, MARGINS, sensitivity


def test_p_rises_as_the_margin_narrows_and_the_smallest_margin_is_on_the_grid():
    v = {k: pd.Series(np.random.default_rng(1).normal(0.0, 0.001, 25)) for k in MARGINS}
    d = sensitivity(v)
    assert len(d) == len(MARGINS) * len(FRACTIONS)
    e1 = d[d.test == "E1"].sort_values("fraction", ascending=False)
    assert e1.tost_p.is_monotonic_increasing
    assert e1.smallest_margin_below_05.iloc[0] in set(e1.margin)
