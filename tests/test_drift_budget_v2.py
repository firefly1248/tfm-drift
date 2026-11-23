import numpy as np
import pandas as pd

from scripts.drift_budget_v2 import LADDER, category, fit_power, hours


def test_categories_follow_the_stage_names():
    assert category("tune S1r_xdown_3") == "S1r_xdown" and category("fit S1r cov 2") == "S1r"
    assert category("tune S2_xup_4") == "S2_tune" and category("fit S2 none 3") == "base"
    assert category("tune B1x_up_5000") == "extrapolation" and category("fit U") == "extrapolation"
    assert category("predict S0 xdown 20000") == "extrapolation" and category("tune U_1000") == "extrapolation"
    assert category("tune B1") == "base" and category("predict S0") == "base" and category("fit S1 cov 2") == "base"


def test_the_power_law_fit_recovers_an_exponent():
    rows = np.array([1_000.0, 4_000.0, 9_000.0])
    f = fit_power(rows, 2e-3 * rows ** 1.3)
    assert np.isclose(f(np.array([2_000.0]))[0], 2e-3 * 2_000 ** 1.3)


def test_each_reduction_step_never_costs_more_and_the_first_step_is_the_full_plan():
    pop_b2 = pd.DataFrame({"name": list("abcdef"), "rows": [1_500, 1_700, 3_000, 8_000, 10_000, 9_000], "seeds": [10, 10, 5, 5, 5, 5],
                           "reserve": [False, False, False, False, True, True]})
    cats = ["base", "S1r", "S1r_xdown", "S2_tune", "extrapolation"]
    pb = pd.DataFrame({c: [10.0 * (i + 1), 40.0 * (i + 1), 100.0 * (i + 1)] for i, c in enumerate(cats)}, index=["a", "c", "e"])
    pc = pd.DataFrame({"base": [1000.0, 3000.0], "extrapolation": [500.0, 700.0]}, index=["x", "y"])
    t = hours(pop_b2, pd.DataFrame({"name": list("12")}), pb, pc)
    assert list(t.step) == LADDER and (t.total_hours.diff().dropna() <= 1e-9).all()
    assert t.total_hours.iloc[0] > t.total_hours.iloc[-1]
