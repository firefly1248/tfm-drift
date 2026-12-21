import shutil
from pathlib import Path

import pandas as pd
from PIL import Image

from scripts import drift_figures_v2 as f

TABLES = ("e_family", "e_companions", "x_family", "x_tost", "x_companions", "c_family", "values_b2", "scores_c")


def copy_tables(dst: Path) -> None:
    for t in TABLES:
        shutil.copy(f.V2 / f"{t}.csv", dst / f"{t}.csv")


def check(out: Path, n: int = 5) -> None:
    files = sorted(out.glob("*.png"))
    assert len(files) == n
    for p in files:
        assert Image.open(p).size == (1200, 1200), p.name


def test_figures_on_existing_tables(tmp_path):
    f.main(f.V2, tmp_path)
    check(tmp_path, 6 if (f.V2 / "tc_reference.csv").exists() else 5)


def test_family_t_rows(tmp_path):
    copy_tables(tmp_path)
    pd.DataFrame({"test": ["E1t", "E3t"], "est": [0.001, 0.002], "lo": [-0.002, -0.001], "hi": [0.004, 0.005], "margin": [0.005, 0.009]}).to_csv(tmp_path / "t_family.csv", index=False)
    items = [f"{fam} family change from control to tiltc, {m}" for fam in ("tfm", "booster") for m in ("auc", "logloss")]
    pd.DataFrame({"item": items, "est": 0.003, "lo": 0.0, "hi": 0.006}).to_csv(tmp_path / "t_companions.csv", index=False)
    f.main(tmp_path, tmp_path / "figures")
    check(tmp_path / "figures")
    assert len(f.tests(tmp_path)) == 9
    assert len(f.family_changes(tmp_path)) == 8
