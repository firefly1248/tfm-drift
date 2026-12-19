"""TabFM with one fresh process per prediction call (TABFM_ISOLATE=1).

On MPS the driver memory of a process grows past the 30 GiB cap while torch's own stays near 3 GiB, and only
exiting the process returns it. The worker builds the same model through drift_run.build, fits on the same
rows, predicts them in chunks of CHUNK rows and exits.
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CHUNK = 250


class IsolatedTabFM:
    def __init__(self, cat_cols: list[str], seed: int):
        self.cat_cols, self.seed = cat_cols, seed

    def fit(self, X, y):
        self.X, self.y, self.classes_ = X, np.asarray(y), np.array([0, 1])
        return self

    def predict_proba(self, X) -> np.ndarray:
        with tempfile.TemporaryDirectory() as d:
            src, dst = Path(d) / "in.joblib", Path(d) / "out.npy"
            joblib.dump(dict(Xtr=self.X, ytr=self.y, Xte=X, cat_cols=self.cat_cols, seed=self.seed), src)
            subprocess.run([sys.executable, "-u", "-m", "scripts.tabfm_isolated", str(src), str(dst)],
                           cwd=ROOT, env={**os.environ, "TABFM_ISOLATE": "0"}, check=True)
            return np.load(dst)


def worker(src: str, dst: str) -> None:
    import torch
    from scripts.drift_run import build
    p = joblib.load(src)
    m = build("tabfm", {}, p["cat_cols"], p["seed"]).fit(p["Xtr"], p["ytr"])
    assert list(m.classes_) == [0, 1]
    out = np.concatenate([m.predict_proba(p["Xte"].iloc[i:i + CHUNK]) for i in range(0, len(p["Xte"]), CHUNK)])
    print(f"tabfm worker: {len(p['Xte'])} rows, driver memory {torch.mps.driver_allocated_memory() / 2**30:.1f} GiB",
          flush=True)
    np.save(dst, out)


if __name__ == "__main__":
    worker(sys.argv[1], sys.argv[2])
