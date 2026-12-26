"""Sensitivity test: imputation with vs without the +-3 SD screening.
    python scripts/imputation/compare_raw.py
Screened runs: results/metrics; raw runs (run_method.py --raw): results/raw/metrics. Same gaps, same settings.
Artificial gaps (L001-L144) lie on hours that are observed in both datasets, so their true values are identical; only the
training data differ. SD3 = the 727 screened hours inside the test split, hidden and scored against their raw values.
Only methods with raw runs are compared. -> results/raw/comparison.csv
"""
import glob
import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))   # repository src/
from data import RESULTS  # noqa: E402

read = lambda d: pd.concat(pd.read_csv(f, dtype={"station": str}) for f in glob.glob(os.path.join(d, "*.csv"))
                           if not f.endswith("_quick.csv"))
raw = read(os.path.join(RESULTS, "raw", "metrics"))
scr = read(os.path.join(RESULTS, "metrics"))
scr = scr[scr.method.isin(raw.method.unique())]
rows = []
for name, m in [("screened", scr), ("raw", raw)]:
    m = m.assign(kind=m.scenario.where(m.scenario == "SD3", "gaps"))
    g = m.groupby(["method", "split", "kind"]).agg(MAE=("MAE", "mean"), RMSE=("RMSE", "mean"), bias=("bias", "mean"),
                                                   R2=("R2", "mean"), runs=("seed", "nunique"))
    rows.append(g.assign(data=name))
T = pd.concat(rows).reset_index().pivot_table(index=["method", "split", "kind"], columns="data", values=["MAE", "bias", "R2", "runs"])
# Paper Table 15 convention: (screened - unscreened) / screened x 100, so positive = better when the flagged hours are kept
T[("MAE", "change_%")] = 100 * (T[("MAE", "screened")] - T[("MAE", "raw")]) / T[("MAE", "screened")]
pd.set_option("display.width", 220)
print(T.round(3))
T.to_csv(os.path.join(RESULTS, "raw", "comparison.csv"))
