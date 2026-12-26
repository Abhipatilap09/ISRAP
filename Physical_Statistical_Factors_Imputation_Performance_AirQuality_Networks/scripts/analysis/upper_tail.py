"""Paper Table 16: MAE for test-gap hours above the station-specific 90th and 95th percentiles.
    python scripts/analysis/upper_tail.py
Percentiles: all valid hourly observations of each station BEFORE the +-3 SD screening (column pm25_original).
Test hours: the artificial gaps of 1-144 h (scenarios L001-L144; the SD3 scenario is excluded), pooled over the three
stations. Deep models: training seed 1; linear, Kalman and regression are deterministic (s0).
Inputs: data/processed/..._3SD_screened.csv, results/predictions/*.csv  ->  results/manuscript/upper_tail.csv
"""
import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))   # repository src/
from data import DATA, RESULTS, STATIONS  # noqa: E402

METHODS = ["brits", "saits", "grin", "regression", "timexer", "exformer", "kalman", "linear"]
DEEP = {"brits", "saits", "grin", "timexer", "exformer"}
SPLITS = {"B": "month-blocked", "A": "chronological"}

d = pd.read_csv(DATA, dtype={"site_number": str}, usecols=["site_number", "pm25_original"])
thr = d.groupby("site_number")["pm25_original"].quantile([0.90, 0.95]).unstack()   # station x {0.90, 0.95}


def predictions(method, split):
    seed = "s1" if method in DEEP else "s0"
    parts = []
    for st in STATIONS:
        p = pd.read_csv(os.path.join(RESULTS, "predictions", f"{method}_{split}_{st}_{seed}.csv"))
        p = p[p.scenario != "SD3"].assign(p90=thr.loc[st, 0.90], p95=thr.loc[st, 0.95])
        parts.append(p)
    p = pd.concat(parts)
    return p.assign(err=(p.pred - p.true).abs())


rows = []
for split, name in SPLITS.items():
    for m in METHODS:
        p = predictions(m, split)
        for q in ["p90", "p95"]:
            sel = p.true > p[q]
            rows.append({"split": split, "partition": name, "method": m, "threshold": q.upper(),
                         "MAE": p.err[sel].mean(), "bias": (p.pred - p.true)[sel].mean(), "hours": int(sel.sum())})
T = pd.DataFrame(rows)
T.to_csv(os.path.join(RESULTS, "manuscript", "upper_tail.csv"), index=False)
print("station percentiles (ug/m3):\n", thr.round(1))
print(T.pivot_table(index="method", columns=["partition", "threshold"], values="MAE").reindex(METHODS).round(2))
print(T.groupby(["partition", "threshold"]).hours.first())
