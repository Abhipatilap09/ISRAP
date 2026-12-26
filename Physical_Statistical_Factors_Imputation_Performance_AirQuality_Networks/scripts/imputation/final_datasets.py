"""Build the two final filled datasets (one per model, never mixed) from the final runs.
    python scripts/imputation/final_datasets.py [--quick]
For each model (BRITS, GRIN) and station: the fill = mean of the 5 training runs (seeds) of that one model; the spread
(SD over the runs) is kept as a column. Measured hours are never changed; only missing hours are filled.
-> results/final/PM25_filled_BRITS.csv, results/final/PM25_filled_GRIN.csv  (the screened dataset + 4 columns)
   pm25_filled     measured value, or the model's fill where the measured value is missing
   is_filled       1 = this hour was filled, 0 = measured
   fill_reason     'missing_in_EPA' or 'removed_3sd' (blank for measured hours)
   fill_sd_runs    SD of the fill over the 5 training runs (blank for measured hours)
"""
import glob
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))   # repository src/
from data import RESULTS, STATIONS, load  # noqa: E402

RAW = os.path.join(RESULTS, "final", "raw")
OUT = os.path.join(RESULTS, "final")
quick = "--quick" in sys.argv
d = load()
for method, label in [("brits", "BRITS"), ("grin", "GRIN")]:
    parts, ok = [], True
    for st in STATIONS:
        files = sorted(f for f in glob.glob(os.path.join(RAW, f"{method}_{st}_s*.csv")) if f.endswith("_quick.csv") == quick)
        if not files:
            print(f"{label} {st}: no runs found"); ok = False; continue
        P = pd.concat([pd.read_csv(f, index_col="t", parse_dates=True).pred.rename(os.path.basename(f)) for f in files], axis=1)
        g = d[d.site_number == st].copy()
        g["fill_mean"] = P.mean(axis=1).reindex(g.t).to_numpy()
        g["fill_sd_runs"] = P.std(axis=1).reindex(g.t).to_numpy() if P.shape[1] > 1 else np.nan
        miss = g.sample_measurement.isna().to_numpy()
        g["is_filled"] = miss.astype(int)
        g["pm25_filled"] = np.where(miss, g.fill_mean, g.sample_measurement)
        g["fill_reason"] = np.where(~miss, "", np.where(g.removed_3sd.astype(bool), "removed_3sd", "missing_in_EPA"))
        g.loc[~miss, "fill_sd_runs"] = np.nan
        f = g[miss]
        print(f"{label} {st}: {P.shape[1]} runs, filled {miss.sum():,} hours "
              f"({(f.fill_reason == 'missing_in_EPA').sum():,} EPA missing, {(f.fill_reason == 'removed_3sd').sum()} screened); "
              f"fill mean {f.pm25_filled.mean():.2f} vs measured mean {g.sample_measurement.mean():.2f}; "
              f"fill min {f.pm25_filled.min():.2f}, max {f.pm25_filled.max():.2f}, below 0: {(f.pm25_filled < 0).mean():.1%}; "
              f"mean SD over runs {f.fill_sd_runs.mean():.2f}; still empty: {g.pm25_filled.isna().sum()}")
        parts.append(g.drop(columns=["fill_mean", "t"]))
    if ok:
        out = pd.concat(parts).sort_values(["site_number", "datetime_utc"])
        path = os.path.join(OUT, f"PM25_filled_{label}{'_quick' if quick else ''}.csv")
        out.to_csv(path, index=False)
        print(f"wrote {path}  ({len(out):,} rows)")
