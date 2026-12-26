"""Paper Table 17: summary of the two completed (filled) PM2.5 datasets.
    python scripts/analysis/filled_summary.py
Coverage (filled station-hours by reason), change in the two-year mean of each station relative to the screened
observations, mean standard deviation across the five training runs, and negative filled values.
Inputs: results/final/PM25_filled_{BRITS,GRIN}.csv  ->  results/manuscript/filled_summary.csv
"""
import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))   # repository src/
from data import RESULTS, STATIONS  # noqa: E402

LABEL = {"0032": "Station 1", "0059": "Station 2", "1069": "Station 3"}
out = {}
for m in ["BRITS", "GRIN"]:
    d = pd.read_csv(os.path.join(RESULTS, "final", f"PM25_filled_{m}.csv"), dtype={"site_number": str},
                    low_memory=False)
    filled = d.is_filled.astype(bool)
    f = d[filled]
    r = {"Naturally missing station-hours": int((f.fill_reason == "missing_in_EPA").sum()),
         "Statistically screened station-hours": int((f.fill_reason == "removed_3sd").sum()),
         "Total reconstructed station-hours": int(filled.sum())}
    for st in STATIONS:
        g = d[d.site_number == st]
        r[f"Change in two-year mean, {LABEL[st]}"] = g.pm25_filled.mean() - g.loc[~g.is_filled.astype(bool), "pm25_filled"].mean()
    r["Mean SD over runs, all reconstructed"] = f.fill_sd_runs.mean()
    r["Mean SD over runs, naturally missing"] = f.loc[f.fill_reason == "missing_in_EPA", "fill_sd_runs"].mean()
    r["Mean SD over runs, statistically screened"] = f.loc[f.fill_reason == "removed_3sd", "fill_sd_runs"].mean()
    r["Negative reconstructed values (%)"] = 100 * (f.pm25_filled < 0).mean()
    r["Minimum reconstructed concentration"] = f.pm25_filled.min()
    out[m] = r
T = pd.DataFrame(out)
T.to_csv(os.path.join(RESULTS, "manuscript", "filled_summary.csv"))
print(T.round(2).to_string())
