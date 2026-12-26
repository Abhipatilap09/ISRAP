"""Step 5: apply the ±3 SD screening and write the dataset used by all imputation experiments.

Rule: for each station, the mean and standard deviation of all its valid PM2.5 hours (2022-2023) are computed; every hour
with |PM2.5 - mean| > 3 SD is set to missing (727 hours, 1.46 % of valid hours; only high values, because every lower limit
is below EPA's -10 ug/m3 floor).
  - sample_measurement: set to empty for the removed hours
  - qualifier: set to "SD3 - Removed by ±3 SD screening (EDA v2)" for the removed hours
  - added columns: pm25_original (the EPA value before screening) and removed_3sd (True for the removed hours)
Same code as the screening block of the original EDA script.

Run from the repository root:  python scripts/data/05_screen_3sd.py
-> data/processed/aqs_era5_hourly_UTC_2022_2023_3SD_screened.csv (or the path given as the first argument)
"""
import os
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]                     # repository root
DATA = ROOT / "data" / "processed" / "aqs_era5_hourly_UTC_2022_2023.csv"
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "processed" / "aqs_era5_hourly_UTC_2022_2023_3SD_screened.csv"

d = pd.read_csv(DATA, dtype={"site_number": str})
ORIG_COLS = list(d.columns)
d["pm"] = d.sample_measurement

sd3 = d.groupby("site_number").pm.agg(["mean", "std"])
d["lo3"] = d.site_number.map(sd3["mean"] - 3 * sd3["std"])
d["hi3"] = d.site_number.map(sd3["mean"] + 3 * sd3["std"])
d["out3"] = d.pm.notna() & ((d.pm < d.lo3) | (d.pm > d.hi3))
d["pm3"] = d.pm.where(~d.out3)
scr = d[ORIG_COLS].copy()
scr["pm25_original"] = d.pm; scr["removed_3sd"] = d.out3; scr["sample_measurement"] = d.pm3
scr.loc[d.out3, "qualifier"] = "SD3 - Removed by ±3 SD screening (EDA v2)"
os.makedirs(OUT.parent, exist_ok=True)
scr.to_csv(OUT, index=False)
print(f"removed {int(d.out3.sum())} hours ({100 * d.out3.sum() / d.pm.notna().sum():.2f} % of valid hours) -> {OUT}")
print(sd3.assign(lower=sd3["mean"] - 3 * sd3["std"], upper=sd3["mean"] + 3 * sd3["std"],
                 removed=d.groupby("site_number").out3.sum()).round(2).to_string())
