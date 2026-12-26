"""Combine EPA AQS API extracts (PM2.5, 88101, Bexar County sites 0032, 0059, 1069) into one hourly file in UTC,
sorted by station (0032, 0059, 1069), then ascending time: 2022-01-01T00:00:00Z .. 2023-12-31T23:00:00Z.

Inputs (all AQS API sampleData, same 29 columns):
  data/raw/aqs_api/aqs_api_pm25_2021-12-31.csv  local 2021-12-31  (supplies UTC 2022-01-01 00:00-05:00)
  data/raw/aqs_api/aqs_api_pm25_2022.csv        local-time year 2022
  data/raw/aqs_api/aqs_api_pm25_2023.csv        local-time year 2023
Time: datetime_utc is built from AQS date_gmt/time_gmt (start of the hourly average). The local columns are
dropped after checking that local = UTC - 6 h for every row (AQS local standard time, no daylight saving).
Rows outside the UTC window (local 2021-12-31 before 18:00, local 2023-12-31 from 18:00) are dropped.
The 24-hour FRM filter samples are written to a separate file.

Run from the repository root:  python scripts/data/03_combine_aqs.py   -> data/raw/aqs_combined/
"""
import os
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]                     # repository root
API = ROOT / "data" / "raw" / "aqs_api"
HERE = str(ROOT / "data" / "raw" / "aqs_combined")                  # output folder
os.makedirs(HERE, exist_ok=True)
SRC = [API / "aqs_api_pm25_2021-12-31.csv", API / "aqs_api_pm25_2022.csv", API / "aqs_api_pm25_2023.csv"]
START, END = pd.Timestamp("2022-01-01 00:00"), pd.Timestamp("2023-12-31 23:00")

parts = [pd.read_csv(f, dtype=str, keep_default_na=False) for f in SRC]
assert all(list(p.columns) == list(parts[0].columns) for p in parts)
d = pd.concat(parts, ignore_index=True)
d["county_code"] = d.county_code.str.zfill(3)
d["site_number"] = d.site_number.str.zfill(4)

utc = pd.to_datetime(d.date_gmt + " " + d.time_gmt)
loc = pd.to_datetime(d.date_local + " " + d.time_local)
assert ((utc - loc) == pd.Timedelta(hours=6)).all(), "local time is not UTC-6 for every row"
d.insert(0, "datetime_utc", utc)
d = d[(d.datetime_utc >= START) & (d.datetime_utc <= END)]
d = d.drop(columns=["date_local", "time_local", "date_gmt", "time_gmt"])

hourly = d[d.sample_duration == "1 HOUR"].sort_values(["site_number", "datetime_utc"])
daily = d[d.sample_duration != "1 HOUR"].sort_values(["site_number", "datetime_utc"])
assert not hourly.duplicated(["datetime_utc", "site_number", "poc"]).any()
full = pd.date_range(START, END, freq="h")
for s, g in hourly.groupby("site_number"):
    assert g.datetime_utc.reset_index(drop=True).equals(pd.Series(full, name="datetime_utc")), f"site {s} not hourly-complete"

for df, name in [(hourly, "aqs_pm25_hourly_UTC_2022_2023.csv"), (daily, "aqs_pm25_24hour_FRM_UTC_2022_2023.csv")]:
    df = df.assign(datetime_utc=df.datetime_utc.dt.strftime("%Y-%m-%dT%H:%M:%SZ"))
    df.to_csv(os.path.join(HERE, name), index=False)

nulls = hourly[hourly.sample_measurement == ""]
print(f"hourly rows={len(hourly)}  {hourly.datetime_utc.min()} .. {hourly.datetime_utc.max()}  sites={hourly.site_number.unique().tolist()}")
print("missing (null-coded) by UTC year:", nulls.groupby(nulls.datetime_utc.dt.year).size().to_dict())
print(f"24-hour FRM samples: {len(daily)}")
