"""Step 4: add ERA5 hourly weather to the combined EPA AQS file (data/raw/aqs_combined/aqs_pm25_hourly_UTC_2022_2023.csv), matched on UTC hour.

ERA5 source: data/raw/era5/*.nc (reanalysis-era5-single-levels, downloaded with scripts/data/02_download_era5.py).
Each station uses its nearest 0.25 deg ERA5 cell: 29.50N 98.50W (0032, 1069), 29.25N 98.25W (0059).
Instantaneous variables are taken at datetime_utc. ERA5 tp at time t is the accumulation over [t-1h, t), so
precipitation for the PM2.5 averaging hour [t, t+1h) is the ERA5 tp at t+1h:
  tp_next_hour_mm = ERA5 tp at t+1h  (rain during the PM2.5 hour)
Unit conversions only: K -> degC, Pa -> hPa, m -> mm. Row order is kept (station, then time).

Run from the repository root:  python scripts/data/04_merge_aqs_era5.py   -> data/processed/aqs_era5_hourly_UTC_2022_2023.csv
"""
import glob
import os
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

ROOT = Path(__file__).resolve().parents[2]                     # repository root
ERA5 = str(ROOT / "data" / "raw" / "era5")
AQS = str(ROOT / "data" / "raw" / "aqs_combined" / "aqs_pm25_hourly_UTC_2022_2023.csv")
OUT = str(ROOT / "data" / "processed" / "aqs_era5_hourly_UTC_2022_2023.csv")
CELL = {"0032": (29.5, -98.5), "1069": (29.5, -98.5), "0059": (29.25, -98.25)}

# ERA5 -> long table (t, latitude, longitude, vars), plus tp at t+1h
ds = {k: xr.concat([xr.open_dataset(f) for f in sorted(glob.glob(os.path.join(ERA5, f"*stepType-{k}.nc")))],
                   dim="valid_time") for k in ("instant", "accum")}
era = xr.merge([ds["instant"][["u10", "v10", "t2m", "d2m", "sp", "blh"]], ds["accum"][["tp"]]], compat="override")
era = era.to_dataframe().reset_index().rename(columns={"valid_time": "t"})
era = era[["t", "latitude", "longitude", "u10", "v10", "t2m", "d2m", "sp", "blh", "tp"]]
assert not era.duplicated(["t", "latitude", "longitude"]).any()
nxt = era[["t", "latitude", "longitude", "tp"]].assign(t=lambda x: x.t - pd.Timedelta(hours=1)).rename(columns={"tp": "tp_next"})
era = era.merge(nxt, on=["t", "latitude", "longitude"], how="left")

aqs = pd.read_csv(AQS, dtype=str, keep_default_na=False)
key = pd.DataFrame({"t": pd.to_datetime(aqs.datetime_utc).dt.tz_convert(None),
                    "latitude": aqs.site_number.map(lambda s: CELL[s][0]),
                    "longitude": aqs.site_number.map(lambda s: CELL[s][1])})
m = key.merge(era, on=["t", "latitude", "longitude"], how="left")
assert len(m) == len(aqs) and (m.t.values == key.t.values).all()

t2m_c, d2m_c = m.t2m - 273.15, m.d2m - 273.15
mag = lambda x: np.exp(17.625 * x / (243.04 + x))
met = pd.DataFrame({
    "era5_latitude": m.latitude, "era5_longitude": m.longitude,
    "u10": m.u10, "v10": m.v10, "ws10": np.hypot(m.u10, m.v10),
    "t2m_c": t2m_c, "d2m_c": d2m_c,
    "rh_pct": (100 * mag(d2m_c) / mag(t2m_c)).clip(upper=100),
    "sp_hpa": m.sp / 100, "blh_m": m.blh,
    "tp_next_hour_mm": (m.tp_next * 1000).clip(lower=0),
})
assert met.notna().all().all(), met.isna().sum()
out = pd.concat([aqs.reset_index(drop=True), met.reset_index(drop=True)], axis=1)
out.to_csv(OUT, index=False)
print(out.shape, out.datetime_utc.iloc[0], "..", out.datetime_utc.iloc[-1])
print("ERA5 cell by site:", out.groupby("site_number")[["era5_latitude", "era5_longitude"]].first().to_dict("index"))
