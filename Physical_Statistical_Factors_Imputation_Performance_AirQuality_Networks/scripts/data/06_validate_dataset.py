"""Independent validation of aqs_era5_hourly_UTC_2022_2023.csv against the original sources.

  A. Structure: rows, order (station then time), UTC hourly completeness, no duplicates.
  B. AQS fields vs the raw AQS API files (every column, as text).
  C. PM2.5 vs the EPA AirData bulk files (data/raw/epa_airdata/hourly_88101_<year>.zip, from
     https://aqs.epa.gov/aqsweb/airdata/hourly_88101_<year>.zip, about 70 MB each), an independent EPA product.
  D. Live spot-check vs the AQS API (needs AQS_EMAIL / AQS_KEY; skipped if unset).
  E. ERA5 fields recomputed directly from the NetCDF files (station -> nearest cell); check E3 compares with an earlier
     independent ERA5 extract for cell 29.5N 98.5W and is skipped if data/raw/era5_original_hourly_2022.csv is absent.
  F. Physical ranges.
Run from the repository root (after steps 1-4):  python scripts/data/06_validate_dataset.py
"""
import glob
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import xarray as xr

ROOT = Path(__file__).resolve().parents[2]                     # repository root
RAW = str(ROOT / "data" / "raw")
SITES = ["0032", "0059", "1069"]
results = []


def check(name, ok, detail=""):
    results.append(ok)
    print(("PASS " if ok else "FAIL ") + name + (f"  [{detail}]" if detail else ""))


d = pd.read_csv(os.path.join(ROOT, "data", "processed", "aqs_era5_hourly_UTC_2022_2023.csv"), dtype=str, keep_default_na=False)
t = pd.to_datetime(d.datetime_utc, format="%Y-%m-%dT%H:%M:%SZ")
pm = pd.to_numeric(d.sample_measurement.replace("", np.nan))

# ---------------------------------------------------------------- A. structure
full = pd.date_range("2022-01-01 00:00", "2023-12-31 23:00", freq="h")
check("A1 52,560 rows = 3 sites x 17,520 UTC hours", len(d) == 52560)
check("A2 all timestamps end in 'Z' (UTC)", d.datetime_utc.str.endswith("Z").all())
check("A3 order: 0032 block, 0059 block, 1069 block", (d.site_number.values == np.repeat(SITES, 17520)).all())
check("A4 each site: every UTC hour 2022-01-01 00:00 .. 2023-12-31 23:00, ascending, no gaps/duplicates",
      all((t[d.site_number == s].values == full.values).all() for s in SITES))
check("A5 single monitor per site (POC 2, method 209, 1 HOUR, parameter 88101)",
      d.poc.eq("2").all() and d.method_code.eq("209").all() and d.sample_duration.eq("1 HOUR").all() and d.parameter_code.eq("88101").all())

# ---------------------------------------------------------------- B. vs raw AQS API files
raw = pd.concat([pd.read_csv(f, dtype=str, keep_default_na=False) for f in [
    os.path.join(RAW, "aqs_api", "aqs_api_pm25_2021-12-31.csv"),
    os.path.join(RAW, "aqs_api", "aqs_api_pm25_2022.csv"),
    os.path.join(RAW, "aqs_api", "aqs_api_pm25_2023.csv")]], ignore_index=True)
raw = raw[raw.sample_duration == "1 HOUR"].copy()
raw["county_code"], raw["site_number"] = raw.county_code.str.zfill(3), raw.site_number.str.zfill(4)
raw["datetime_utc"] = pd.to_datetime(raw.date_gmt + " " + raw.time_gmt).dt.strftime("%Y-%m-%dT%H:%M:%SZ")
check("B1 raw local time = UTC - 6 h for every record",
      ((pd.to_datetime(raw.date_gmt + " " + raw.time_gmt) - pd.to_datetime(raw.date_local + " " + raw.time_local)) == pd.Timedelta(hours=6)).all())
j = d.merge(raw, on=["site_number", "datetime_utc"], how="left", suffixes=("", "_raw"), indicator=True)
check("B2 every row found in the raw AQS API files", (j._merge == "both").all(), f"{(j._merge != 'both').sum()} not found")
aqs_cols = [c for c in raw.columns if c in d.columns and c not in ("site_number", "datetime_utc")]
bad = {c: int((j[c] != j[c + "_raw"]).sum()) for c in aqs_cols if (j[c] != j[c + "_raw"]).any()}
check(f"B3 all {len(aqs_cols)} AQS columns identical to the raw text (incl. qualifier, MDL, coordinates)", not bad, str(bad))

# ---------------------------------------------------------------- C. vs EPA AirData bulk files
parts = []
for y in (2021, 2022, 2023):
    for ch in pd.read_csv(os.path.join(RAW, "epa_airdata", f"hourly_88101_{y}.zip"), dtype=str, chunksize=2_000_000):
        parts.append(ch[(ch["State Code"] == "48") & (ch["County Code"] == "029") & ch["Site Num"].isin(SITES) & (ch.POC == "2")])
ad = pd.concat(parts)
ad = pd.DataFrame({"site_number": ad["Site Num"], "datetime_utc": pd.to_datetime(ad["Date GMT"] + " " + ad["Time GMT"]).dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
                   "airdata": ad["Sample Measurement"].astype(float)})
k = d[["site_number", "datetime_utc"]].assign(pm=pm).merge(ad, on=["site_number", "datetime_utc"], how="left")
both = k.pm.notna() & k.airdata.notna()
check("C1 PM2.5 equals EPA AirData value wherever both exist", np.allclose(k.pm[both], k.airdata[both]), f"{both.sum()} hours compared")
check("C2 no AirData value missing from the dataset", not (k.pm.isna() & k.airdata.notna()).any())
check("C3 no dataset value absent from AirData", not (k.pm.notna() & k.airdata.isna()).any())
check("C4 every missing PM2.5 hour has an AQS null-data qualifier", d.qualifier[pm.isna()].ne("").all(),
      f"{int(pm.isna().sum())} missing")

# ---------------------------------------------------------------- D. live AQS API spot-check
email, key = os.environ.get("AQS_EMAIL"), os.environ.get("AQS_KEY")
if email and key:
    random.seed(7)
    days = sorted(random.sample(list(pd.date_range("2022-01-02", "2023-12-30").strftime("%Y%m%d")), 3))
    ok, n = True, 0
    for i, (s, day) in enumerate(zip(SITES, days)):
        if i:
            time.sleep(6)
        js = requests.get("https://aqs.epa.gov/data/api/sampleData/bySite", timeout=300, params=dict(
            email=email, key=key, param="88101", bdate=day, edate=day, state="48", county="029", site=s)).json()
        live = pd.DataFrame(js["Data"])
        live = live[(live.sample_duration == "1 HOUR") & (live.poc.astype(str) == "2")]
        live["datetime_utc"] = pd.to_datetime(live.date_gmt + " " + live.time_gmt).dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        x = live.merge(d[d.site_number == s].assign(pm=pm), on="datetime_utc")
        n += len(x)
        ok &= len(x) == 24 and bool(((x.sample_measurement_x.astype(float) - x.pm).abs().fillna(0) < 1e-9).all()
                                    and (x.sample_measurement_x.isna() == x.pm.isna()).all())
    check("D1 live AQS API (3 random site-days) identical to dataset", ok, f"{n} hours, days {days}")
else:
    print("SKIP D1 live AQS API check (set AQS_EMAIL and AQS_KEY)")

# ---------------------------------------------------------------- E. ERA5 recomputed from NetCDF
nc = {kk: xr.concat([xr.open_dataset(f) for f in sorted(glob.glob(os.path.join(RAW, "era5", f"*stepType-{kk}.nc")))],
                    dim="valid_time") for kk in ("instant", "accum")}
cell = {"0032": (29.5, -98.5), "0059": (29.25, -98.25), "1069": (29.5, -98.5)}
coord = d[["latitude", "longitude"]].astype(float)
for s in SITES:  # nearest 0.25 deg grid point to the monitor
    lat, lon = coord[d.site_number == s].iloc[0]
    assert (round(lat * 4) / 4, round(lon * 4) / 4) == cell[s], s
check("E1 each site uses its nearest ERA5 grid point", all(
    (d.era5_latitude[d.site_number == s].astype(float).eq(cell[s][0]).all() and d.era5_longitude[d.site_number == s].astype(float).eq(cell[s][1]).all())
    for s in SITES))
maxdiff = {}
for s in SITES:
    rows = d.site_number == s
    ins = nc["instant"].sel(latitude=cell[s][0], longitude=cell[s][1]).sel(valid_time=full.values)
    tp_next = nc["accum"].tp.sel(latitude=cell[s][0], longitude=cell[s][1]).sel(valid_time=(full + pd.Timedelta(hours=1)).values).values
    ref = {"u10": ins.u10.values, "v10": ins.v10.values, "t2m_c": ins.t2m.values - 273.15, "d2m_c": ins.d2m.values - 273.15,
           "sp_hpa": ins.sp.values / 100, "blh_m": ins.blh.values, "tp_next_hour_mm": np.clip(tp_next * 1000, 0, None),
           "ws10": np.hypot(ins.u10.values, ins.v10.values)}
    e = lambda x: np.exp(17.625 * x / (243.04 + x))
    ref["rh_pct"] = np.minimum(100 * e(ref["d2m_c"]) / e(ref["t2m_c"]), 100)
    for v, r in ref.items():
        maxdiff[v] = max(maxdiff.get(v, 0), float((np.abs(d.loc[rows, v].astype(float).values - r) / np.maximum(np.abs(r), 1)).max()))
check("E2 all ERA5 columns equal values recomputed from the NetCDF files (relative diff < 1e-6, float32 precision)",
      all(x < 1e-6 for x in maxdiff.values()), ", ".join(f"{k}={v:.1e}" for k, v in maxdiff.items()))
E3_FILE = os.path.join(RAW, "era5_original_hourly_2022.csv")
if os.path.exists(E3_FILE):
    o = pd.read_csv(E3_FILE)
    o["datetime_utc"] = o.datetime_utc.str.replace("+00:00", "Z")
    x = d[d.site_number == "0032"].merge(o, on="datetime_utc", suffixes=("", "_o"))
    diff = {"t2m": (x.t2m_c.astype(float) + 273.15 - x.t2m).abs().max(), "sp": (x.sp_hpa.astype(float) * 100 - x.sp).abs().max(),
            "u10": (x.u10.astype(float) - x.u10_o).abs().max(), "blh": (x.blh_m.astype(float) - x.blh).abs().max()}
    check("E3 cell 29.5N 98.5W agrees with the original ERA5 file data/raw/era5_original_hourly_2022.csv",
          diff["t2m"] < 1e-3 and diff["sp"] < 0.1 and diff["u10"] < 1e-4 and diff["blh"] < 1e-3,
          f"{len(x)} hours; " + ", ".join(f"{k}={v:.1e}" for k, v in diff.items()))
else:
    print("E3 skipped: no earlier ERA5 extract in data/raw/")

# ---------------------------------------------------------------- F. physical ranges
f = d[["u10", "v10", "t2m_c", "d2m_c", "rh_pct", "sp_hpa", "blh_m", "tp_next_hour_mm"]].astype(float)
check("F1 no missing weather values", f.notna().all().all())
check("F2 weather in physical ranges", f.t2m_c.between(-20, 50).all() and (f.d2m_c <= f.t2m_c + 0.5).all() and f.rh_pct.between(0, 100).all()
      and f.sp_hpa.between(900, 1050).all() and f.blh_m.between(0, 6000).all() and f.tp_next_hour_mm.between(0, 100).all(),
      f"T {f.t2m_c.min():.1f}..{f.t2m_c.max():.1f} C, P {f.sp_hpa.min():.0f}..{f.sp_hpa.max():.0f} hPa, tp max {f.tp_next_hour_mm.max():.1f} mm")
check("F3 PM2.5 within AQS-valid range (-10 .. 1000 ug/m3)", pm.dropna().between(-10, 1000).all(), f"{pm.min()} .. {pm.max()}")

print(f"\n{sum(results)}/{len(results)} checks passed")
