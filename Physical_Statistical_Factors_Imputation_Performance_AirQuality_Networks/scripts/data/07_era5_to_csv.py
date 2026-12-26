"""Step 7 (convenience): write all downloaded ERA5 fields to one CSV file, so the meteorology can be used without NetCDF tools.

Input : data/raw/era5/era5_bexar_*_stepType-instant.nc and *_stepType-accum.nc (from scripts/data/02_download_era5.py)
Output: data/processed/era5_hourly_UTC_2022_2023.csv

One row per ERA5 grid point per hour: all 4 grid points of the download box (29.50/29.25 N x 98.50/98.25 W) and every
hour in the files (2022-01-01 00:00 to 2024-01-01 00:00 UTC). Values are in the original ERA5 units, unchanged:
  u10, v10  10 m wind components (m/s)
  t2m, d2m  2 m temperature and dew-point temperature (K)
  sp        surface pressure (Pa)
  blh       boundary-layer height (m)
  tp        total precipitation accumulated over the hour ENDING at datetime_utc (m)
The processed station file (data/processed/aqs_era5_hourly_UTC_2022_2023.csv) uses the same data, converted to the
paper's units, at the two grid points nearest the stations.

The files are read with h5py (NetCDF-4 files are HDF5 files), so only numpy, pandas and h5py are needed.
Run from the repository root:  python scripts/data/07_era5_to_csv.py
"""
import glob
import os
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]                     # repository root
ERA5 = ROOT / "data" / "raw" / "era5"
OUT = ROOT / "data" / "processed" / "era5_hourly_UTC_2022_2023.csv"
VARS = {"instant": ["u10", "v10", "t2m", "d2m", "sp", "blh"], "accum": ["tp"]}


def read(var, ds):
    """Return a variable as float64, applying _FillValue, scale_factor and add_offset if present."""
    d = ds[var]
    x = d[:].astype("float64")
    fill = d.attrs.get("_FillValue")
    if fill is not None:
        x[x == np.asarray(fill).item()] = np.nan
    return x * float(d.attrs.get("scale_factor", 1.0)) + float(d.attrs.get("add_offset", 0.0))


def load(kind):
    frames = []
    for f in sorted(glob.glob(str(ERA5 / f"*stepType-{kind}.nc"))):
        with h5py.File(f, "r") as ds:
            t = pd.to_datetime(ds["valid_time"][:], unit="s")
            lat, lon = ds["latitude"][:], ds["longitude"][:]
            T, LA, LO = np.meshgrid(t, lat, lon, indexing="ij")
            cols = {"datetime_utc": T.ravel(), "latitude": LA.ravel(), "longitude": LO.ravel()}
            for v in VARS[kind]:
                cols[v] = read(v, ds).ravel()
            frames.append(pd.DataFrame(cols))
    if not frames:
        raise SystemExit(f"No *stepType-{kind}.nc files in {ERA5}")
    return pd.concat(frames, ignore_index=True)


df = load("instant").merge(load("accum"), on=["datetime_utc", "latitude", "longitude"], how="outer")
df = df.drop_duplicates(["datetime_utc", "latitude", "longitude"])
df = df.sort_values(["latitude", "longitude", "datetime_utc"], ascending=[False, True, True]).reset_index(drop=True)
df["datetime_utc"] = df["datetime_utc"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
os.makedirs(OUT.parent, exist_ok=True)
df.to_csv(OUT, index=False, float_format="%.6g")
print(f"{OUT}: {len(df)} rows, {df['datetime_utc'].nunique()} hours x "
      f"{df.groupby(['latitude', 'longitude']).ngroups} grid points, columns {list(df.columns)}")
