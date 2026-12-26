"""Download ERA5 hourly single-level data for the Bexar County PM2.5 stations, UTC years 2022 and 2023.

Grid cells (0.25 deg): 29.50N 98.50W (stations 32, 1069) and 29.25N 98.25W (station 59).
One NetCDF per month: data/raw/era5/era5_bexar_YYYY_MM.nc, plus era5_bexar_2024_01_01.nc (only 2024-01-01 00:00Z,
needed because the precipitation for the PM2.5 hour [t, t+1) is the ERA5 accumulation valid at t+1).

Setup:  pip install "cdsapi>=0.7.4"   and put your own CDS token in ~/.cdsapirc
        (free account: https://cds.climate.copernicus.eu/how-to-api; the token is never stored in this repository).
Run from the repository root:    python scripts/data/02_download_era5.py
"""
import os
import zipfile
from pathlib import Path
import cdsapi

ROOT = Path(__file__).resolve().parents[2]                     # repository root
OUT = str(ROOT / "data" / "raw" / "era5")
VARIABLES = [
    "10m_u_component_of_wind",   # u10
    "10m_v_component_of_wind",   # v10
    "2m_temperature",            # t2m
    "2m_dewpoint_temperature",   # d2m
    "surface_pressure",          # sp
    "boundary_layer_height",     # blh
    "total_precipitation",       # tp
]
AREA = [29.5, -98.5, 29.25, -98.25]  # North, West, South, East -> 2 x 2 grid points
HOURS = [f"{h:02d}:00" for h in range(24)]
DAYS = [f"{d:02d}" for d in range(1, 32)]  # CDS ignores days that do not exist in a month


def request(year, month, days, hours):
    return {
        "product_type": ["reanalysis"],
        "variable": VARIABLES,
        "year": [str(year)],
        "month": [f"{month:02d}"],
        "day": days,
        "time": hours,
        "area": AREA,
        "data_format": "netcdf",
        "download_format": "unarchived",
    }


def main():
    os.makedirs(OUT, exist_ok=True)
    c = cdsapi.Client()
    jobs = [(y, m, DAYS, HOURS, f"era5_bexar_{y}_{m:02d}.nc") for y in (2022, 2023) for m in range(1, 13)]
    jobs.append((2024, 1, ["01"], ["00:00"], "era5_bexar_2024_01_01.nc"))
    for y, m, days, hours, name in jobs:
        path = os.path.join(OUT, name)
        if os.path.exists(path) or os.path.exists(path[:-3] + "_data_stream-oper_stepType-instant.nc"):
            print("skip (exists):", name)
            continue
        print("requesting:", name)
        c.retrieve("reanalysis-era5-single-levels", request(y, m, days, hours), path)
        # CDS puts instantaneous and accumulated (tp) variables in separate NetCDFs and then ships a zip
        if zipfile.is_zipfile(path):
            with zipfile.ZipFile(path) as z:
                for member in z.namelist():
                    target = os.path.join(OUT, name[:-3] + "_" + os.path.basename(member))
                    with z.open(member) as src, open(target, "wb") as dst:
                        dst.write(src.read())
            os.replace(path, path[:-3] + ".zip")


if __name__ == "__main__":
    main()
