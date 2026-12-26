# Data

Hourly PM2.5 at three EPA monitors in Bexar County (San Antonio), Texas, merged with ERA5 weather at each station's
nearest 0.25° grid cell. Times are UTC, from 1 Jan 2022 00:00 to 31 Dec 2023 23:00. There is one row per station per
hour: 52,560 rows (3 × 17,520). Rows are ordered station 0032, then 0059, then 1069, each in time order.

| Station (paper) | AQS site ID | ERA5 grid cell |
|---|---|---|
| Station 1 | 48-029-0032 | 29.50°N, 98.50°W |
| Station 2 | 48-029-0059 | 29.25°N, 98.25°W |
| Station 3 | 48-029-1069 | 29.50°N, 98.50°W |

## Files

| File | What it is | Made by |
|---|---|---|
| `processed/aqs_era5_hourly_UTC_2022_2023.csv` | The merged dataset. PM2.5 values are exactly as issued by EPA (passed 19/19 validation checks). | `scripts/data/01`–`04` |
| `processed/aqs_era5_hourly_UTC_2022_2023_3SD_screened.csv` | The same data with the ±3 SD screening applied. Used by all imputation experiments. | `scripts/data/05_screen_3sd.py` |
| `processed/era5_hourly_UTC_2022_2023.csv` | **All ERA5 data in one CSV**: the 4 grid points of the download box (29.50/29.25°N × 98.50/98.25°W), every hour 2022-01-01 00:00 – 2024-01-01 00:00 UTC (70,084 rows). Original ERA5 units: `u10`, `v10` (m/s), `t2m`, `d2m` (K), `sp` (Pa), `blh` (m), `tp` (m, accumulated over the hour ending at `datetime_utc`). | `scripts/data/07_era5_to_csv.py` |
| `raw/era5/era5_bexar_*.nc` (50 files) | ERA5 hourly fields over Bexar County as downloaded from the Copernicus CDS: one `instant` and one `accum` (precipitation) NetCDF per month, Jan 2022 – Dec 2023, plus 1 Jan 2024 00:00 UTC (needed for the last hour's precipitation). | `scripts/data/02_download_era5.py` |
| `raw/aqs_api/aqs_api_pm25_2023.csv`, `aqs_api_pm25_2021-12-31.csv` | EPA AQS API downloads in local standard time, exactly as returned by the API. 2021-12-31 supplies the first 6 UTC hours of 2022. | `scripts/data/01_download_aqs.py` |
| `raw/aqs_combined/aqs_pm25_hourly_UTC_2022_2023.csv` | All three stations, both years, converted to UTC (52,560 rows). Input to step 4. | `scripts/data/03_combine_aqs.py` |

## Sources and licences

- **PM2.5: U.S. EPA Air Quality System (AQS)**
  - Accessed through the AQS Data Mart API, https://aqs.epa.gov/data/api/sampleData/bySite: parameter 88101 (PM2.5
    local conditions), POC 2 (Met One BAM-1022, method 209).
  - The monitors are operated by the Texas Commission on Environmental Quality (TCEQ).
  - The API needs a free key, https://aqs.epa.gov/data/api/signup?email=YOUR_EMAIL. Pass it through the environment
    variables `AQS_EMAIL` and `AQS_KEY`, never in code.
  - EPA data are in the U.S. public domain.
- **Weather: ERA5 hourly data on single levels**
  - Copernicus Climate Change Service (C3S) Climate Data Store, dataset `reanalysis-era5-single-levels`.
    Hersbach, H. et al. (2023), doi:10.24381/cds.adbb2d47.
  - The download needs a free CDS account, with its token in your own `~/.cdsapirc`.
  - Contains modified Copernicus Climate Change Service information (2022–2023). Neither the European Commission nor
    ECMWF is responsible for any use of this information.
- **Optional, for `scripts/data/06_validate_dataset.py` only:** EPA AirData bulk files,
  https://aqs.epa.gov/aqsweb/airdata/hourly_88101_2022.zip and `..._2023.zip`. Place them in `raw/epa_airdata/`.

## Rebuilding the data

The raw files above are included, so steps 1–3 can be skipped: `python scripts/data/04_merge_aqs_era5.py` rebuilds
`processed/aqs_era5_hourly_UTC_2022_2023.csv` from them. (Checked: the EPA columns are identical and the ERA5 values agree to
floating-point rounding, < 0.001.) The 2022 API download (`aqs_api_pm25_2022.csv`) is not included; its data are fully
contained in `raw/aqs_combined/`, and it can be re-downloaded with `python scripts/data/01_download_aqs.py 2022`.

To rebuild everything from scratch:

From the repository root, with `requirements.txt` installed:

```
python scripts/data/01_download_aqs.py 2021-12-31     # needs AQS_EMAIL and AQS_KEY
python scripts/data/01_download_aqs.py 2022
python scripts/data/01_download_aqs.py 2023
python scripts/data/02_download_era5.py               # needs ~/.cdsapirc
python scripts/data/03_combine_aqs.py
python scripts/data/04_merge_aqs_era5.py
python scripts/data/05_screen_3sd.py
python scripts/data/07_era5_to_csv.py               # optional: ERA5 as one CSV
python scripts/data/06_validate_dataset.py            # optional
```

## ±3 SD screening

For each station, the mean and standard deviation (SD) of all its valid PM2.5 hours in 2022–2023 are computed. Every
hour with |PM2.5 − mean| > 3 × SD is set to missing.

| Station | Mean | SD | Lower limit | Upper limit | Hours removed |
|---|---|---|---|---|---|
| Station 1 (0032) | 8.70 | 6.92 | −12.1 | 29.5 | 253 |
| Station 2 (0059) | 7.21 | 6.28 | −11.6 | 26.1 | 282 |
| Station 3 (1069) | 8.96 | 7.15 | −12.5 | 30.4 | 192 |
| **All** | | | | | **727 (1.46 %)** |

All values are in µg/m³. Every lower limit is below EPA's −10 µg/m³ floor, so only high values are removed.

In the screened file, the 727 removed hours have:
- an empty `sample_measurement`;
- `qualifier` set to `SD3 - Removed by ±3 SD screening (EDA v2)`.

Two columns are added for every row:
- `pm25_original`: the EPA value before screening;
- `removed_3sd`: `True` for the removed hours.

Every other value is unchanged.

| | Merged (as delivered) | Screened |
|---|---|---|
| Missing PM2.5 hours | 2,760 (all with an EPA null-data code) | 3,487 (2,760 EPA-coded + 727 SD3) |
| Observed share | 94.75 % | 93.37 % |

## Columns

| Column | Meaning | Unit |
|---|---|---|
| `datetime_utc` | Start of the hour, UTC | |
| `state_code` … `cbsa_code` | EPA AQS fields as issued (site, parameter 88101, POC 2, coordinates, method code 209, qualifier, …) | |
| `sample_measurement` | Hourly PM2.5 | µg/m³ |
| `era5_latitude`, `era5_longitude` | ERA5 grid cell used for the station | ° |
| `u10`, `v10`, `ws10` | 10-m wind toward east, toward north, and wind speed √(u10² + v10²) | m/s |
| `t2m_c`, `d2m_c` | 2-m temperature and dew point (converted from K) | °C |
| `rh_pct` | Relative humidity from temperature and dew point (Magnus formula), capped at 100 | % |
| `sp_hpa` | Surface pressure (converted from Pa) | hPa |
| `blh_m` | Boundary-layer height | m |
| `tp_next_hour_mm` | Precipitation during the PM2.5 hour, i.e. the ERA5 accumulation valid at t+1 (converted from m) | mm |
| `pm25_original`, `removed_3sd` | Screened file only (see above) | µg/m³, – |
