"""Step 1: download hourly PM2.5 (parameter 88101) for Bexar County, TX, sites 0032, 0059 and 1069 from the EPA AQS
Data Mart API, including null-coded hours with their qualifier (the AirData bulk files leave those out).
API docs: https://aqs.epa.gov/aqsweb/documents/data_api.html

Setup (once): request a free key at https://aqs.epa.gov/data/api/signup?email=YOUR_EMAIL (it arrives by email) and put it
in environment variables, never in the code:
    PowerShell:  $env:AQS_EMAIL="you@example.com"; $env:AQS_KEY="yourkey"
    bash:        export AQS_EMAIL=you@example.com AQS_KEY=yourkey
Run from the repository root (three calls; local 2021-12-31 supplies UTC 2022-01-01 00:00-05:00):
    python scripts/data/01_download_aqs.py 2021-12-31
    python scripts/data/01_download_aqs.py 2022
    python scripts/data/01_download_aqs.py 2023
-> data/raw/aqs_api/aqs_api_pm25_<year or day>.csv
"""
import os
import sys
import time
from pathlib import Path
import requests
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]                     # repository root
RAW = ROOT / "data" / "raw" / "aqs_api"
URL = "https://aqs.epa.gov/data/api/sampleData/bySite"
SITES = ["0032", "0059", "1069"]


def fetch(bdate, edate, site, email, key):
    params = {"email": email, "key": key, "param": "88101", "bdate": bdate, "edate": edate,
              "state": "48", "county": "029", "site": site}
    r = requests.get(URL, params=params, timeout=300)
    r.raise_for_status()
    js = r.json()
    status = js["Header"][0]["status"]
    if status not in ("Success", "No data matched your selection"):
        raise RuntimeError(f"site {site}: {status} {js['Header'][0].get('error')}")
    return pd.DataFrame(js.get("Data", []))


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "2023"               # a year (2022) or one day (2021-12-31)
    bdate, edate = (tag.replace("-", ""),) * 2 if "-" in tag else (f"{tag}0101", f"{tag}1231")
    email, key = os.environ["AQS_EMAIL"], os.environ["AQS_KEY"]
    frames = []
    for i, site in enumerate(SITES):
        if i:
            time.sleep(6)  # API limit: max 10 requests per minute
        d = fetch(bdate, edate, site, email, key)
        print(f"site {site}: {len(d)} rows")
        frames.append(d)
    d = pd.concat(frames, ignore_index=True)
    RAW.mkdir(parents=True, exist_ok=True)
    path = RAW / f"aqs_api_pm25_{tag}.csv"
    d.to_csv(path, index=False)
    hourly = d[d.sample_duration == "1 HOUR"]
    print(f"saved {path}: {len(d)} rows; hourly POC/site counts:", hourly.groupby(["site_number", "poc"]).size().to_dict())
    print("null-coded hourly rows:", int(hourly.sample_measurement.isna().sum()),
          hourly[hourly.sample_measurement.isna()].qualifier.value_counts().to_dict())


if __name__ == "__main__":
    main()
