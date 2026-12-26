"""Export the two train/validation/test splits of the paper (Section 5) as a CSV, one row per station-hour.
    python scripts/analysis/export_splits.py
Columns: datetime_utc, station, split_chronological (A), split_month_blocked (B) and month_blocked_buffer
(True = within 12 h of a month-blocked boundary; artificial gaps shorter than 96 h are not placed there).
The labels are produced by src/data.py split_labels(); this file only makes them easy to reuse.
-> results/splits/split_labels.csv
"""
import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))   # repository src/
from data import RESULTS, STATIONS, load, split_labels, station_frame  # noqa: E402

d = load()
rows = []
for st in STATIONS:
    X, _ = station_frame(d, st)
    lab = split_labels(X.index)
    rows.append(pd.DataFrame({"datetime_utc": X.index.strftime("%Y-%m-%dT%H:%M:%SZ"), "station": st,
                              "split_chronological": lab["A"][0], "split_month_blocked": lab["B"][0],
                              "month_blocked_buffer": lab["B"][1]}))
T = pd.concat(rows)
os.makedirs(os.path.join(RESULTS, "splits"), exist_ok=True)
T.to_csv(os.path.join(RESULTS, "splits", "split_labels.csv"), index=False)
print(T.groupby("station")[["split_chronological", "split_month_blocked"]].value_counts().unstack(fill_value=0)
      if hasattr(pd.DataFrame, "value_counts") else T.head())
