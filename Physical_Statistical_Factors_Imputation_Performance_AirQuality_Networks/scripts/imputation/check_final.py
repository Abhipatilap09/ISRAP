"""Physical check of the two final filled datasets.
    python scripts/imputation/check_final.py
For every filled hour: compare the fill with what the two neighbour stations measured at the same hour, and (for hours
removed by the +-3 SD screening) with the removed original value. Also looks at the longest gap of each station.
Reads results/final/PM25_filled_BRITS.csv and PM25_filled_GRIN.csv.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))   # repository src/
from data import RESULTS, STATIONS  # noqa: E402

pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
for label in ["BRITS", "GRIN"]:
    d = pd.read_csv(os.path.join(RESULTS, "final", f"PM25_filled_{label}.csv"), dtype={"site_number": str})
    d["t"] = pd.to_datetime(d.datetime_utc).dt.tz_convert(None)
    meas = d.pivot(index="t", columns="site_number", values="sample_measurement")
    print(f"\n================ {label} ================")
    rows = []
    for st in STATIONS:
        g = d[d.site_number == st].set_index("t")
        nb = [s for s in STATIONS if s != st]
        nbmean = meas[nb].mean(axis=1).reindex(g.index)                 # neighbours' measured mean (NaN if both missing)
        for reason in ["missing_in_EPA", "removed_3sd"]:
            f = g[g.fill_reason == reason]
            nbm = nbmean.reindex(f.index)
            ok = nbm.notna()
            r = dict(station=st, reason=reason, hours=len(f), fill_mean=f.pm25_filled.mean(),
                     nb_measured_mean=nbm.mean(), nb_available=ok.mean(),
                     fill_minus_nb=(f.pm25_filled - nbm)[ok].mean(),
                     corr_with_nb=np.corrcoef(f.pm25_filled[ok], nbm[ok])[0, 1] if ok.sum() > 2 else np.nan,
                     station_measured_mean=g.sample_measurement.mean())
            if reason == "removed_3sd":
                r["original_mean"] = f.pm25_original.mean()
                r["MAE_vs_original"] = (f.pm25_filled - f.pm25_original).abs().mean()
            rows.append(r)
    print(pd.DataFrame(rows).round(2).to_string(index=False))

    # measured neighbour mean at the station's own measured hours (reference for fill_minus_nb)
    print("\nreference: station minus neighbour mean at MEASURED hours (should be similar to fill_minus_nb):")
    for st in STATIONS:
        nb = [s for s in STATIONS if s != st]
        diff = (meas[st] - meas[nb].mean(axis=1)).dropna()
        print(f"  {st}: {diff.mean():+.2f}  (corr {meas[st].corr(meas[nb].mean(axis=1)):.2f})")

    print("\nlongest gap per station:")
    for st in STATIONS:
        g = d[d.site_number == st].set_index("t")
        m = g.is_filled.to_numpy().astype(bool)
        run_id = np.cumsum(np.r_[True, m[1:] != m[:-1]])
        runs = pd.Series(run_id[m]).value_counts()
        rid = runs.idxmax()
        idx = g.index[m][run_id[m] == rid]
        gg = g.loc[idx[0]:idx[-1]]
        nb = [s for s in STATIONS if s != st]
        nbm = meas[nb].mean(axis=1).reindex(gg.index)
        loc_h = (gg.index - pd.Timedelta(hours=6)).hour
        cyc = gg.pm25_filled.groupby(loc_h).mean()
        nbcyc = nbm.groupby(loc_h).mean()
        print(f"  {st}: {len(gg)} h, {idx[0]} -> {idx[-1]}; fill mean {gg.pm25_filled.mean():.2f}, "
              f"neighbours measured {nbm.mean():.2f}, corr {gg.pm25_filled.corr(nbm):.2f}; daily-cycle range "
              f"fill {cyc.max() - cyc.min():.2f} vs neighbours {nbcyc.max() - nbcyc.min():.2f}; "
              f"SD over runs {gg.fill_sd_runs.mean():.2f}")
