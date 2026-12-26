"""Data, features, the two 70/10/20 splits and the fixed artificial gaps (Imputation Methods Guide, Sections 4-5)."""
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = str(Path(__file__).resolve().parents[1])                 # repository root
DATA = os.path.join(ROOT, "data", "processed", "aqs_era5_hourly_UTC_2022_2023_3SD_screened.csv")
RESULTS = os.path.join(ROOT, "results")
GAPS_DIR = os.path.join(RESULTS, "gaps")

STATIONS = ["0032", "0059", "1069"]
SPLITS = ["A", "B"]
WEATHER = ["u10", "v10", "ws10", "t2m_c", "d2m_c", "rh_pct", "sp_hpa"]
TEST_LENGTHS = [1, 3, 6, 12, 24, 48, 72, 144]      # artificial gap lengths scored on the test split (hours)
VAL_LENGTHS = [1, 3, 6, 12, 24, 48]                # validation gaps (early stopping); short enough for Option B blocks
N_TEST, N_VAL = 30, 15                             # gaps per length (fewer if the split has no room)
GAP_SEED = 42                                      # the same gaps for every method and every training seed
SPACING = 24                                       # hours kept between two gaps of the same length


def load():
    d = pd.read_csv(DATA, dtype={"site_number": str})
    d["t"] = pd.to_datetime(d["datetime_utc"]).dt.tz_convert(None)
    return d.sort_values(["site_number", "t"]).reset_index(drop=True)


def station_frame(d, st):
    """Feature table for one target station (one row per UTC hour, NaN = missing). Column 0 is the target."""
    pm = d.pivot(index="t", columns="site_number", values="sample_measurement")
    g = d[d.site_number == st].set_index("t")
    X = pd.DataFrame(index=g.index)
    X["pm"] = g["sample_measurement"]
    for s in STATIONS:
        if s != st:
            X[f"pm_{s}"] = pm[s]
    for c in WEATHER:
        X[c] = g[c]
    X["log_blh"] = np.log(g["blh_m"])
    X["log_rain"] = np.log1p(g["tp_next_hour_mm"].clip(lower=0))
    loc = X.index - pd.Timedelta(hours=6)                       # local standard time (UTC-6)
    X["hour_sin"], X["hour_cos"] = np.sin(2 * np.pi * loc.hour / 24), np.cos(2 * np.pi * loc.hour / 24)
    X["doy_sin"], X["doy_cos"] = np.sin(2 * np.pi * loc.dayofyear / 365.25), np.cos(2 * np.pi * loc.dayofyear / 365.25)
    X["weekend"] = (loc.dayofweek >= 5).astype(float)
    extra = pd.DataFrame({"pm_original": g["pm25_original"], "removed_3sd": g["removed_3sd"].astype(bool)}, index=g.index)
    return X.astype("float64"), extra


def split_labels(idx):
    """Option A: chronological 70/10/20. Option B: 70/10/20 inside every month with 24-h buffers at the boundaries."""
    n = len(idx)
    n_tr, n_va = int(round(.7 * n)), int(round(.1 * n))
    A = np.array(["train"] * n_tr + ["valid"] * n_va + ["test"] * (n - n_tr - n_va))
    hm = np.asarray(idx.days_in_month) * 24
    pos = np.asarray((idx - idx.to_period("M").start_time) / pd.Timedelta(hours=1)) / hm
    B = np.select([pos < .7, pos < .8], ["train", "valid"], default="test")
    dist = np.minimum.reduce([abs(pos - .7) * hm, abs(pos - .8) * hm, pos * hm, (1 - pos) * hm])
    return {"A": (A, np.zeros(n, bool)), "B": (B, dist < 12)}


def make_gaps(obs, lab, buf, which, lengths, n_per, rng, local_hour):
    """Non-overlapping artificial gaps of each length inside split `which`, on observed hours only, with an observed hour
    on both sides, away from buffers (relaxed for gaps >= 96 h, which cannot fit otherwise in Option B test blocks),
    weighted towards local daytime starts (08-14 h) like the real gaps."""
    n, rows = len(obs), []
    for L in lengths:
        ok = (lab == which) & obs & (~buf if L < 96 else np.ones(n, bool))
        full = np.convolve(ok.astype(int), np.ones(L, int), "valid") == L
        s = np.where(full)[0]
        s = s[(s >= 1) & (s + L < n)]
        s = s[obs[s - 1] & obs[s + L]]
        if len(s) == 0:
            continue
        w = np.where((local_hour[s] >= 8) & (local_hour[s] <= 14), 1.5, 1.0)
        order = s[np.argsort(-rng.random(len(s)) ** (1 / w))]   # weighted sampling without replacement
        taken, chosen = np.zeros(n, bool), []
        for st in order:
            if not taken[max(0, st - SPACING):min(n, st + L + SPACING)].any():
                taken[st:st + L] = True
                chosen.append(int(st))
                if len(chosen) == n_per:
                    break
        rows += [(which, L, st) for st in sorted(chosen)]
    return pd.DataFrame(rows, columns=["set", "length_h", "start"])


def gaps_path(split, st):
    return os.path.join(GAPS_DIR, f"gaps_{split}_{st}.csv")


def load_gaps(split, st):
    return pd.read_csv(gaps_path(split, st))


def sd3_runs(extra, lab):
    """Runs of consecutive screened (SD3) hours inside the test split; their true values are in pm25_original."""
    m = extra["removed_3sd"].to_numpy() & (lab == "test")
    runs, i, n = [], 0, len(m)
    while i < n:
        if m[i]:
            j = i
            while j + 1 < n and m[j + 1]:
                j += 1
            runs.append((i, j - i + 1))
            i = j + 1
        else:
            i += 1
    return runs


def scenarios(X, extra, lab, gaps):
    """Evaluation scenarios: one per test gap length (only that length hidden) plus the real screened hours (SD3).
    Returns {name: (runs, truth_list)} where runs = [(start, length)]."""
    y, out = X["pm"].to_numpy(), {}
    for L, g in gaps[gaps.set == "test"].groupby("length_h"):
        runs = list(zip(g.start, g.length_h))
        out[f"L{L:03d}"] = (runs, [y[s:s + l] for s, l in runs])
    runs = sd3_runs(extra, lab)
    po = extra["pm_original"].to_numpy()
    out["SD3"] = (runs, [po[s:s + l] for s, l in runs])
    return out


def hide(y, runs):
    """Copy of a 1-D array with the run hours set to NaN."""
    z = y.copy()
    for s, l in runs:
        z[s:s + l] = np.nan
    return z


def metrics(true, pred):
    t, p = np.concatenate(true), np.concatenate(pred)
    k = ~np.isnan(p) & ~np.isnan(t)
    t, p = t[k], p[k]
    e = p - t
    return dict(n_hours=int(k.sum()), n_unfilled=int((~k).sum()), MAE=float(np.mean(abs(e))), RMSE=float(np.sqrt(np.mean(e ** 2))),
                bias=float(np.mean(e)), R2=float(1 - np.sum(e ** 2) / np.sum((t - t.mean()) ** 2)) if len(t) > 1 else np.nan)
