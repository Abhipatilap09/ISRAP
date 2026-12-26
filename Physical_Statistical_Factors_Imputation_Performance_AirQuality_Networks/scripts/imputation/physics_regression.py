"""Which type of regression is PM2.5, physically? Compares physics-motivated regression forms on the same hours.
    python scripts/imputation/physics_regression.py [--raw]
--raw: use the raw EPA PM2.5 (pm25_original, before the +-3 SD screening) -> results/physics_regression/raw/
Fit on the Option B training split, scored on the Option B test split (hours where PM2.5 and all inputs are measured).
Two input sets:
  weather only  - the station's PM2.5 from meteorology + calendar (isolates the physics of dilution / removal)
  + neighbours  - also the two neighbour stations at the same hour (what the regression baseline uses)
Forms:
  linear       PM = a + sum b_i x_i
  polynomial   degree 2: adds squares and pairwise products (small ridge penalty)
  power law    box model C ~ E / (u * h): log PM = a + b log(ws) + c log(BLH) + ... (fit on PM > 0, back-transformed)
  boosting     flexible nonlinear reference (gradient-boosted trees), no fixed form
Also fits the box-model exponent directly: PM vs ventilation coefficient VC = wind speed x boundary-layer height.
-> results/physics_regression/forms.csv, ventilation.csv
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))   # repository src/
from data import RESULTS, STATIONS, load, split_labels  # noqa: E402

RAW = "--raw" in sys.argv
OUT = os.path.join(RESULTS, "physics_regression", "raw" if RAW else "")
os.makedirs(OUT, exist_ok=True)
d = load()
if RAW:                                                       # raw EPA values incl. the 727 screened hours
    d["sample_measurement"] = d["pm25_original"]
pm = d.pivot(index="t", columns="site_number", values="sample_measurement")


def frame(st):
    g = d[d.site_number == st].set_index("t")
    loc = g.index - pd.Timedelta(hours=6)
    F = pd.DataFrame(index=g.index)
    F["pm"] = g.sample_measurement
    for s in STATIONS:
        if s != st:
            F[f"nb_{s}"] = pm[s]
    F["ws"] = g.ws10.clip(lower=0.1)
    F["blh"] = g.blh_m.clip(lower=10)
    F["rain"] = g.tp_next_hour_mm.clip(lower=0)
    F["rh"], F["t2m"], F["u10"], F["v10"], F["sp"] = g.rh_pct, g.t2m_c, g.u10, g.v10, g.sp_hpa
    F["hs"], F["hc"] = np.sin(2 * np.pi * loc.hour / 24), np.cos(2 * np.pi * loc.hour / 24)
    F["ds"], F["dc"] = np.sin(2 * np.pi * loc.dayofyear / 365.25), np.cos(2 * np.pi * loc.dayofyear / 365.25)
    F["we"] = (loc.dayofweek >= 5).astype(float)
    return F


WEATHER = ["ws", "blh", "rain", "rh", "t2m", "u10", "v10", "sp", "hs", "hc", "ds", "dc", "we"]


def log_inputs(X):
    """Physics transform for the power-law form: log of the multiplicative drivers, others as they are."""
    Z = X.copy()
    Z["ws"], Z["blh"], Z["rain"] = np.log(X.ws), np.log(X.blh), np.log1p(X.rain)
    for c in [c for c in X if c.startswith("nb_")]:
        Z[c] = np.log(X[c].clip(lower=0.5))
    return Z


rows, vent = [], []
for st in STATIONS:
    F = frame(st)
    lab, _ = split_labels(F.index)["B"]
    nbs = [c for c in F if c.startswith("nb_")]
    for setname, cols in [("weather only", WEATHER), ("+ neighbours", nbs + WEATHER)]:
        ok = F[["pm"] + cols].notna().all(axis=1).to_numpy()
        tr, te = ok & (lab == "train"), ok & (lab == "test")
        Xtr, Xte, ytr, yte = F.loc[tr, cols], F.loc[te, cols], F.pm[tr], F.pm[te]
        preds = {
            "linear": make_pipeline(StandardScaler(), LinearRegression()).fit(Xtr, ytr).predict(Xte),
            "polynomial (degree 2)": make_pipeline(StandardScaler(), PolynomialFeatures(2), Ridge(alpha=1.0)).fit(Xtr, ytr).predict(Xte),
            "boosting (no fixed form)": HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=0).fit(Xtr, ytr).predict(Xte),
        }
        pos = ytr > 0
        lm = make_pipeline(StandardScaler(), LinearRegression()).fit(log_inputs(Xtr[pos]), np.log(ytr[pos]))
        resid = np.log(ytr[pos]) - lm.predict(log_inputs(Xtr[pos]))
        preds["power law (box model)"] = np.exp(lm.predict(log_inputs(Xte))) * np.mean(np.exp(resid))   # smearing back-transform
        for form, p in preds.items():
            e = p - yte.to_numpy()
            rows.append(dict(station=st, inputs=setname, form=form, MAE=np.abs(e).mean(), RMSE=np.sqrt((e ** 2).mean()),
                             R2=1 - (e ** 2).sum() / ((yte - yte.mean()) ** 2).sum(), n_train=int(tr.sum()), n_test=int(te.sum())))
    # box-model exponent: daily means, PM vs ventilation coefficient (no neighbours, no other drivers)
    day = F[["pm", "ws", "blh"]].assign(vc=F.ws * F.blh).dropna()
    day = day.groupby((day.index - pd.Timedelta(hours=6)).date).mean()
    day = day[day.pm > 0]
    b, a = np.polyfit(np.log(day.vc), np.log(day.pm), 1)
    r = np.corrcoef(np.log(day.vc), np.log(day.pm))[0, 1]
    r_lin = np.corrcoef(day.vc, day.pm)[0, 1]
    vent.append(dict(station=st, days=len(day), exponent_b=b, R2_loglog=r ** 2, R2_linear=r_lin ** 2))

R = pd.DataFrame(rows)
R.to_csv(os.path.join(OUT, "forms.csv"), index=False)
V = pd.DataFrame(vent)
V.to_csv(os.path.join(OUT, "ventilation.csv"), index=False)
pd.set_option("display.width", 200)
order = ["linear", "polynomial (degree 2)", "power law (box model)", "boosting (no fixed form)"]
for setname in ["weather only", "+ neighbours"]:
    t = R[R.inputs == setname].pivot_table(index="form", columns="station", values=["MAE", "R2"]).reindex(order)
    t[("MAE", "mean")] = t["MAE"].mean(axis=1); t[("R2", "mean")] = t["R2"].mean(axis=1)
    print(f"\n== {setname}: Option B test split (MAE ug/m3, R2)\n{t.round(3)}")
print(f"\n== box model: daily PM vs ventilation coefficient (ws x BLH), PM ~ VC^b\n{V.round(3)}")
print(f"\nwrote {OUT}")
