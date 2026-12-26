"""Figures and tables of the exploratory analysis (the figure part of the original EDA report script; the PDF report
part is not included). Run through scripts/figures/eda_relabelled.py, which labels the stations Station 1/2/3.
Input: data/processed/aqs_era5_hourly_UTC_2022_2023.csv (as delivered by EPA, before screening).
Output: figures and T_v2_*.csv tables in results/eda/ (or $EDA_OUT_DIR).
The screened dataset is written by scripts/data/05_screen_3sd.py, not here.
"""
import json
import os
import re
from datetime import date
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

ROOT = str(Path(__file__).resolve().parents[1])                 # repository root
FIG = os.environ.get("EDA_OUT_DIR") or os.path.join(ROOT, "results", "eda")
DATA = os.path.join(ROOT, "data", "processed", "aqs_era5_hourly_UTC_2022_2023.csv")
os.makedirs(FIG, exist_ok=True)

# ============================================================================ chart style
ST = ["0032", "0059", "1069"]
COL = {"0032": "#2a78d6", "0059": "#eb6834", "1069": "#1baf7a"}  # validated categorical slots 1-3
INKH, INK2H, MUTEDH, GRIDH, AXISH, SURFH = "#1f1e1c", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#ffffff"
SEQ = ["#f0efec", "#cfe0f6", "#9ec5f4", "#5e9fe9", "#2a78d6", "#184f95"]
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 220, "savefig.bbox": "tight", "font.family": "Arial", "font.size": 8,
                     "figure.facecolor": SURFH, "axes.facecolor": SURFH, "axes.edgecolor": AXISH, "axes.labelcolor": INK2H,
                     "axes.titlesize": 8.6, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlecolor": INKH,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRIDH,
                     "grid.linewidth": .5, "axes.axisbelow": True, "xtick.color": MUTEDH, "ytick.color": MUTEDH,
                     "xtick.labelcolor": INK2H, "ytick.labelcolor": INK2H, "lines.linewidth": 1.8, "legend.frameon": False,
                     "legend.fontsize": 7.4})

d = pd.read_csv(DATA, dtype={"site_number": str})
ORIG_COLS = list(d.columns)
d["t"] = pd.to_datetime(d.datetime_utc, format="%Y-%m-%dT%H:%M:%SZ")
d["tl"] = d.t - pd.Timedelta(hours=6)
d["pm"] = d.sample_measurement
d["year"] = d.t.dt.year
d["month"] = d.t.dt.to_period("M")
meta = d.groupby("site_number")[["latitude", "longitude", "era5_latitude", "era5_longitude"]].first()


def save(fig, name):
    path = os.path.join(FIG, name)
    fig.savefig(path); plt.close(fig)
    return path


# ---------------------------------------------------------------- Fig 1 pipeline diagram
fig, ax = plt.subplots(figsize=(7.4, 1.5)); ax.set_xlim(0, 100); ax.set_ylim(0, 30); ax.axis("off")


def box(x, y, w, h, title, sub, fc):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fc, ec="none"))
    ax.text(x + w / 2, y + h * .68, title, ha="center", va="center", fontsize=7.6, fontweight="bold", color=INKH)
    ax.text(x + w / 2, y + h * .30, sub, ha="center", va="center", fontsize=6.4, color=INK2H)


def arrow(x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=9, color=MUTEDH, linewidth=1.1))


box(1, 18, 19, 10, "EPA AQS Data Mart API", "PM2.5 · 88101 · 3 sites\nhourly + null-data codes", "#e6eefb")
box(1, 2, 19, 10, "ECMWF ERA5 (CDS)", "reanalysis, 0.25° grid\n7 variables, hourly UTC", "#fdeee6")
box(26, 18, 19, 10, "Combine + convert", "local (UTC−6) → UTC\n2022-01-01 → 2023-12-31", "#f3f2ee")
box(26, 2, 19, 10, "Nearest-cell match", "K→°C, Pa→hPa, m→mm\nRH, wind speed, rain t+1", "#f3f2ee")
box(51, 10, 21, 10, "Merged dataset", "52,560 rows × 37 columns\nstation × UTC hour", "#dcefe6")
box(78, 10, 21, 10, "Validation: 19/19 pass", "vs AQS API, EPA AirData,\nlive API, ERA5 NetCDF", "#dcefe6")
arrow(20.8, 23, 25.2, 23); arrow(20.8, 7, 25.2, 7); arrow(45.8, 23, 50.6, 17); arrow(45.8, 7, 50.6, 13); arrow(72.8, 15, 77.2, 15)
ax.text(88.5, 5, "→ exploratory data analysis", ha="center", fontsize=7, color=INK2H, style="italic")
F_PIPE = save(fig, "R1_pipeline.png")

# ---------------------------------------------------------------- Fig 2 study-area map
fig, ax = plt.subplots(figsize=(3.55, 3.3))
for la in (29.25, 29.5):
    for lo in (-98.5, -98.25):
        used = (la, lo) in [(29.5, -98.5), (29.25, -98.25)]
        ax.add_patch(Rectangle((lo - .125, la - .125), .25, .25, fc="#eef4fc" if used else "none", ec=AXISH, lw=.8,
                               ls="-" if used else ":"))
        ax.plot(lo, la, marker="+", color=MUTEDH, ms=7, mew=1)
        ax.text(lo + .008, la - .022, f"{la:.2f}N {abs(lo):.2f}W", fontsize=5.8, color=MUTEDH)
for a, b, txt in [("0032", "1069", "13.8 mi"), ("1069", "0059", "18.2 mi"), ("0032", "0059", "24.9 mi")]:
    xa, ya, xb, yb = meta.loc[a, "longitude"], meta.loc[a, "latitude"], meta.loc[b, "longitude"], meta.loc[b, "latitude"]
    ax.plot([xa, xb], [ya, yb], color=AXISH, lw=.9, ls="--", zorder=1)
    dx, dy = {("0032", "1069"): (0, .012), ("1069", "0059"): (.03, .012), ("0032", "0059"): (.045, -.045)}[(a, b)]
    ax.text((xa + xb) / 2 + dx, (ya + yb) / 2 + dy, txt, fontsize=6.2, color=INK2H, ha="center", bbox=dict(fc="white", ec="none", pad=.6))
for s in ST:
    x, y = meta.loc[s, "longitude"], meta.loc[s, "latitude"]
    ax.scatter(x, y, s=60, color=COL[s], edgecolor="white", linewidth=1.5, zorder=3)
    ax.text(x + (.018 if s != "0032" else -.018), y + .028, f"Station {s}", fontsize=7.2, fontweight="bold", color=INKH,
            ha="left" if s != "0032" else "right")
ax.scatter(-98.4936, 29.4241, marker="*", s=90, color=INKH, zorder=3)
ax.text(-98.4936 - .018, 29.4241 - .012, "Downtown\nSan Antonio", fontsize=6.4, color=INKH, ha="right", va="top")
ax.set_xlim(-98.70, -98.09); ax.set_ylim(29.10, 29.66); ax.set_aspect(1 / np.cos(np.radians(29.4)))
ax.set_xlabel("Longitude (°)"); ax.set_ylabel("Latitude (°)"); ax.set_title("Monitors and ERA5 0.25° grid cells")
ax.add_patch(Rectangle((0, 0), 0, 0, fc="#eef4fc", ec=AXISH, label="ERA5 cell used"))
ax.plot([], [], marker="+", ls="none", color=MUTEDH, label="ERA5 grid point")
ax.plot([], [], color=AXISH, ls="--", label="distance between stations")
ax.legend(loc="lower left", fontsize=6.2)
F_MAP = save(fig, "R2_study_area_map.png")

# ---------------------------------------------------------------- Fig 3 missing heatmap
miss = d.groupby(["site_number", "month"]).pm.apply(lambda x: 100 * x.isna().mean()).unstack()
fig, ax = plt.subplots(figsize=(3.75, 1.85))
bounds = [0, .5, 2, 5, 15, 40, 100]
im = ax.imshow(miss.values, aspect="auto", cmap=ListedColormap(SEQ), norm=BoundaryNorm(bounds, len(SEQ)))
ax.set_yticks(range(3)); ax.set_yticklabels([f"Stn {s}" for s in miss.index])
ax.set_xticks(range(0, 24, 3)); ax.set_xticklabels([m.strftime("%b %y") for m in miss.columns[::3]], fontsize=6.6)
ax.grid(False)
for i in range(3):
    for j in range(24):
        if miss.values[i, j] >= 15:
            ax.text(j, i, f"{miss.values[i, j]:.0f}", ha="center", va="center", fontsize=5.8, color="white")
ax.set_xticks(np.arange(-.5, 24, 1), minor=True); ax.set_yticks(np.arange(-.5, 3, 1), minor=True)
ax.grid(which="minor", color="white", linewidth=1.2); ax.tick_params(which="minor", length=0)
cb = fig.colorbar(im, ax=ax, fraction=.04, pad=.02, ticks=bounds); cb.ax.tick_params(labelsize=6); cb.outline.set_visible(False)
cb.set_label("% of hours missing", fontsize=6.6, color=INK2H)
ax.set_title("Missing PM2.5 by station and month (UTC)")
F_HEAT = save(fig, "R3_missing_heatmap.png")

# ---------------------------------------------------------------- Fig 4 distributions
bins = np.arange(-10, 51, 1)
fig, axes = plt.subplots(1, 3, figsize=(7.4, 1.8), sharey=True)
for ax, s in zip(axes, ST):
    for y, kw in [(2022, dict(histtype="stepfilled", alpha=.35)), (2023, dict(histtype="step", linewidth=1.5))]:
        v = d.loc[(d.site_number == s) & (d.year == y), "pm"].dropna()
        ax.hist(v.clip(upper=50), bins=bins, density=True, color=COL[s], label=f"{y} · median {v.median():.1f}", **kw)
    ax.axvline(0, color=INK2H, lw=.8, ls=":")
    ax.set_title(f"Station {s}"); ax.set_xlabel("PM2.5 (µg/m³)  [> 50 drawn at 50]"); ax.legend(loc="upper right")
axes[0].set_ylabel("Density")
F_DIST = save(fig, "R4_distributions.png")

# ---------------------------------------------------------------- Fig 5 boxplot
fig, ax = plt.subplots(figsize=(3.6, 2.35))
pos, data, cols = [], [], []
for i, s in enumerate(ST):
    for j, y in enumerate((2022, 2023)):
        pos.append(i * 2.6 + j); data.append(d.loc[(d.site_number == s) & (d.year == y), "pm"].dropna()); cols.append(COL[s])
bp = ax.boxplot(data, positions=pos, widths=.7, patch_artist=True, showfliers=True,
                flierprops=dict(marker="o", markersize=1.8, markerfacecolor=MUTEDH, markeredgecolor="none", alpha=.45),
                medianprops=dict(color=INKH, linewidth=1.3), whiskerprops=dict(color=INK2H, lw=.8), capprops=dict(color=INK2H, lw=.8))
for k, (p_, c) in enumerate(zip(bp["boxes"], cols)):
    p_.set_facecolor(c); p_.set_alpha(.8 if k % 2 == 0 else .4); p_.set_edgecolor("white")
ax.axhline(35, color=INK2H, lw=.8, ls="--")
ax.text(pos[-1] + .5, 39, "35 µg/m³ (24-h NAAQS level)", fontsize=6, color=INK2H, ha="right", bbox=dict(fc="white", ec="none", pad=.8))
ax.set_xticks(pos); ax.set_xticklabels([f"{s}\n{y}" for s in ST for y in ("2022", "2023")], fontsize=6.8)
ax.set_ylabel("PM2.5 (µg/m³)"); ax.set_title("Hourly PM2.5 by station and year")
F_BOX = save(fig, "R5_boxplot.png")

# ---------------------------------------------------------------- Fig 6 negatives per month
neg = d.dropna(subset=["pm"]).groupby(["site_number", "month"]).pm.apply(lambda x: 100 * (x < 0).mean()).unstack()
fig, ax = plt.subplots(figsize=(3.6, 2.1))
xm = neg.columns.to_timestamp()
for yy in (2022, 2023):
    ax.axvspan(pd.Timestamp(f"{yy}-04-01"), pd.Timestamp(f"{yy}-09-30"), color="#f3f2ee", zorder=0)
    ax.text(pd.Timestamp(f"{yy}-06-30"), 13.5, "Apr–Sep", fontsize=6.2, color=MUTEDH, ha="center")
for s in ST:
    ax.plot(xm, neg.loc[s].values, color=COL[s], marker="o", ms=2.8, lw=1.4, label=f"Station {s}")
ax.set_ylabel("% of valid hours below 0"); ax.set_ylim(0, 14.5)
ax.legend(loc="upper center", bbox_to_anchor=(.5, -.16), ncol=3, fontsize=6.3)
ax.set_title("Negative readings per month")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y")); ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 4, 7, 10]))
ax.tick_params(axis="x", labelsize=6.4)
F_NEG = save(fig, "R6_negatives.png")

# ---------------------------------------------------------------- Fig 7 holiday episodes (PM2.5 top, BLH bottom; no dual axis)
fig, axes = plt.subplots(2, 2, figsize=(7.4, 2.85), sharex="col", gridspec_kw=dict(height_ratios=[2.1, 1]))
for c, (t0, t1, title) in enumerate([("2022-12-24 12:00", "2022-12-25 12:00", "Christmas Eve 2022"),
                                     ("2022-12-31 12:00", "2023-01-01 12:00", "New Year's Eve 2022 → 2023")]):
    w = d[(d.tl >= t0) & (d.tl <= t1)]
    for s in ST:
        g = w[w.site_number == s]
        axes[0, c].plot(g.tl, g.pm, color=COL[s], lw=1.6, label=f"Station {s}")
    axes[0, c].set_title(f"{title} — local time (UTC−6)"); axes[0, c].set_ylabel("PM2.5 (µg/m³)")
    axes[0, c].axvline(pd.Timestamp(t0[:10]) + pd.Timedelta(days=1), color=MUTEDH, lw=.8, ls=":")
    for (la, lo), g in w.drop_duplicates(["tl", "era5_latitude"]).groupby(["era5_latitude", "era5_longitude"]):
        axes[1, c].plot(g.tl, g.blh_m, color=INK2H if la == 29.5 else "#eb6834", lw=1.2, ls="-" if la == 29.5 else "--",
                        label=f"{la:.2f}N cell" + (" (0032, 1069)" if la == 29.5 else " (0059)"))
    axes[1, c].set_ylabel("BLH (m)"); axes[1, c].set_yscale("log"); axes[1, c].set_ylim(10, 30000)
    axes[1, c].xaxis.set_major_formatter(mdates.DateFormatter("%d %b\n%H:%M")); axes[1, c].tick_params(axis="x", labelsize=6.4)
axes[0, 0].legend(loc="upper left"); axes[1, 0].legend(loc="upper center", fontsize=6, ncol=2); axes[1, 1].legend(loc="upper center", fontsize=6, ncol=2)
F_HOL = save(fig, "R7_holiday_episodes.png")

# ---------------------------------------------------------------- Fig 8 isolated spike
fig, ax = plt.subplots(figsize=(3.6, 2.0))
w = d[(d.t >= "2023-08-08 07:00") & (d.t <= "2023-08-09 07:00")]
for s in ST:
    g = w[w.site_number == s]
    ax.plot(g.t, g.pm, color=COL[s], lw=1.5, marker="o" if s == "1069" else None, ms=2.5, label=f"Station {s}")
ax.annotate("136 µg/m³ at 19:00 UTC\n(no AQS qualifier)", xy=(pd.Timestamp("2023-08-08 19:00"), 136),
            xytext=(pd.Timestamp("2023-08-08 21:00"), 105), fontsize=6.4, color=INKH, arrowprops=dict(arrowstyle="-", color=INK2H, lw=.8))
ax.set_ylabel("PM2.5 (µg/m³)"); ax.set_xlabel("8–9 Aug 2023 (UTC)")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M")); ax.tick_params(axis="x", labelsize=6.4)
ax.legend(loc="upper left", fontsize=6.3); ax.set_title("Single-hour spike at station 1069")
F_SPIKE = save(fig, "R8_spike.png")

# ---------------------------------------------------------------- Fig 9 weather PDFs with means (2 x 4)  [v2: KDE curves + means]
from scipy.stats import gaussian_kde as _kde
w = d.drop_duplicates(["t", "era5_latitude"]).copy()
w["wdir"] = (np.degrees(np.arctan2(-w.u10, -w.v10)) + 360) % 360  # direction the wind blows FROM
cells = [(29.5, "#2a78d6", "-", "Cell A 29.50N 98.50W (stations 0032, 1069)"), (29.25, "#eb6834", "--", "Cell B 29.25N 98.25W (station 0059)")]
panels = [("t2m_c", "Temperature (°C)"), ("d2m_c", "Dew point (°C)"), ("rh_pct", "Relative humidity (%)"), ("ws10", "Wind speed (m/s)"),
          ("wdir", "Wind direction, blowing from"), ("sp_hpa", "Surface pressure (hPa)"), ("blh_m", "Boundary-layer height (m)"),
          ("tp_next_hour_mm", "Rain, wet hours ≥ 0.1 mm (mm/h, log)")]
fig, axes = plt.subplots(2, 4, figsize=(7.4, 3.2))
for ax, (v, lab_) in zip(axes.flat, panels):
    txt = []
    for la, c, ls, lab2 in cells:
        x = w.loc[w.era5_latitude == la, v].values
        if v == "wdir":                      # circular: wrap the kernel around 0/360 and use the vector-mean direction
            g = np.linspace(0, 360, 361); dens = _kde(np.r_[x - 360, x, x + 360], bw_method=.05)(g) * 3
            m = (np.degrees(np.arctan2(np.sin(np.radians(x)).mean(), np.cos(np.radians(x)).mean())) + 360) % 360
        elif v == "tp_next_hour_mm":         # wet hours only, density of log10(rain)
            x = x[x >= .1]; lg = np.log10(x); g10 = np.linspace(-1, 1.3, 300); dens = _kde(lg)(g10); g = 10 ** g10; m = x.mean()
        else:
            lo_, hi_ = np.percentile(x, [.1, 99.9]) if v != "blh_m" else (0, 3200)
            g = np.linspace(lo_, hi_, 400); dens = _kde(x)(g); m = x.mean()
        ax.plot(g, dens, color=c, lw=1.4, ls=ls, label=lab2)
        if ls == "-":
            ax.fill_between(g, dens, color=c, alpha=.12, lw=0)
        ax.axvline(m, color=c, lw=.9, ls=":")
        nd = 0 if v in ("blh_m", "wdir") else 1 if v in ("t2m_c", "d2m_c", "rh_pct", "sp_hpa") else 2
        txt.append(f"{'A' if la == 29.5 else 'B'} {m:.{nd}f}{'°' if v == 'wdir' else ''}")
    ax.set_title(("vector mean " if v == "wdir" else "mean (wet h) " if v == "tp_next_hour_mm" else "mean ") + " · ".join(txt),
                 fontsize=6, fontweight="normal", color=INK2H, loc="left", pad=2)
    ax.set_xlabel(lab_, fontsize=7); ax.set_yticks([]); ax.grid(axis="y", visible=False); ax.set_ylim(0, ax.get_ylim()[1] * 1.05)
    if v == "wdir":
        ax.set_xticks([0, 90, 180, 270, 360]); ax.set_xticklabels(["N", "E", "S", "W", "N"]); ax.set_xlim(0, 360)
    if v == "tp_next_hour_mm":
        ax.set_xscale("log"); ax.set_xticks([.1, 1, 10]); ax.set_xticklabels(["0.1", "1", "10"])
axes[0, 0].set_ylabel("Probability density"); axes[1, 0].set_ylabel("Probability density")
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=2, fontsize=7, bbox_to_anchor=(.5, 1.05))
fig.tight_layout()
F_WX = save(fig, "R9_weather_pdf_v2.png")


# ============================================================================ v2 additions (professor's review comments)
REV = FIG
os.makedirs(REV, exist_ok=True)
from scipy import stats
from scipy.stats import gaussian_kde
from statsmodels.tsa.stattools import acf


def save2(fig, name):
    path = os.path.join(REV, name)
    fig.savefig(path); plt.close(fig)
    return path


d["h"] = d.tl.dt.hour
rng_ = lambda v, n=2: f"{min(v):.{n}f}–{max(v):.{n}f}"

# ---------------------------------------------------------------- V1 every variable: mean and physical-range check
VARS = [("pm", "PM2.5", "µg/m³", -10, 1000, "−10 to 1,000", 2),
        ("t2m_c", "Temperature", "°C", -40, 55, "−40 to 55", 1),
        ("d2m_c", "Dew point", "°C", -50, 35, "−50 to 35 and ≤ temperature", 1),
        ("rh_pct", "Relative humidity", "%", 0, 100, "0 to 100", 1),
        ("ws10", "Wind speed (10 m)", "m/s", 0, 75, "0 to 75", 2),
        ("u10", "u10 (eastward wind)", "m/s", -75, 75, "−75 to 75", 2),
        ("v10", "v10 (northward wind)", "m/s", -75, 75, "−75 to 75", 2),
        ("sp_hpa", "Surface pressure", "hPa", 870, 1085, "870 to 1,085", 1),
        ("blh_m", "Boundary-layer height", "m", 0, 6000, "above 0 to 6,000", 0),
        ("tp_next_hour_mm", "Precipitation", "mm/h", 0, 300, "0 to 300", 2)]
vrows = []
for c, name, unit, lo, hi, rtxt, nd in VARS:
    x = d[c]; ok = x.dropna()
    bad = (ok < lo) | (ok > hi)
    if c == "blh_m":
        bad = bad | (ok <= 0)
    if c == "d2m_c":
        bad = bad | (ok > d.loc[ok.index, "t2m_c"] + 0.05)
    vrows.append(dict(variable=name, unit=unit, valid_range=rtxt, mean=ok.mean(), sd=ok.std(), min=ok.min(), max=ok.max(),
                      missing=int(x.isna().sum()), non_physical=int(bad.sum()), nd=nd))
VT = pd.DataFrame(vrows)
VT.drop(columns="nd").to_csv(f"{REV}/T_v2_variable_summary.csv", index=False)

# ---------------------------------------------------------------- V2 ±3 SD screening (per station, all valid hours 2022-2023)
sd3 = d.groupby("site_number").pm.agg(["mean", "std"])
d["lo3"] = d.site_number.map(sd3["mean"] - 3 * sd3["std"])
d["hi3"] = d.site_number.map(sd3["mean"] + 3 * sd3["std"])
d["out3"] = d.pm.notna() & ((d.pm < d.lo3) | (d.pm > d.hi3))
d["pm3"] = d.pm.where(~d.out3)
scr = d[ORIG_COLS].copy()
scr["pm25_original"] = d.pm; scr["removed_3sd"] = d.out3; scr["sample_measurement"] = d.pm3
scr.loc[d.out3, "qualifier"] = "SD3 - Removed by ±3 SD screening (EDA v2)"      # own reason code for Step 2
# (the screened file itself is written by scripts/data/05_screen_3sd.py with the same rule)

PF = d.pivot(index="t", columns="site_number", values="pm")[ST]
P3 = d.pivot(index="t", columns="site_number", values="pm3")[ST]
p90 = PF.quantile(.9)
hol = lambda x: (x.month == 12 and x.day in (24, 31) and x.hour >= 18) or (x.month == 1 and x.day == 1 and x.hour <= 6) or \
                (x.month == 12 and x.day == 25 and x.hour <= 6)
srows = []
for s in ST:
    g = d[d.site_number == s]; o = g[g.out3]
    oth = [x for x in ST if x != s]
    nb = PF.loc[o.t, oth]
    nbr_hi = 100 * ((nb >= p90[oth]).any(axis=1)).mean()
    srows.append(dict(station=s, mean=sd3.loc[s, "mean"], sd=sd3.loc[s, "std"], lo=g.lo3.iloc[0], hi=g.hi3.iloc[0], removed=len(o),
                      pct=100 * len(o) / g.pm.notna().sum(), r2022=int((o.year == 2022).sum()), r2023=int((o.year == 2023).sum()),
                      low=int((o.pm < o.lo3).sum()), max_kept=g.pm3.max(), nbr_hi=nbr_hi,
                      mjj=100 * o.tl.dt.month.isin([5, 6, 7]).mean(), holiday=int(o.tl.apply(hol).sum())))
ST3 = pd.DataFrame(srows)
ST3.to_csv(f"{REV}/T_v2_3SD_screening.csv", index=False)
N_REM = int(ST3.removed.sum()); PCT_REM = 100 * N_REM / d.pm.notna().sum()
N_MISS_NEW = int(d.pm3.isna().sum())

drows = []
for s in ST:
    for lab_, col in (("Full data", "pm"), ("Screened", "pm3")):
        v = d.loc[d.site_number == s, col].dropna()
        drows.append(dict(station=s, data=lab_, n=len(v), mean=v.mean(), sd=v.std(), median=v.median(), p95=v.quantile(.95),
                          max=v.max(), skew=v.skew(), cv=100 * v.std() / v.mean()))
DS3 = pd.DataFrame(drows)
DS3.to_csv(f"{REV}/T_v2_3SD_descriptive_before_after.csv", index=False)


def relations(Pm, col):
    pairs = [("0032", "1069"), ("0059", "1069"), ("0032", "0059")]
    hr = [Pm[a].corr(Pm[b]) for a, b in pairs]
    cnt = Pm.notna().resample("D").sum(); D = Pm.resample("D").mean().where(cnt >= 18)
    dr = [D[a].corr(D[b]) for a, b in pairs]
    r2 = [Pm[s].corr(Pm[[o for o in ST if o != s]].mean(axis=1)) ** 2 for s in ST]
    ac = [acf(Pm[s], nlags=48, missing="conservative") for s in ST]
    out = {"Hourly correlation between stations (r)": rng_(hr), "Daily-mean correlation between stations (r)": rng_(dr),
           "Variance shared with neighbour mean (R²)": rng_(r2), "Autocorrelation at 1 h": rng_([a[1] for a in ac]),
           "Hours until autocorrelation < 0.5": f"{min(int(np.argmax(a < .5)) for a in ac)}–{max(int(np.argmax(a < .5)) for a in ac)} h"}
    for var, nm in (("t2m_c", "temperature"), ("d2m_c", "dew point"), ("sp_hpa", "surface pressure"), ("v10", "v10")):
        vals = []
        for s in ST:
            g = d[d.site_number == s].set_index("t"); c = g[col].resample("D").count()
            dd = pd.concat([g[col].resample("D").mean(), g[var].resample("D").mean()], axis=1)[c >= 18]
            vals.append(stats.spearmanr(dd.iloc[:, 0], dd.iloc[:, 1], nan_policy="omit").statistic)
        out[f"Daily Spearman ρ, PM2.5 vs {nm}"] = f"{min(vals):+.2f} to {max(vals):+.2f}"
    return out


REL = pd.DataFrame({"Full data": relations(PF, "pm"), "±3 SD screened": relations(P3, "pm3")})
REL.to_csv(f"{REV}/T_v2_3SD_relationships_before_after.csv")

fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.35), gridspec_kw=dict(width_ratios=[1.6, 1]))
ax = axes[0]
ax.scatter(d.t, d.pm, s=.4, color="#d6d5cf", rasterized=True, label="kept hours (all stations)")
for s in ST:
    o = d[(d.site_number == s) & d.out3]
    ax.scatter(o.t, o.pm, s=4, color=COL[s], zorder=3, label=f"removed, {s} (> {sd3.loc[s, 'mean'] + 3 * sd3.loc[s, 'std']:.1f})")
    ax.axhline(sd3.loc[s, "mean"] + 3 * sd3.loc[s, "std"], color=COL[s], lw=.7, ls="--")
ax.set_ylim(-12, 80); ax.set_ylabel("PM2.5 (µg/m³)  [axis cut at 80]")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y")); ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 4, 7, 10]))
ax.tick_params(axis="x", labelsize=6.4); ax.legend(fontsize=5.8, loc="upper left", markerscale=2.2, ncol=2)
ax.set_title("Hours removed by the ±3 SD rule")
ax = axes[1]
mc = d[d.out3].groupby([d.tl.dt.month, "site_number"]).size().unstack(fill_value=0).reindex(range(1, 13), fill_value=0)
bot = np.zeros(12)
for s in ST:
    ax.bar(range(1, 13), mc.get(s, 0), bottom=bot, color=COL[s], width=.75, label=s); bot += mc.get(s, 0).values
ax.set_xticks(range(1, 13)); ax.set_xticklabels(list("JFMAMJJASOND")); ax.set_xlabel("Month (local)")
ax.set_ylabel("Hours removed"); ax.legend(fontsize=6.2); ax.set_title("Removed hours by month")
F_S3 = save2(fig, "V2_3SD_removed_hours.png")

# ---------------------------------------------------------------- V3 probability density functions of PM2.5
xg = np.linspace(-12, 60, 600)
prows = []
fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.25), sharey=True)
for ax, s in zip(axes, ST):
    allv = d.loc[d.site_number == s, "pm"].dropna()
    m, sd = allv.mean(), allv.std()
    ax.axvspan(m + 3 * sd, 60, color="#f3f2ee", zorder=0)
    ax.text(m + 3 * sd + 1, .118, "removed by\n±3 SD rule", fontsize=5.6, color=MUTEDH, va="top")
    for y, kw in [(2022, dict(fill=True)), (2023, dict(fill=False)), ("both", None)]:
        v = allv if y == "both" else d.loc[(d.site_number == s) & (d.year == y), "pm"].dropna()
        k = gaussian_kde(v); dens = k(xg)
        prows.append(dict(station=s, year="2022–23" if y == "both" else y, n=len(v), mean=v.mean(), median=v.median(),
                          mode=xg[np.argmax(dens)], sd=v.std(), skew=v.skew(), within=100 * ((v - m).abs() <= 3 * sd).mean()))
        if y == "both":
            continue
        if kw["fill"]:
            ax.fill_between(xg, dens, color=COL[s], alpha=.3, lw=0, label="2022")
        else:
            ax.plot(xg, dens, color=COL[s], lw=1.5, label="2023")
    ax.axvline(m, color=INKH, lw=1.1, label=f"mean {m:.2f}")
    ax.axvline(allv.median(), color=INKH, lw=1, ls="--", label=f"median {allv.median():.1f}")
    for b in (m - 3 * sd, m + 3 * sd):
        ax.axvline(b, color=MUTEDH, lw=.9, ls=":")
    ax.plot([], [], color=MUTEDH, ls=":", label="mean ± 3 SD")
    ax.set_xlim(-12, 50); ax.set_ylim(0, .125); ax.set_title(f"Station {s}"); ax.set_xlabel("PM2.5 (µg/m³)")
    ax.legend(fontsize=5.6, loc="center right", bbox_to_anchor=(.99, .5), handlelength=1.6)
axes[0].set_ylabel("Probability density (1 / (µg/m³))")
F_PDF = save2(fig, "V2_pdf_pm25.png")
PT = pd.DataFrame(prows); PT.to_csv(f"{REV}/T_v2_pdf_summary.csv", index=False)

# ---------------------------------------------------------------- V4 every variable versus hour of day
wv = d.drop_duplicates(["t", "era5_latitude"]).copy()
HV = [("t2m_c", "Temperature", "°C", 1), ("d2m_c", "Dew point", "°C", 1), ("rh_pct", "Relative humidity", "%", 1),
      ("ws10", "Wind speed", "m/s", 2), ("u10", "u10 (eastward)", "m/s", 2), ("v10", "v10 (northward)", "m/s", 2),
      ("sp_hpa", "Surface pressure", "hPa", 2), ("blh_m", "Boundary-layer height", "m", 0), ("tp_next_hour_mm", "Precipitation", "mm/h", 3)]


def hourstats(x, h):
    ok = x.notna(); x = x[ok].astype(float); h = h[ok]
    gm = x.groupby(h).mean()
    eta2 = ((x.groupby(h).transform("mean") - x.mean()) ** 2).sum() / ((x - x.mean()) ** 2).sum()
    th = 2 * np.pi * h.values / 24
    X = np.column_stack([np.ones(len(x)), np.sin(th), np.cos(th)])
    beta = np.linalg.lstsq(X, x.values, rcond=None)[0]
    rc = np.sqrt(max(0, 1 - ((x.values - X @ beta) ** 2).sum() / ((x.values - x.mean()) ** 2).sum()))
    return dict(mean=x.mean(), peak=int(gm.idxmax()), trough=int(gm.idxmin()), amp=gm.max() - gm.min(), eta2=100 * eta2, rc=rc,
                rlin=np.corrcoef(h.values, x.values)[0, 1], profile=gm)


HS = {}
for s in ST:
    g = d[d.site_number == s]; HS[("pm", s)] = hourstats(g.pm3, g.h)       # Step 3 section: screened PM2.5
for v, *_ in HV:
    for la in (29.5, 29.25):
        g = wv[wv.era5_latitude == la]; HS[(v, la)] = hourstats(g[v], g.h)
hrows = []
for s in ST:
    r = HS[("pm", s)]
    hrows.append(dict(variable="PM2.5", unit="µg/m³", where=f"Station {s}", **{k: r[k] for k in r if k != "profile"}))
for v, nm, unit, nd in HV:
    for la, cell in ((29.5, "A"), (29.25, "B")):
        r = HS[(v, la)]
        hrows.append(dict(variable=nm, unit=unit, where=f"Cell {cell}", **{k: r[k] for k in r if k != "profile"}))
HT = pd.DataFrame(hrows); HT.to_csv(f"{REV}/T_v2_hour_of_day_by_variable.csv", index=False)

fig, axes = plt.subplots(2, 5, figsize=(7.4, 3.25), sharex=True)
hh = np.arange(24)
for ax, (v, nm, unit, nd) in zip(axes.flat, [("pm", "PM2.5", "µg/m³", 1)] + HV):
    if v == "pm":
        for s in ST:
            g = d[d.site_number == s].groupby("h").pm3
            ax.fill_between(hh, g.quantile(.25), g.quantile(.75), color=COL[s], alpha=.1, lw=0)
            ax.plot(hh, g.mean(), color=COL[s], lw=1.4, label=s)
        ax.legend(fontsize=5.4, loc="upper right", handlelength=1)
    else:
        for la, c, ls, lab2 in ((29.5, "#2a78d6", "-", "A"), (29.25, "#eb6834", "--", "B")):
            g = wv[wv.era5_latitude == la].groupby("h")[v]
            if v != "tp_next_hour_mm":
                ax.fill_between(hh, g.quantile(.25), g.quantile(.75), color=c, alpha=.1, lw=0)
            ax.plot(hh, g.mean(), color=c, lw=1.3, ls=ls, label=f"cell {lab2}")
        if v == "t2m_c":
            ax.legend(fontsize=5.4, loc="upper left", handlelength=1.4)
    ax.set_title(f"{nm} ({unit})", fontsize=7)
    ax.set_xticks([0, 6, 12, 18]); ax.tick_params(labelsize=6)
for ax in axes[1]:
    ax.set_xlabel("Local hour (UTC−6)", fontsize=6.4)
fig.tight_layout(h_pad=.6, w_pad=.4)
F_HOUR = save2(fig, "V2_diurnal_all_variables.png")

# PM2.5 vs weather correlation computed separately for each local hour (Spearman, mean of the three stations)
CV = [("t2m_c", "Temperature"), ("d2m_c", "Dew point"), ("rh_pct", "Relative humidity"), ("sp_hpa", "Surface pressure"),
      ("tp_next_hour_mm", "Precipitation"), ("ws10", "Wind speed"), ("u10", "u10 (eastward)"), ("v10", "v10 (northward)"),
      ("blh_m", "Boundary-layer height")]
MH = np.zeros((len(CV), 24)); MA = np.zeros(len(CV))
for i, (v, _) in enumerate(CV):
    MH[i] = [np.mean([stats.spearmanr(*d.loc[(d.site_number == s) & (d.h == h_), ["pm3", v]].dropna().T.values).statistic for s in ST])
             for h_ in range(24)]
    MA[i] = np.mean([stats.spearmanr(*d.loc[d.site_number == s, ["pm3", v]].dropna().T.values).statistic for s in ST])
pd.DataFrame(np.column_stack([MH, MA]), index=[n for _, n in CV], columns=[f"{h_:02d}h" for h_ in range(24)] + ["all hours"]).round(3) \
    .to_csv(f"{REV}/T_v2_pm_weather_correlation_by_hour.csv")
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
DIV = LinearSegmentedColormap.from_list("div", ["#184f95", "#5e9fe9", "#f0efec", "#f08a6c", "#b8232f"])
M = np.column_stack([MH, np.full(len(CV), np.nan), MA])
fig, ax = plt.subplots(figsize=(7.4, 2.75))
im = ax.imshow(M, cmap=DIV, norm=TwoSlopeNorm(0, -.5, .5), aspect="auto")
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        if not np.isnan(M[i, j]):
            ax.text(j, i, f"{M[i, j]:.2f}".replace("0.", ".").replace("-.", "−."), ha="center", va="center", fontsize=4.6,
                    color="white" if abs(M[i, j]) > .3 else INKH, fontweight="bold" if j == 25 else None)
ax.set_yticks(range(len(CV))); ax.set_yticklabels([n for _, n in CV], fontsize=6.6)
ax.set_xticks(list(range(24)) + [25]); ax.set_xticklabels([str(h_) for h_ in range(24)] + ["all"], fontsize=6)
ax.set_xlabel("Local hour (UTC−6)", fontsize=6.6); ax.grid(False)
for sp_ in ax.spines.values():
    sp_.set_visible(False)
cb = fig.colorbar(im, ax=ax, fraction=.025, pad=.015); cb.set_label("Spearman ρ with PM2.5", fontsize=6.4)
cb.ax.tick_params(labelsize=5.8); cb.outline.set_visible(False)
ax.set_title("Correlation of PM2.5 with each weather variable, computed separately for every hour of the day (mean of 3 stations)")
F_HCOR = save2(fig, "V2_pm_weather_correlation_by_hour.png")

# ============================================================================ v2 review round 2: weather PDFs, code sources, correlation matrices
# ---------------------------------------------------------------- W1 PDFs of every meteorological variable (each ERA5 cell-hour once)
WXV = [("t2m_c", "Temperature", "°C", 1), ("d2m_c", "Dew point", "°C", 1), ("rh_pct", "Relative humidity", "%", 1),
       ("ws10", "Wind speed", "m/s", 2), ("u10", "u10 (eastward wind)", "m/s", 2), ("v10", "v10 (northward wind)", "m/s", 2),
       ("wdir", "Wind direction (from)", "°", 0), ("sp_hpa", "Surface pressure", "hPa", 1), ("blh_m", "Boundary-layer height", "m", 0),
       ("tp_next_hour_mm", "Precipitation (wet hours)", "mm/h", 2)]
ww = d.drop_duplicates(["t", "era5_latitude"]).copy()
ww["wdir"] = (np.degrees(np.arctan2(-ww.u10, -ww.v10)) + 360) % 360
wrows = []
fig, axes = plt.subplots(2, 5, figsize=(7.4, 3.5))
for ax, (v, nm, unit, nd) in zip(axes.flat, WXV):
    for la, c, ls, cell in ((29.5, "#2a78d6", "-", "A"), (29.25, "#eb6834", "--", "B")):
        x = ww.loc[ww.era5_latitude == la, v].values.astype(float)
        wet = None
        if v == "wdir":
            g = np.linspace(0, 360, 361); dens = gaussian_kde(np.r_[x - 360, x, x + 360], bw_method=.05)(g) * 3
            m = (np.degrees(np.arctan2(np.sin(np.radians(x)).mean(), np.cos(np.radians(x)).mean())) + 360) % 360
            med = np.nan; sdv = np.nan; skw = np.nan
        elif v == "tp_next_hour_mm":
            wet = 100 * (x >= .1).mean(); xw = x[x >= .1]
            g10 = np.linspace(-1, 1.3, 300); dens = gaussian_kde(np.log10(xw))(g10); g = 10 ** g10
            m, med, sdv, skw = xw.mean(), np.median(xw), xw.std(ddof=1), pd.Series(xw).skew()
        else:
            lo_, hi_ = (0, 3200) if v == "blh_m" else np.percentile(x, [.1, 99.9])
            g = np.linspace(lo_, hi_, 400); dens = gaussian_kde(x)(g)
            m, med, sdv, skw = x.mean(), np.median(x), x.std(ddof=1), pd.Series(x).skew()
        mode = g[np.argmax(dens)]
        ax.plot(g, dens, color=c, lw=1.3, ls=ls, label=f"cell {cell}")
        if ls == "-":
            ax.fill_between(g, dens, color=c, alpha=.12, lw=0)
        ax.axvline(m, color=c, lw=.9, ls=":")
        wrows.append(dict(variable=nm, unit=unit, cell=cell, n=len(x) if wet is None else int((x >= .1).sum()), mean=m, median=med,
                          mode=mode, sd=sdv, skew=skw, wet_pct=wet, nd=nd))
    ax.set_title(nm, fontsize=6.6); ax.set_yticks([]); ax.grid(axis="y", visible=False); ax.tick_params(labelsize=5.8)
    ax.set_xlabel(unit, fontsize=6)
    if v == "wdir":
        ax.set_xticks([0, 90, 180, 270, 360]); ax.set_xticklabels(["N", "E", "S", "W", "N"]); ax.set_xlim(0, 360)
    if v == "tp_next_hour_mm":
        ax.set_xscale("log"); ax.set_xticks([.1, 1, 10]); ax.set_xticklabels(["0.1", "1", "10"])
axes[0, 0].set_ylabel("Probability density", fontsize=6.4); axes[1, 0].set_ylabel("Probability density", fontsize=6.4)
h_, l_ = axes[0, 0].get_legend_handles_labels()
fig.legend(h_, ["29.50°N, 98.50°W (Stations 1 and 3)", "29.25°N, 98.25°W (Station 2)"], loc="upper center", ncol=2, fontsize=6.6,
           bbox_to_anchor=(.5, 1.04))
fig.tight_layout(h_pad=.8, w_pad=.5)
F_WXPDF = save2(fig, "V2_pdf_all_weather.png")
WT = pd.DataFrame(wrows); WT.drop(columns="nd").to_csv(f"{REV}/T_v2_pdf_weather_summary.csv", index=False)

# ---------------------------------------------------------------- W2 where the missing-data reason codes come from (fig: data flow)
fig, ax = plt.subplots(figsize=(7.4, 1.35)); ax.set_xlim(0, 100); ax.set_ylim(0, 20); ax.axis("off")
for x0, w0, t1, t2, fc in [(0, 18, "TCEQ monitors", "operator of 0032, 0059, 1069\n(AQS agency code 1035)", "#e6eefb"),
                           (21, 19, "EPA AQS database", "hourly value or null code\nfrom the Qualifiers table", "#f3f2ee"),
                           (43, 19, "AQS Data Mart API", "sampleData/bySite returns\nevery hour, null rows too", "#f3f2ee"),
                           (65, 16, "Our merged file", "column qualifier,\ncopied verbatim", "#dcefe6"),
                           (84, 16, "v2 screening", "adds code SD3 for\n727 removed hours", "#fdeee6")]:
    ax.add_patch(FancyBboxPatch((x0 + .5, 2), w0 - 1, 16, boxstyle="round,pad=0.3,rounding_size=1", fc=fc, ec="none"))
    ax.text(x0 + w0 / 2, 13.2, t1, ha="center", va="center", fontsize=7, fontweight="bold", color=INKH)
    ax.text(x0 + w0 / 2, 7, t2, ha="center", va="center", fontsize=5.8, color=INK2H)
for x1 in (18.6, 40.6, 62.6, 81.6):
    ax.add_patch(FancyArrowPatch((x1, 10), (x1 + 2.6, 10), arrowstyle="-|>", mutation_scale=8, color=MUTEDH, lw=1))
F_CODES = save2(fig, "V2_reason_code_sources.png")
QUAL = d[d.pm.isna()].qualifier.value_counts()          # verbatim AQS strings in the original data

# ---------------------------------------------------------------- W3 correlation matrix of every variable at each station (screened PM2.5)
CMV = [("pm_own", "PM2.5 (this station)"), ("pm_n1", "PM2.5 neighbour 1"), ("pm_n2", "PM2.5 neighbour 2"), ("t2m_c", "Temperature"),
       ("d2m_c", "Dew point"), ("rh_pct", "Relative humidity"), ("sp_hpa", "Surface pressure"), ("ws10", "Wind speed"),
       ("u10", "u10 (eastward)"), ("v10", "v10 (northward)"), ("blh_m", "Boundary-layer height"), ("tp_next_hour_mm", "Precipitation")]
P3w = d.pivot(index="t", columns="site_number", values="pm3")[ST]
CM = {}
for s in ST:
    o = [x for x in ST if x != s]
    g = d[d.site_number == s].set_index("t")[["t2m_c", "d2m_c", "rh_pct", "sp_hpa", "ws10", "u10", "v10", "blh_m", "tp_next_hour_mm"]]
    g = g.join(P3w[s].rename("pm_own")).join(P3w[o[0]].rename("pm_n1")).join(P3w[o[1]].rename("pm_n2"))
    CM[s] = g[[k for k, _ in CMV]].corr(method="spearman")
    CM[s].round(3).to_csv(f"{REV}/T_v2_correlation_matrix_{s}.csv")
fig = plt.figure(figsize=(7.4, 7.3))
gs = fig.add_gridspec(2, 2, hspace=.2, wspace=.08)
labs_ = [n for _, n in CMV]
for k, s in enumerate(ST):
    ax = fig.add_subplot(gs[k // 2, k % 2])
    o = [x for x in ST if x != s]
    M_ = CM[s].values.copy(); M_[np.triu_indices_from(M_, 1)] = np.nan
    im_ = ax.imshow(M_, cmap=DIV, norm=TwoSlopeNorm(0, -1, 1))
    for i in range(len(CMV)):
        for j in range(i + 1):
            ax.text(j, i, f"{M_[i, j]:.2f}".replace("0.", ".").replace("-.", "−.") if i != j else "1", ha="center", va="center",
                    fontsize=4.6, color="white" if abs(M_[i, j]) > .55 else INKH)
    yl = [l.replace("neighbour 1", f"at {o[0]}").replace("neighbour 2", f"at {o[1]}") for l in labs_]
    ax.set_yticks(range(len(CMV))); ax.set_yticklabels(yl if k % 2 == 0 else [""] * len(CMV), fontsize=5.6)
    ax.set_xticks(range(len(CMV))); ax.set_xticklabels([str(i + 1) for i in range(len(CMV))], fontsize=5.4)
    ax.grid(False); [sp_.set_visible(False) for sp_ in ax.spines.values()]
    ax.set_title(f"Station {s}", fontsize=7.6)
axk = fig.add_subplot(gs[1, 1]); axk.axis("off")
cax = axk.inset_axes([.04, .9, .9, .045]); cb = fig.colorbar(im_, cax=cax, orientation="horizontal")
cb.set_label("Spearman ρ (hourly, ±3 SD-screened PM2.5)", fontsize=6.4); cb.ax.tick_params(labelsize=5.6); cb.outline.set_visible(False)
axk.text(.04, .68, "Column numbers = row order:\n" + "\n".join(f"{i + 1}  {n}" for i, n in enumerate(labs_)), fontsize=5.8, va="top",
         color=INK2H, transform=axk.transAxes)
F_CORRM = save2(fig, "V2_correlation_matrix_by_station.png")
